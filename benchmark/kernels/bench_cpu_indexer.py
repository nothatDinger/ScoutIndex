"""Compare C4 scorers or benchmark the full CPU scoring and Top-K path."""

import argparse
import hashlib
import random
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel, _value_table


def load_baseline(ref):
    source = "python/sglang/srt/layers/attention/dsv4/cpu_indexer.cpp"
    repo = Path(__file__).resolve().parents[2]
    code = subprocess.check_output(
        ["git", "-C", repo, "cat-file", "blob", f"{ref}:{source}"]
    )
    # load_inline builds in a temporary directory. Resolve the selector from
    # the same revision as the scorer, including when benchmarking HEAD.
    for suffix in ("mailbox", "topk"):
        header = source.replace(".cpp", f"_{suffix}.h")
        include = f'#include "{Path(header).name}"'.encode()
        if include in code:
            content = subprocess.check_output(
                ["git", "-C", repo, "cat-file", "blob", f"{ref}:{header}"]
            )
            code = code.replace(include, content, 1).replace(include, b"")
    return load_inline(
        "index_baseline_" + hashlib.sha256(code).hexdigest()[:16],
        cpp_sources=code.decode(),
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        with_cuda=False,
        no_implicit_headers=True,
    )


def check_amx(score, fp4, threads, length, lut):
    """Exercise all four K slices and the partial tail before timing."""
    # Small, exactly representable values give an exact FP32 reference.
    # Vary both the keys and the head weights to catch a misplaced result.
    q = (torch.arange(64 * 128).reshape(64, 128) % 7 - 2).float()
    weights = (torch.arange(64) % 5 + 1).float()
    codes = (torch.arange(64 * 128).reshape(64, 128) % 5).byte()
    dense = codes.float() * 0.5
    if fp4:
        packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        keys = packed.view(1, 4, 16, 4, 16)
        scales = torch.full((1, 4, 16, 4), 127, dtype=torch.uint8)
    else:
        keys = dense.to(torch.float8_e4m3fn).view(torch.uint8).view(1, 4, 16, 8, 16)
        scales = torch.ones(1, 4, 16, 1)
    pages = torch.zeros((length + 63) // 64, dtype=torch.int32)
    expected = (dense @ q.T).relu() @ weights
    actual = score(q, weights, keys, scales, pages, length, lut, threads)
    torch.testing.assert_close(
        actual, expected[torch.arange(length) % 64], rtol=0, atol=0
    )


def bench_p0(args, kernel, q, weights, cache, table, lut, length):
    """Pair all four modes on the same rows with a fixed scoring backend."""
    rows, k = table.size(0), 512
    active = [(r, length) for r in range(rows)]
    score = kernel.fp4_scores if args.fp4 else kernel.fp8_scores
    batch = kernel.fp4_batch_topk if args.fp4 else kernel.fp8_batch_topk
    modes = ("original", "avx512_topk", "batch", "batch+avx512_topk")
    results = [torch.empty(rows, k, dtype=torch.int32) for _ in modes]
    times = [[] for _ in modes]
    hits = [0] * len(modes)
    tie_changes = [0] * len(modes)
    rng = random.Random(5327)
    warmup = 4
    for step in range(warmup + args.rounds):
        layer = step % len(cache)
        keys, scales = cache[layer]
        query, w = q[layer], weights[layer]
        order = list(range(len(modes)))
        rng.shuffle(order)
        for mode in order:
            out = results[mode]
            simd = mode in (1, 3)
            used = 0
            start = perf_counter_ns()
            if mode >= 2:
                used, _ = batch(
                    query, w, keys, scales, table, active, lut, args.threads, out, simd
                )
            else:
                for r in range(rows):
                    logits = score(
                        query[r],
                        w[r],
                        keys,
                        scales,
                        table[r],
                        length,
                        lut,
                        args.threads,
                    )
                    if simd:
                        used += kernel.select_topk(logits, out[r])
                    else:
                        out[r].copy_(logits.topk(k, sorted=False).indices)
            elapsed = (perf_counter_ns() - start) / 1e6
            if step >= warmup:
                times[mode].append(elapsed)
                hits[mode] += used
        reference = results[0].sort(dim=1).values
        for mode in range(1, len(modes)):
            actual = results[mode].sort(dim=1).values
            # Only recompute mismatches, outside the timed region. Ties
            # may change membership but must preserve the score multiset.
            for r in (actual != reference).any(dim=1).nonzero().flatten().tolist():
                ids = actual[r].long()
                if ids[0] < 0 or ids[-1] >= length or (ids[1:] == ids[:-1]).any():
                    raise AssertionError(f"{modes[mode]} returned invalid indices")
                logits = score(
                    query[r], w[r], keys, scales, table[r], length, lut, args.threads
                )
                torch.testing.assert_close(
                    logits[ids].sort().values,
                    logits[reference[r].long()].sort().values,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                    msg=f"{modes[mode]} Top-K mismatch on layer {layer}, row {r}",
                )
                tie_changes[mode] += 1

    print(
        f"{'FP4' if args.fp4 else 'FP8'} | {'AMX-BF16' if args.amx else 'FP32'} | "
        f"{args.threads} threads | {args.rounds} paired rounds | {rows} x {length} -> {k}"
    )
    print("CPU score + select       p50 ms   p95 ms   paired speedup   AVX-512 rows")
    for mode, samples in enumerate(times):
        speedup = median(a / b for a, b in zip(times[0], samples, strict=True))
        p95 = sorted(samples)[(len(samples) * 95 - 1) // 100]
        print(
            f"{modes[mode]:22} {median(samples):8.3f} {p95:8.3f}"
            f" {speedup:14.3f}x   {hits[mode]}/{rows * args.rounds}"
        )
    print(
        f"Verified {(warmup + args.rounds) * rows} Top-{k} rows per mode including warmup"
    )
    print(
        "Rows with different tied indices", dict(zip(modes, tie_changes, strict=True))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--baseline-ref", help="Git revision of the reference kernel"
    )
    comparison.add_argument(
        "--amx",
        action="store_true",
        help="Compare AVX-512 to AMX-BF16 or use AMX as the fixed --p0 scorer",
    )
    parser.add_argument(
        "--p0",
        action="store_true",
        help="Compare row/batch scoring with PyTorch and exact AVX-512 Top-K",
    )
    parser.add_argument(
        "--threads", type=int, required=True, help="OpenMP threads in each kernel"
    )
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument(
        "--fp4", action="store_true", help="Use packed FP4 keys (default FP8)"
    )
    args = parser.parse_args()
    if not (args.p0 or args.amx or args.baseline_ref):
        parser.error("choose --baseline-ref, --amx or --p0")
    if args.p0 and args.baseline_ref:
        parser.error("--p0 uses the scorer in this checkout")
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")

    torch.manual_seed(5136)
    torch.set_num_threads(1)
    current = _cpu_kernel()
    name = "fp4_scores" if args.fp4 else "fp8_scores"
    native = getattr(current, name)
    if args.amx:
        try:
            amx_kernel = _cpu_kernel(amx=True)
        except (ImportError, OSError, RuntimeError) as exc:
            parser.error(f"AMX benchmark unavailable: {exc}")
        reason = amx_kernel.amx_unavailable_reason()
        if reason:
            parser.error(f"AMX benchmark unavailable: {reason}")
        score = (native, getattr(amx_kernel, name))
    elif not args.p0:
        score = (getattr(load_baseline(args.baseline_ref), name), native)
    if args.p0 and not current.avx512_topk_available():
        parser.error("--p0 requires AVX-512F and POPCNT")

    # A single rank's share of a batch of 32 at TP4, with 69,224 compressed slots.
    rows, length, page, layers, heads = 8, 8653, 64, 21, 64
    num_pages = rows * ((length + page - 1) // page)
    table = torch.randperm(num_pages, dtype=torch.int32).reshape(rows, -1)
    dtype = torch.float8_e4m3fn
    lut = _value_table(None if args.fp4 else dtype)
    if args.amx:
        try:
            check_amx(score[1], args.fp4, args.threads, length, lut)
        except (amx_kernel.AMXUnavailable, AssertionError) as exc:
            parser.error(f"AMX preflight failed: {exc}")
        print(f"AMX preflight passed: {length} exact scores", flush=True)
    q = torch.randn(layers, rows, heads, 128).to(dtype).float()
    if (args.amx or args.p0) and args.fp4:
        q = lut[torch.randint(16, q.shape)]
    weights = torch.randn(layers, rows, heads)
    cache = []
    for _ in range(layers):
        if args.fp4:
            payload = torch.randint(256, (num_pages, 64 * page), dtype=torch.uint8)
            scales = torch.randint(123, 131, (num_pages, 4 * page), dtype=torch.uint8)
        else:
            payload = torch.randn(num_pages, 128 * page).to(dtype).view(torch.uint8)
            scales = torch.rand(num_pages, page).view(torch.uint8)
        cache.append(
            index_key_views(
                torch.cat((payload, scales), dim=1), None, page, args.fp4, False
            )
        )

    if args.p0:
        return bench_p0(
            args,
            amx_kernel if args.amx else current,
            q,
            weights,
            cache,
            table,
            lut,
            length,
        )

    # Rotate layer working sets and balance which implementation reads them first.
    order = [0, 1] * ((args.rounds + 1) // 2)
    random.Random(5327).shuffle(order)
    warmup = [0, 1] * 3
    times = [[], []]
    max_error = 0.0
    max_relative_l2 = 0.0
    matches = []
    topk = 512
    for step, first in enumerate(warmup + order[: args.rounds]):
        layer = step % layers
        keys, scales = cache[layer]
        logits = {}
        for mode in (first, 1 - first):
            start = perf_counter_ns()
            scores = [
                score[mode](
                    q[layer, row],
                    weights[layer, row],
                    keys,
                    scales,
                    table[row],
                    length,
                    lut,
                    args.threads,
                )
                for row in range(rows)
            ]
            elapsed = (perf_counter_ns() - start) / 1e6
            logits[mode] = torch.stack(scores)
            if step >= len(warmup):
                times[mode].append(elapsed)
        if args.amx:
            if not all(torch.isfinite(v).all() for v in logits.values()):
                raise RuntimeError("Nonfinite scores in AMX comparison")
            diff = logits[0] - logits[1]
            max_error = max(max_error, diff.abs().max().item())
            max_relative_l2 = max(
                max_relative_l2,
                (diff.norm() / logits[0].norm().clamp_min(1e-12)).item(),
            )
            # ReLU ties can reorder selected indices. Compare sets per row.
            selected = [logits[i].topk(topk, sorted=False).indices for i in (0, 1)]
            mask = torch.zeros_like(logits[0], dtype=torch.bool)
            mask.scatter_(1, selected[0], True)
            matches.extend(mask.gather(1, selected[1]).sum(1).tolist())
        else:
            torch.testing.assert_close(
                logits[0].view(torch.int32), logits[1].view(torch.int32), rtol=0, atol=0
            )

    paired = median(new / old for old, new in zip(*times))
    print(
        f"{'FP4' if args.fp4 else 'FP8'} | {args.threads} threads | {args.rounds} measured pairs"
    )
    labels = ("AVX-512", "AMX-BF16") if args.amx else ("baseline", "current")
    print(
        f"Median score time (8 rows): {median(times[0]):.3f} ms {labels[0]}, {median(times[1]):.3f} ms {labels[1]}"
    )
    print(f"Median paired change: {(paired - 1) * 100:+.1f}%")
    if args.amx:
        print(f"Median paired speedup: {1 / paired:.3f}x")
        print(
            f"Maximum absolute error: {max_error:.6g}, maximum relative L2: {max_relative_l2:.6g}"
        )
        print(
            f"Top-{topk} overlap: {sum(matches) / (len(matches) * topk):.6%}, worst row {min(matches)}/{topk}"
        )
    else:
        print(
            f"{rows * length * (args.rounds + len(warmup)):,} logits matched bit for bit"
        )


if __name__ == "__main__":
    main()
