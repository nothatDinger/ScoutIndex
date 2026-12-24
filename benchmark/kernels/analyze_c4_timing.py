"""Summarize sampled DeepSeek V4 decode replays from one TP group per directory."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

LAYER_TIMES = (
    "preceding_ms",
    "gap_ms",
    "h2d_ms",
    "next_stage_ms",
    "d2h_ms",
    "cpu_ms",
    "q_wait_ms",
    "k_wait_ms",
    "score_ms",
    "select_ms",
)


def model_layout(row):
    return tuple(
        (layer["layer"], layer["ratio"], tuple(sorted(layer)))
        for layer in row.get("model_layers", [])
    )


def model_totals(row):
    """Sum main-stream spans on a single rank, separating nested markers."""
    totals = Counter()
    for layer in row["model_layers"]:
        name = {0: "swa", 4: "csa", 128: "hca"}.get(layer["ratio"], "other")
        totals["gpu_" + name + "_attn_ms"] += layer["attention_ms"]
        for field in ("attn_prepare_ms", "mlp_prepare_ms", "mlp_finish_ms"):
            totals["gpu_boundary_ms"] += layer[field]
        totals["gpu_mlp_ms"] += layer["mlp_ms"]
        for field in ("predict_ms", "index_query_ms", "index_compress_ms"):
            if field in layer:
                totals["gpu_" + field] += layer[field]
    return totals


def read_groups(directory, bs, tp, skip):
    groups = defaultdict(dict)
    sources = {}
    for path in sorted(directory.glob("c4-rank*-pid*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["bs"] != bs:
                    continue
                rank = row["rank"]
                if sources.setdefault(rank, path) != path:
                    raise ValueError(f"Mixed runs in {directory} for rank {rank}")
                group = groups[row["forward"]]
                if rank in group:
                    raise ValueError(
                        f"Duplicate forward {row['forward']} on rank {rank}"
                    )
                group[rank] = row
    if len(sources) != tp:
        raise ValueError(
            f"Found {len(sources)} ranks for bs={bs} in {directory}, expected {tp}"
        )
    complete = []
    for fid, group in sorted(groups.items()):
        if len(group) != tp:
            continue
        rows = [group[r] for r in sorted(group)]
        shapes = {
            (
                r["bucket"],
                r["length_sum"],
                r["backend"],
                model_layout(r),
                tuple(layer["layer"] for layer in r.get("layers", [])),
            )
            for r in rows
        }
        if len(shapes) != 1:
            raise ValueError(
                f"Inconsistent rank metadata at forward {fid} in {directory}"
            )
        if complete and len(rows[0].get("layers", [])) != len(
            complete[0][0].get("layers", [])
        ):
            raise ValueError(f"Inconsistent CSA count at forward {fid} in {directory}")
        if complete and model_layout(rows[0]) != model_layout(complete[0][0]):
            raise ValueError(
                f"Inconsistent model probes at forward {fid} in {directory}"
            )
        complete.append(rows)
    trimmed = complete[skip:]
    if not trimmed:
        raise ValueError(f"No complete steps after --skip {skip} in {directory}")
    return trimmed, len(groups) - len(complete)


def step_metrics(rows):
    """Reduce each complete step separately. TP ranks run concurrently."""
    values = {}
    for metric in ("period_ms", "graph_ms", "probe_ms"):
        values[metric] = median(r[metric] for r in rows)
    values["max_rank_period_ms"] = max(r["period_ms"] for r in rows)
    values["probe_minus_graph_ms"] = values["probe_ms"] - values["graph_ms"]
    if rows[0].get("model_layers"):
        totals = [model_totals(row) for row in rows]
        values.update({field: median(t[field] for t in totals) for field in totals[0]})
    if not rows[0].get("layers"):
        return values
    for metric in ("head_ms", "prepare_ms", "prepare_gap_ms", "tail_ms"):
        values[metric] = median(r[metric] for r in rows)
    for metric in ("metadata_wait_ms", "worker_idle_wait_ms", "previous_step_wait_ms"):
        if all(metric in r for r in rows):
            values["max_rank_" + metric] = max(r[metric] for r in rows)
    for metric in LAYER_TIMES:
        totals = [sum(layer[metric] for layer in r["layers"]) for r in rows]
        values[metric] = median(totals)
        if metric in ("cpu_ms", "gap_ms"):
            values["max_rank_" + metric] = max(totals)
    services = [
        sum(max(0, layer["cpu_ms"] - layer["q_wait_ms"]) for layer in r["layers"])
        for r in rows
    ]
    values["max_rank_service_ms"] = max(services)
    values["service_spread_ms"] = max(services) - median(services)
    values["max_rank_score_ms"] = max(
        sum(layer["score_ms"] for layer in r["layers"]) for r in rows
    )
    values["sum_layer_max_gap_ms"] = sum(
        max(item["gap_ms"] for item in layers)
        for layers in zip(*(r["layers"] for r in rows), strict=True)
    )
    for metric in (
        "d2h_wait_ms",
        "tp_gather_ms",
        "prefetch_join_ms",
        "swap_ms",
        "tail_merge_ms",
        "q_to_consumer_ms",
    ):
        if any(metric in layer for layer in rows[0]["layers"]):
            values["max_rank_" + metric] = max(
                sum(layer.get(metric, 0) for layer in r["layers"]) for r in rows
            )
    if rows[0]["layers"][0].get("gpu_resident"):
        values["first_gpu_segment_ms"] = median(
            r["layers"][0]["gpu_segment_ms"] for r in rows
        )
    else:
        values["first_gap_ms"] = median(r["layers"][0]["gap_ms"] for r in rows)
    return values


def print_stats(name, samples):
    values = sorted(samples)
    p95 = values[math.ceil(0.95 * len(values)) - 1]
    print(f"{name:27} {mean(values):9.3f} {median(values):9.3f} {p95:9.3f}")


def summarize(directory, bs, tp, skip):
    groups, dropped = read_groups(directory, bs, tp, skip)
    steps = [step_metrics(group) for group in groups]
    first = groups[0][0]
    lengths = [
        g[0]["length_sum"] / bs for g in groups if g[0]["length_sum"] is not None
    ]
    print(f"\n{directory}  {first['backend']}  BS={bs}  TP={tp}")
    print(
        f"{len(steps)} complete samples, {dropped} unmatched, {skip} warmup samples excluded"
    )
    if lengths:
        print(f"Average sequence length range {min(lengths):.1f} to {max(lengths):.1f}")
    if first.get("model_layers"):
        model = first["model_layers"]
        print(
            f"{len(model)} GPU layers by compression ratio {dict(Counter(layer['ratio'] for layer in model))}, "
            f"{sum('predict_ms' in layer for layer in model)} predictions, "
            f"{sum('index_query_ms' in layer for layer in model)} current mailbox queries, "
            f"{sum('index_compress_ms' in layer for layer in model)} index compressions. "
            "These intervals are included in attention. Boundary includes communication and normalization."
        )
    if first.get("layers"):
        layers = first["layers"]
        for r in groups[0]:
            if "observed_cpus" in r:
                print(
                    f"rank {r['rank']} pinned={r['pinned_cpus']} observed={r['observed_cpus']}"
                )
        print(
            f"{len(layers)} CSA, {sum(lay['predicted'] for lay in layers)} predicted, "
            f"{sum(lay['staged_next'] for lay in layers)} next transfers in TopK, "
            f"{layers[0]['threads']} threads/rank"
        )
        scored = [
            lay
            for group in groups
            for row in group
            for lay in row["layers"]
            if lay["rows"] and not lay.get("gpu_resident")
        ]
        if scored:
            if any("compact_rows" in s for s in scored):
                compact = sum(s.get("compact_rows", 0) for s in scored)
                print(
                    f"Compact tail merge on {compact}/{sum(s['rows'] for s in scored)} CPU-scored rows"
                )
            if all("batch_rows" in s for s in scored):
                rows = sum(s["rows"] for s in scored)
                print(
                    f"AVX-512 TopK on {sum(s['avx512_topk_rows'] for s in scored)}/{rows} scored rows, "
                    f"batched {sum(s['batch_rows'] for s in scored)}/{rows} rows "
                    f"in {sum(s['batch_calls'] for s in scored)} native calls"
                )
            if all("projection_rows" in s for s in scored):
                counts = sorted({s["projection_rows"] for s in scored})
                print(
                    f"Query projection rows/rank {counts} for bucket {first['bucket']}"
                )
            for flag in ("short_lut", "pipelined", "fused_query"):
                if all(flag in s for s in scored):
                    print(
                        f"{flag} on {sum(s[flag] for s in scored)}/{len(scored)} scored layers"
                    )
            if all("amx" in s for s in scored):
                print(
                    f"AMX-BF16 selected on {sum(s['amx'] for s in scored)}/{len(scored)} scored layers across ranks"
                )
            print(
                f"Per scored layer and rank: mean {mean(s['slots'] for s in scored):.1f} slots, "
                f"{mean(s['deferred'] > 0 for s in scored):.1%} deferred, "
                f"{mean(s['k_wait_ms'] > 0 for s in scored):.1%} entered K wait"
            )
    print(f"{'ms per step':27} {'mean':>9} {'p50':>9} {'p95':>9}")
    for name in steps[0]:
        print_stats(name, [s[name] for s in steps])
    if first.get("layers"):
        print("\nPer-rank p50 of step totals (ms)")
        print("rank       gap       cpu     score    select    q_wait    k_wait")
        for records in zip(*groups, strict=True):
            row = [
                median(sum(layer[k] for layer in r["layers"]) for r in records)
                for k in (
                    "gap_ms",
                    "cpu_ms",
                    "score_ms",
                    "select_ms",
                    "q_wait_ms",
                    "k_wait_ms",
                )
            ]
            print(f"{records[0]['rank']:4}" + "".join(f"{v:10.3f}" for v in row))
        skew = []
        gaps = defaultdict(list)
        for group in groups:
            for layers in zip(*(r["layers"] for r in group), strict=True):
                stamps = [item["submit_ns"] for item in layers]
                if None not in stamps:
                    skew.append((max(stamps) - min(stamps)) * 1e-6)
                gaps[layers[0]["layer"]].append(
                    median(item["gap_ms"] for item in layers)
                )
        print(f"\n{len(gaps)} CSA layers, per-layer milliseconds")
        if skew:
            print_stats("host_submit_skew_ms", skew)
        for layer in sorted(gaps, key=lambda i: median(gaps[i]), reverse=True)[:5]:
            print_stats(f"layer {layer} gap_ms", gaps[layer])
    return mean(s["period_ms"] for s in steps)


def summarize_decode(directory, trim, window):
    paths = list(directory.glob("decode-pid*.jsonl"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one scheduler log in {directory}, found {len(paths)}"
        )
    with paths[0].open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    steps = [r for r in records if r["event"] == "decode"]
    if trim:
        steps = steps[trim:-trim]
    if not steps:
        raise ValueError("No decode launches left after trimming")
    bs = [r["decode_bs"] for r in steps]
    print(
        f"\n{directory}  {len(bs)} decode launches  peak={max(bs)}  limit={steps[0]['limit']}"
    )
    # Require a contiguous run, never crossing an idle gap.
    sustained = [
        min(bs[i : i + window])
        for i in range(len(bs) - window + 1)
        if not any(r["after_idle"] for r in steps[i + 1 : i + window])
    ]
    if sustained:
        print(f"Best minimum BS over {window} consecutive launches: {max(sustained)}")
    blocked = Counter()
    for row in steps:
        blocked.update(row["admission_stops"])
    print("Admission stops (polls):", dict(blocked))
    print(f"{'per launch':27} {'mean':>9} {'p50':>9} {'p95':>9}")
    for field in (
        "decode_bs",
        "running_bs",
        "waiting",
        "prealloc",
        "transferring",
        "retracted",
        "request_slots_free",
        "metadata_free",
        "full_free",
        "full_live_headroom",
        "swa_free",
        "c4_free",
        "host_c4_free",
        "launch_interval_ms",
    ):
        samples = [r[field] for r in steps if field in r]
        if samples:
            print_stats(field, samples)
    if "block_transfers" in steps[0]:
        for field in ("block_transfers", "block_sync_ms_total"):
            print(f"{field} delta: {steps[-1][field] - steps[0][field]:.3f}")
    waits = defaultdict(list)
    for record in records:
        if record["event"] != "admit":
            continue
        if trim and not (
            steps[0]["time_ns"] <= record["time_ns"] <= steps[-1]["time_ns"]
        ):
            continue
        for req in record["waits"]:
            for key, value in req.items():
                waits[key].append(value)
    for key, samples in waits.items():
        print_stats(key, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument(
        "--decode-only",
        action="store_true",
        help="Read unpadded scheduler launches instead of graph samples",
    )
    parser.add_argument(
        "--trim", type=int, default=0, help="Discard N decode launches at each end"
    )
    parser.add_argument(
        "--window", type=int, default=64, help="Consecutive launches for sustained BS"
    )
    parser.add_argument(
        "--skip", type=int, default=3, help="Discard first N aligned samples per run"
    )
    args = parser.parse_args()
    if min(args.tp, args.bs, args.window) < 1 or min(args.skip, args.trim) < 0:
        parser.error("Use positive sizes and nonnegative --skip and --trim")
    try:
        if args.decode_only:
            for directory in args.directories:
                summarize_decode(directory, args.trim, args.window)
            return
        times = [summarize(d, args.bs, args.tp, args.skip) for d in args.directories]
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    if len(times) > 1:
        print("\nMean decode period relative to first directory")
        for d, ms in zip(args.directories, times, strict=True):
            print(f"{d}  {ms:.3f} ms  delta {ms - times[0]:+.3f} ms")


if __name__ == "__main__":
    main()
