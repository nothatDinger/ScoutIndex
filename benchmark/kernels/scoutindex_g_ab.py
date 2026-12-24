#!/usr/bin/env python3
"""Stage G paired layer-ahead benchmark. Run inside one gpuq TP4 allocation."""

import argparse
import csv
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import scoutindex_p1_g as g

# A = previous CSA input, B = current CSA input. Always report B - A.
METRICS = ("tpot_mean_ms", "tpot_p95_ms", "step_ms", "step_p95_ms", "d_tok_s")
DIAGNOSTICS = (
    "graph_breaks_max",
    "graph_segments_max",
    "predicted_layers",
    "staged_next_layers",
    "max_rank_service_ms_p50",
    "max_rank_score_ms_p50",
    "q_wait_ms_p50",
    "sum_layer_max_gap_ms_p50",
    "max_rank_d2h_wait_ms_p50",
    "max_rank_tp_gather_ms_p50",
    "period_ms_p50",
)


def arm_dir(root, bs, ahead):
    return root / f"bs{bs}" / f"ahead{ahead}"


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def run(a):
    mask = g.allocation()
    # Reuse the single-arm parser and all its validation. Each arm gets a
    # fresh service, graph capture, trace directory and the same seed series.
    common = [
        "run",
        "G",
        "--variant=p1",
        "--kv-prefetch=0",
        f"--threads={a.threads}",
        f"--node-map={a.node_map}",
        f"--seed={a.seed}",
        f"--repeat={a.repeat}",
        f"--every={a.every}",
    ]
    if a.model:
        common.append(f"--model={a.model}")
    if a.layers:
        common.extend(["--trace=layers", "--model-timing"])
    if a.dry_run:
        common.append("--dry-run")
    arms = [
        g.options(
            [
                *common,
                f"--layer-ahead={ahead}",
                f"--out={arm_dir(a.out, bs, ahead)}",
                f"--cap={bs}",
                f"--bs={bs}",
            ]
        )
        for bs in a.bs
        for ahead in a.order
    ]
    if not a.dry_run:
        commit = revision()
        a.out.mkdir(parents=True, exist_ok=False)
        g.dump(
            a.out / "ab.json",
            dict(
                revision=commit,
                gpus=mask,
                bs=a.bs,
                order=a.order,
                seeds=list(range(a.seed, a.seed + a.repeat)),
                model=arms[0].model,
                threads=a.threads,
                node_map=a.node_map,
                trace=arms[0].trace,
                every=a.every,
            ),
        )
    for arm in arms:
        if g.allocation() != mask:
            raise ValueError("GPU allocation changed between arms")
        if not a.dry_run and revision() != commit:
            raise ValueError("Git revision changed between arms")
        print(f"BS={arm.cap} ahead={arm.layer_ahead} GPUs={mask}", flush=True)
        g.run(arm)
    return 0 if a.dry_run else report(a.out)


def read_arm(root, meta, bs, ahead):
    folder = arm_dir(root, bs, ahead)
    if not (folder / "plan.json").is_file():
        return {}
    plan = g.read(folder / "plan.json")
    # Check the recorded service environment offline. Never consult this
    # machine's current CUDA_VISIBLE_DEVICES or require the checkpoint.
    expected = dict(
        stage="G",
        variant="p1",
        cap=bs,
        trace=meta["trace"],
        model=meta["model"],
        threads=meta["threads"],
        node_map=meta["node_map"],
        every=meta["every"],
        kv_prefetch=0,
        model_timing=meta["trace"] == "layers",
        layer_ahead=ahead,
        repeat=len(meta["seeds"]),
        common=32512,
        window=128,
        trim=32,
    )
    (service,) = plan["services"]
    env = g.d_env(argparse.Namespace(**expected), plan["d_logs"])
    env["CUDA_VISIBLE_DEVICES"] = meta["gpus"]
    if service["env"] != env or any(plan[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected Stage G settings in {folder}/plan.json")
    if [(j["target"], j["ol"], j["seed"]) for j in plan["jobs"]] != [
        (bs, 512, seed) for seed in meta["seeds"]
    ]:
        raise ValueError(f"Unexpected workload in {folder}/plan.json")
    path = folder / "trials.csv"
    if not path.is_file():
        return {}
    by_seed = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if seed in by_seed or seed not in meta["seeds"]:
                raise ValueError(f"Duplicate or unexpected seed {seed} in {path}")
            if (
                int(row["target"]) != bs
                or int(row["ol"]) != 512
                or any(row[k] != str(expected[k]) for k in g.RUN_FIELDS)
            ):
                raise ValueError(f"Unexpected trial settings in {path}")
            by_seed[seed] = row
    return by_seed


def qualification(row, bs, metrics):
    if row is None:
        return "pending"
    if row["status"] != "ok":
        return row["status"]
    if int(row["limit"]) != bs or not row.get("d_tok_s"):
        return "no_stable_window"
    for key in metrics:
        if not row.get(key) or not math.isfinite(float(row[key])):
            return "missing_" + key
        if key in METRICS and float(row[key]) <= 0:
            return "invalid_" + key
    return "ok"


def report(root):
    meta = g.read(root / "ab.json")
    trace = meta["trace"]
    metrics = METRICS + (DIAGNOSTICS if trace == "layers" else ())
    pairs, summary = [], []
    for bs in meta["bs"]:
        on, off = (read_arm(root, meta, bs, ahead) for ahead in (1, 0))
        valid = []
        for seed in meta["seeds"]:
            a, b = on.get(seed), off.get(seed)
            pair = dict(
                bs=bs,
                trace=trace,
                seed=seed,
                ahead1_status=qualification(a, bs, metrics),
                ahead0_status=qualification(b, bs, metrics),
            )
            pairs.append(pair)
            if pair["ahead1_status"] != "ok" or pair["ahead0_status"] != "ok":
                continue
            values = {}
            for key in metrics:
                x, y = float(a[key]), float(b[key])
                values["ahead1_" + key] = x
                values["ahead0_" + key] = y
                values["delta_" + key] = y - x
            for metric, name in (("tpot_mean_ms", "tpot"), ("d_tok_s", "throughput")):
                values[name + "_delta_pct"] = (
                    100 * values["delta_" + metric] / values["ahead1_" + metric]
                )
            values["tpot_ratio"] = (
                values["ahead0_tpot_mean_ms"] / values["ahead1_tpot_mean_ms"]
            )
            valid.append(values)
            pair.update({k: round(v, 5) for k, v in values.items()})
        row = dict(bs=bs, trace=trace, planned=len(meta["seeds"]), qualified=len(valid))
        if len(valid) == row["planned"]:
            row.update({k: round(median(v[k] for v in valid), 5) for k in valid[0]})
            row["tpot_slower_pairs"] = sum(v["delta_tpot_mean_ms"] > 0 for v in valid)
        summary.append(row)
        print(
            f"BS={bs} {trace} pairs={len(valid)}/{row['planned']} "
            f"TPOT delta={row.get('delta_tpot_mean_ms', '-')} ms "
            f"throughput delta={row.get('throughput_delta_pct', '-')}%"
        )
    g.write_csv(root / "paired.csv", pairs)
    g.write_csv(root / "summary.csv", summary)
    print(root / "summary.csv")
    return int(any(r["qualified"] != r["planned"] for r in summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("report", help="re-pair existing trials offline").add_argument(
        "out", type=Path
    )
    p = modes.add_parser("run")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", help="checkpoint path (default: MODEL_PATH)")
    p.add_argument("--bs", nargs="+", type=int, help="one cap=BS per entry")
    p.add_argument("--seed", type=int, default=11000)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--node-map", default="0,0,1,1")
    p.add_argument("--reverse", action="store_true", help="run ahead=0 first")
    p.add_argument(
        "--layers", action="store_true", help="diagnostic layer and model timing"
    )
    p.add_argument("--every", type=int, default=17)
    p.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if a.action == "report":
        return report(a.out)
    a.bs = a.bs or ([304] if a.layers else [64, 128, 192, 256, 304])
    a.order = [0, 1] if a.reverse else [1, 0]
    if len(set(a.bs)) != len(a.bs) or a.seed + a.repeat > 2**32:
        p.error("Use distinct batch sizes and 32-bit seeds")
    nodes = a.node_map.split(",")
    if not all(n.isdecimal() for n in nodes) or sorted(
        Counter(map(int, nodes)).values()
    ) != [2, 2]:
        p.error("Use two NUMA nodes with two local ranks each")
    return run(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        KeyError,
    ) as exc:
        sys.exit(str(exc))
