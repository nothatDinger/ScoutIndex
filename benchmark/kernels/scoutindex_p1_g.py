#!/usr/bin/env python3
"""DeepSeek-V4-Flash, TP4, one host. Stage G only. Isolated decode using fake prefill."""

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PY = sys.executable
HOST = "127.0.0.1"
IL = 32768
RUN_FIELDS = (
    "stage",
    "variant",
    "layer_ahead",
    "threads",
    "node_map",
    "model_timing",
    "kv_prefetch",
    "cap",
    "trace",
    "common",
)
WAIT = (
    "pd_prealloc_ms",
    "pd_bootstrap_ms",
    "pd_after_bootstrap_ms",
    "pd_transfer_queue_ms",
    "pd_waiting_ms",
)
VARIANTS = {
    "p0": (),
    "local": ("local",),
    "lut": ("short_lut",),
    "pipeline": ("pipelined",),
    "fused": ("fused_query",),
    "cpu": ("short_lut", "pipelined", "fused_query"),
    "p1": ("short_lut", "pipelined", "fused_query", "local"),
}
ANALYZER = Path("benchmark/kernels/analyze_c4_timing.py")


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def base_env():
    # Role isolation even if the parent shell exported old D settings.
    e = os.environ.copy()
    for k in list(e):
        if k.startswith(("SGLANG_DSV4_CPU_INDEXER_", "SGLANG_DSV4_C4_")) or k in (
            "SGLANG_INDEX_LAYER_AHEAD",
            "SGLANG_DEBUG_INDEX_AHEAD_SCORING",
            "SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD",
            "SGLANG_DEBUG_HISPARSE_SKIP_IO",
            "SGLANG_AUTO_NUMA_BIND",
        ):
            e.pop(k)
    e["PYTHONUNBUFFERED"] = "1"
    if Path("python/sglang/launch_server.py").is_file():
        e["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(Path("python").resolve()), e.get("PYTHONPATH")])
        )
    return e


def d_env(a, folder):
    flags = VARIANTS[a.variant]
    env = {
        "SGLANG_AUTO_NUMA_BIND": "0",
        "SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD": "0",
        "SGLANG_INDEX_LAYER_AHEAD": str(a.layer_ahead),
        "SGLANG_DEBUG_INDEX_AHEAD_SCORING": "target_main",
        "SGLANG_DSV4_C4_INDEX_GRAPH_MODE": "in_graph",
        "SGLANG_DSV4_C4_FIRST_CSA_GPU": "1",
        "SGLANG_DSV4_C4_KV_PREFETCH": str(a.kv_prefetch),
        "SGLANG_DSV4_CPU_INDEXER_SHORT_LUT": str(int("short_lut" in flags)),
        "SGLANG_DSV4_CPU_INDEXER_PIPELINE": str(int("pipelined" in flags)),
        "SGLANG_DSV4_CPU_INDEXER_FUSED_QUERY": str(int("fused_query" in flags)),
        "SGLANG_DSV4_C4_LOCAL_PREDICTION": str(int("local" in flags)),
        "SGLANG_DSV4_C4_MODEL_TIMING": str(int(a.model_timing)),
        "SGLANG_DEBUG_HISPARSE_SKIP_IO": "0",
        "SGLANG_DSV4_CPU_INDEXER_PIN_CORES": "1",
        "SGLANG_DSV4_CPU_INDEXER_THREADS": str(a.threads),
        "SGLANG_DSV4_CPU_INDEXER_NUMA_NODES": a.node_map,
        "SGLANG_DSV4_CPU_INDEXER_AMX": "1",
        "SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK": "1",
        "SGLANG_DSV4_CPU_INDEXER_BATCH": "1",
    }
    if a.trace != "off":
        env["SGLANG_DSV4_C4_DECODE_STATS_DIR"] = str(folder)
    if a.trace == "layers":
        env["SGLANG_DSV4_C4_TIMING_DIR"] = str(folder)
        env["SGLANG_DSV4_C4_TIMING_EVERY"] = str(a.every)
    return env


def allocation() -> str:
    """Keep gpuq's physical mask and rank order. Never infer or renumber IDs."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = mask.split(",")
    numeric = all(re.fullmatch(r"0|[1-9][0-9]*", x) for x in ids)
    uuids = all(
        re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", x)
        for x in ids
    )
    if not (numeric or uuids) or len(ids) != 4 or len({x.lower() for x in ids}) != 4:
        raise ValueError("Expected four distinct GPUs in gpuq's CUDA_VISIBLE_DEVICES")
    return mask


def servers(a):
    port = int(os.getenv("FAKE_PORT", "30011"))
    url = f"http://{HOST}:{port}"
    env = {"CUDA_VISIBLE_DEVICES": allocation()}
    args = [
        PY,
        "-m",
        "sglang.launch_server",
        "--model-path",
        a.model,
        "--tp-size",
        "4",
        "--host",
        HOST,
        "--port",
        str(port),
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        "fake",
        "--context-length",
        "36998",
        "--mem-fraction-static",
        "0.8",
        "--page-size",
        "256",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--chunked-prefill-size",
        "4096",
        "--max-prefill-tokens",
        "16384",
        "--max-running-requests",
        str(a.cap),
    ]
    env.update(d_env(a, a.out / "d-trace"))
    config = dict(
        pool_mode="shared",
        target_context_len=36864,
        target_prompt_len=IL,
        min_context_len=36864,
        top_k=512,
        device_buffer_size=1024,
    )
    # Intentionally omit --swa-full-tokens-ratio on D.
    args += [
        "--disaggregation-decode-extra-slots",
        "64",
        "--dsv4-attn-backend",
        "flashmla",
        "--disable-radix-cache",
        "--enable-hisparse",
        "--hisparse-config",
        json.dumps(config, separators=(",", ":")),
        "--cuda-graph-max-bs-decode",
        str(a.cap),
    ]
    return [dict(name="D", cmd=args, env=env, port=port, ready=url + "/ready")], url


def client(a, url, j, root):
    cmd = [
        PY,
        "-m",
        "sglang.benchmark.serving",
        "--backend",
        "sglang",
        "--base-url",
        url.rstrip("/"),
        "--model",
        a.model,
        "--tokenizer",
        a.model,
        "--dataset-name",
        "generated-shared-prefix",
        "--tokenize-prompt",
        "--gsp-num-groups",
        "1",
        "--gsp-prompts-per-group",
        str(j["requests"]),
        "--gsp-system-prompt-len",
        str(a.common),
        "--gsp-question-len",
        str(IL - a.common),
        "--gsp-output-len",
        str(j["ol"]),
        "--gsp-range-ratio",
        "1",
        "--num-prompts",
        str(j["requests"]),
        "--max-concurrency",
        str(j["clients"]),
        "--seed",
        str(j["seed"]),
        "--warmup-requests",
        "1",
        "--output-file",
        str(root / "bench.jsonl"),
    ]
    return cmd + ["--fake-prefill"]


def make_plan(a):
    services, url = servers(a)
    a.d_logs = a.out / "d-trace"
    jobs = []
    for ol in a.ol:
        for rep in range(1, a.repeat + 1):
            for c in a.bs:
                case = f"wave-o{ol}-c{c}-r{rep}"
                j = dict(
                    case=case,
                    kind="wave",
                    ol=ol,
                    clients=c,
                    target=c,
                    requests=c,
                    rep=rep,
                    seed=a.seed + len(jobs),
                )
                j["cmd"] = client(a, url, j, a.out / case)
                jobs.append(j)
    return dict(
        stage=a.stage,
        action=a.action,
        variant=a.variant,
        layer_ahead=a.layer_ahead,
        model_timing=a.model_timing,
        kv_prefetch=a.kv_prefetch,
        threads=a.threads,
        node_map=a.node_map,
        every=a.every,
        d_logs=str(a.d_logs),
        model=a.model,
        cap=a.cap,
        trace=a.trace,
        common=a.common,
        window=a.window,
        trim=a.trim,
        repeat=a.repeat,
        url=url,
        services=services,
        jobs=jobs,
    )


def preflight(services):
    ports = set()
    for spec in services:
        if spec["env"]["CUDA_VISIBLE_DEVICES"] != allocation():
            raise ValueError("GPU allocation changed before launch")
        port = spec["port"]
        if not 0 < port < 65536 or port in ports:
            raise ValueError(f"Invalid or duplicate port {port}")
        ports.add(port)
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, port))


def healthy(children):
    for proc, path in children:
        if proc.poll() is not None:
            raise RuntimeError(f"Service exited ({proc.returncode}), inspect {path}")


def start(spec, a, children):
    path = a.out / (spec["name"] + ".log")
    print("Starting", spec["name"], "log", path, flush=True)
    with path.open("wb") as log:
        proc = subprocess.Popen(
            spec["cmd"],
            env=base_env() | spec["env"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    children.append((proc, path))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    end = time.monotonic() + a.startup_timeout
    while time.monotonic() < end:
        healthy(children)
        try:
            with opener.open(spec["ready"], timeout=3) as resp:
                if resp.status == 200:
                    print("Ready", spec["ready"], flush=True)
                    return
        except (OSError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Not ready: {spec['ready']}, inspect {path}")


def stop(children):
    # Only our own service groups, each created with start_new_session=True.
    for proc, path in reversed(children):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=45)
        except ProcessLookupError:
            proc.wait()
        except subprocess.TimeoutExpired:
            print("Shutdown timeout", path, file=sys.stderr)
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def snapshot(path):
    st = path.stat()
    return st.st_ino, st.st_size


def log_paths(a):
    paths = []
    if a.trace != "off":
        paths = list(a.d_logs.glob("decode-pid*.jsonl"))
        if len(paths) > 1:
            raise ValueError(
                "Mixed D scheduler logs. Use a new trace directory per service."
            )
        if a.trace == "layers":
            paths += list(a.d_logs.glob("c4-rank*-pid*.jsonl"))
    return paths


def capture(a, before, root):
    paths = log_paths(a)
    if set(before) - set(paths):
        raise ValueError("Missing/rotated server log")
    for path in paths:
        inode, size = snapshot(path)
        old, offset = before.get(path, (inode, 0))
        if inode != old or size < offset:
            raise ValueError(f"Log rotated during trial: {path}")
        dest = root / path.name
        with path.open("rb") as src, dest.open("wb") as dst:
            src.seek(offset)
            shutil.copyfileobj(src, dst)


def quantile(seq, q):
    return sorted(seq)[max(0, math.ceil(q * len(seq)) - 1)]


def describe(seq):
    return dict(
        n=len(seq),
        minimum=min(seq),
        mean=round(statistics.mean(seq), 4),
        p05=quantile(seq, 0.05),
        p50=quantile(seq, 0.5),
        p95=quantile(seq, 0.95),
        peak=max(seq),
    )


def decode(rows, job, window, trim):
    target = job["target"]
    admits = [r for r in rows if r["event"] == "admit" and r.get("waits")]
    steps = [r for r in rows if r["event"] == "decode"]
    total = sum(len(r["waits"]) for r in admits)
    # The benchmark runs one warmup request synchronously before the main wave.
    matched = (
        total == job["requests"] + 1
        and len(admits) >= 2
        and len(admits[0]["waits"]) == 1
    )
    if matched:
        admits = admits[1:]
        steps = [r for r in steps if r["time_ns"] >= admits[0]["time_ns"]]
    if len(steps) <= trim * 2:
        raise ValueError(f"Only {len(steps)} launches. Check the D trace and trim.")
    if trim:
        steps = steps[trim:-trim]
    waits = defaultdict(list)
    for r in admits:
        for w in r["waits"]:
            for k, v in w.items():
                waits[k].append(v)
    stops = Counter()
    for s in steps:
        stops.update(s.get("admission_stops", {}))
    sizes = [s["decode_bs"] for s in steps]
    elapsed = steps[-1]["time_ns"] - steps[0]["time_ns"]
    if elapsed <= 0:
        raise ValueError("Invalid D timestamps")
    out = dict(
        limit=steps[0]["limit"],
        admissions_with_warmup=total,
        trace_matched=matched,
        waits_ms={k: describe(v) for k, v in waits.items()},
        admission_polls=dict(stops),
        decode_bs=describe(sizes),
        share_at_target_pct=round(100 * sizes.count(target) / len(sizes), 2),
        dispatch_tok_s_including_idle=round(sum(sizes[:-1]) * 1e9 / elapsed, 2),
    )
    queues = ("waiting", "prealloc", "transferring", "retracted")
    for key in queues + (
        "request_slots_free",
        "metadata_free",
        "full_live_headroom",
        "full_free",
        "swa_free",
        "c4_free",
        "host_c4_free",
    ):
        vals = [r[key] for r in steps if key in r]
        if vals:
            out[key] = describe(vals)
    best = None
    start = 0
    run = []
    longest = []
    for i, r in enumerate(steps):
        if r.get("after_idle"):
            start = i
        if i - start + 1 >= window:
            best = max(best or 0, min(sizes[i + 1 - window : i + 1]))
        # A quiet wave requires exact BS, no admissions or queues and consecutive dispatches.
        quiet = (
            job["kind"] == "wave"
            and matched
            and r["time_ns"] > admits[-1]["time_ns"]
            and r["decode_bs"] == target
            and all(r.get(k) == 0 for k in queues)
            and "scheduler_forward" in r
        )
        if run and (
            not quiet
            or r.get("after_idle")
            or r["scheduler_forward"] != run[-1]["scheduler_forward"] + 1
            or r["time_ns"] <= run[-1]["time_ns"]
        ):
            if len(run) > len(longest):
                longest = run
            run = []
        if quiet:
            run.append(r)
    if len(run) > len(longest):
        longest = run
    out.update(
        best_window_min_bs=best,
        quiet_launches=len(longest),
        quiet_dispatch_estimate=None,
    )
    if len(longest) >= window + 1:
        ms = [(y["time_ns"] - x["time_ns"]) / 1e6 for x, y in zip(longest, longest[1:])]
        step = statistics.mean(ms)
        tps = target * 1000 / step
        out["quiet_dispatch_estimate"] = dict(
            first_forward=longest[0]["scheduler_forward"],
            last_forward=longest[-1]["scheduler_forward"],
            intervals=len(ms),
            mean_step_ms=round(step, 4),
            p95_step_ms=round(quantile(ms, 0.95), 4),
            decode_tok_s=round(tps, 2),
            req_s_needed=round(tps / (job["ol"] - 1), 3),
        )
    return out


def analyze(root, plan, j):
    if not (root / "client.ok").is_file():
        raise ValueError("Benchmark did not exit successfully")
    lines = (root / "bench.jsonl").read_text().strip().splitlines()
    if len(lines) != 1:
        raise ValueError("Expected exactly one benchmark row")
    b = json.loads(lines[0])
    n = j["requests"]
    ok = (
        b.get("completed") == n
        and b.get("total_input_tokens") == n * IL
        and b.get("total_output_tokens") == n * j["ol"]
        and b.get("duration", 0) > 0
    )
    keys = (
        "completed duration total_input_tokens total_output_tokens concurrency "
        "request_throughput output_throughput mean_ttft_ms median_ttft_ms p95_ttft_ms "
        "mean_tpot_ms median_tpot_ms p95_tpot_ms cache_report"
    ).split()
    c = {k: b[k] for k in keys if k in b}
    out = dict(complete_and_lengths_match=ok, client=c)
    if ok:
        for k in ("output_throughput", "concurrency", "mean_tpot_ms", "mean_ttft_ms"):
            if not math.isfinite(b[k]) or b[k] < 0:
                raise ValueError("Invalid " + k)
        before = n / b["duration"] * b["mean_ttft_ms"] / 1000
        c.update(
            client_before_first_token=round(before, 3),
            client_after_first_token=round(b["concurrency"] - before, 3),
        )
    if plan["trace"] != "off" and ok:
        paths = list(root.glob("decode-pid*.jsonl"))
        if len(paths) != 1:
            raise ValueError(
                "Need exactly one decode-pid*.jsonl. Check --d-logs and trace settings."
            )
        with paths[0].open() as f:
            out["D"] = decode(
                [json.loads(s) for s in f if s.strip()], j, plan["window"], plan["trim"]
            )
    dump(root / "summary.json", out)
    if not ok:
        raise ValueError("Completion or token totals mismatch. Inspect bench.jsonl.")
    return out


def compact(r):
    c, d = r["client"], r.get("D", {})
    q = d.get("quiet_dispatch_estimate") or {}
    bs = d.get("decode_bs", {})
    row = dict(
        completed=c["completed"],
        e2e_tok_s=c["output_throughput"],
        req_s=c.get("request_throughput"),
        ttft_mean_ms=c["mean_ttft_ms"],
        ttft_p50_ms=c.get("median_ttft_ms"),
        ttft_p95_ms=c.get("p95_ttft_ms"),
        tpot_mean_ms=c["mean_tpot_ms"],
        tpot_p50_ms=c.get("median_tpot_ms"),
        tpot_p95_ms=c.get("p95_tpot_ms"),
        client_avg=c["concurrency"],
        before_first_avg=c["client_before_first_token"],
        after_first_avg=c["client_after_first_token"],
        limit=d.get("limit"),
        bs_p05=bs.get("p05"),
        bs_p50=bs.get("p50"),
        bs_p95=bs.get("p95"),
        bs_peak=bs.get("peak"),
        best_min=d.get("best_window_min_bs"),
        at_target_pct=d.get("share_at_target_pct"),
        dispatch_tok_s=d.get("dispatch_tok_s_including_idle"),
        quiet_n=d.get("quiet_launches"),
        d_tok_s=q.get("decode_tok_s"),
        step_ms=q.get("mean_step_ms"),
        step_p95_ms=q.get("p95_step_ms"),
        need_req_s=q.get("req_s_needed"),
        headroom_min=d.get("full_live_headroom", {}).get("minimum"),
        retracted_peak=d.get("retracted", {}).get("peak"),
    )
    for key in WAIT:
        for pct in ("p50", "p95"):
            row[key + "_" + pct] = d.get("waits_ms", {}).get(key, {}).get(pct)
    for key in ("waiting", "transferring", "prealloc"):
        row[key + "_p95"] = d.get(key, {}).get("p95")
    return row


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plan_ahead(plan):
    # Older runs only recorded the value in the Decode environment.
    value = int(plan["services"][0]["env"]["SGLANG_INDEX_LAYER_AHEAD"])
    if value not in (0, 1) or plan.get("layer_ahead", value) != value:
        raise ValueError("Inconsistent layer-ahead settings in plan.json")
    return value


def check_affinity(groups, threads):
    for group in groups:
        occupied = set()
        for row in group:
            pinned = set(row["pinned_cpus"])
            observed = {cpu for cpu in row["observed_cpus"] if cpu >= 0}
            # OpenMP may leave lanes unused. Every observed lane must be local.
            if (
                len(pinned) != threads
                or pinned & occupied
                or not observed
                or not observed <= pinned
                or any(layer["threads"] != threads for layer in row["layers"])
            ):
                raise ValueError(
                    f"Check CPU affinity for rank {row['rank']} in layers.txt"
                )
            occupied.update(pinned)


def check_layers(analyzer, root, plan, bs):
    groups, _ = analyzer.read_groups(root, bs, 4, 3)
    flags = VARIANTS[plan["variant"]]
    scored = [
        (row, layer)
        for group in groups
        for row in group
        for layer in row["layers"]
        if layer["rows"] and not layer.get("gpu_resident")
    ]
    if not scored:
        raise ValueError("No CPU-scored layers")
    if any(
        len(r["layers"]) != 21
        or not r["layers"][0].get("gpu_resident")
        or any(layer.get("gpu_resident") for layer in r["layers"][1:])
        for group in groups
        for r in group
    ):
        raise ValueError("Expected Flash with 21 CSA layers and the first on GPU")
    env = plan["services"][0]["env"]
    if env.get("SGLANG_DSV4_CPU_INDEXER_NUMA_NODES"):
        check_affinity(groups, plan["threads"])
    ahead = plan_ahead(plan)
    if any(
        layer["predicted"] != (ahead and i > 0)
        or layer["staged_next"] != (ahead and i < 20)
        for group in groups
        for row in group
        for i, layer in enumerate(row["layers"])
    ):
        raise ValueError("Unexpected C4 query schedule")
    if plan["model_timing"] and any(
        not r.get("model_layers")
        or sum("predict_ms" in layer for layer in r["model_layers"]) != 20 * ahead
        or sum("index_query_ms" in layer for layer in r["model_layers"])
        != 20 * (1 - ahead)
        for group in groups
        for r in group
    ):
        raise ValueError("Missing GPU model markers or incomplete query coverage")
    if any(not layer.get("amx") for _, layer in scored):
        raise ValueError("AMX fallback detected, inspect layers.txt")
    for flag in ("short_lut", "pipelined", "fused_query"):
        if not any(layer.get(flag) for _, layer in scored) and flag in flags:
            raise ValueError(f"{flag} never selected")
        if any(layer.get(flag) for _, layer in scored) and flag not in flags:
            raise ValueError(f"Unexpected {flag}")
    for row, layer in scored:
        bucket = row["bucket"]
        per = (bucket + 3) // 4
        expected = (
            min(per, bucket - per * row["rank"])
            if "local" in flags and 3 * per < bucket
            else bucket
        )
        if layer.get("projection_rows") != expected:
            raise ValueError(
                f"Unexpected projection rows on rank {row['rank']} in bucket {bucket}"
            )
    if plan["model_timing"]:
        gpu_rows = []
        for i, layer in enumerate(groups[0][0]["model_layers"]):
            stats = {"layer": layer["layer"], "ratio": layer["ratio"]}
            for metric in layer:
                if metric.endswith("_ms"):
                    seq = [
                        statistics.median(r["model_layers"][i][metric] for r in group)
                        for group in groups
                    ]
                    stats[metric + "_p50"] = round(statistics.median(seq), 5)
                    stats[metric + "_p95"] = round(quantile(seq, 0.95), 5)
            gpu_rows.append(stats)
        write_csv(root / "gpu_layers.csv", gpu_rows)
    values = [analyzer.step_metrics(g) for g in groups]
    summary = {
        "tp_samples": len(groups),
        "predicted_layers": sum(layer["predicted"] for layer in groups[0][0]["layers"]),
        "staged_next_layers": sum(
            layer["staged_next"] for layer in groups[0][0]["layers"]
        ),
        "projection_rows_min": min(layer["projection_rows"] for _, layer in scored),
        "projection_rows_max": max(layer["projection_rows"] for _, layer in scored),
    }
    # Old timing logs have no graph counters. Keep those reports readable.
    for key in ("graph_breaks", "graph_segments"):
        if key in groups[0][0]:
            counts = [row[key] for group in groups for row in group]
            summary[key + "_min"] = min(counts)
            summary[key + "_max"] = max(counts)
    for flag in ("short_lut", "pipelined", "fused_query"):
        summary[flag + "_pct"] = round(
            100 * statistics.mean(bool(layer.get(flag)) for _, layer in scored), 2
        )
    for k in values[0]:
        seq = [v[k] for v in values]
        summary[k + "_p50"] = round(statistics.median(seq), 5)
        summary[k + "_p95"] = round(quantile(seq, 0.95), 5)
    return summary


def report(folder):
    plan = read(folder / "plan.json")
    if plan["stage"] != "G" or plan.get("variant") not in VARIANTS:
        raise ValueError("Expected a P1 Stage G plan")
    plan["layer_ahead"] = plan_ahead(plan)
    analyzer = None
    if plan["trace"] == "layers":
        spec = importlib.util.spec_from_file_location("c4_analyzer", ANALYZER)
        analyzer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analyzer)

    rows = []
    groups = defaultdict(list)
    for j in plan["jobs"]:
        root = folder / j["case"]
        row = {k: plan[k] for k in RUN_FIELDS}
        row.update({k: v for k, v in j.items() if k != "cmd"})
        row["status"] = "pending"
        if root.exists():
            try:
                r = analyze(root, plan, j)
                row.update(compact(r))
                if analyzer is not None:
                    row.update(check_layers(analyzer, root, plan, j["target"]))
                d = r.get("D", {})
                row["status"] = "ok"
                if d and not d["trace_matched"]:
                    row["status"] = "check_admissions"
                elif d and d["limit"] != plan["cap"]:
                    row["status"] = "check_limit"
            except (ValueError, OSError, KeyError, TypeError) as e:
                row.update(status="failed", reason=str(e))
                if (root / "summary.json").exists():
                    try:
                        row["completed"] = read(root / "summary.json")["client"].get(
                            "completed"
                        )
                    except (ValueError, OSError, KeyError, TypeError):
                        pass
        rows.append(row)
        groups[(j["kind"], j["ol"], j["clients"])].append(row)
    write_csv(folder / "trials.csv", rows)
    table = []
    for (kind, ol, c), group in groups.items():
        valid = [r for r in group if r["status"] == "ok"]
        entry = {
            k: group[0][k]
            for k in (*RUN_FIELDS, "kind", "ol", "clients", "target", "requests")
        }
        entry.update(
            planned=len(group),
            valid=len(valid),
            stable=sum(r.get("d_tok_s") is not None for r in valid),
        )
        if len(valid) == len(group):
            for k in valid[0]:
                if k in entry or k in ("status", "rep", "seed", "case"):
                    continue
                values = [row.get(k) for row in valid]
                entry[k] = (
                    round(statistics.median(values), 4) if None not in values else None
                )
        table.append(entry)
    write_csv(folder / "groups.csv", table)
    lines = [
        f"{plan['stage']} {plan['variant']}  layer_ahead={plan['layer_ahead']}  model_timing={plan['model_timing']}  prefetch={plan['kv_prefetch']}  trace={plan['trace']}  cap={plan['cap']}  common={plan['common']}  repeats={plan['repeat']}"
    ]
    for kind, ol in dict.fromkeys((r["kind"], r["ol"]) for r in table):
        part = [r for r in table if (r["kind"], r["ol"]) == (kind, ol)]
        ok = [r for r in part if r["valid"] == r["planned"]]
        lines.append(f"{kind} OL={ol}   complete groups {len(ok)}/{len(part)}")
        if kind == "wave" and plan["trace"] != "off":
            stable = [r for r in ok if r["stable"] == r["planned"]]
            if stable:
                peak = max(stable, key=lambda r: r["d_tok_s"])
                high = max(stable, key=lambda r: r["target"])
                lines.append(
                    f"  max stable BS={high['target']} ({high['d_tok_s']} tok/s); "
                    f"peak D estimate={peak['d_tok_s']} tok/s at BS={peak['target']}, step={peak['step_ms']} ms"
                )
            else:
                lines.append("  no fully qualified quiet window")
    bad = [r for r in rows if r["status"] != "ok"]
    lines.append(
        f"{len(bad)} unqualified/pending trials. Details in trials.csv and groups.csv."
    )
    text = "\n".join(lines)
    (folder / "peaks.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return len(bad)


def run_trial(a, plan, j, children):
    root = a.out / j["case"]
    root.mkdir()
    print("Trial", j["case"], "seed", j["seed"], "log", root / "client.log", flush=True)
    (root / "command.txt").write_text(shlex.join(j["cmd"]) + "\n")
    before = {p: snapshot(p) for p in log_paths(a)}
    try:
        with (root / "client.log").open("wb") as log:
            subprocess.run(
                j["cmd"],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=a.timeout,
                env=base_env() | {"SGLANG_IS_IN_CI": "0"},
            )
        (root / "client.ok").touch()
    finally:
        capture(a, before, root)
    healthy(children)
    result = analyze(root, plan, j)
    if plan["trace"] == "layers" and j["kind"] == "wave":
        analyzer = ANALYZER
        if analyzer.is_file():
            with (root / "layers.txt").open("w") as log:
                check = subprocess.run(
                    [
                        PY,
                        str(analyzer),
                        str(root),
                        "--tp",
                        "4",
                        "--bs",
                        str(j["target"]),
                        "--skip",
                        "3",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=base_env(),
                )
            if check.returncode:
                print("No aligned TP layer summary. Inspect", root / "layers.txt")
        else:
            print("Run from the repository root for automatic layer analysis")
    d = result.get("D", {})
    if d and (not d["trace_matched"] or d["limit"] != a.cap):
        print(
            "WARNING: check admission count and effective D limit in",
            root / "summary.json",
        )
    m = compact(result)
    print(
        "E2E tok/s",
        round(m["e2e_tok_s"], 2),
        "TPOT ms",
        round(m["tpot_mean_ms"], 2),
        "BS p50",
        m["bs_p50"],
        "quiet launches",
        m["quiet_n"],
        "D estimate",
        m["d_tok_s"],
        flush=True,
    )


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    modes.add_parser("report", help="recompute one run").add_argument("out", type=Path)
    s = modes.add_parser("run")
    s.add_argument("stage", choices=["G"])
    s.add_argument("--model", default=os.getenv("MODEL_PATH"))
    s.add_argument("--out", required=True, type=Path, help="new output directory")
    s.add_argument("--variant", choices=VARIANTS, required=True)
    s.add_argument(
        "--layer-ahead",
        type=int,
        choices=[0, 1],
        default=0,
        help="Use current CSA inputs (0, default) or predict from the previous CSA (1)",
    )
    s.add_argument(
        "--kv-prefetch",
        type=int,
        choices=[0, 1],
        default=0,
        help="Enable C4 KV prefetch on Decode for comparison (default: off)",
    )
    s.add_argument(
        "--model-timing", action="store_true", help="extra GPU markers, diagnostic only"
    )
    s.add_argument(
        "--trace", choices=["off", "scheduler", "layers"], default="scheduler"
    )
    s.add_argument("--cap", type=int, default=290)
    s.add_argument("--ol", type=int, nargs="+", default=[512])
    s.add_argument("--bs", type=int, nargs="+", default=[96, 256, 288])
    s.add_argument("--common", type=int, default=32512)
    s.add_argument("--seed", type=int, default=11000)
    s.add_argument("--repeat", type=int, default=3)
    s.add_argument("--window", type=int, default=128)
    s.add_argument("--trim", type=int, default=32)
    s.add_argument("--threads", type=int, default=20)
    s.add_argument("--node-map", default="0,0,1,1")
    s.add_argument("--every", type=int, default=17)
    s.add_argument("--timeout", type=int, default=3600)
    s.add_argument("--startup-timeout", type=int, default=2400)
    s.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    a.out = a.out.resolve()
    if a.action == "report":
        return a
    if not a.model:
        p.error("Set MODEL_PATH or --model")
    if a.model_timing and a.trace != "layers":
        p.error("--model-timing requires --trace layers")
    if (
        min(a.threads, a.startup_timeout) < 1
        or a.every < 5
        or not re.fullmatch(r"\d+(,\d+){3}", a.node_map)
    ):
        p.error(
            "Check --threads, --every (>=5), --startup-timeout, --node-map (4 comma-separated NUMA IDs)"
        )
    if any(len(set(v)) != len(v) for v in (a.ol, a.bs)):
        p.error("Duplicate value. Use --repeat for repeats.")
    if min([a.window, a.cap, a.timeout, a.repeat] + a.bs) < 1 or max(a.bs) > a.cap:
        p.error("Need positive counts and --bs <= --cap")
    if (
        min(a.ol) < 2
        or max(a.ol) > 4096
        or not 0 <= a.common < IL
        or a.trim < 0
        or a.seed < 0
    ):
        p.error("Check --ol (2..4096), --common (0..32767), --trim and --seed")
    if a.trace != "off" and min(a.ol) <= 2 * a.trim + 1:
        p.error("Output too short for --trim")
    return a


def run(a):
    plan = make_plan(a)
    if plan["jobs"][-1]["seed"] >= 2**32:
        raise ValueError("Use smaller seeds")
    if a.dry_run:
        for spec in plan["services"]:
            print(
                spec["name"],
                shlex.join([f"{k}={v}" for k, v in spec["env"].items()] + spec["cmd"]),
            )
        for j in plan["jobs"]:
            print(j["case"], shlex.join(j["cmd"]))
        return 0
    if not Path("python/sglang/launch_server.py").is_file() or not ANALYZER.is_file():
        raise ValueError("Run from the SGLang repository root")
    flags = Path("python/sglang/srt/environ.py").read_text()
    if "SGLANG_DSV4_C4_LOCAL_PREDICTION" not in flags:
        raise ValueError("This checkout lacks the ScoutIndex P1 changes")
    preflight(plan["services"])
    a.out.mkdir(parents=True, exist_ok=False)
    dump(a.out / "plan.json", plan)
    if a.action == "run" and a.trace != "off":
        a.d_logs.mkdir()
    children = []

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    print("Output", a.out, flush=True)
    try:
        for spec in plan["services"]:
            start(spec, a, children)
        for j in plan["jobs"]:
            healthy(children)
            run_trial(a, plan, j, children)
    finally:
        try:
            stop(children)
        finally:
            bad = report(a.out)
    return int(bad > 0)


def main():
    a = options()
    if a.action == "report":
        return int(report(a.out) > 0)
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
