# Measure the DeepSeek V4 C4 decode handoff

Use a single NVIDIA CUDA node with one TP group, graph replay, HiSparse and ordinary single-token decode. The examples use DeepSeek-V4-Flash, TP4 and 32 active requests. The switches only select the measurement and index schedule. Keep the model, runtime flags, HiSparse configuration, prompts, request concurrency, generation length and CPU placement fixed across launches. Check that the GPU-resident index fits and both runs actually maintain the requested batch size.

## Collect two runs

Start from this checkout with its Python package active. Use a new directory for each server process group. Run the same benchmark to completion after each launch, then stop that server before starting the next one. Save end-to-end wall time and per-request TTFT separately.

For the GPU-resident index, apply these variables to your existing HiSparse launch command.

```bash
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-gpu
export SGLANG_DSV4_C4_TIMING_EVERY=37
export SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1
export SGLANG_INDEX_LAYER_AHEAD=0
```

For CPU scoring with fused handoffs, use the same launch command with these variables. Set the thread count to the budget used in your reference run.

```bash
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-fused
export SGLANG_DSV4_C4_TIMING_EVERY=37
export SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0
export SGLANG_INDEX_LAYER_AHEAD=1
export SGLANG_DEBUG_INDEX_AHEAD_SCORING=target_main
export SGLANG_DSV4_C4_INDEX_GRAPH_MODE=fused
export SGLANG_DSV4_CPU_INDEXER_THREADS=11
```

The optional third run uses CPU scoring with each layer's own Q. Keep the CPU settings, set `SGLANG_INDEX_LAYER_AHEAD=0`, `SGLANG_DSV4_C4_INDEX_GRAPH_MODE=baseline` and use a third timing directory. Predicted queries can change Top-K, cache hits and outputs. The two primary runs measure the total change in execution path.

```bash
python benchmark/kernels/analyze_c4_timing.py /tmp/c4-gpu /tmp/c4-fused --tp 4 --bs 32
```

The analyzer needs only Python 3.10+. It joins ranks by forward ID within each run, excludes incomplete rank sets and skips the first three aligned samples. Check the sequence length ranges and sample counts. For a short smoke test use `--skip 0`. A fused run with 21 local CSAs should report 20 predictions and 20 transfers staged in TopK. Unset `SGLANG_DSV4_C4_TIMING_DIR` to disable sampling. Repeat clean runs with sampling off for throughput claims.

## Read the results

The sampler uses three consecutive decode forwards of the same batch and bucket sizes. A gap in model forward IDs, such as intervening prefill, cancels that sample. The default cadence of 37 forwards rotates through four-token compression phases. The sampler adds no graph breaks or extra synchronization calls. It polls a completion event on a later decode forward before reading the timings. A final pending sample may remain unwritten at shutdown.

- `period_ms` measures the interval between the first and second graph completions on the main stream. It includes work between replays. Compare its mean across runs for the steady decode difference.
- `graph_ms` brackets the second graph replay. `probe_ms` brackets the third with layer probes enabled. Check `probe_minus_graph_ms` across many samples for measurement perturbation. Adjacent steps can have different real work.
- `gap_ms` spans the main-stream marker after submitting the current key writer to the marker immediately before the Top-K H2D copy. This measures the exposed handoff on that stream. Other streams may be busy. It includes host scheduling and any late work before submission. `first_gap_ms` isolates the first local CSA.
- `preceding_ms` runs from the previous Top-K copy completion (or metadata readiness for the first CSA) to the current writer marker. It can include graph launches, TP AllGather, KV swap-in, model computation and waits. The trace cannot separate these operations. `prepare_gap_ms` brackets the once-per-step metadata callback on the main stream.
- `head_ms` and `tail_ms` cover the beginning of replay up to the metadata callback and the end of replay after the last Top-K copy. Check each rank's raw record with `probe_ms ≈ head_ms + prepare_gap_ms + sum(preceding_ms + gap_ms + h2d_ms) + tail_ms`. This identity applies before taking medians.
- `d2h_ms` brackets Q and weight copies on the side stream after its dependency. `h2d_ms` brackets the local Top-K copy on the main stream. Both may include host submission delays. `next_stage_ms` measures the host work before scoring in the Top-K callback, including submission of the next query in fused mode.
- `cpu_ms` covers scoring through final selection, including input preparation, `q_wait_ms`, `k_wait_ms`, native scoring calls (`score_ms`) and Top-K selection (`select_ms`). `prepare_ms` is the metadata callback's host time. CPU and device intervals overlap. Do not sum them to estimate step time.
- Layer timings are summed within each rank before taking the median across ranks for each forward. The script also prints per-rank totals, the maximum rank totals and the spread of CPU submission timestamps across ranks (`host_submit_skew_ms`, single host). This spread is a clue to imbalance. It does not measure collective runtime.

Compare the GPU and fused decode periods before attributing any end-to-end gap to decode. A large main-stream gap together with small CPU waits points to scoring or selection finishing late. A small gap with long preceding intervals warrants a closer look at TP collectives, KV traffic and other GPU work. CPU waiting for a writer can coincide with useful GPU work.
