# Measure the DeepSeek V4 C4 decode handoff

Use a single NVIDIA CUDA node with one TP group, graph replay, HiSparse and ordinary single-token decode. The examples use DeepSeek-V4-Flash, TP4 and 32 active requests. The switches only select the measurement and index schedule. Keep the model, runtime flags, HiSparse configuration, prompts, request concurrency, generation length and CPU placement fixed across launches. Check that the GPU-resident index fits and both runs actually maintain the requested batch size.

## Separate prefill and decode settings

In a PD deployment, use `launch_scoutindex_p0.sh` and the environment
examples below only for the decode process. Keep the original prefill
command, cache settings and process affinity. Scope generic switches such
as `SGLANG_AUTO_NUMA_BIND` to the decode process.

Run the launcher inside a four-GPU gpuq job. It preserves the order in
`CUDA_VISIBLE_DEVICES` and requires four distinct numeric IDs or four
distinct full GPU UUIDs. Keep `scoutindex_p1_g.py` beside the launcher
for this check. C4 KV prefetch defaults to off. Set
`SGLANG_DSV4_C4_KV_PREFETCH=1` on the decode command to opt in.

With `--disaggregation-mode prefill`, the SWA planner keeps the original
model-provided ratio and honors explicit overrides. The worker ignores
the C4 layer-ahead and GPU-first settings, KV prefetch flag, NUMA node map,
scheduler log directory and layer timing directory even if inherited. The
first CSA reserves no extra GPU index storage on PD prefill. Standalone
servers retain the same decode options as PD decode workers.

## Place CPU scoring and Index K on two sockets

On a Linux CUDA decode server, select one NUMA node per local model rank.
For TP4 with two ranks on each node, use the following environment with
the CPU scoring command below. Check `nvidia-smi topo -m` and
`lscpu -e=CPU,CORE,SOCKET,NODE` first. Node numbers can differ from socket IDs.

```bash
export SGLANG_DSV4_CPU_INDEXER_NUMA_NODES=0,0,1,1
export SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1
export SGLANG_DSV4_CPU_INDEXER_THREADS=11
export SGLANG_AUTO_NUMA_BIND=0
```

Use a common allowed CPU mask for ranks sharing a node. Disabling automatic
process binding is useful when all four GPUs sit on one socket. If the GPUs
already span both sockets and rank placement matches, the process can stay
GPU-local. Avoid conflicting `--numa-node` or external CPU masks. Zero threads
selects the physical cores available per node-local peer, capped by the
shared cgroup CPU quota per rank. Explicit thread counts must fit. Reserve
cores for prefill and communication.

This opt-in path targets the in-graph mailbox. It binds the
host index mapping before first touch and CUDA registration. If `mbind`
is unavailable it warns and uses local first touch. Check the logged PID
and first host Index K address in `/proc/PID/numa_maps` and the sampled
`pinned_cpus` and `observed_cpus`. Unused OpenMP lanes can report -1.
Unset the node list to restore the existing allocator and placement.
For request-sized HiSparse, omit `--swa-full-tokens-ratio` to size SWA
by request demand. An explicit ratio still sets a lower bound.

## Measure unpadded decode concurrency

For scheduler logs alone set `SGLANG_DSV4_C4_DECODE_STATS_DIR` to a fresh
directory. It defaults to the C4 timing directory when that is set.
The lead scheduler logs each decode launch, including size changes and
eager steps. Use a separate directory per run and TP group.

```bash
python benchmark/kernels/analyze_c4_timing.py /tmp/c4-ingraph --decode-only --trim 100 --window 128
```

`decode_bs` counts requests in the batch being dispatched before graph
padding. `running_bs` is the scheduler snapshot and can lag a merge.
The sustained value is the best minimum over a window of consecutive
launches without an idle gap. The launch interval is a host metric.
Admission stops count polling decisions, including repeated attempts.
Pool free counts are snapshots before any borrowing. PD preallocation
includes bootstrap and post-bootstrap allocation. Transfer queue time
can include waiting for prefill.

For in-graph samples, `d2h_wait_ms` measures the main stream joining Q copies,
`gap_ms` the mailbox wait of CTA 0, `tail_merge_ms` the existing
`h2d_ms` interval, `tp_gather_ms` the gather, `prefetch_join_ms` the exposed
join, and `swap_ms` the final KV swap. `q_to_consumer_ms` measures Q publication
to mailbox entry on the device clock. These intervals can overlap the existing
preceding and tail metrics. `metadata_wait_ms`, `worker_idle_wait_ms` and
`previous_step_wait_ms` measure existing host waits. Timing graphs contain
additional marker kernels. Unset both directories and restart for throughput.

## Collect two runs

Start from this checkout with its Python package active. Use a new directory for each server process group. Run the same benchmark to completion after each launch, then stop that server before starting the next one. Save end-to-end wall time and per-request TTFT separately.

For the GPU-resident index, apply these variables to your existing HiSparse launch command.

```bash
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-gpu
export SGLANG_DSV4_C4_TIMING_EVERY=37
export SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1
export SGLANG_INDEX_LAYER_AHEAD=0
```

For CPU scoring with the current layer's query and in-graph handoffs on CUDA, use the same launch command with these variables. Set the thread count to the budget used in your reference run.

```bash
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-ingraph
export SGLANG_DSV4_C4_TIMING_EVERY=37
export SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0
export SGLANG_INDEX_LAYER_AHEAD=0
export SGLANG_DEBUG_INDEX_AHEAD_SCORING=target_main
export SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph
export SGLANG_DSV4_CPU_INDEXER_THREADS=11
```

Each CSA computes Q and weights from its own input. The copy stream transfers them to the CPU while the GPU writes compressed keys. The GPU waits for the CPU in the tail merge kernel. To compare against per-CSA host callbacks, unset `SGLANG_DSV4_CPU_INDEXER_NUMA_NODES` and set `SGLANG_DSV4_C4_INDEX_GRAPH_MODE=baseline`. To reproduce the old approximate schedule with a manual launch, set `SGLANG_INDEX_LAYER_AHEAD=1`. The Stage G runner accepts `--layer-ahead 0` (default) or `--layer-ahead 1`. The [paired benchmark](scoutindex_g_ab.md) keeps TP4, NUMA placement and in-graph scoring fixed across both runs. Sampled breakable graphs report `graph_breaks` and `graph_segments` for the whole captured bucket.

```bash
python benchmark/kernels/analyze_c4_timing.py /tmp/c4-gpu /tmp/c4-ingraph --tp 4 --bs 32
```

The analyzer needs only Python 3.10+. It joins ranks by forward ID within each run, excludes incomplete rank sets and skips the first three aligned samples. Check the sequence length ranges and sample counts. For a short smoke test use `--skip 0`. With 21 local CSAs, expect zero predictions and zero next-layer transfers. The last 20 CSAs each publish their own Q and wait for history inside a single captured segment. Unset `SGLANG_DSV4_C4_TIMING_DIR` to disable sampling. Repeat clean runs with sampling off for throughput claims.

## Read the results

The sampler uses three consecutive decode forwards of the same batch and bucket sizes. A gap in model forward IDs, such as intervening prefill, cancels that sample. The default cadence of 37 forwards rotates through four-token compression phases. The sampler adds no graph breaks or extra synchronization calls. It polls a completion event on a later decode forward before reading the timings. A final pending sample may remain unwritten at shutdown.

- `period_ms` measures the interval between the first and second graph completions on the main stream. It includes work between replays. Compare its mean across runs for the steady decode difference.
- `graph_ms` brackets the second graph replay. `probe_ms` brackets the third with layer probes enabled. Check `probe_minus_graph_ms` across many samples for measurement perturbation. Adjacent steps can have different real work.
- For mailbox layers, `gap_ms` measures CTA 0 waiting for the mailbox inside the merge kernel. It excludes earlier dependencies such as the Q copy join. For host callbacks, it spans the main-stream marker after submitting the current key writer to the marker immediately before the Top-K H2D copy, including host scheduling and any late work before submission. `first_gap_ms` isolates the first local CPU CSA when it uses a callback.
- `preceding_ms` runs from the previous Top-K copy completion (or metadata readiness for the first CSA) to the current writer marker. It can include graph launches, TP AllGather, KV swap-in, model computation and waits. The extra in-graph stage markers break out the gather, prefetch join and swap. `prepare_gap_ms` brackets the once-per-step metadata callback on the main stream.
- `head_ms` and `tail_ms` cover the beginning of replay up to the metadata callback and the end of replay after the last Top-K copy. Check each rank's raw record with `probe_ms ≈ head_ms + prepare_gap_ms + sum(preceding_ms + gap_ms + h2d_ms) + tail_ms`. This identity applies before taking medians.
- `d2h_ms` brackets Q and weight copies on the side stream after its dependency. `h2d_ms` brackets the local Top-K copy on the main stream. Both may include host submission delays. `next_stage_ms` measures the host work before scoring in the Top-K callback, including submission of the next query in fused mode.
- `cpu_ms` covers scoring through final selection, including input preparation, `q_wait_ms`, `k_wait_ms`, native scoring calls (`score_ms`) and Top-K selection (`select_ms`). `prepare_ms` is the metadata callback's host time. CPU and device intervals overlap. Do not sum them to estimate step time.
- Layer timings are summed within each rank before taking the median across ranks for each forward. The script also prints per-rank totals, the maximum rank totals and the spread of CPU submission timestamps across ranks (`host_submit_skew_ms`, single host). This spread is a clue to imbalance. It does not measure collective runtime.

Compare the GPU and fused decode periods before attributing any end-to-end gap to decode. A large main-stream gap together with small CPU waits points to scoring or selection finishing late. A small gap with long preceding intervals warrants a closer look at TP collectives, KV traffic and other GPU work. CPU waiting for a writer can coincide with useful GPU work.

## Isolate the three in-graph optimizations

Use the CPU launch settings above with `SGLANG_DSV4_CPU_INDEXER_AMX=1`, `SGLANG_DSV4_CPU_INDEXER_BATCH=1` and `SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1` on a validated AMX machine. All three switches below default to 0. Change them before starting each server so the pool allocation and graph capture agree. Keep normal KV I/O enabled.

| Run | `SGLANG_DSV4_C4_COMPACT_TAIL` | `SGLANG_DSV4_C4_FIRST_CSA_GPU` | `SGLANG_DSV4_C4_KV_PREFETCH` |
| --- | --- | --- | --- |
| Control | 0 | 0 | 0 |
| P0-2 | 1 | 0 | 0 |
| P1-1 | 0 | 1 | 0 |
| P1-2 | 0 | 0 | 1 |
| Combined | 1 | 1 | 1 |

- **P0-2** uses the historical cutoff and its output slot for a single live key when the compressed length exceeds K and K is at least two. The score mailbox keeps its original capacity for multiple writes. Check the compact row count in the analyzer. K=512 needs two historical floats for the single-key comparison. `h2d_ms` for mailbox layers includes the GPU tail merge.
- **P1-1** keeps the first local CSA's complete Index-K and scales in GPU memory. Each rank budgets one layer, approximately 33 bytes per full token for FP8 or 17 for FP4, plus page padding. Attention KV still uses HiSparse. With 21 CSAs, expect 1 host break, 2 graph segments and 20 CPU-scored queries (the metadata break also kicks the mailbox worker so the entire model forward runs in one graph segment). The first GPU segment spans chain launch through the first GPU Top-K, including intervening work. It is already included in `preceding_ms`. Check `first_gpu_segment_ms`, the next CSA's `gap_ms`, the new cache capacity and the steady-state period. Verify retrieval quality because the GPU scorer may rank nearly equal keys differently.
- **P1-2** warms the current CSA's attention KV on a separate stream. Stable history beyond the hot buffer can be fetched as soon as the local CPU Top-K is published. With row sharding, each rank can prefetch its own rows (8 of 32 at TP4). The final swap uses the merged, gathered Top-K and resolves the newest slot. In a CUDA trace, look for `c4_stage_prefetch_kernel` followed by a HiSparse swap before the final swap of the same CSA. The extra cache lookup, speculative transfers and stream join can cost more than they hide. The exposed join is included in the following `preceding_ms` or `tail_ms` and reported separately as `prefetch_join_ms`. Compare `period_ms` and clean throughput.

Start with TP4, BS32, 32K input, fixed generated length and continuous decode. Use the same request mix and cache warmth. For prefetch, repeat at a longer context with measurable host misses. Check final Top-K and KV values against the control before comparing timings. Run the CUDA parity and prefetch tests on the target host.

```bash
python -m pytest -q test/registered/kernels/ops/attention/test_c4_tail_merge.py
python -m pytest -q test/registered/kernels/ops/kvcache/test_hisparse.py -k dsv4_prefetch
```

## Compare AMX-BF16 and AVX-512 scoring

This optional DeepSeek V4 CPU decode path supports 32 or 64 index heads of dimension 128. It uses 16-key AMX tiles, FP32 accumulation, ReLU and FP32 head weighting. The input layout stays paged FP8 or FP4. Each scoring call packs the query once and unpacks only the current key tiles into BF16 scratch buffers. Existing CPU Top-K selection, TP gathering, query projection and graph scheduling stay in place.

Use a Linux x86-64 host with AMX-TILE, AMX-BF16, AVX512F, AVX512BW, AVX512_BF16 and Linux XTILEDATA permission. Use GCC 12+ or Clang 16+ with OpenMP and an AMX-capable assembler. A virtual machine must expose the CPU features to the guest.

Linux grants [dynamic XSTATE permission per process](https://github.com/torvalds/linux/blob/v6.8/Documentation/arch/x86/xstate.rst#L72-L81). As an extra check, each OpenMP worker verifies XCR0 bits 17 and 18, requests XTILEDATA with `ARCH_REQ_XCOMP_PERM` and verifies the grant before its first tile instruction. The worker caches the result for its lifetime. If a new worker fails the probe, the server recomputes the affected range with the original scorer and disables AMX for that head count in this process.

Each worker loads a 64-byte tile configuration and releases it after scoring. Every active tile has 16 rows of 64 bytes. Each `_tile_dpbf16ps(dst, a, b)` multiplies 16 keys by 16 heads over 32 BF16 elements. The packed query has 16 rows, one per BF16 pair. Four consecutive products accumulate all 128 dimensions before ReLU. In AT&T disassembly the destination appears last, as in `tdpbf16ps %tmm5,%tmm4,%tmm0`.

First run a paired microbenchmark in the server environment. This builds both native extensions before timing starts and warms the build cache for workers using the same cache directory. Each pair scores the same 8 rows of 8,653 keys per row, rotating through 21 layers. The benchmark includes query packing and key decoding. It times only the scoring calls and checks the selected sets outside the timed section. It stops with the reason if AMX is unavailable.

```bash
python benchmark/kernels/bench_cpu_indexer.py --amx --threads 11 --rounds 64
python benchmark/kernels/bench_cpu_indexer.py --amx --threads 11 --rounds 64 --fp4
```

Look for `AMX preflight passed: 8653 exact scores` before interpreting timings. The preflight uses the requested thread budget, a partial final tile and a dense reference with exactly representable inputs. A failed worker probe or any incorrect score stops the benchmark. If the multi-threaded check fails, repeat with `--threads 1` to isolate worker initialization.

For the server comparison, keep the CPU offload and fused settings above in both runs. Restart the server for each setting, with a fresh directory for each run.

```bash
# First launch
export SGLANG_DSV4_CPU_INDEXER_AMX=0
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-avx512
```

```bash
# Second launch
export SGLANG_DSV4_CPU_INDEXER_AMX=1
export SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4-amx
```

```bash
python benchmark/kernels/analyze_c4_timing.py /tmp/c4-avx512 /tmp/c4-amx --tp 4 --bs 32
```

The default is off. The server builds the AMX extension only when requested. If the build, runtime probe or head count check fails, the server logs a warning and uses the original CPU scorer. Check the analyzer's AMX-BF16 count for the scored layers across ranks. Compare `score_ms`, `gap_ms` and `period_ms` in that order, then repeat with sampling disabled for end-to-end throughput. A faster scorer can still be hidden by other work. BF16 input conversion and changes to reduction order can affect close scores and Top-K ties. Validate task accuracy on representative prompts before deploying.

## Measure batched scoring and AVX-512 Top-K (P0)

First hold the scorer fixed and measure CPU scoring through writing the int32 indices. Use `--amx` for AMX-BF16 with the same strict preflight as above. Omit it to use the original FP32 scorer. The four-way benchmark requires AVX-512F and POPCNT.

```bash
python benchmark/kernels/bench_cpu_indexer.py --p0 --amx --threads 11 --rounds 64
python benchmark/kernels/bench_cpu_indexer.py --p0 --amx --threads 11 --rounds 64 --fp4
```

Each round runs all four modes on the same inputs in shuffled order. The benchmark reports p50, p95, the median of paired speedup ratios and the number of rows using AVX-512 selection. It checks the selected sets outside the timed interval. Different indices at a tied cutoff are counted separately and must preserve the selected scores. The microbenchmark excludes CUDA transfers, writer waits and TP collectives.

For the server, keep the fused configuration, CPU placement and `SGLANG_DSV4_CPU_INDEXER_AMX` fixed. Restart for each row and save samples in separate directories. Both new switches default to zero and apply only to DeepSeek V4 CPU index decode.

| Mode | `SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK` | `SGLANG_DSV4_CPU_INDEXER_BATCH` |
| --- | --- | --- |
| original | 0 | 0 |
| avx512_topk | 1 | 0 |
| batch | 0 | 1 |
| batch+avx512_topk | 1 | 1 |

Batching groups ready rows into one native call, distributing 16-key tiles across one OpenMP team. With both switches enabled the team also selects in parallel across rows. Rows with outstanding writes retain the existing page readiness checks. Short rows keep their original indices and padding.

AVX-512 selection uses FP32 scores and writes indices in ascending logical position. As with PyTorch CPU largest Top-K, NaNs rank above positive infinity. When only some equal scores or NaNs fit, the earliest positions win. This keeps ties on the vector path. Both index order and membership at a tied cutoff can differ from `torch.topk(sorted=False)`. Check model accuracy and HiSparse cache behavior on representative prompts. On CPUs without the required instructions the server uses PyTorch selection.

Check the analyzer's batched row count and AVX-512 row count against all scored rows. Batching adds no graph breaks. Compare `score_ms` and `select_ms` together, then check `cpu_ms`, `gap_ms` and `period_ms` for the effect on decode. Repeat with sampling disabled to measure end-to-end throughput.

## Stage G experiments for the FP8 mailbox

The [Stage G guide in Chinese](scoutindex_p1_g.md) covers the P0 and P1
comparison, optional per-layer traces and how to interpret the results.

For isolated Decode, keep the first CSA on GPU, use the fake disaggregation
backend and send requests with `--fake-prefill`. Leave the Prefill server
unchanged. All five switches default to zero. The PD prefill role ignores
them. Restart Decode after each change to rebuild the captured graphs.

| Variable | Effect when set to 1 |
| --- | --- |
| `SGLANG_DSV4_CPU_INDEXER_SHORT_LUT` | Use two vector lookups and restore the sign for a sign-symmetric FP8 table. |
| `SGLANG_DSV4_CPU_INDEXER_PIPELINE` | Alternate two unpack buffers on contiguous K tiles and configure AMX once per worker range. |
| `SGLANG_DSV4_CPU_INDEXER_FUSED_QUERY` | Pack FP8 Q directly into BF16 and unpack weights in the scoring team. |
| `SGLANG_DSV4_C4_LOCAL_PREDICTION` | Project the current CSA's index Q and weights on the rank's own rows. Preserve global compressor input and TP gather. |
| `SGLANG_DSV4_C4_MODEL_TIMING` | Add main-stream model probes to a layer trace when `SGLANG_DSV4_C4_TIMING_DIR` is set. |

The CPU switches target FP8 E4M3FN, batched AMX and in-graph mailboxes.
The general scorer still handles overlapping writes. Check actual
`short_lut`, `pipelined`, `fused_query` counts and `projection_rows` in
`analyze_c4_timing.py`. At TP4 a 288-row graph should project 72 rows per
rank with local projection. Compare quality on representative data before
rollout because a different GEMM row count can affect rounding.

Use `max_rank_service_ms` for CPU comparisons. Fused query moves work
from before the scoring timer into it. `score_ms` is the median of TP
rank totals, while `max_rank_score_ms` reports the slowest. Both are
reduced per step before calculating percentiles.

The optional model trace records layer IDs, compression ratios, attention,
MLP and surrounding boundary intervals in `model_layers`. Boundaries include
normalization and communication. Index query projection and compression are
nested inside CSA attention. The marker kernels run on every replay even
when they skip timestamp writes. Disable model and layer timing for final
scheduler throughput and step comparisons.
