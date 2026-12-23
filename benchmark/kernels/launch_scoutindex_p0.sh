#!/usr/bin/env bash
# DSV4-Flash / TP4 Mooncake decode. Set MODEL_PATH and append site-specific flags.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the DeepSeek-V4-Flash checkpoint}"
# Reject conflicting role overrides before exporting decode settings or creating logs.
previous=
for arg in "$@"; do
    if [[ $previous == --disaggregation-mode && $arg != decode ]] ||
       [[ $arg == --disaggregation-mode=* && $arg != --disaggregation-mode=decode ]]; then
        echo "This launcher is for PD decode only. Use your existing prefill command for PD prefill." >&2
        exit 2
    fi
    previous=$arg
done
# Inherit gpuq's exact allocation. Validate before any CUDA import.
python - "$(dirname -- "${BASH_SOURCE[0]}")" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from scoutindex_p1_g import allocation

try:
    allocation()
except ValueError as exc:
    sys.exit(str(exc))
PY
export SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0
export SGLANG_INDEX_LAYER_AHEAD=1
export SGLANG_DEBUG_INDEX_AHEAD_SCORING=target_main
export SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph
export SGLANG_DSV4_C4_FIRST_CSA_GPU=1
export SGLANG_DSV4_C4_KV_PREFETCH="${SGLANG_DSV4_C4_KV_PREFETCH:-0}"
export SGLANG_DEBUG_HISPARSE_SKIP_IO=0
export SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1
export SGLANG_DSV4_CPU_INDEXER_THREADS="${THREADS:-11}"
export SGLANG_DSV4_CPU_INDEXER_AMX="${SGLANG_DSV4_CPU_INDEXER_AMX:-1}"
export SGLANG_DSV4_CPU_INDEXER_BATCH="${SGLANG_DSV4_CPU_INDEXER_BATCH:-1}"
export SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK="${SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK:-1}"

# Rank order, independent of the IDs in CUDA_VISIBLE_DEVICES.
if [[ ${NODE_MAP:-0,0,1,1} == stock ]]; then
    unset SGLANG_DSV4_CPU_INDEXER_NUMA_NODES
else
    export SGLANG_DSV4_CPU_INDEXER_NUMA_NODES="${NODE_MAP:-0,0,1,1}"
    export SGLANG_AUTO_NUMA_BIND="${SGLANG_AUTO_NUMA_BIND:-0}"
fi

unset SGLANG_DSV4_C4_TIMING_DIR SGLANG_DSV4_C4_DECODE_STATS_DIR
case "${TRACE:-off}" in
    off) ;;
    scheduler|layers)
        out=$(mktemp -d "${TRACE_ROOT:-/tmp}/scoutindex-XXXXXXXX")
        echo "C4 logs in $out" >&2
        export SGLANG_DSV4_C4_DECODE_STATS_DIR="$out"
        if [[ $TRACE == layers ]]; then
            export SGLANG_DSV4_C4_TIMING_DIR="$out"
            export SGLANG_DSV4_C4_TIMING_EVERY="${EVERY:-37}"
        fi
        ;;
    *) echo "TRACE expects off, scheduler or layers" >&2; exit 2 ;;
esac

mode=${POOL_MODE:-shared}
case "$mode" in
    shared|auto) ;;
    *) echo "POOL_MODE expects shared or auto" >&2; exit 2 ;;
esac
target=${TARGET_CONTEXT:-36864}
minimum=${MIN_CONTEXT:-$target}
cap=${CAP:-192}
config=$(printf '{"pool_mode":"%s","target_context_len":%d,"target_prompt_len":32768,"min_context_len":%d,"top_k":512,"device_buffer_size":1024}' "$mode" "$target" "$minimum")

# Leave --swa-full-tokens-ratio unset for request-based sizing.
exec python -m sglang.launch_server \
    --model-path "$MODEL_PATH" --tp-size 4 \
    --host "${D_HOST:-127.0.0.1}" --port "${D_PORT:-30001}" \
    --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
    --disaggregation-decode-extra-slots "${EXTRA_SLOTS:-64}" \
    --dsv4-attn-backend flashmla --kv-cache-dtype fp8_e4m3 --page-size 256 \
    --disable-radix-cache --enable-hisparse --hisparse-config "$config" \
    --max-running-requests "$cap" --cuda-graph-max-bs-decode "$cap" "$@"
