"""C4 decode options can be inherited by both workers of a PD deployment."""

from typing import NamedTuple

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_disagg


def _is_pd_prefill() -> bool:
    # Standalone kernel benchmarks may run without a published server config.
    # Read the current role before consulting any cached placement.
    return (
        get_context().is_config_namespace_published("disagg")
        and get_disagg().disaggregation_mode == "prefill"
    )


def c4_layer_ahead_enabled() -> bool:
    return not _is_pd_prefill() and envs.SGLANG_INDEX_LAYER_AHEAD.get()


def c4_in_graph_enabled() -> bool:
    """Gate the Decode mailbox and its GPU pool budget for either Q source."""
    return (
        not _is_pd_prefill()
        and envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.get() == "in_graph"
        and envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.get() in ("auto", "target_main")
    )


def c4_kv_prefetch_enabled() -> bool:
    """Do not allocate C4 prefetch resources on a PD prefill worker."""
    return not _is_pd_prefill() and envs.SGLANG_DSV4_C4_KV_PREFETCH.get()


def index_numa_nodes() -> str | None:
    nodes = envs.SGLANG_DSV4_CPU_INDEXER_NUMA_NODES.get()
    return None if nodes and _is_pd_prefill() else nodes


def c4_timing_dir() -> str | None:
    return None if _is_pd_prefill() else envs.SGLANG_DSV4_C4_TIMING_DIR.get()


def c4_decode_stats_dir() -> str | None:
    if _is_pd_prefill():
        return None
    return (
        envs.SGLANG_DSV4_C4_DECODE_STATS_DIR.get()
        or envs.SGLANG_DSV4_C4_TIMING_DIR.get()
    )


class C4DecodeOptions(NamedTuple):
    short_lut: bool = False
    pipeline: bool = False
    fused_query: bool = False
    local_prediction: bool = False
    model_timing: bool = False


def c4_decode_options() -> C4DecodeOptions:
    if _is_pd_prefill():
        return C4DecodeOptions()
    return C4DecodeOptions(
        short_lut=envs.SGLANG_DSV4_CPU_INDEXER_SHORT_LUT.get(),
        pipeline=envs.SGLANG_DSV4_CPU_INDEXER_PIPELINE.get(),
        fused_query=envs.SGLANG_DSV4_CPU_INDEXER_FUSED_QUERY.get(),
        local_prediction=envs.SGLANG_DSV4_C4_LOCAL_PREDICTION.get(),
        model_timing=bool(c4_timing_dir()) and envs.SGLANG_DSV4_C4_MODEL_TIMING.get(),
    )
