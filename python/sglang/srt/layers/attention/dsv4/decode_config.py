"""C4 decode options can be inherited by both workers of a PD deployment."""

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_disagg


def _is_pd_prefill() -> bool:
    # Standalone kernel benchmarks may run without a published server config.
    # Read the current role before consulting any cached placement.
    return (
        get_context().is_config_namespace_published("disagg")
        and get_disagg().disaggregation_mode == "prefill"
    )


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
