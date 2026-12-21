"""Explicit per-local-rank placement for the DSV4 C4 mailbox and its Index K."""

import logging
import os
from functools import cache
from pathlib import Path
from typing import NamedTuple

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.decode_config import index_numa_nodes

logger = logging.getLogger(__name__)


class IndexPlacement(NamedTuple):
    node: int
    cpus: tuple[int, ...]


def _parse_cpulist(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            out.update(range(int(lo_s), int(hi_s) + 1))
        else:
            out.add(int(token))
    return out


def _ordered_physical_cores(cpus: set[int], cpu_root: Path) -> list[int]:
    # Pick the lowest logical CPU ID in `cpus` for each unique SMT sibling group.
    seen_groups: set[str] = set()
    ordered: list[int] = []
    for cpu in sorted(cpus):
        group_key = str(cpu)
        try:
            raw = (
                (cpu_root / f"cpu{cpu}" / "topology/thread_siblings_list")
                .read_text()
                .strip()
            )
            if raw:
                group_key = raw
        except OSError:
            pass
        if group_key not in seen_groups:
            seen_groups.add(group_key)
            ordered.append(cpu)
    return ordered


def _cfs_limit(cpus: int) -> int:
    # A container's CFS quota can be smaller than its affinity mask. Also
    # account for parent limits when the worker runs in a nested cgroup v2.
    root = Path("/sys/fs/cgroup")
    current = root
    try:
        for entry in Path("/proc/self/cgroup").read_text().splitlines():
            if entry.startswith("0::") and ".." not in Path(entry[3:]).parts:
                current = root / entry[3:].lstrip("/")
                break
        while current.is_relative_to(root):
            limit = current / "cpu.max"
            if limit.is_file():
                quota, period = limit.read_text().split()
                if quota != "max":
                    cpus = min(cpus, max(1, int(quota) // int(period)))
            current = current.parent
    except OSError:
        pass
    return cpus


def _plan_placement(nodes, rank, threads, allowed, node_cpus, cpu_root, quota):
    node = nodes[rank]
    peers = [i for i, n in enumerate(nodes) if n == node]
    cores = _ordered_physical_cores(allowed & node_cpus, cpu_root)
    # A node-local affinity mask can already exclude all other sockets.
    # Divide that mask by local peers, but the shared cgroup quota by all ranks.
    if threads == 0:
        threads = min(len(cores) // len(peers), max(1, quota // len(nodes)))
    if threads < 1 or threads * len(peers) > len(cores):
        raise ValueError(
            f"C4 NUMA node {node} has {len(cores)} usable physical cores "
            f"for {len(peers)} ranks requesting {threads} threads each. "
            "Check the process cpuset, SGLANG_AUTO_NUMA_BIND and "
            "SGLANG_DSV4_CPU_INDEXER_THREADS."
        )
    start = peers.index(rank) * threads
    return IndexPlacement(node, tuple(cores[start : start + threads]))


def index_placement() -> IndexPlacement | None:
    spec = index_numa_nodes()
    if not spec:
        return None
    import torch

    from sglang.srt.runtime_context import get_parallel

    if not (
        envs.SGLANG_DSV4_CPU_INDEXER_PIN_CORES.get()
        and envs.SGLANG_INDEX_LAYER_AHEAD.get()
        and envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.get() == "in_graph"
        and envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.get() in ("auto", "target_main")
    ):
        raise ValueError(
            "Explicit C4 NUMA placement requires pinned in_graph layer-ahead scoring"
        )
    rank, size = 0, 1
    if torch.distributed.is_initialized():
        parallel = get_parallel()
        size = max(1, parallel.launch_world_size * parallel.dp_size // parallel.nnodes)
        rank = torch.distributed.get_rank() % size
    return _placement(spec, rank, size, envs.SGLANG_DSV4_CPU_INDEXER_THREADS.get())


@cache
def _placement(spec: str, rank: int, size: int, threads: int) -> IndexPlacement:
    fields = [item.strip() for item in spec.split(",")]
    if len(fields) != size or not all(item.isdecimal() for item in fields):
        raise ValueError(
            f"SGLANG_DSV4_CPU_INDEXER_NUMA_NODES expects {size} comma-separated "
            f"NUMA node IDs in local rank order, got {spec!r}"
        )
    nodes = tuple(map(int, fields))
    node = nodes[rank]
    node_path = Path(f"/sys/devices/system/node/node{node}/cpulist")
    if not hasattr(os, "sched_getaffinity") or not node_path.is_file():
        raise ValueError(f"C4 NUMA node {node} is unavailable on this host")
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Mems_allowed_list:") and node not in _parse_cpulist(
            line.split(":")[1]
        ):
            raise ValueError(f"C4 NUMA node {node} is outside Mems_allowed_list")
    result = _plan_placement(
        nodes,
        rank,
        threads,
        os.sched_getaffinity(0),
        _parse_cpulist(node_path.read_text()),
        Path("/sys/devices/system/cpu"),
        _cfs_limit(os.cpu_count() or 1),
    )
    logger.info(
        "C4 Index K and scoring local rank %d/%d NUMA node %d, CPUs %s",
        rank,
        size,
        node,
        result.cpus,
    )
    return result
