"""CPU scoring and logical TopK for the HiSparse C4 decode indexer."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.cpu_numa import (
    _cfs_limit,
    _ordered_physical_cores,
    _parse_cpulist,
    index_placement,
)
from sglang.srt.layers.attention.dsv4.decode_config import (
    C4DecodeOptions,
    c4_decode_options,
    c4_layer_ahead_enabled,
    c4_timing_dir,
)
from sglang.srt.layers.attention.dsv4.row_shard import RowShard
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    get_breakable_capture_recorder,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    get_current_stream,
)
from sglang.srt.model_executor.runner_utils.c4_timing import (
    C4ModelTiming,
    C4Stage,
    current_c4_sample,
    stage_intervals,
)
from sglang.srt.model_executor.step_span_utils import detailed_annotations_enabled
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.nvtx_utils import (
    NVTX_FORWARD_ENABLED,
    forward_nvtx_range,
    profile_method,
)

if TYPE_CHECKING:
    from types import ModuleType

    from sglang.srt.layers.attention.dsa.glm_index_offload import GLMIndexKeyCache
    from sglang.srt.layers.attention.dsv4.indexer import IndexerQuery
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

logger = logging.getLogger(__name__)


def link_index_prediction_layers(layers, *, subbatch_start=None):
    """Link consecutive local layers that compute a fresh decode TopK."""
    previous = None
    for layer in layers:
        attn = layer.self_attn
        indexer = getattr(attn, "indexer", None)
        if (
            indexer is None
            or getattr(attn, "skip_topk", False)  # GLM IndexShare
            or getattr(attn, "compress_ratio", 4) != 4  # DeepSeek V4 CSA
        ):
            continue
        if previous is not None:
            previous.next_index_attention = weakref.ref(attn)
            if (
                subbatch_start is not None
                and previous.layer_id < subbatch_start <= attn.layer_id
            ):
                previous.next_index_crosses_subbatch_split = True
        previous = indexer


@cache
def _index_worker(device: torch.device):
    # The native scorer already parallelizes across this rank's CPU budget.
    # Accelerator device selection is thread-local, including pinned allocations.
    initializer = (
        partial(torch.get_device_module(device).set_device, device)
        if device.type != "cpu"
        else None
    )
    return ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="index-lookahead", initializer=initializer
    )


@dataclass
class IndexPrediction:
    """Query operands retained until TopK, possibly across two indexed layers."""

    layer_id: int
    # Hold the projected tensors through the consumer's graph segment. In
    # particular, graph-pool storage must not alias a later kernel during D2H.
    operands: tuple[IndexerQuery, torch.Tensor] | None
    fp8_dtype: torch.dtype
    preshuffle: bool
    weight_scale: float
    query: _CPUIndexQuery | None = None
    history: Future[Callable[[], torch.Tensor]] | None = None
    score_at_target: Callable[[], Callable[[], torch.Tensor]] | None = None
    mailbox_slot: int | None = None
    d2h_done: torch.Event | None = None
    kv_prefetch_done: torch.Event | None = None
    # A local projection still consumes a global raw-index buffer and performs
    # the usual TP gather. The D2H and tail merge operands are already sliced.
    global_rows: int | None = None

    @staticmethod
    def take(batch, layer_id: int) -> IndexPrediction | None:
        prediction = getattr(batch, "index_prediction", None)
        if prediction is not None and prediction.layer_id == layer_id:
            batch.index_prediction = None
            return prediction
        return None


class _MailboxStep(NamedTuple):
    seq: int
    has_scored: bool
    page_table: torch.Tensor


# A CPU-resident first CSA kicks the worker in its TopK callback. Only
# layer-ahead execution already has the first mailbox query at that point.
_MailboxStart = tuple[int, tuple["IndexerQuery", torch.Tensor] | None]


class _QueryStage(NamedTuple):
    """Arguments retained by a TopK break for the next CSA's query copy."""

    q: IndexerQuery
    weights: torch.Tensor
    pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache
    layer_id: int
    num_reqs: int
    out_shape: tuple[int, int]
    prediction: IndexPrediction


def _select_rank_physical_cpus(
    affinity: set[int],
    *,
    num_threads: int,
    rank_in_group: int,
    group_world: int,
    numa_cpus: set[int] | None = None,
    cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> list[int]:
    if (
        num_threads <= 0
        or group_world <= 0
        or not (0 <= rank_in_group < group_world)
        or not affinity
    ):
        return []
    needed = group_world * num_threads
    if numa_cpus:
        local_phys = _ordered_physical_cores(affinity & numa_cpus, cpu_root)
        if len(local_phys) >= needed:
            start = rank_in_group * num_threads
            return local_phys[start : start + num_threads]
    all_phys = _ordered_physical_cores(affinity, cpu_root)
    if len(all_phys) >= needed:
        start = rank_in_group * num_threads
        return all_phys[start : start + num_threads]
    return []


@cache
def _gpu_pci_sysfs_dir(
    device_index: int, pci_root: Path = Path("/sys/bus/pci/devices")
) -> Path | None:
    try:
        from cuda.bindings import runtime as rt

        err, raw = rt.cudaDeviceGetPCIBusId(24, int(device_index))
        if err != rt.cudaError_t.cudaSuccess or not raw:
            return None
        bdf = (
            raw.decode("ascii", errors="ignore")
            if isinstance(raw, (bytes, bytearray))
            else str(raw)
        )
        bdf = bdf.split("\x00", 1)[0].strip().lower()
        if not bdf:
            return None
        path = pci_root / bdf
        return path if path.is_dir() else None
    except Exception:
        return None


def _gpu_numa_info(device_index: int) -> tuple[int | None, set[int] | None]:
    pci_dir = _gpu_pci_sysfs_dir(device_index)
    if pci_dir is None:
        return None, None
    numa_node: int | None = None
    numa_cpus: set[int] | None = None
    try:
        val = int((pci_dir / "numa_node").read_text().strip())
        if val >= 0:
            numa_node = val
    except (OSError, ValueError):
        pass
    try:
        parsed = _parse_cpulist((pci_dir / "local_cpulist").read_text())
        if parsed:
            numa_cpus = parsed
    except (OSError, ValueError):
        pass
    return numa_node, numa_cpus


@cache
def _cached_worker_core_affinity(
    device_index: int,
    num_threads: int,
    local_rank: int,
    local_ranks: int,
) -> tuple[int, ...]:
    if not hasattr(os, "sched_getaffinity"):
        return ()
    affinity = os.sched_getaffinity(0)
    my_numa, numa_cpus = _gpu_numa_info(device_index)
    slot_rank = local_rank
    slot_world = max(1, local_ranks)
    if local_ranks > 1 and my_numa is not None and 0 <= device_index < local_ranks:
        peers = [i for i in range(local_ranks) if _gpu_numa_info(i)[0] == my_numa]
        if device_index in peers:
            slot_rank = peers.index(device_index)
            slot_world = len(peers)
    selected = tuple(
        _select_rank_physical_cpus(
            affinity,
            num_threads=num_threads,
            rank_in_group=slot_rank,
            group_world=slot_world,
            numa_cpus=numa_cpus,
        )
    )
    if selected:
        logger.info(
            "HiSparse C4 CPU indexer pinned rank (local %d/%d, device %d) "
            "OpenMP workers to physical CPUs %s",
            local_rank,
            local_ranks,
            device_index,
            list(selected),
        )
    return selected


def _resolve_worker_core_affinity(
    device_index: int,
    num_threads: int,
    local_rank: int,
    local_ranks: int,
) -> tuple[int, ...]:
    if not envs.SGLANG_DSV4_CPU_INDEXER_PIN_CORES.get():
        return ()
    placement = index_placement()
    if placement is not None:
        if len(placement.cpus) != num_threads:
            raise RuntimeError("C4 NUMA thread budget changed after worker creation")
        return placement.cpus
    return _cached_worker_core_affinity(
        int(device_index), int(num_threads), int(local_rank), int(local_ranks)
    )


def _physical_core_count(affinity: set[int], cpu_root: Path) -> int:
    # SMT siblings have the same list even if only one sibling is in this cpuset.
    try:
        siblings = {
            (cpu_root / f"cpu{cpu}" / "topology/thread_siblings_list")
            .read_text()
            .strip()
            for cpu in affinity
        }
        if siblings and "" not in siblings:
            return len(siblings)
    except OSError:
        pass
    return len(affinity)


@cache
def _available_cpus(*, physical_cores: bool = False) -> int:
    if hasattr(os, "sched_getaffinity"):
        affinity = os.sched_getaffinity(0)
        cpus = (
            _physical_core_count(affinity, Path("/sys/devices/system/cpu"))
            if physical_cores
            else len(affinity)
        )
    else:
        cpus = os.cpu_count() or 1
    return _cfs_limit(cpus)


@cache
def _scoring_threads(
    configured: int, cpus: int, local_ranks: int, shard_size: int
) -> int:
    if configured < 0:
        raise ValueError("SGLANG_DSV4_CPU_INDEXER_THREADS must be nonnegative")
    threads = configured or max(1, cpus // local_ranks)
    logger.info(
        "HiSparse C4 CPU indexer uses up to %d scoring threads per rank "
        "(CPU budget %d, local model workers %d, row-sharding group size %d)",
        threads,
        cpus,
        local_ranks,
        shard_size,
    )
    return threads


class CPUDecodeIndexer:
    """Stage a replicated index query against the decode step's host page table."""

    def __init__(
        self,
        page_size: int,
        *,
        num_init_tokens: int = 0,
        num_local_tokens: int = 0,
        default_ahead_scoring: str = "target_main",
        use_amx: bool = False,
        use_avx512_topk: bool = False,
        use_batch: bool = False,
    ):
        self.num_init_tokens = num_init_tokens
        self.num_local_tokens = num_local_tokens
        self.use_amx = use_amx
        self.use_avx512_topk = use_avx512_topk
        self.use_batch = use_batch
        self.page_size = page_size
        self.layer_ahead = c4_layer_ahead_enabled()
        self.ahead_scoring = envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.get()
        if self.ahead_scoring == "auto":
            self.ahead_scoring = default_ahead_scoring
        self._time_c4 = default_ahead_scoring == self.ahead_scoring == "target_main"
        self._sample = None
        self.model_timers = None
        self.options = c4_decode_options() if self._time_c4 else C4DecodeOptions()
        if self.ahead_scoring not in ("early_worker", "target_worker", "target_main"):
            raise ValueError(
                "SGLANG_DEBUG_INDEX_AHEAD_SCORING expects auto, early_worker, "
                "target_worker, or target_main"
            )
        self.row_shard = None
        local_ranks = 1
        local_rank = 0
        if torch.distributed.is_initialized():
            parallel = get_parallel()
            local_ranks = max(
                1, parallel.launch_world_size * parallel.dp_size // parallel.nnodes
            )
            local_rank = torch.distributed.get_rank() % local_ranks
            if parallel.attn_tp_size > 1 and parallel.attn_cp_size == 1:
                self.row_shard = RowShard(
                    group=parallel.attn_tp_group,
                    rank=parallel.attn_tp_rank,
                    world=parallel.attn_tp_size,
                    row_align=1,
                )
        self._local_rank = local_rank
        self._local_ranks = local_ranks
        configured = envs.SGLANG_DSV4_CPU_INDEXER_THREADS.get()
        # Use the same budget across diagnostic schedules for a given model.
        physical_cores = (
            configured == 0
            and default_ahead_scoring == "target_main"
            and self.layer_ahead
        )
        placement = index_placement() if self._time_c4 else None
        if placement is not None:
            self.num_threads = len(placement.cpus)
        else:
            self.num_threads = _scoring_threads(
                configured,
                _available_cpus(physical_cores=physical_cores),
                local_ranks,
                self.row_shard.world if self.row_shard else 1,
            )
        self._lengths_cpu: torch.Tensor | None = None
        self._write_locs_cpu: torch.Tensor | None = None
        self._in_graph_ws: _C4MailboxWorkspace | None = None
        self._in_graph_pool: Any = None
        self._gpu_first_spec: tuple[int, int, int] | None = None
        self._kicked_in_prepare: bool = False

    def _shard_for(self, rows: int) -> RowShard | None:
        # A single query has no row-level parallelism. Decide from the static
        # output shape so every rank takes the same path during graph capture.
        return self.row_shard if rows > 1 else None

    @staticmethod
    def can_use_in_graph(pool: Any, layer_id: int, device: torch.device) -> bool:
        if device.type != "cuda":
            return False
        if hasattr(pool, "get_index_k_with_scale_buffer"):
            return pool.get_index_k_with_scale_buffer(layer_id) is not None
        if hasattr(pool, "get_local_buffer"):
            return pool.get_local_buffer(layer_id) is not None
        if hasattr(pool, "get_host_index_k_buffers"):
            payload, split_scales = pool.get_host_index_k_buffers(layer_id)
            return split_scales is None and payload.is_pinned()
        return False

    def get_model_timers(self, num_layers, device):
        if not self.options.model_timing or device.type != "cuda":
            return None
        if self.model_timers is None:
            with _relaxed_cuda_capture_mode(device):
                self.model_timers = C4ModelTiming(num_layers, device)
            self.model_timers.begin(self._sample)
        return self.model_timers

    @eager_on_graph
    @profile_method("c4_index.prepare_metadata", nvtx_enabled=NVTX_FORWARD_ENABLED)
    def prepare(
        self,
        page_table: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        write_locs: torch.Tensor | None,
    ) -> None:
        self._kicked_in_prepare = False
        self._sample = current_c4_sample.get() if self._time_c4 else None
        if self._sample is not None:
            self._sample.prepare_start.record()
            started = perf_counter_ns()
        sync_device: torch.device | None = None
        if compressed_seq_lens.device.type == "cpu":
            lengths_cpu = compressed_seq_lens.reshape(-1)
        else:
            sync_device = compressed_seq_lens.device
            len_flat = compressed_seq_lens.reshape(-1)
            lengths_cpu = torch.empty(
                len_flat.shape, dtype=len_flat.dtype, device="cpu", pin_memory=True
            )
            lengths_cpu.copy_(len_flat, non_blocking=True)

        if write_locs is None:
            write_locs_cpu = None
        elif write_locs.device.type == "cpu":
            write_locs_cpu = write_locs.reshape(-1)
        else:
            if sync_device is None:
                sync_device = write_locs.device
            wl_flat = write_locs.reshape(-1)
            write_locs_cpu = torch.empty(
                wl_flat.shape, dtype=wl_flat.dtype, device="cpu", pin_memory=True
            )
            write_locs_cpu.copy_(wl_flat, non_blocking=True)

        pt_eager_cpu: torch.Tensor | None = None
        if page_table.device.type != "cpu" and page_table.size(1) <= 1024:
            if sync_device is None:
                sync_device = page_table.device
            pt_src = (
                page_table
                if page_table.dtype == torch.int32
                else page_table.to(dtype=torch.int32)
            )
            pt_eager_cpu = torch.empty(
                pt_src.shape, dtype=torch.int32, device="cpu", pin_memory=True
            )
            pt_eager_cpu.copy_(pt_src, non_blocking=True)

        if sync_device is not None:
            if self._sample is not None:
                wait_start = perf_counter_ns()
            torch.get_device_module(sync_device).current_stream(
                sync_device
            ).synchronize()
            if self._sample is not None:
                self._sample.details["metadata_wait_ms"] = (
                    perf_counter_ns() - wait_start
                ) * 1e-6

        self.lengths = lengths_cpu.tolist()
        self._lengths_cpu = lengths_cpu
        self._write_locs_cpu = write_locs_cpu
        pages = -(-max(self.lengths, default=0) // self.page_size)
        if pt_eager_cpu is not None:
            self.page_table = pt_eager_cpu[:, :pages]
        else:
            self.page_table = page_table[:, :pages].to(device="cpu", dtype=torch.int32)
        if pages > self.page_table.size(1):
            raise RuntimeError(
                f"CPUDecodeIndexer.prepare: max compressed_seq_len="
                f"{max(self.lengths, default=0)} requires {pages} pages "
                f"(page_size={self.page_size}), but page_table has shape "
                f"{tuple(page_table.shape)}"
            )
        self.stable_lengths = [0] * len(self.lengths)
        if self._gpu_first_spec is None and pages and write_locs_cpu is not None:
            # A page may appear in several requests. Exclude every physical
            # destination of this step, including the compressor's dummy slot.
            writing_pages = write_locs_cpu // self.page_size
            busy = torch.isin(self.page_table, writing_pages)
            columns = torch.arange(pages, device="cpu", dtype=torch.int32)
            first_busy = torch.where(busy, columns, pages).amin(dim=1).tolist()
            self.stable_lengths = [
                min(length, first * self.page_size)
                for length, first in zip(self.lengths, first_busy)
            ]
        ws_step = None
        if self._gpu_first_spec is not None:
            _, num_reqs, _ = self._gpu_first_spec
            ws_step = self._prepare_mailbox_step(num_reqs)
        if self.model_timers is not None:
            self.model_timers.begin(self._sample)
        if self._sample is not None:
            self._sample.prepare_ms = (perf_counter_ns() - started) * 1e-6
            self._sample.ready.record()
        if ws_step is not None:
            assert self._gpu_first_spec is not None
            layer_id, num_reqs, topk = self._gpu_first_spec
            gpu_first = None
            if self._sample is not None:
                rows = [
                    (i, n) for i, n in enumerate(self.lengths[:num_reqs]) if n > topk
                ]
                gpu_first = self._sample.stage(layer_id, rows)
            self._kick_mailbox(ws_step, gpu_first=gpu_first)
            self._kicked_in_prepare = True

    def _ensure_in_graph_workspace(
        self,
        q: IndexerQuery,
        weights: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache,
        out_shape: tuple[int, int],
        in_graph_chain: tuple[tuple[int, float, bool], ...],
        fp8_dtype: torch.dtype,
        preshuffle: bool,
    ) -> None:
        rows = slice(0, out_shape[0])
        local_rows = out_shape[0]
        shard = self._shard_for(out_shape[0])
        if shard is not None:
            rows = shard.local_rows(out_shape[0])
            local_rows = shard.rows_per_rank(out_shape[0])
        self.row_slice = rows
        self._in_graph_pool = pool
        fp4 = isinstance(q, tuple)
        heads = q[0].size(1) if fp4 else q.size(1)
        w_dtype = (
            weights.dtype
            if weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
            else torch.float32
        )
        self._in_graph_ws = _get_mailbox_workspace(
            device=weights.device,
            pool=pool,
            page_size=self.page_size,
            global_rows=out_shape[0],
            local_rows=local_rows,
            topk=out_shape[1],
            heads=heads,
            fp4=fp4,
            w_dtype=w_dtype,
            chain=in_graph_chain,
            fp8_dtype=fp8_dtype,
            preshuffle=preshuffle,
            use_amx=self.use_amx,
            options=self.options,
        )

    def bind_gpu_first_in_graph(
        self,
        q: IndexerQuery,
        weights: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache,
        layer_id: int,
        num_reqs: int,
        out_shape: tuple[int, int],
        *,
        in_graph_chain: tuple[tuple[int, float, bool], ...],
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        preshuffle: bool = False,
    ) -> None:
        """Bind mailbox workspace for GPU-resident L0 without splitting the CUDA graph."""
        if self._in_graph_ws is None:
            with _relaxed_cuda_capture_mode(weights.device):
                self._ensure_in_graph_workspace(
                    q,
                    weights,
                    pool,
                    out_shape,
                    in_graph_chain,
                    fp8_dtype,
                    preshuffle,
                )
        self._gpu_first_spec = (layer_id, int(num_reqs), int(out_shape[1]))
        if get_breakable_capture_recorder() is not None or self._kicked_in_prepare:
            return
        gpu_first = None
        if self._sample is not None:
            rows = [
                (i, n)
                for i, n in enumerate(self.lengths[:num_reqs])
                if n > out_shape[1]
            ]
            gpu_first = self._sample.stage(layer_id, rows)
        self._kick_mailbox(self._prepare_mailbox_step(num_reqs), gpu_first=gpu_first)

    def _stage_query_on_capture(
        self,
        q: IndexerQuery,
        weights: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache,
        layer_id: int,
        num_reqs: int,
        out_shape: tuple[int, int],
        prediction: IndexPrediction | None = None,
        *,
        in_graph_chain: tuple[tuple[int, float, bool], ...] | None = None,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        preshuffle: bool = False,
    ) -> None:
        del layer_id, num_reqs, prediction
        if in_graph_chain:
            self._ensure_in_graph_workspace(
                q,
                weights,
                pool,
                out_shape,
                in_graph_chain,
                fp8_dtype,
                preshuffle,
            )

    @eager_on_graph(on_capture=_stage_query_on_capture)
    @profile_method("c4_index.stage_query", nvtx_enabled=NVTX_FORWARD_ENABLED)
    def stage_query(
        self,
        q: IndexerQuery,
        weights: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache,
        layer_id: int,
        num_reqs: int,
        out_shape: tuple[int, int],
        prediction: IndexPrediction | None = None,
        *,
        in_graph_chain: tuple[tuple[int, float, bool], ...] | None = None,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        preshuffle: bool = False,
    ) -> None:
        if in_graph_chain and self._in_graph_ws is None:
            self._ensure_in_graph_workspace(
                q,
                weights,
                pool,
                out_shape,
                in_graph_chain,
                fp8_dtype,
                preshuffle,
            )
        if in_graph_chain and getattr(pool, "gpu_csa_layer_id", None) == layer_id:
            # Start the worker before the GPU-only segment. Slot 0 publishes
            # Q on the same captured D2H stream as all later predictions.
            gpu_first = None
            if self._sample is not None:
                rows = [
                    (i, n)
                    for i, n in enumerate(self.lengths[:num_reqs])
                    if n > out_shape[1]
                ]
                gpu_first = self._sample.stage(layer_id, rows)
            self._kick_mailbox(
                self._prepare_mailbox_step(num_reqs), gpu_first=gpu_first
            )
            return
        # The layer-load wait from the pool must precede the query-ready event
        # so the CPU can safely read historical pages as soon as Q arrives.
        rows = slice(0, out_shape[0])
        shard = self._shard_for(out_shape[0])
        if shard is not None:
            rows = shard.local_rows(out_shape[0])
            out_shape = (shard.rows_per_rank(out_shape[0]), out_shape[1])
            if isinstance(q, tuple):
                q = (q[0][rows], q[1][rows])
            else:
                q = q[rows]
            weights = weights[rows]
        pending = _CPUIndexQuery(
            q,
            weights,
            pool.get_host_index_k_buffers(layer_id),
            self.lengths[rows.start : min(num_reqs, rows.stop)],
            out_shape,
            layer_id=prediction.layer_id if prediction is not None else layer_id,
            sample=self._sample,
            use_amx=self.use_amx,
            use_avx512_topk=self.use_avx512_topk,
            use_batch=self.use_batch,
        )
        if prediction is None:
            self.row_slice, self.pending = rows, pending
            return
        prediction.query = pending
        score = partial(
            pending.score_history,
            self.page_table[rows],
            page_size=self.page_size,
            fp8_dtype=prediction.fp8_dtype,
            preshuffle=prediction.preshuffle,
            weight_scale=prediction.weight_scale,
            stable_lengths=self.stable_lengths[rows],
            num_threads=self.num_threads,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        if self.ahead_scoring == "early_worker":
            prediction.history = _index_worker(weights.device).submit(score)
        else:
            # Bind page metadata to this replay just as for an early submission.
            prediction.score_at_target = score

    def predict(
        self,
        batch,
        layer_id,
        q,
        weights,
        pool,
        out_shape,
        *,
        fp8_dtype,
        preshuffle,
        weight_scale,
        cache_layer_id=None,
        stage_with_topk: bool = False,
    ) -> _QueryStage | None:
        prediction = IndexPrediction(
            layer_id, (q, weights), fp8_dtype, preshuffle, weight_scale
        )
        # Keep tensor arguments visible to the graph recorder. The target drops
        # prediction.operands during capture, before the first replay.
        stage_args = _QueryStage(
            q,
            weights,
            pool,
            layer_id if cache_layer_id is None else cache_layer_id,
            batch.req_pool_indices.numel(),
            out_shape,
            prediction,
        )
        if not stage_with_topk:
            self.stage_query(*stage_args)
        batch.index_prediction = prediction
        return stage_args if stage_with_topk else None

    def current_layer_slot(self, layer_id: int) -> int | None:
        """Only the first CSA bootstraps the workspace. Later CSAs publish in order."""
        if self._in_graph_ws is None:
            return None
        # compress_layer_id is local to the PP stage and skips non-CSA layers.
        ordinal = self._in_graph_pool.layer_mapping[layer_id].compress_layer_id
        if ordinal == 0:
            return None
        slot = ordinal - 1
        assert self._in_graph_ws.layer_ids[slot] == layer_id
        return slot

    def local_prediction_slice(self, rows: int) -> slice | None:
        # The CPU-first bootstrap still stages a global query via a callback.
        # Gate on static bucket dimensions only, so every TP peer agrees.
        if not self.options.local_prediction or self._gpu_first_spec is None:
            return None
        shard = self._shard_for(rows)
        if shard is None or shard.world <= 1:
            return None
        if shard.rows_per_rank(rows) * (shard.world - 1) >= rows:
            return None  # Empty shard: use the original projection on all ranks.
        return shard.local_rows(rows)

    def predict_in_graph(
        self,
        batch,
        layer_id: int,
        q: IndexerQuery,
        weights: torch.Tensor,
        out_shape: tuple[int, int],
        *,
        num_reqs: int,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        slot_idx: int,
        stage_in_graph: bool,
        local_projection: bool = False,
    ) -> _MailboxStart | None:
        prediction = IndexPrediction(
            layer_id,
            (q, weights),
            fp8_dtype,
            preshuffle,
            weight_scale,
            mailbox_slot=slot_idx,
            global_rows=out_shape[0] if local_projection else None,
        )
        batch.index_prediction = prediction
        if stage_in_graph:
            self.stage_query_in_graph(prediction, out_shape[0])
            return None
        return int(num_reqs), (q, weights)

    def stage_query_in_graph(self, query: IndexPrediction, num_rows: int) -> None:
        """Publish Q and weights on the capture's copy stream, before the K writer."""
        ws = self._in_graph_ws
        slot = query.mailbox_slot
        assert ws is not None and slot is not None and query.operands is not None
        q, weights = query.operands
        shard = self._shard_for(num_rows)
        rows = shard.local_rows(num_rows) if shard is not None else slice(0, num_rows)
        if query.global_rows is not None:
            assert shard is not None and query.global_rows == num_rows
            rows = slice(0, rows.stop - rows.start)
            assert weights.shape[0] == rows.stop
            assert (q[0] if isinstance(q, tuple) else q).shape[0] == rows.stop
        ws.projection_rows[slot] = weights.shape[0]
        query.d2h_done = ws.stage_query_d2h(
            slot,
            q,
            weights,
            rows,
            record_stream=(get_breakable_capture_recorder() is None),
            emit_event=True,
        )

    def write_topk(
        self,
        out: torch.Tensor,
        *,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        prediction: IndexPrediction | None = None,
        next_query: _QueryStage | None = None,
        mailbox_start: _MailboxStart | None = None,
    ) -> None:
        shard = self._shard_for(out.size(0))
        local = (
            out
            if shard is None
            else out.new_empty((shard.rows_per_rank(out.size(0)), out.size(1)))
        )
        self._write_local_topk(
            local,
            fp8_dtype=fp8_dtype,
            preshuffle=preshuffle,
            weight_scale=weight_scale,
            prediction=prediction,
            next_query=next_query,
            mailbox_start=mailbox_start,
        )
        if prediction is not None:
            prediction.operands = None
        if shard is not None:
            # All ranks, including padding-only ranks, issue this collective
            # in the GPU segment that consumes the host TopK.
            shard.gather_into(out, local)

    def prefetch_csa(
        self, prediction: IndexPrediction, batch, coordinator, lengths: torch.Tensor
    ) -> None:
        ws = self._in_graph_ws
        assert ws is not None and prediction.mailbox_slot is not None
        slot = prediction.mailbox_slot
        layer = self._in_graph_pool.layer_mapping[prediction.layer_id]
        prediction.kv_prefetch_done = coordinator.prefetch_c4_history(
            req_pool_indices=batch.req_pool_indices,
            compressed_seq_lens=lengths,
            layer_id=layer.compress_layer_id,
            rows=self.row_slice,
            step_ctrl=ws.step_ctrl_dev,
            mailbox_sync=ws.mailbox_sync_dev,
            hist_indices=ws.hist_indices_dev[slot],
            dirty_meta=ws.dirty_meta_dev,
            slot_idx=slot,
            q_ready=prediction.d2h_done,
        )

    def write_topk_in_graph(
        self,
        out: torch.Tensor,
        *,
        prediction: IndexPrediction,
    ) -> None:
        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
            c4_wait_and_tail_merge,
        )

        ws = self._in_graph_ws
        assert ws is not None and prediction.mailbox_slot is not None
        assert prediction.operands is not None
        slot_idx = prediction.mailbox_slot
        is_last_csa = slot_idx == ws.num_layers - 1
        q, weights = prediction.operands
        main_stream = get_current_stream(out.device)
        wait_query = prediction.d2h_done is not None or is_last_csa
        if wait_query:
            ws.mark_stage(slot_idx, C4Stage.QUERY_WAIT)
        if prediction.d2h_done is not None:
            main_stream.wait_event(prediction.d2h_done)
            prediction.d2h_done = None
        if is_last_csa:
            main_stream.wait_stream(_query_copy_stream(out.device))
        if wait_query:
            ws.mark_stage(slot_idx, C4Stage.QUERY_WAIT, end=True)

        shard = self._shard_for(out.size(0))
        if shard is None:
            local = out
            q_local = q
            w_local = weights
        else:
            local = out.new_empty((shard.rows_per_rank(out.size(0)), out.size(1)))
            if prediction.global_rows is not None:
                assert prediction.global_rows == out.size(0)
                q_local, w_local = q, weights
            else:
                rows = shard.local_rows(out.size(0))
                q_local = (q[0][rows], q[1][rows]) if isinstance(q, tuple) else q[rows]
                w_local = weights[rows]

        c4_wait_and_tail_merge(
            step_ctrl=ws.step_ctrl_dev,
            mailbox_sync=ws.mailbox_sync_dev,
            hist_indices=ws.hist_indices_dev[slot_idx],
            hist_scores=ws.hist_scores_dev[slot_idx],
            dirty_meta=ws.dirty_meta_dev,
            q=q_local,
            weights=w_local,
            kv_payload=ws.kv_payload_dev[slot_idx],
            out_indices=local,
            slot_idx=slot_idx,
            page_size=self.page_size,
            fp8_dtype=prediction.fp8_dtype,
            preshuffle=prediction.preshuffle,
            weight_scale=ws.effective_weight_scale[slot_idx],
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        prediction.operands = None
        if shard is not None:
            ws.mark_stage(slot_idx, C4Stage.GATHER)
            shard.gather_into(out, local)
            ws.mark_stage(slot_idx, C4Stage.GATHER, end=True)
        # Join this layer only, after the final IDs are known. The side
        # stream may already be working on a different layer's LRU and KV.
        if prediction.kv_prefetch_done is not None:
            ws.mark_stage(slot_idx, C4Stage.PREFETCH_JOIN)
            main_stream.wait_event(prediction.kv_prefetch_done)
            ws.mark_stage(slot_idx, C4Stage.PREFETCH_JOIN, end=True)
            prediction.kv_prefetch_done = None
        if is_last_csa and get_breakable_capture_recorder() is None:
            ws.record_step_done(main_stream)

    @eager_on_graph
    @profile_method("c4_index.local_topk", nvtx_enabled=NVTX_FORWARD_ENABLED)
    def _write_local_topk(
        self,
        out: torch.Tensor,
        *,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        prediction: IndexPrediction | None = None,
        next_query: _QueryStage | None = None,
        mailbox_start: _MailboxStart | None = None,
    ) -> None:
        if prediction is None:
            pending, self.pending = self.pending, None
        else:
            pending, prediction.query = prediction.query, None
            assert pending is not None
        timing = pending.timing
        writes_done = None
        if timing is not None:
            # Reuse the actual writer event. The next main-stream marker is
            # immediately before the local indices are submitted to the GPU.
            timing.writer.record()
            writes_done = timing.writer
            self._sample.used.append(timing)
            timing.data["predicted"] = prediction is not None
            timing.data["staged_next"] = next_query is not None or (
                mailbox_start is not None and mailbox_start[1] is not None
            )
            timing.data["threads"] = self.num_threads
            started = perf_counter_ns()
        elif pending.rows and out.device.type != "cpu":
            # Recorded on every replay, immediately after the compressor segment
            # was launched. Recording does not block the CPU on the writer.
            writes_done = (
                torch.get_device_module(out.device)
                .current_stream(out.device)
                .record_event()
            )
        # Publish this replay's writer before joining the scoring worker. It
        # can now score a full row as soon as the actual key writes are visible.
        pending.publish_writes(writes_done)
        ws_step = None
        if mailbox_start is not None:
            num_reqs, first_query = mailbox_start
            ws_step = self._prepare_mailbox_step(num_reqs)
            ws = self._in_graph_ws
            if ws_step.has_scored and first_query is not None:
                assert ws is not None
                ws.stage_query_d2h(
                    0,
                    *first_query,
                    self.row_slice,
                    record_stream=True,
                    emit_event=False,
                )
        elif next_query is not None:
            # Copy on the side stream while the host scores the current layer.
            # Publish this layer's writer before any next-layer transfer fence.
            self.stage_query.run_eager(*next_query)
        if timing is not None:
            score_started = perf_counter_ns()
            timing.data["next_stage_ms"] = (score_started - started) * 1e-6
        if prediction is None:
            finish = pending.score_history(
                self.page_table[self.row_slice],
                page_size=self.page_size,
                fp8_dtype=fp8_dtype,
                preshuffle=preshuffle,
                weight_scale=weight_scale,
                stable_lengths=self.stable_lengths[self.row_slice],
                num_threads=self.num_threads,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
            )
        else:
            score, prediction.score_at_target = prediction.score_at_target, None
            history, prediction.history = prediction.history, None
            if score is not None and self.ahead_scoring == "target_worker":
                history = _index_worker(out.device).submit(score)
            if history is None:
                assert score is not None and self.ahead_scoring == "target_main"
                finish = score()
            else:
                name = (
                    f"c4_index.join_history layer={prediction.layer_id}"
                    if NVTX_FORWARD_ENABLED or detailed_annotations_enabled()
                    else "c4_index.join_history"
                )
                with forward_nvtx_range(name):
                    finish = history.result()
        indices = finish()
        # The next GPU segment consumes this buffer at its captured address.
        with forward_nvtx_range("c4_index.submit_indices"):
            if timing is not None:
                submitted = perf_counter_ns()
                timing.data["submit_ns"] = submitted
                timing.data["cpu_ms"] = (submitted - score_started) * 1e-6
                timing.submit.record()
            out.copy_(indices, non_blocking=True)
            if timing is not None:
                timing.copied.record()
        if ws_step is not None:
            self._kick_mailbox(ws_step)

    def _prepare_mailbox_step(self, num_reqs: int) -> _MailboxStep:
        ws = self._in_graph_ws
        assert ws is not None and self._lengths_cpu is not None
        return ws.prepare_step(
            page_table_cpu=self.page_table,
            lengths_cpu=self._lengths_cpu,
            write_locs_cpu=self._write_locs_cpu,
            page_size=self.page_size,
            row_slice=self.row_slice,
            num_reqs=num_reqs,
            sample_active=self._sample is not None,
        )

    def _kick_mailbox(self, step: _MailboxStep, *, gpu_first=None) -> None:
        ws = self._in_graph_ws
        assert ws is not None
        if self._sample is not None:
            from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
                c4_record_step_timer,
            )

            c4_record_step_timer(ws.step_ctrl_dev, 4)
            if gpu_first is not None:
                gpu_first.copied.record()
            self._sample.in_graph_reader = partial(
                ws.collect_timing,
                step.seq,
                self.num_threads,
                gpu_first=gpu_first,
                layer_ahead=self.layer_ahead,
            )
        pool = self._in_graph_pool
        if pool is not None and hasattr(pool, "wait_layer_transfer"):
            for lid in ws.layer_ids:
                pool.wait_layer_transfer(lid)
        ws.kick(
            step.seq,
            step.page_table,
            num_threads=self.num_threads,
            use_amx=self.use_amx,
            use_avx512_topk=self.use_avx512_topk,
            use_batch=self.use_batch,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
            record_timing=self._sample is not None,
            local_rank=self._local_rank,
            local_ranks=self._local_ranks,
        )

    def mark_swap(self, prediction: IndexPrediction | None, *, end=False) -> None:
        ws = self._in_graph_ws
        if ws is not None:
            slot = prediction.mailbox_slot if prediction is not None else -1
            if slot is not None:
                ws.mark_stage(slot, C4Stage.SWAP, end=end)

    def mark_gpu_first_done(self) -> None:
        # Sampling is configured before graph capture. Keep the marker
        # out of throughput-only replays.
        if not c4_timing_dir():
            return
        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import c4_record_step_timer

        assert self._in_graph_ws is not None
        c4_record_step_timer(self._in_graph_ws.step_ctrl_dev, 5)


@cache
def _cpu_kernel(*, amx: bool = False):
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    # Keep the original binary independent of AMX toolchain support. Both
    # variants use the same page table checks and tensor ABI.
    flags = ["-O3", "-fopenmp"]
    if amx:
        flags.append("-DSGLANG_BUILD_C4_AMX")
    return load_extension_with_recovery(
        "sglang_c4_cpu_indexer_amx" if amx else "sglang_c4_cpu_indexer",
        [str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=flags,
        extra_ldflags=["-fopenmp"],
        with_cuda=False,
    )


@dataclass
class _AMXBackend:
    # A worker first joining a later OpenMP team may fail its own probe.
    # Keep that failure sticky for subsequent layers with this head count.
    kernel: ModuleType | None = None


@cache
def _amx_backend(heads: int) -> _AMXBackend:
    if heads not in (32, 64):
        reason = f"unsupported head count {heads}"
    else:
        try:
            kernel = _cpu_kernel(amx=True)
            reason = kernel.amx_unavailable_reason()
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"optional AMX extension failed to load: {exc}"
    if reason:
        logger.warning("C4 AMX unavailable (%s), using the original CPU scorer", reason)
        return _AMXBackend()
    logger.info("C4 CPU indexer selected AMX-BF16 scoring for %d heads", heads)
    return _AMXBackend(kernel)


@cache
def _value_table(fp8_dtype: torch.dtype | None):
    if fp8_dtype is None:
        from sglang.srt.layers.quantization.kvfp4_tensor import E2M1_VALUES

        return torch.tensor(E2M1_VALUES, device="cpu", dtype=torch.float32)
    return torch.arange(256, dtype=torch.uint8, device="cpu").view(fp8_dtype).float()


def _dequantize_query(q, fp8_dtype, split_fp4):
    if isinstance(q, torch.Tensor):
        return q.view(fp8_dtype).float().contiguous()
    packed, exponents = q
    packed = packed.view(torch.uint8)
    batch, heads, _ = packed.shape
    if split_fp4:
        # FlyDSL pads the final axis to four 16-head tiles.
        exponents = exponents[:, 0, :, :, : heads // 16].permute(0, 3, 2, 1)
    else:
        exponents = exponents.contiguous().view(torch.uint8)
    scales = (exponents.reshape(batch, heads, 4).int() << 23).view(torch.float32)
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    values = _value_table(None)[nibbles].view(batch, heads, 4, 32)
    return (values * scales.unsqueeze(-1)).view(batch, heads, 128)


@cache
def _query_copy_stream(device: torch.device):
    return torch.get_device_module(device).Stream(device=device)


def _copy_to_host(tensor, stream):
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    tensor.record_stream(stream)
    return host


class _CPUIndexQuery:
    """One layer's in-flight host query and logical TopK output."""

    def __init__(
        self,
        q: IndexerQuery,
        weights: torch.Tensor,
        host_buffers: tuple[torch.Tensor, torch.Tensor | None],
        lengths: list[int],
        out_shape: tuple[int, int],
        *,
        layer_id: int | None = None,
        sample=None,
        use_amx: bool = False,
        use_avx512_topk: bool = False,
        use_batch: bool = False,
    ):
        self.layer_id = layer_id
        self.use_amx = use_amx
        self.use_avx512_topk = use_avx512_topk
        self.use_batch = use_batch
        self.host_buffers = host_buffers
        self.out_shape = out_shape
        self.pin_memory = weights.device.type != "cpu"
        self.lengths = lengths[: min(weights.size(0), out_shape[0])]
        self.rows = [
            (row, length)
            for row, length in enumerate(self.lengths)
            if length > out_shape[1]
        ]
        self.timing = sample.stage(layer_id, self.rows) if sample is not None else None
        self._writes_done: torch.Event | None = None
        self._writes_submitted = False
        self.query_ready = None
        if not self.rows:
            return
        if weights.device.type == "cpu":
            self.q, self.weights = q, weights
            return

        device = weights.device
        device_module = torch.get_device_module(device)
        copy_stream = _query_copy_stream(device)
        copy_stream.wait_stream(device_module.current_stream(device))
        with (
            forward_nvtx_range("c4_index.submit_query"),
            device_module.stream(copy_stream),
        ):
            if self.timing is not None:
                self.timing.q_begin.record(copy_stream)
            if isinstance(q, tuple):
                packed, scales = q
                self.q = (
                    _copy_to_host(packed.view(torch.uint8), copy_stream),
                    _copy_to_host(scales, copy_stream),
                )
            else:
                self.q = _copy_to_host(q, copy_stream)
            self.weights = _copy_to_host(weights, copy_stream)
            if self.timing is not None:
                self.timing.q_end.record(copy_stream)
                self.timing.query_copied = True
                self.query_ready = self.timing.q_end
            else:
                self.query_ready = copy_stream.record_event()

    def publish_writes(self, event: torch.Event | None) -> None:
        # A synchronous CPU writer needs no event. Before publication, even
        # an absent event must leave the writable pages off limits.
        self._writes_done = event
        self._writes_submitted = True

    def _writes_ready(self) -> bool:
        return self._writes_submitted and (
            self._writes_done is None or self._writes_done.query()
        )

    def topk(self, page_table, *, writes_done=None, **kwargs):
        self.publish_writes(writes_done)
        finish = self.score_history(page_table, **kwargs)
        return finish()

    @torch.no_grad()
    @profile_method("c4_index.score_history", nvtx_enabled=NVTX_FORWARD_ENABLED)
    def score_history(
        self,
        page_table: torch.Tensor,
        *,
        page_size: int,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        stable_lengths: list[int],
        num_threads: int = 1,
        num_init_tokens: int = 0,
        num_local_tokens: int = 0,
    ) -> Callable[[], torch.Tensor]:
        """Score ready pages and return the continuation for the real key writer."""
        result = torch.full(
            self.out_shape,
            -1,
            device="cpu",
            dtype=torch.int32,
            pin_memory=self.pin_memory,
        )
        topk = result.size(1)
        for row, length in enumerate(self.lengths):
            if length <= topk:
                torch.arange(length, device="cpu", out=result[row, :length])
        if not self.rows:
            return lambda: result
        timing = self.timing
        if self.query_ready is not None:
            with forward_nvtx_range("c4_index.wait_query"):
                if timing is not None:
                    started = perf_counter_ns()
                self.query_ready.synchronize()
                if timing is not None:
                    timing.data["q_wait_ms"] = (perf_counter_ns() - started) * 1e-6

        with forward_nvtx_range("c4_index.prepare_inputs"):
            payload, split_scales = self.host_buffers
            fp4 = isinstance(self.q, tuple)
            query = _dequantize_query(self.q, fp8_dtype, split_scales is not None)
            weights = self.weights.float().reshape(query.shape[:2]).contiguous()
            if split_scales is not None:
                weights = weights * weight_scale
            keys, scales = index_key_views(
                payload, split_scales, page_size, fp4, preshuffle
            )
            values = _value_table(None if fp4 else fp8_dtype)
            backend = _amx_backend(query.size(1)) if self.use_amx else None
            amx = backend.kernel if backend is not None else None
            kernel = amx or _cpu_kernel()
            score = kernel.fp4_scores if fp4 else kernel.fp8_scores
            if timing is not None:
                timing.data["amx"] = amx is not None
                timing.data.update(avx512_topk_rows=0, batch_rows=0, batch_calls=0)

        detailed = detailed_annotations_enabled()

        def fallback_amx(exc):
            nonlocal kernel, score
            if amx is None or not isinstance(exc, amx.AMXUnavailable):
                raise exc
            # Overwrite the entire affected range or batch before publishing
            # anything. Some workers may already have written their tiles.
            backend.kernel = None
            logger.warning("%s, switching to the original CPU scorer", exc)
            kernel = _cpu_kernel()
            score = kernel.fp4_scores if fp4 else kernel.fp8_scores
            if timing is not None:
                timing.data["amx"] = False

        def score_range(row, start, end, out=None):
            # A partial range always starts on a page boundary.
            pages = page_table[row, start // page_size :]
            q_row, w_row = query[row], weights[row]
            length = end - start
            name = f"c4_index.score slots={length}" if detailed else "c4_index.score"
            args = (q_row, w_row, keys, scales, pages, length, values, num_threads, out)
            with forward_nvtx_range(name):
                if timing is not None:
                    started = perf_counter_ns()
                try:
                    logits = score(*args)
                except RuntimeError as exc:
                    fallback_amx(exc)
                    logits = score(*args)
                if timing is not None:
                    timing.data["score_ms"] += (perf_counter_ns() - started) * 1e-6
                return logits

        def select(row, logits):
            if num_init_tokens:
                logits[:num_init_tokens] = float("inf")
            if num_local_tokens:
                logits[-num_local_tokens:] = float("inf")
            with forward_nvtx_range("c4_index.select"):
                if timing is not None:
                    started = perf_counter_ns()
                if self.use_avx512_topk:
                    used = kernel.select_topk(logits, result[row])
                    if timing is not None:
                        timing.data["avx512_topk_rows"] += int(used)
                else:
                    result[row].copy_(logits.topk(topk, sorted=False).indices)
                if timing is not None:
                    timing.data["select_ms"] += (perf_counter_ns() - started) * 1e-6

        def score_batch(rows):
            args = (
                query,
                weights,
                keys,
                scales,
                page_table,
                rows,
                values,
                num_threads,
                result,
                self.use_avx512_topk,
                timing is not None,
            )
            name = "fp4_batch_topk" if fp4 else "fp8_batch_topk"
            with forward_nvtx_range("c4_index.batch_topk"):
                if timing is not None:
                    started = perf_counter_ns()
                try:
                    selected, select_ns = getattr(kernel, name)(*args)
                except RuntimeError as exc:
                    fallback_amx(exc)
                    selected, select_ns = getattr(kernel, name)(*args)
                if timing is not None:
                    timing.data["score_ms"] += (
                        perf_counter_ns() - started - select_ns
                    ) * 1e-6
                    timing.data["select_ms"] += select_ns * 1e-6
                    timing.data["batch_calls"] += 1
                    timing.data["batch_rows"] += len(rows)
                    timing.data["avx512_topk_rows"] += selected

        # Preserve logical order for the single final TopK, including score ties.
        # Only keep partial logits for rows encountered while the writer is busy.
        deferred = []
        writes_ready = False
        rows = self.rows
        batch = self.use_batch and not (num_init_tokens or num_local_tokens)
        if batch and len(rows) > 1:
            # A ready row must never force us to wait for an unrelated writer.
            stable = [(r, n) for r, n in rows if stable_lengths[r] == n]
            if len(stable) == len(rows) or self._writes_ready():
                score_batch(rows)
                rows = []
            elif len(stable) > 1:
                score_batch(stable)
                rows = [(r, n) for r, n in rows if stable_lengths[r] < n]
        for i, (row, length) in enumerate(rows):
            prefix = stable_lengths[row]
            if prefix < length and not writes_ready:
                writes_ready = self._writes_ready()
                if writes_ready and batch and len(rows) - i > 1:
                    score_batch(rows[i:])
                    break
            if prefix == length or writes_ready:
                select(row, score_range(row, 0, length))
            else:
                logits = None
                if prefix:
                    # Reserve the last page for the usual append. A shared
                    # busy page can instead leave a much larger unseen suffix.
                    logits = query.new_empty(min(length, prefix + page_size))
                    score_range(row, 0, prefix, logits[:prefix])
                deferred.append((row, prefix, length, logits))

        @torch.no_grad()
        def finish():
            name = (
                f"c4_index.finish layer={self.layer_id} deferred={len(deferred)}"
                if detailed or NVTX_FORWARD_ENABLED
                else "c4_index.finish"
            )
            with forward_nvtx_range(name):
                if timing is not None:
                    timing.data["deferred"] = len(deferred)
                if deferred and not writes_ready and not self._writes_ready():
                    assert self._writes_done is not None
                    with forward_nvtx_range("c4_index.wait_key_writes"):
                        if timing is not None:
                            started = perf_counter_ns()
                        self._writes_done.synchronize()
                        if timing is not None:
                            timing.data["k_wait_ms"] = (
                                perf_counter_ns() - started
                            ) * 1e-6
                # Release each row's buffer after selection, including rows that
                # need to grow past the single reserved page.
                while deferred:
                    row, prefix, length, logits = deferred.pop()
                    if logits is None:
                        logits = score_range(row, 0, length)
                    else:
                        if logits.numel() < length:
                            logits.resize_(length)
                        score_range(row, prefix, length, logits[prefix:])
                    select(row, logits)
            return result

        return finish


def cpu_index_topk(
    q: IndexerQuery,
    weights: torch.Tensor,
    host_buffers: tuple[torch.Tensor, torch.Tensor | None],
    page_table: torch.Tensor,
    lengths: list[int],
    out_shape: tuple[int, int],
    *,
    page_size: int,
    fp8_dtype: torch.dtype,
    preshuffle: bool,
    weight_scale: float,
    num_threads: int = 1,
    use_amx: bool = False,
    use_avx512_topk: bool = False,
    use_batch: bool = False,
) -> torch.Tensor:
    """Return compressed token positions per request, padded with -1."""
    return _CPUIndexQuery(
        q,
        weights,
        host_buffers,
        lengths,
        out_shape,
        use_amx=use_amx,
        use_avx512_topk=use_avx512_topk,
        use_batch=use_batch,
    ).topk(
        page_table,
        page_size=page_size,
        fp8_dtype=fp8_dtype,
        preshuffle=preshuffle,
        weight_scale=weight_scale,
        stable_lengths=lengths,
        num_threads=num_threads,
    )


_MAILBOX_LOCK = threading.Lock()
_MAILBOX_WORKERS: dict[tuple[int, int], Any] = {}
_MAILBOX_WORKSPACES: dict[tuple[Any, ...], _C4MailboxWorkspace] = {}


def _close_mailbox_workers() -> None:
    with _MAILBOX_LOCK:
        workers = list(_MAILBOX_WORKERS.values())
        _MAILBOX_WORKERS.clear()
        _MAILBOX_WORKSPACES.clear()
    for worker in workers:
        try:
            worker.close()
        except Exception:
            pass


atexit.register(_close_mailbox_workers)


def _select_mailbox_kernel(use_amx: bool, heads: int) -> ModuleType:
    if use_amx:
        backend = _amx_backend(heads)
        if backend.kernel is not None:
            return backend.kernel
    return _cpu_kernel(amx=False)


def _shared_mailbox_worker(device_index: int, kernel_mod: ModuleType) -> Any:
    key = (device_index, id(kernel_mod))
    with _MAILBOX_LOCK:
        worker = _MAILBOX_WORKERS.get(key)
        if worker is None:
            worker = kernel_mod.C4MailboxWorker()
            _MAILBOX_WORKERS[key] = worker
        return worker


def _device_index_k_payload(
    pool: Any, layer_id: int, device: torch.device
) -> torch.Tensor:
    if hasattr(pool, "get_index_k_with_scale_buffer"):
        buf = pool.get_index_k_with_scale_buffer(layer_id)
        if buf is not None:
            return buf.view(torch.uint8)
    if hasattr(pool, "get_local_buffer"):
        buf = pool.get_local_buffer(layer_id)
        if buf is not None:
            return buf.view(torch.uint8)
    from sglang.srt.mem_cache.pool_host.common import _resolve_device_accessible_ptr_fn
    from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

    host_payload, split_scales = pool.get_host_index_k_buffers(layer_id)
    assert split_scales is None, "in_graph C4 tail-merge requires fused index-K layout"
    assert host_payload.is_pinned(), "in_graph C4 tail-merge requires pinned index-K"
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    resolve = _resolve_device_accessible_ptr_fn()
    ptr = (
        resolve(host_payload, index) if resolve is not None else host_payload.data_ptr()
    )
    view = tensor_from_pointer(
        ptr,
        host_payload.nbytes,
        shape=tuple(host_payload.shape),
        dtype=host_payload.dtype,
        device_id=index,
        device_type=device.type,
    ).view(torch.uint8)
    view._host_owner = host_payload  # type: ignore[attr-defined]
    return view


@contextmanager
def _relaxed_cuda_capture_mode(device: torch.device):
    if device.type != "cuda":
        yield
        return
    try:
        from cuda.bindings import runtime as rt
    except ImportError:
        yield
        return
    err, prev_mode = rt.cudaThreadExchangeStreamCaptureMode(
        rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
    )
    swapped = err == rt.cudaError_t.cudaSuccess and prev_mode is not None
    try:
        yield
    finally:
        if swapped:
            rt.cudaThreadExchangeStreamCaptureMode(prev_mode)


class _C4MailboxWorkspace:
    """Mapped pinned host mailboxes and C++ plan for one CUDA Graph bucket."""

    def __init__(
        self,
        *,
        device: torch.device,
        pool: Any,
        page_size: int,
        global_rows: int,
        local_rows: int,
        topk: int,
        heads: int,
        fp4: bool,
        w_dtype: torch.dtype,
        chain: tuple[tuple[int, float, bool], ...],
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        kernel_mod: ModuleType,
        worker: Any,
        options: C4DecodeOptions = C4DecodeOptions(),
    ):
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        self.device = device
        try:
            self.pool_ref: Callable[[], Any] | None = weakref.ref(pool)
        except TypeError:
            self.pool_ref = None
        self.kernel_mod = kernel_mod
        self.worker = worker
        self.num_layers = len(chain)
        self.projection_rows = [global_rows] * self.num_layers
        self.local_rows = local_rows
        self.topk = topk
        self.heads = heads
        self.fp4 = fp4
        self.w_dtype = w_dtype
        self.layer_ids = tuple(lid for lid, _, _ in chain)
        self.last_kicked_seq = 0
        self.prev_step_done_event: torch.cuda.Event | None = None

        max_dirty = max(256, global_rows * 4)
        self.time_stages = bool(c4_timing_dir())
        words = 8 + (self.num_layers + 1) * 8 if self.time_stages else 8
        self.step_ctrl_host, self.step_ctrl_dev = alloc_mapped_host_buffer(
            (words,), torch.int64, device
        )
        self.mailbox_sync_host, self.mailbox_sync_dev = alloc_mapped_host_buffer(
            (self.num_layers, 16), torch.int64, device
        )
        self.dirty_meta_host, self.dirty_meta_dev = alloc_mapped_host_buffer(
            (local_rows, 4 + 2 * max_dirty), torch.int32, device
        )

        fp8_amx = not fp4 and fp8_dtype == torch.float8_e4m3fn
        self.plan = kernel_mod.C4MailboxPlan(
            self.num_layers,
            local_rows,
            topk,
            heads,
            page_size,
            fp4,
            short_lut=fp8_amx and options.short_lut,
            pipeline=fp8_amx and options.pipeline,
            fused_query=fp8_amx and options.fused_query,
        )
        self.plan.bind_control(
            self.step_ctrl_host, self.mailbox_sync_host, self.dirty_meta_host
        )

        self.in_q_host: list[torch.Tensor] = []
        self.in_q_scales_host: list[torch.Tensor | None] = []
        self.in_weights_host: list[torch.Tensor] = []
        self.hist_indices_host: list[torch.Tensor] = []
        self.hist_indices_dev: list[torch.Tensor] = []
        self.hist_scores_host: list[torch.Tensor] = []
        self.hist_scores_dev: list[torch.Tensor] = []
        self.kv_payload_dev: list[torch.Tensor] = []
        self.effective_weight_scale: list[float] = []

        pin = device.type != "cpu"
        q_cols = 64 if fp4 else 128
        for slot_idx, (layer_id, weight_scale, layer_fp4) in enumerate(chain):
            assert layer_fp4 == fp4, (
                "mixed FP4/FP8 CSA indexers in one chain unsupported"
            )
            host_payload, split_scales = pool.get_host_index_k_buffers(layer_id)
            keys_view, scales_view = index_key_views(
                host_payload, split_scales, page_size, fp4, preshuffle
            )
            values = _value_table(None if fp4 else fp8_dtype)
            in_q = torch.empty(
                (local_rows, heads, q_cols),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=pin,
            )
            in_qs = (
                torch.empty(
                    (local_rows, heads, 4),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=pin,
                )
                if fp4
                else None
            )
            in_w = torch.empty(
                (local_rows, heads),
                dtype=w_dtype,
                device="cpu",
                pin_memory=pin,
            )
            h_idx_h, h_idx_d = alloc_mapped_host_buffer(
                (local_rows, topk), torch.int32, device
            )
            h_val_h, h_val_d = alloc_mapped_host_buffer(
                (local_rows, topk), torch.float32, device
            )
            kv_dev = _device_index_k_payload(pool, layer_id, device)
            self.plan.configure_layer(
                slot_idx,
                layer_id,
                keys_view,
                scales_view,
                values,
                float(weight_scale),
                split_scales is not None,
                in_q,
                in_qs,
                in_w,
                h_idx_h,
                h_val_h,
            )
            self.in_q_host.append(in_q)
            self.in_q_scales_host.append(in_qs)
            self.in_weights_host.append(in_w)
            self.hist_indices_host.append(h_idx_h)
            self.hist_indices_dev.append(h_idx_d)
            self.hist_scores_host.append(h_val_h)
            self.hist_scores_dev.append(h_val_d)
            self.kv_payload_dev.append(kv_dev)
            self.effective_weight_scale.append(
                float(weight_scale) if split_scales is not None else 1.0
            )

    def matches_pool(self, pool: Any) -> bool:
        return self.pool_ref is None or self.pool_ref() is pool

    def record_step_done(self, stream: torch.Stream) -> None:
        if self.prev_step_done_event is None:
            self.prev_step_done_event = torch.cuda.Event(enable_timing=False)
        self.prev_step_done_event.record(stream)

    def mark_stage(self, slot: int, stage: C4Stage, *, end=False) -> None:
        # Capture the markers only in diagnostic graphs. The kernel itself
        # checks sample_active during replay. No host callbacks or stream sync.
        if self.time_stages:
            from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
                c4_record_step_timer,
            )

            c4_record_step_timer(self.step_ctrl_dev, stage.offset(slot, end))

    def prepare_step(
        self,
        *,
        page_table_cpu: torch.Tensor,
        lengths_cpu: torch.Tensor,
        write_locs_cpu: torch.Tensor | None,
        page_size: int,
        row_slice: slice,
        num_reqs: int,
        sample_active: bool,
    ) -> _MailboxStep:
        if sample_active:
            wait_start = perf_counter_ns()
        self.worker.wait_idle()
        if sample_active:
            idle_done = perf_counter_ns()
        if self.prev_step_done_event is not None:
            self.prev_step_done_event.synchronize()
        if sample_active:
            self.worker_idle_wait_ms = (idle_done - wait_start) * 1e-6
            self.previous_step_wait_ms = (
                (perf_counter_ns() - idle_done) * 1e-6
                if self.prev_step_done_event is not None
                else 0.0
            )

        valid_limit = min(int(num_reqs), int(row_slice.stop))
        has_scored = bool(
            self.kernel_mod.build_dirty_meta(
                page_table_cpu,
                lengths_cpu,
                write_locs_cpu,
                page_size,
                self.topk,
                int(row_slice.start),
                valid_limit,
                self.dirty_meta_host,
                envs.SGLANG_DSV4_C4_COMPACT_TAIL.get(),
            )
        )
        pt_slice = page_table_cpu[row_slice]
        cols = max(1, pt_slice.size(1))
        pt_local = torch.zeros((self.local_rows, cols), dtype=torch.int32, device="cpu")
        if pt_slice.numel() > 0:
            pt_local[: pt_slice.size(0), : pt_slice.size(1)].copy_(pt_slice)

        step_seq = int(self.worker.allocate_step_seq())
        if sample_active:
            self.mailbox_sync_host[:, 12] = 0
            self.step_ctrl_host[4:].zero_()
        self.step_ctrl_host[0] = step_seq
        self.step_ctrl_host[1] = 1 if sample_active else 0
        self.step_ctrl_host[2] = 1 if has_scored else 0
        self.step_ctrl_host[3] = 0
        return _MailboxStep(step_seq, has_scored, pt_local)

    def stage_query_d2h(
        self,
        slot_idx: int,
        q: IndexerQuery,
        weights: torch.Tensor,
        row_slice: slice,
        *,
        record_stream: bool,
        emit_event: bool,
    ) -> torch.Event | None:
        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
            c4_publish_q_ready,
            c4_record_q_begin,
        )

        device_module = torch.get_device_module(self.device)
        copy_stream = _query_copy_stream(self.device)
        copy_stream.wait_stream(get_current_stream(self.device))
        valid_rows = max(0, int(row_slice.stop) - int(row_slice.start))
        with (
            forward_nvtx_range("c4_index.submit_query_mailbox"),
            device_module.stream(copy_stream),
        ):
            c4_record_q_begin(self.step_ctrl_dev, self.mailbox_sync_dev, slot_idx)
            if valid_rows > 0:
                if self.fp4:
                    assert isinstance(q, tuple)
                    q_p, q_s = q
                    self.in_q_host[slot_idx][:valid_rows].copy_(
                        q_p[row_slice].view(torch.uint8), non_blocking=True
                    )
                    qs_dst = self.in_q_scales_host[slot_idx]
                    assert qs_dst is not None
                    qs_dst[:valid_rows].copy_(
                        q_s[row_slice]
                        .contiguous()
                        .view(torch.uint8)
                        .reshape(valid_rows, self.heads, 4),
                        non_blocking=True,
                    )
                    if record_stream:
                        q_p.record_stream(copy_stream)
                        q_s.record_stream(copy_stream)
                else:
                    assert isinstance(q, torch.Tensor)
                    self.in_q_host[slot_idx][:valid_rows].copy_(
                        q[row_slice].view(torch.uint8), non_blocking=True
                    )
                    if record_stream:
                        q.record_stream(copy_stream)
                w_sub = weights[row_slice].reshape(valid_rows, self.heads)
                if w_sub.dtype != self.w_dtype:
                    w_sub = w_sub.to(self.w_dtype)
                self.in_weights_host[slot_idx][:valid_rows].copy_(
                    w_sub, non_blocking=True
                )
                if record_stream:
                    weights.record_stream(copy_stream)
            c4_publish_q_ready(self.step_ctrl_dev, self.mailbox_sync_dev, slot_idx)
            return copy_stream.record_event() if emit_event else None

    def kick(
        self,
        step_seq: int,
        page_table_local: torch.Tensor,
        *,
        num_threads: int,
        use_amx: bool,
        use_avx512_topk: bool,
        use_batch: bool,
        num_init_tokens: int,
        num_local_tokens: int,
        record_timing: bool,
        local_rank: int = 0,
        local_ranks: int = 1,
    ) -> None:
        if hasattr(self.worker, "set_core_affinity"):
            dev_idx = self.device.index or 0
            pin_cores = _resolve_worker_core_affinity(
                dev_idx, num_threads, local_rank, local_ranks
            )
            if getattr(self, "_last_pin_cores", None) != pin_cores:
                self.worker.set_core_affinity(list(pin_cores))
                self._last_pin_cores = pin_cores
        self.worker.kick_plan(
            self.plan,
            step_seq,
            page_table_local,
            num_threads,
            use_amx,
            use_avx512_topk,
            use_batch,
            num_init_tokens,
            num_local_tokens,
            record_timing,
        )
        self.last_kicked_seq = step_seq

    def collect_timing(
        self,
        step_seq: int,
        num_threads: int,
        l0_copied_event: torch.cuda.Event,
        probe_end_event: torch.cuda.Event,
        *,
        gpu_first=None,
        layer_ahead: bool,
    ) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
        self.worker.wait_step(step_seq)
        host_stats = self.plan.layer_stats()
        timers = self.step_ctrl_host.tolist() if self.time_stages else None
        details = dict(
            worker_idle_wait_ms=self.worker_idle_wait_ms,
            previous_step_wait_ms=self.previous_step_wait_ms,
            pinned_cpus=getattr(self, "_last_pin_cores", ()),
            observed_cpus=self.worker.observed_cpus(),
        )
        if timers and gpu_first is None:
            details["first_cpu_stages"] = stage_intervals(timers, -1)
        compact_rows = int(self.dirty_meta_host[:, 3].sum().item())
        mask64 = (1 << 64) - 1
        l0_copied_ns = int(self.step_ctrl_host[4].item()) & mask64
        prev_done_ns = l0_copied_ns
        out_layers: list[dict[str, Any]] = []
        if gpu_first is not None:
            # The event and timer[4] mark chain launch. Timer[5] follows the
            # first GPU Top-K. Include the lead-in once in preceding_ms.
            lead_ms = l0_copied_event.elapsed_time(gpu_first.copied)
            l0_copied_event = gpu_first.copied
            prev_done_ns = int(self.step_ctrl_host[5].item()) & mask64
            gpu_ms = max(0, prev_done_ns - l0_copied_ns) * 1e-6
            out_layers.append(
                dict(
                    gpu_first.data,
                    predicted=False,
                    staged_next=layer_ahead,
                    threads=num_threads,
                    gpu_resident=True,
                    preceding_ms=lead_ms + gpu_ms,
                    gpu_segment_ms=gpu_ms,
                    d2h_ms=0.0,
                    h2d_ms=0.0,
                    cpu_ms=0.0,
                    gap_ms=0.0,
                    next_stage_ms=0.0,
                    submit_ns=None,
                    **(stage_intervals(timers, -1) if timers else {}),
                )
            )
        for p in range(self.num_layers):
            sync_row = self.mailbox_sync_host[p]
            q_begin_ns = int(sync_row[1].item()) & mask64
            q_end_ns = int(sync_row[2].item()) & mask64
            wait_enter_ns = int(sync_row[9].item()) & mask64
            wait_exit_ns = int(sync_row[10].item()) & mask64
            merge_done_ns = int(sync_row[11].item()) & mask64

            preceding_ms = (
                ((wait_enter_ns - prev_done_ns) & mask64) * 1e-6
                if prev_done_ns and wait_enter_ns >= prev_done_ns
                else 0.0
            )
            gap_ms = (
                ((wait_exit_ns - wait_enter_ns) & mask64) * 1e-6
                if wait_exit_ns >= wait_enter_ns
                else 0.0
            )
            h2d_ms = (
                ((merge_done_ns - wait_exit_ns) & mask64) * 1e-6
                if merge_done_ns >= wait_exit_ns
                else 0.0
            )
            has_rows = host_stats[p]["rows"] > 0
            d2h_ms = (
                ((q_end_ns - q_begin_ns) & mask64) * 1e-6
                if has_rows and q_begin_ns and q_end_ns >= q_begin_ns
                else 0.0
            )
            entry = dict(host_stats[p], projection_rows=self.projection_rows[p])
            if timers:
                entry.update(stage_intervals(timers, p))
                entry["q_to_consumer_ms"] = (
                    (wait_enter_ns - q_end_ns) * 1e-6
                    if has_rows and 0 < q_end_ns <= wait_enter_ns
                    else 0.0
                )
                entry["tail_merge_ms"] = h2d_ms
            entry.update(
                predicted=layer_ahead,
                staged_next=layer_ahead and p < self.num_layers - 1,
                compact_rows=compact_rows,
                threads=num_threads,
                next_stage_ms=0.0,
                preceding_ms=preceding_ms,
                gap_ms=gap_ms,
                h2d_ms=h2d_ms,
                d2h_ms=d2h_ms,
            )
            out_layers.append(entry)
            prev_done_ns = merge_done_ns

        total_after_l0_ms = l0_copied_event.elapsed_time(probe_end_event)
        seg2_csa_ms = (
            ((prev_done_ns - l0_copied_ns) & mask64) * 1e-6
            if l0_copied_ns and prev_done_ns >= l0_copied_ns
            else 0.0
        )
        tail_ms = max(0.0, total_after_l0_ms - seg2_csa_ms)
        return out_layers, tail_ms, details


def _get_mailbox_workspace(
    *,
    device: torch.device,
    pool: Any,
    page_size: int,
    global_rows: int,
    local_rows: int,
    topk: int,
    heads: int,
    fp4: bool,
    w_dtype: torch.dtype,
    chain: tuple[tuple[int, float, bool], ...],
    fp8_dtype: torch.dtype,
    preshuffle: bool,
    use_amx: bool,
    options: C4DecodeOptions = C4DecodeOptions(),
) -> _C4MailboxWorkspace:
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    kernel_mod = _select_mailbox_kernel(use_amx, heads)
    worker = _shared_mailbox_worker(dev_idx, kernel_mod)
    key = (
        dev_idx,
        id(pool),
        page_size,
        global_rows,
        local_rows,
        topk,
        heads,
        fp4,
        w_dtype,
        chain,
        fp8_dtype,
        preshuffle,
        id(kernel_mod),
        options,
    )
    with _MAILBOX_LOCK:
        ws = _MAILBOX_WORKSPACES.get(key)
        if ws is not None and ws.matches_pool(pool):
            return ws
    ws = _C4MailboxWorkspace(
        device=dev,
        pool=pool,
        page_size=page_size,
        global_rows=global_rows,
        local_rows=local_rows,
        topk=topk,
        heads=heads,
        fp4=fp4,
        w_dtype=w_dtype,
        chain=chain,
        fp8_dtype=fp8_dtype,
        preshuffle=preshuffle,
        kernel_mod=kernel_mod,
        worker=worker,
        options=options,
    )
    with _MAILBOX_LOCK:
        _MAILBOX_WORKSPACES[key] = ws
    return ws
