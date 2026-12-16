"""CPU scoring and logical TopK for the HiSparse C4 decode indexer."""

from __future__ import annotations

import logging
import os
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.row_shard import RowShard
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.c4_timing import current_c4_sample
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
    """One decode batch's handoff from an indexed layer to its successor."""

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

    @staticmethod
    def take(batch, layer_id: int) -> IndexPrediction | None:
        prediction = getattr(batch, "index_prediction", None)
        if prediction is not None and prediction.layer_id == layer_id:
            batch.index_prediction = None
            return prediction
        return None


class _QueryStage(NamedTuple):
    """Arguments retained by a TopK break for the next CSA's query copy."""

    q: IndexerQuery
    weights: torch.Tensor
    pool: DeepSeekV4TokenToKVPool | GLMIndexKeyCache
    layer_id: int
    num_reqs: int
    out_shape: tuple[int, int]
    prediction: IndexPrediction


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
        self.ahead_scoring = envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.get()
        if self.ahead_scoring == "auto":
            self.ahead_scoring = default_ahead_scoring
        self._time_c4 = default_ahead_scoring == self.ahead_scoring == "target_main"
        self._sample = None
        if self.ahead_scoring not in ("early_worker", "target_worker", "target_main"):
            raise ValueError(
                "SGLANG_DEBUG_INDEX_AHEAD_SCORING expects auto, early_worker, "
                "target_worker, or target_main"
            )
        self.row_shard = None
        local_ranks = 1
        if torch.distributed.is_initialized():
            parallel = get_parallel()
            local_ranks = max(
                1, parallel.launch_world_size * parallel.dp_size // parallel.nnodes
            )
            if parallel.attn_tp_size > 1 and parallel.attn_cp_size == 1:
                self.row_shard = RowShard(
                    group=parallel.attn_tp_group,
                    rank=parallel.attn_tp_rank,
                    world=parallel.attn_tp_size,
                    row_align=1,
                )
        configured = envs.SGLANG_DSV4_CPU_INDEXER_THREADS.get()
        # Use the same budget across diagnostic schedules for a given model.
        physical_cores = (
            configured == 0
            and default_ahead_scoring == "target_main"
            and envs.SGLANG_INDEX_LAYER_AHEAD.get()
        )
        self.num_threads = _scoring_threads(
            configured,
            _available_cpus(physical_cores=physical_cores),
            local_ranks,
            self.row_shard.world if self.row_shard else 1,
        )

    def _shard_for(self, rows: int) -> RowShard | None:
        # A single query has no row-level parallelism. Decide from the static
        # output shape so every rank takes the same path during graph capture.
        return self.row_shard if rows > 1 else None

    @eager_on_graph
    @profile_method("c4_index.prepare_metadata", nvtx_enabled=NVTX_FORWARD_ENABLED)
    def prepare(
        self,
        page_table: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        write_locs: torch.Tensor | None,
    ) -> None:
        self._sample = current_c4_sample.get() if self._time_c4 else None
        if self._sample is not None:
            self._sample.prepare_start.record()
            started = perf_counter_ns()
        self.lengths = compressed_seq_lens.reshape(-1).tolist()
        pages = -(-max(self.lengths, default=0) // self.page_size)
        self.page_table = page_table[:, :pages].to(device="cpu", dtype=torch.int32)
        self.stable_lengths = [0] * len(self.lengths)
        if pages and write_locs is not None:
            # A page may appear in several requests. Exclude every physical
            # destination of this step, including the compressor's dummy slot.
            writing_pages = write_locs.to(device="cpu") // self.page_size
            busy = torch.isin(self.page_table, writing_pages)
            columns = torch.arange(pages, device="cpu", dtype=torch.int32)
            first_busy = torch.where(busy, columns, pages).amin(dim=1).tolist()
            self.stable_lengths = [
                min(length, first * self.page_size)
                for length, first in zip(self.lengths, first_busy)
            ]
        if self._sample is not None:
            self._sample.prepare_ms = (perf_counter_ns() - started) * 1e-6
            self._sample.ready.record()

    @eager_on_graph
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
    ) -> None:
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

    def write_topk(
        self,
        out: torch.Tensor,
        *,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        prediction: IndexPrediction | None = None,
        next_query: _QueryStage | None = None,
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
        )
        if prediction is not None:
            prediction.operands = None
        if shard is not None:
            # All ranks, including padding-only ranks, issue this collective
            # in the GPU segment that consumes the host TopK.
            shard.gather_into(out, local)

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
            timing.data["staged_next"] = next_query is not None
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
        if next_query is not None:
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
