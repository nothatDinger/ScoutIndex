"""Sparse copy-engine transfers for the host-backed decode index."""

import logging
from functools import cache

import numpy as np
import torch

from sglang.kernels.jit.utils import load_jit
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.decode_index_cache import (
    DecodeIndexCache,
    has_active_layer_transfer,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

logger = logging.getLogger(__name__)


@cache
def _dma_module():
    return load_jit(
        "dsv4_index_page_dma",
        cuda_files=["kvcacheio/index_page_dma.cuh"],
        cuda_wrappers=[
            ("copy_index_page_ranges", "copy_index_page_ranges"),
            ("prefetch_index_page_ranges", "prefetch_index_page_ranges"),
        ],
    )


def _page_ranges(mask: np.ndarray) -> torch.Tensor:
    # Each pair bounds a contiguous run, including runs touching either end.
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return torch.from_numpy(edges.astype(np.int64, copy=False).reshape(-1, 2))


class DMADecodeIndexCache(DecodeIndexCache):
    needs_eager_transfers = True
    _cpu_planned = False
    _last_was_cpu_planned = False
    _pending_cpu_plan = None
    _step_prefetched_early = False

    # A full graph would freeze memcpy addresses from the dummy capture batch.
    # Keep submissions and the final join eager. The stable slot-ready events
    # are external waits inside the consumer graphs.
    _join_transfer_stream = eager_on_graph(DecodeIndexCache._join_transfer_stream)

    def __init__(self, host_views, page_size, host_buffers):
        super().__init__(host_views, page_size)
        # NVIDIA packs keys and scales into a single allocation per layer.
        # cudaMemcpyHostToDevice takes its CPU address, including under UVA.
        assert len(host_buffers) == len(host_views)
        self.host_buffers = host_buffers
        host = dict(device="cpu", pin_memory=self.device.type == "cuda")
        self.host_seen = torch.empty_like(self.seen, **host)
        self.host_warm = torch.empty_like(self.warm_pages, **host)
        self.host_track = torch.empty_like(self.track_step, **host)
        self.plan_ready = self.module.Event()
        self.ranges = None
        self.missing_ranges = None
        self._empty_ranges = torch.empty((0, 2), dtype=torch.int64, device="cpu")
        cap = self.pages.numel()
        self._cpu_warm = np.zeros(cap, dtype=np.bool_)
        self._cpu_visible = np.zeros(cap, dtype=np.bool_)
        self._cpu_planned = False
        self._last_was_cpu_planned = False
        self._device_warm_synced = True
        self._pending_cpu_plan = None
        self._step_prefetched_early = False
        self.track_tail = False
        module = _dma_module()
        self.copy_ranges = module.copy_index_page_ranges
        self._prefetch_ranges = None
        if self.device.type == "cuda":
            self._prefetch_ranges = module.prefetch_index_page_ranges
            self._transfer_stream = self.stream.cuda_stream
            self._slot_handles = []
            for (dst,), released, ready in zip(
                self.slots, self.released, self.ready, strict=True
            ):
                # PyTorch creates the native handles on first record. Keep
                # their owners on the cache for the lifetime of every replay.
                released.record(self.stream)
                ready.record(self.stream)
                self._slot_handles.append(
                    (dst.view(torch.uint8), released.cuda_event, ready.cuda_event)
                )
        self._mapping_revision = None
        self._row_revisions: dict[int, int] = {}
        # Consume scheduler metadata once, on the actual eager call or replay.
        self._next_page_counts = None
        self._step_layout = None
        self._tail_layout = None
        self._warm_layout = None

    def note_intervening_prefill(
        self,
        out_cache_loc: torch.Tensor | None,
        *,
        compress_ratio: int = 4,
        req_to_token_pool=None,
        rows: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        extend_lens: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        self._step_prefetched_early = False
        self._pending_cpu_plan = None
        self._warm_layout = None
        if out_cache_loc is None:
            self._cpu_warm.fill(False)
            self._device_warm_synced = True
            super().prepare_forward(None)
            return

        # Selectively clear touched pages in CPU warm mask when mirror is ready.
        cleared_on_cpu = False
        full_ps = self.page_size * compress_ratio
        mirror = (
            req_to_token_pool.ensure_index_page_mirror(full_ps)
            if req_to_token_pool is not None
            and hasattr(req_to_token_pool, "ensure_index_page_mirror")
            else None
        )
        if (
            mirror is not None
            and rows is not None
            and seq_lens is not None
            and extend_lens is not None
            and rows.device.type == seq_lens.device.type == "cpu"
        ):
            ext_list = (
                extend_lens.tolist()
                if torch.is_tensor(extend_lens)
                else list(extend_lens)
            )
            seq_list = seq_lens.tolist()
            row_list = rows.tolist()
            if len(row_list) == len(seq_list) == len(ext_list):
                required = {
                    int(r): (max(0, int(s)) // compress_ratio + self.page_size - 1)
                    // self.page_size
                    for r, s in zip(row_list, seq_list)
                }
                host_pages = mirror.try_resolve(required)
                if host_pages is not None:
                    host_np = host_pages.numpy()
                    cap = self._cpu_warm.size
                    for r, s, e in zip(row_list, seq_list, ext_list):
                        c4_start = max(0, (int(s) - int(e)) // compress_ratio)
                        c4_end = max(0, int(s)) // compress_ratio
                        p0 = c4_start // self.page_size
                        p1 = min(
                            host_np.shape[1],
                            (c4_end + self.page_size - 1) // self.page_size,
                        )
                        if p1 > p0:
                            ids = host_np[int(r), p0:p1]
                            valid = ids[(ids >= 0) & (ids < cap)]
                            self._cpu_warm[valid] = False
                    cleared_on_cpu = True
        if not cleared_on_cpu:
            self._cpu_warm.fill(False)
        super().note_intervening_prefill(
            out_cache_loc, compress_ratio=compress_ratio, **kwargs
        )
        if not cleared_on_cpu:
            self.warm_pages.zero_()
            self._device_warm_synced = True

    def prepare_forward(
        self,
        owners,
        *,
        rows=None,
        full_lengths=None,
        mapping_revision=None,
        row_owners=None,
        req_to_token=None,
        req_to_token_pool=None,
        full_page_size: int = 0,
        pool=None,
        allow_early_prefetch: bool = False,
    ):
        # Ordinary one-token decode appends to the original request row.
        # A prefix rewrite can rebind an already visible page at the same length.
        self._step_prefetched_early = False
        self._pending_cpu_plan = None
        prev_owners = self.previous_owners
        row_rev_fn = getattr(req_to_token_pool, "row_mapping_revision", None)
        if (
            callable(row_rev_fn)
            and owners
            and row_owners is not None
            and rows is not None
            and rows.device.type == "cpu"
            and rows.numel() == len(row_owners)
        ):
            row_ids = [int(r) for r in rows.tolist()]
            current_revs = {r: row_rev_fn(r) for r in row_ids}
            if any(v is None for v in current_revs.values()):
                remapped = mapping_revision != self._mapping_revision
                self._row_revisions.clear()
            else:
                remapped = bool(
                    prev_owners
                    and any(
                        ro in prev_owners
                        and self._row_revisions.get(r) != current_revs[r]
                        for r, ro in zip(row_ids, row_owners, strict=True)
                    )
                )
                self._row_revisions = current_revs
        else:
            remapped = mapping_revision != self._mapping_revision
            self._row_revisions.clear()
        self._mapping_revision = mapping_revision
        if remapped:
            self.warm_pages.zero_()
            self._cpu_warm.fill(False)
            self._device_warm_synced = True
            self._warm_layout = None
            prev_owners = None
        elif not owners:
            self._cpu_warm.fill(False)
            self._device_warm_synced = True
            self._warm_layout = None
        elif owners != prev_owners:
            self._warm_layout = None
            if not prev_owners or not (owners & prev_owners):
                self._cpu_warm.fill(False)
                self._device_warm_synced = True

        if remapped:
            self.previous_owners = None
        super().prepare_forward(
            owners,
            row_owners=row_owners,
            full_lengths=full_lengths,
            req_to_token=req_to_token,
        )
        self._next_page_counts = None
        if (
            owners
            and mapping_revision is not None
            and rows is not None
            and full_lengths is not None
            and rows.device.type == full_lengths.device.type == "cpu"
            and rows.numel() == full_lengths.numel() == len(owners)
        ):
            # Preserve batch order until replay selects this rank's row slice.
            self._next_page_counts = tuple(
                (row, (length // 4 + self.page_size - 1) // self.page_size)
                for row, length in zip(
                    rows.tolist(), full_lengths.tolist(), strict=True
                )
            )
            if req_to_token_pool is not None and hasattr(
                req_to_token_pool, "ensure_index_page_mirror"
            ):
                full_ps = full_page_size or (self.page_size * 4)
                mirror = req_to_token_pool.ensure_index_page_mirror(full_ps)
                if mirror is not None:
                    required = {
                        int(r): int(cnt) for r, cnt in self._next_page_counts if cnt > 0
                    }
                    host_pages = mirror.try_resolve(required)
                    if host_pages is not None:
                        added = (
                            set()
                            if (prev_owners and not remapped and owners <= prev_owners)
                            else (
                                (owners - prev_owners)
                                if (prev_owners and not remapped)
                                else set(owners)
                            )
                        )
                        if row_owners is not None and len(row_owners) == len(
                            self._next_page_counts
                        ):
                            cold_flags = tuple(ro in added for ro in row_owners)
                        else:
                            cold_flags = tuple(
                                bool(added) for _ in self._next_page_counts
                            )
                        self._pending_cpu_plan = (
                            host_pages,
                            self._next_page_counts,
                            cold_flags,
                        )
                        if (
                            allow_early_prefetch
                            and pool is not None
                            and not has_active_layer_transfer(pool)
                        ):
                            self._launch_early_cpu_prefetch(pool)
                    elif owners != prev_owners and bool(
                        owners - (prev_owners or set())
                    ):
                        # Device path will run; ensure _cpu_warm does not hold stale hits.
                        self._cpu_warm.fill(False)
            elif owners != prev_owners and bool(owners - (prev_owners or set())):
                self._cpu_warm.fill(False)

    def prepare_batch(
        self,
        forward_batch,
        *,
        pool,
        req_to_token_pool,
    ) -> None:
        if has_active_layer_transfer(pool):
            self.prepare_forward(None)
            return
        mode = forward_batch.forward_mode
        if mode.is_decode():
            owners = (
                forward_batch.c4_index_decode_owners
                if forward_batch.tbo_split_seq_index is None
                else None
            )
            allow_early = (
                bool(owners)
                and not envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD.get()
                and forward_batch.spec_info is None
                and forward_batch.tbo_parent_token_range is None
            )
            self.prepare_forward(
                owners,
                rows=forward_batch.req_pool_indices_cpu,
                full_lengths=forward_batch.seq_lens_cpu,
                mapping_revision=getattr(
                    req_to_token_pool, "page_mapping_revision", None
                ),
                row_owners=getattr(forward_batch, "c4_index_decode_row_owners", None),
                req_to_token=getattr(req_to_token_pool, "req_to_token", None),
                req_to_token_pool=req_to_token_pool,
                full_page_size=self.page_size * 4,
                pool=pool,
                allow_early_prefetch=allow_early,
            )
            return
        if (
            mode.is_extend_or_draft_extend_or_mixed()
            and forward_batch.out_cache_loc is not None
        ):
            self.note_intervening_prefill(
                forward_batch.out_cache_loc,
                req_to_token_pool=req_to_token_pool,
                rows=forward_batch.req_pool_indices_cpu,
                seq_lens=forward_batch.seq_lens_cpu,
                extend_lens=forward_batch.extend_seq_lens_cpu,
            )
            return
        self.prepare_forward(None)

    def _apply_cpu_plan(self, pending, rows_slice: slice | None, layout_tag) -> None:
        host_pages, counts, cold_flags = pending
        local_counts = counts if rows_slice is None else counts[rows_slice]
        local_cold = cold_flags if rows_slice is None else cold_flags[rows_slice]
        self._step_layout = (frozenset(local_counts), layout_tag)
        previous, self._warm_layout = self._warm_layout, None
        self._tail_layout = None
        if self._last_was_cpu_planned and self._step_layout == previous:
            self.missing_ranges = self._empty_ranges
            self._cpu_planned = True
            self.track_tail = True
            if self.device.type == "cpu":
                self.missing_count.zero_()
            return

        host_np = host_pages.numpy()
        cap = self._cpu_visible.size
        max_cols = host_np.shape[1]
        visible = self._cpu_visible
        visible.fill(False)
        for (req_row, cnt), is_cold in zip(local_counts, local_cold, strict=True):
            if cnt <= 0:
                continue
            ids = host_np[int(req_row), : min(int(cnt), max_cols)]
            valid = ids[(ids >= 0) & (ids < cap)]
            visible[valid] = True
            if is_cold:
                self._cpu_warm[valid] = False
                self._device_warm_synced = False

        self.track_tail = True
        self.ranges = _page_ranges(visible)
        self.missing_ranges = _page_ranges(visible & ~self._cpu_warm)
        self._cpu_planned = True
        self._last_was_cpu_planned = True
        if self.device.type == "cpu":
            self.count.fill_(int(np.count_nonzero(visible)))
            missing_n = int(
                (self.missing_ranges[:, 1] - self.missing_ranges[:, 0]).sum().item()
                if self.missing_ranges.numel()
                else 0
            )
            self.missing_count.fill_(missing_n)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "HiSparse C4 CPU-mirrored DMA plan: visible_index_pages=%d, "
                "missing_ranges=%d, ranges=%d",
                np.count_nonzero(visible),
                self.missing_ranges.size(0),
                self.ranges.size(0),
            )

    def _prefetch_cpu_planned(self, pool, layer: int) -> None:
        if has_active_layer_transfer(pool):
            pool.wait_layer_transfer(pool.sources_by_ratio[4][layer])
        self._load_host(layer, self.buffers(layer), missing=layer == 0)
        self.ready[layer % len(self.slots)].record(self.stream)

    def _launch_early_cpu_prefetch(self, pool) -> None:
        pending, self._pending_cpu_plan = self._pending_cpu_plan, None
        self._next_page_counts = None
        self._apply_cpu_plan(pending, rows_slice=None, layout_tag=None)
        self.stream.wait_stream(self.module.current_stream(self.device))
        with self.module.stream(self.stream):
            for layer in range(min(len(self.slots), len(self.host_views))):
                self._prefetch_cpu_planned(pool, layer)
        # Clear warm mask until this step's final CSA layer completes.
        self._cpu_warm.fill(False)
        self._device_warm_synced = False
        self._step_prefetched_early = True

    @eager_on_graph
    def start_step(
        self,
        pool,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        lengths_in_full_tokens: bool = False,
        rows: slice | None = None,
    ) -> None:
        if self._step_prefetched_early:
            self._step_prefetched_early = False
            return
        if (
            self._pending_cpu_plan is not None
            and lengths_in_full_tokens
            and len(self._pending_cpu_plan[1]) <= page_table.size(0)
        ):
            pending, self._pending_cpu_plan = self._pending_cpu_plan, None
            self._next_page_counts = None
            layout_tag = None if rows is None else page_table.shape
            self._apply_cpu_plan(pending, rows_slice=rows, layout_tag=layout_tag)
            self.stream.wait_stream(self.module.current_stream(self.device))
            with self.module.stream(self.stream):
                for layer in range(min(len(self.slots), len(self.host_views))):
                    self._prefetch_cpu_planned(pool, layer)
            self._cpu_warm.fill(False)
            self._device_warm_synced = False
            return

        self._pending_cpu_plan = None
        self._cpu_planned = False
        self._last_was_cpu_planned = False
        super().start_step(
            pool,
            page_table,
            lengths,
            lengths_in_full_tokens=lengths_in_full_tokens,
            rows=rows,
        )

    @eager_on_graph
    def release(self, pool, layer):
        upcoming = layer + len(self.slots)
        no_active_transfer = not has_active_layer_transfer(pool)
        # A pending plan is polled only once, in _load_host on the slow path.
        if upcoming < len(self.host_views):
            if (
                self.ranges is not None
                and self._prefetch_ranges is not None
                and no_active_transfer
            ):
                dst, released, ready = self._slot_handles[layer % len(self.slots)]
                self._prefetch_ranges(
                    self.host_buffers[upcoming],
                    dst,
                    self.ranges,
                    self._transfer_stream,
                    released,
                    ready,
                )
                return
            if self._cpu_planned and no_active_transfer:
                released_ev = self.released[layer % len(self.slots)]
                released_ev.record(self.module.current_stream(self.device))
                self.stream.wait_event(released_ev)
                with self.module.stream(self.stream):
                    self._load_host(upcoming, self.buffers(upcoming))
                    self.ready[upcoming % len(self.slots)].record(self.stream)
                return

        is_tail_prefetch = (
            upcoming >= len(self.host_views)
            and layer == self.tail_layer
            and len(self.host_views) > len(self.slots)
        )
        is_last_layer = layer == len(self.host_views) - 1
        if (
            upcoming >= len(self.host_views)
            and self._cpu_planned
            and no_active_transfer
        ):
            if is_tail_prefetch and self.track_tail:
                if self._prefetch_ranges is not None:
                    dst, released, ready = self._slot_handles[0]
                    self._prefetch_ranges(
                        self.host_buffers[0],
                        dst,
                        self.ranges,
                        self._transfer_stream,
                        released,
                        ready,
                    )
                else:
                    released_ev = self.released[0]
                    released_ev.record(self.module.current_stream(self.device))
                    self.stream.wait_event(released_ev)
                    with self.module.stream(self.stream):
                        self._load_host(0, self.slots[0], enabled=self.track_step)
                self._tail_layout = self._step_layout
            elif len(self.host_views) <= len(self.slots) and self.track_tail:
                self._tail_layout = self._step_layout
            if is_last_layer:
                if self._tail_layout is not None:
                    self._cpu_warm[:] = self._cpu_visible
                    self._device_warm_synced = False
                self._warm_layout = self._tail_layout
                self._step_layout = self._tail_layout = None
                self._cpu_planned = False
            return

        # External restores need the pool's layer fence on the transfer stream.
        super().release(pool, layer)
        if layer == self.tail_layer:
            # Only scheduler-owned steps have a reusable layout.
            self._tail_layout = self._step_layout
        if is_last_layer:
            if self._cpu_planned and self._tail_layout is not None:
                self._cpu_warm[:] = self._cpu_visible
                self._device_warm_synced = False
            self._warm_layout = self._tail_layout
            self._step_layout = self._tail_layout = None
            self._cpu_planned = False

    def _plan_pages(self, page_table, lengths, lengths_in_full_tokens, rows):
        counts, self._next_page_counts = self._next_page_counts, None
        self._step_layout = None
        if (
            counts is not None
            and lengths_in_full_tokens
            and len(counts) <= page_table.size(0)
        ):
            # Reordering within a shard preserves its page union. Moving a
            # request across shards changes it, even at the same batch size.
            local_counts = counts if rows is None else counts[rows]
            layout_tag = None if rows is None else page_table.shape
            self._step_layout = (frozenset(local_counts), layout_tag)
        previous, self._warm_layout = self._warm_layout, None
        self._tail_layout = None
        if self._step_layout is not None and self._step_layout == previous:
            # pages/count/seen and the CPU ranges still describe the live union.
            # The completed tail already placed every first-layer page in slot 0.
            self.missing_ranges = self._empty_ranges
            self.missing_count.zero_()
            return

        if not self._device_warm_synced:
            self.warm_pages.copy_(
                torch.from_numpy(self._cpu_warm.view(np.uint8)), non_blocking=True
            )
            self._device_warm_synced = True
        super()._plan_pages(page_table, lengths, lengths_in_full_tokens, rows)
        self.host_seen.copy_(self.seen, non_blocking=True)
        self.host_warm.copy_(self.warm_pages, non_blocking=True)
        self.host_track.copy_(self.track_step, non_blocking=True)
        # Reads and any subsequent overwrite use the same transfer stream.
        # Re-recording the event supersedes an unconsumed, older plan.
        self.plan_ready.record(self.stream)
        self.ranges = self.missing_ranges = None

    def _ranges_ready(self):
        if self.ranges is not None:
            return True
        if not self.plan_ready.query():
            return False
        visible = self.host_seen.numpy() != 0
        self.track_tail = bool(self.host_track.item())
        self.ranges = _page_ranges(visible)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "HiSparse C4 DMA plan: visible_index_pages=%d, max_index_page_id=%d, "
                "index_slot_pages=%d, ranges=%d",
                np.count_nonzero(visible),
                int(self.ranges[-1, 1]) - 1 if self.ranges.numel() else -1,
                visible.size,
                self.ranges.size(0),
            )
        if self.missing_ranges is None:
            self.missing_ranges = (
                _page_ranges(visible & (self.host_warm.numpy() == 0))
                if self.track_tail
                else self.ranges
            )
        return True

    def _load_host(self, layer, destination, *, missing=False, enabled=None):
        if missing and self.missing_ranges is self._empty_ranges:
            return
        if not self._ranges_ready():
            # The live device page list is ready in stream order. Gather from
            # the mapped host view while the pinned masks are still in flight.
            return super()._load_host(
                layer, destination, missing=missing, enabled=enabled
            )
        if enabled is not None and not self.track_tail:
            return
        ranges = self.missing_ranges if missing else self.ranges
        if ranges.numel():
            (dst,) = destination
            self.copy_ranges(self.host_buffers[layer], dst.view(torch.uint8), ranges)
