"""Sparse copy-engine transfers for the host-backed decode index."""

import logging
from functools import cache

import numpy as np
import torch

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.attention.dsv4.decode_index_cache import DecodeIndexCache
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

    # A full graph would freeze memcpy addresses from the dummy capture batch.
    # Keep submissions and the final join eager. The stable slot-ready events
    # are external waits inside the consumer graphs.
    start_step = eager_on_graph(DecodeIndexCache.start_step)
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
        self._empty_ranges = torch.empty((0, 2), dtype=torch.int64, device="cpu")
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
        # Consume scheduler metadata once, on the actual eager call or replay.
        self._next_page_counts = None
        self._step_layout = None
        self._tail_layout = None
        self._warm_layout = None

    def prepare_forward(
        self, owners, *, rows=None, full_lengths=None, mapping_revision=None
    ):
        # Ordinary one-token decode appends to the original request row.
        # A prefix rewrite can rebind an already visible page at the same length.
        remapped = mapping_revision != self._mapping_revision
        self._mapping_revision = mapping_revision
        if remapped and owners and owners == self.previous_owners:
            self.warm_pages.zero_()
        if remapped or not owners or owners != self.previous_owners:
            self._warm_layout = None
        super().prepare_forward(owners)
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

    @eager_on_graph
    def release(self, pool, layer):
        upcoming = layer + len(self.slots)
        # A pending plan is polled only once, in _load_host on the slow path.
        if (
            upcoming < len(self.host_views)
            and self.ranges is not None
            and self._prefetch_ranges is not None
            and getattr(pool, "layer_transfer_counter", None) is None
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

        # External restores need the pool's layer fence on the transfer stream.
        # The tail also handles next-token prefetch and odd-stage relocation.
        super().release(pool, layer)
        if layer == self.tail_layer:
            # Only scheduler-owned steps have a reusable layout.
            self._tail_layout = self._step_layout
        if layer == len(self.host_views) - 1:
            # The last release also orders the odd-stage relocation to slot 0.
            # A skipped or interrupted tail cannot advertise a warm page plan.
            self._warm_layout = self._tail_layout
            self._step_layout = self._tail_layout = None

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
            self._step_layout = (frozenset(local_counts), page_table.shape)
        previous, self._warm_layout = self._warm_layout, None
        self._tail_layout = None
        if self._step_layout is not None and self._step_layout == previous:
            # pages/count/seen and the CPU ranges still describe the live union.
            # The completed tail already placed every first-layer page in slot 0.
            self.missing_ranges = self._empty_ranges
            self.missing_count.zero_()
            return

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
