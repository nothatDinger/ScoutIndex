"""Double-buffered device views of the host-backed CSA index during decode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import (
    collect_index_pages,
    copy_packed_index_rows,
    load_index_pages,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

Buffers = tuple[torch.Tensor, ...]
NUM_INDEX_STAGING_SLOTS = 2


def has_active_layer_transfer(pool) -> bool:
    """Return True only when an external layerwise KV restore is live for this batch."""
    counter = getattr(pool, "layer_transfer_counter", None)
    if counter is None:
        return False
    consumer = getattr(counter, "consumer_index", None)
    if isinstance(consumer, int):
        if consumer < 0:
            return False
        futures = getattr(counter, "futures", None)
        if isinstance(futures, dict):
            return futures.get(consumer) is not None
    return True


def _make_transfer_stream(module, device: torch.device):
    """Prefer a high-priority stream so SM-backed H2D kernels are not starved by GEMMs."""
    if device.type == "cuda":
        stream_cls = getattr(module, "Stream", None)
        priority_range = getattr(stream_cls, "priority_range", None)
        if callable(priority_range):
            try:
                _low, high = priority_range()
                if isinstance(high, int) and high < 0:
                    return module.Stream(priority=high)
            except Exception:
                pass
    return module.Stream()


class DecodeIndexCache:
    needs_eager_transfers = False
    _defer_final_join = False
    _pending_final_join = False

    def __init__(
        self,
        host_views: list[Buffers],
        page_size: int,
        *,
        load_pages=load_index_pages,
    ):
        # The registered host pages also have accelerator addresses. Keep their
        # physical page numbers in both slots so the native page table works.
        assert host_views
        self.host_views = host_views
        self.page_size = page_size
        self._load_pages = load_pages
        self.slots = [
            tuple(
                torch.zeros_like(buf.view(torch.uint8)).view(buf.dtype) for buf in layer
            )
            for layer in host_views[:NUM_INDEX_STAGING_SLOTS]
        ]
        prototype = host_views[0][0]
        self.device = prototype.device
        self.module = torch.get_device_module(self.device)
        with torch.accelerator.device_index(self.device.index):
            self.stream = _make_transfer_stream(self.module, self.device)
        # DMA records readiness outside the graph. Its consumer must wait on
        # the live event at replay, at the original index-compressor boundary.
        external = self.needs_eager_transfers and self.device.type == "cuda"
        event_kwargs = {"external": True} if external else {}
        self.ready = [self.module.Event(**event_kwargs) for _ in self.slots]
        self.released = [self.module.Event() for _ in self.slots]
        # Only the page IDs and count change across batches and graph replays.
        cap = prototype.size(0)
        self.pages = prototype.new_empty((cap,), dtype=torch.int32)
        self.seen = torch.empty_like(self.pages)
        self.count = self.pages.new_empty((1,))
        # Extra sentinel byte at index `cap` absorbs masked/padding slots sync-free.
        self._warm_storage = prototype.new_zeros((cap + 1,), dtype=torch.uint8)
        self.warm_pages = self._warm_storage[:cap]
        self.missing_pages = torch.empty_like(self.pages)
        self.missing_count = torch.empty_like(self.count)
        self.track_step = self.warm_pages.new_zeros((1,))
        self.tail_prefetched = torch.zeros_like(self.track_step)
        self.previous_owners: frozenset[tuple[int, int]] | None = None
        # Last CSA layer using slot 0 (always even). Releasing it loads the next
        # step's layer-0 keys directly into slot 0 without an odd-stage D2D copy.
        self.tail_layer = (len(host_views) - 1) & ~1
        self._defer_final_join = False
        self._pending_final_join = False

    def invalidate_c4_slots(self, c4_slots: torch.Tensor | None) -> None:
        if c4_slots is None or c4_slots.numel() == 0:
            return
        cap = self.pages.numel()
        pages = (
            torch.where(
                c4_slots > 0,
                torch.div(c4_slots, self.page_size, rounding_mode="floor"),
                cap,
            )
            .clamp(0, cap)
            .long()
        )
        self._warm_storage.index_fill_(0, pages.reshape(-1), 0)

    def note_intervening_prefill(
        self,
        out_cache_loc: torch.Tensor | None,
        *,
        compress_ratio: int = 4,
        **kwargs,
    ) -> None:
        """Invalidate only physical pages written by an intervening prefill/mixed step."""
        self._pending_final_join = False
        if out_cache_loc is None:
            self.prepare_forward(None)
            return
        if out_cache_loc.numel() > 0:
            cap = self.pages.numel()
            full_page = self.page_size * compress_ratio
            pages = (
                torch.where(
                    out_cache_loc > 0,
                    torch.div(out_cache_loc, full_page, rounding_mode="floor"),
                    cap,
                )
                .clamp(0, cap)
                .long()
            )
            self._warm_storage.index_fill_(0, pages.reshape(-1), 0)
        self.track_step.zero_()

    def _invalidate_cold_request_pages(
        self,
        cold_requests: list[tuple[int, int]],
        req_to_token: torch.Tensor,
        *,
        compress_ratio: int = 4,
    ) -> None:
        cap = self.pages.numel()
        full_page = self.page_size * compress_ratio
        for req_slot, full_len in cold_requests:
            c4_len = max(0, int(full_len)) // compress_ratio
            n_pages = (c4_len + self.page_size - 1) // self.page_size
            if n_pages <= 0:
                continue
            raw = req_to_token[int(req_slot), : n_pages * full_page : full_page]
            pages = (
                torch.div(raw.clamp_min(0), full_page, rounding_mode="floor")
                .clamp(0, cap)
                .long()
            )
            self._warm_storage.index_fill_(0, pages, 0)

    def prepare_forward(
        self,
        owners: frozenset[tuple[int, int]] | None,
        *,
        row_owners: tuple[tuple[int, int], ...] | None = None,
        full_lengths: torch.Tensor | None = None,
        req_to_token: torch.Tensor | None = None,
    ) -> None:
        # On the real forward stream, before eager execution or graph replay.
        self._pending_final_join = False
        if not owners:
            self.warm_pages.zero_()
            self.track_step.zero_()
            self.previous_owners = owners
            return

        prev = self.previous_owners
        if not prev:
            self.warm_pages.zero_()
        elif owners != prev:
            added = owners - prev
            if not added:
                # Only finished requests left the batch; surviving warm pages remain valid.
                pass
            elif (
                not (owners & prev)
                or row_owners is None
                or full_lengths is None
                or req_to_token is None
                or full_lengths.device.type != "cpu"
                or len(row_owners) != full_lengths.numel()
            ):
                self.warm_pages.zero_()
            else:
                cold = [
                    (r, length)
                    for (r, gen), length in zip(
                        row_owners, full_lengths.tolist(), strict=True
                    )
                    if (r, gen) in added
                ]
                self._invalidate_cold_request_pages(cold, req_to_token)
        self.track_step.fill_(True)
        self.previous_owners = owners

    def prepare_batch(
        self,
        forward_batch,
        *,
        pool: DeepSeekV4TokenToKVPool,
        req_to_token_pool,
    ) -> None:
        """Orchestrate per-forward cache state before eager execution or graph replay."""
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
            self.prepare_forward(
                owners,
                row_owners=getattr(forward_batch, "c4_index_decode_row_owners", None),
                full_lengths=forward_batch.seq_lens_cpu,
                req_to_token=getattr(req_to_token_pool, "req_to_token", None),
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

    def buffers(self, layer: int) -> Buffers:
        return self.slots[layer % len(self.slots)]

    def _load_host(self, layer, destination, *, missing=False, enabled=None):
        pages, count = (
            (self.missing_pages, self.missing_count)
            if missing
            else (self.pages, self.count)
        )
        for src, dst in zip(self.host_views[layer], destination, strict=True):
            self._load_pages(src, dst, pages, count, enabled=enabled)

    def _prefetch(self, pool: DeepSeekV4TokenToKVPool, layer: int) -> None:
        pool.wait_layer_transfer(pool.sources_by_ratio[4][layer])
        self._load_host(layer, self.buffers(layer), missing=layer == 0)
        self.ready[layer % len(self.slots)].record(self.stream)

    def _plan_pages(self, page_table, lengths, lengths_in_full_tokens, rows):
        if rows is not None:
            page_table, lengths = page_table[rows], lengths[rows]
        collect_index_pages(
            page_table,
            lengths,
            self.page_size,
            self.seen,
            self.pages,
            self.count,
            length_divisor=4 if lengths_in_full_tokens else 1,
            warm_pages=self.warm_pages,
            track_step=self.track_step,
            missing_pages=self.missing_pages,
            missing_count=self.missing_count,
        )

    def start_step(
        self,
        pool: DeepSeekV4TokenToKVPool,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        lengths_in_full_tokens: bool = False,
        rows: slice | None = None,
    ) -> None:
        # The batch page table is a snapshot of req_to_token. Fork as soon as
        # it is ready so packing and the initial loads overlap attention planning.
        self.stream.wait_stream(self.module.current_stream(self.device))
        with self.module.stream(self.stream):
            self._plan_pages(page_table, lengths, lengths_in_full_tokens, rows)
            for layer in range(min(len(self.slots), len(self.host_views))):
                self._prefetch(pool, layer)
            # Only a newly completed tail may advertise pages to a later forward.
            self.warm_pages.zero_()
            self.tail_prefetched.zero_()

    def _wait_ready(self, layer: int) -> None:
        self.module.current_stream(self.device).wait_event(
            self.ready[layer % len(self.slots)]
        )

    def acquire(self, layer: int) -> Buffers:
        self._wait_ready(layer)
        return self.buffers(layer)

    def back_up(
        self, layer: int, loc: torch.Tensor, *, fp4: bool, preshuffle: bool
    ) -> None:
        # Only this step's new compressed rows need writing back. The producer
        # stream orders the append and backup before the consumer releases the slot.
        copy_packed_index_rows(
            self.buffers(layer),
            self.host_views[layer],
            loc,
            loc,
            self.page_size,
            fp4=fp4,
            preshuffle=preshuffle,
        )

    def release(self, pool: DeepSeekV4TokenToKVPool, layer: int) -> None:
        upcoming = layer + len(self.slots)
        is_tail_prefetch = (
            upcoming >= len(self.host_views)
            and layer == self.tail_layer
            and len(self.host_views) > len(self.slots)
        )
        is_last_layer = layer == len(self.host_views) - 1
        if (
            upcoming >= len(self.host_views)
            and not is_tail_prefetch
            and not is_last_layer
        ):
            return
        # The last MQA read has been submitted. Top-K and attention can proceed
        # while the copy stream refills the released slot.
        released = self.released[layer % len(self.slots)]
        released.record(self.module.current_stream(self.device))
        self.stream.wait_event(released)
        with self.module.stream(self.stream):
            if upcoming < len(self.host_views):
                self._prefetch(pool, upcoming)
            elif is_tail_prefetch:
                # Layer zero's append and host backup precede this release, and
                # tail_layer is always even so its buffer is fixed at slots[0].
                self._load_host(0, self.slots[0], enabled=self.track_step)
                self.tail_prefetched.copy_(self.track_step)
            if is_last_layer:
                # One- and two-layer stages retain layer zero in its scoring slot.
                prefetched = (
                    self.tail_prefetched
                    if len(self.host_views) > len(self.slots)
                    else self.track_step
                )
                torch.mul(self.seen, prefetched, out=self.warm_pages)
                self.track_step.zero_()

    def _join_transfer_stream(self) -> None:
        self.module.current_stream(self.device).wait_stream(self.stream)

    def begin_model_forward(self) -> None:
        self._defer_final_join = True
        self._pending_final_join = False

    def finish_layer(self, layer: int) -> None:
        if layer == len(self.host_views) - 1:
            if self._defer_final_join:
                self._pending_final_join = True
            else:
                # Join after the final Top-K and KV swap for standalone callers.
                self._join_transfer_stream()

    def finish_model_forward(self) -> None:
        if not self._defer_final_join:
            return
        self._defer_final_join = False
        if self._pending_final_join:
            self._pending_final_join = False
            self._join_transfer_stream()
