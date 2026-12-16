"""Which ids each request holds: one row per request, a column per sub-pool kind
of id the plan gives a request.

A row holds the owner's token ids by position (`req_to_token`) and, when the
plan has a state sub-pool, the request's state slot and, with the extra buffer,
the tracking slots it cycles through. Ids only: the bytes live in the arena, and
the allocator's id spaces translate the ids a row holds. Row 0 is padding:
CUDA-graph padded batches read and write it.

Each usable row is in one `RowState`, changed only by the table's methods, so
what holds the rows is counted, not derived from the free list's length.

The scheduler, the attention backends and the speculative workers read the
columns under the names a static request pool gives them, so one request
table serves both placements.
"""

from __future__ import annotations

import enum
import logging
import os
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

_MAMBA_DEBUG_ASSERTS = os.environ.get("SGLANG_MAMBA_DEBUG_ASSERTS", "0") == "1"


class StateTracking(msgspec.Struct, frozen=True, kw_only=True):
    """How a request tracks its state for the prefix cache: with the extra
    buffer it holds `track_slots` tracking slots (taking `initial_slots` of
    them up front), otherwise none."""

    extra_buffer: bool
    lazy: bool
    track_slots: int
    initial_slots: int


class RowResets:
    """Rows handed out whose request-scoped device state is not reset yet.

    Handing out a reused row only marks it; the next `ModelRunner.forward`
    resets it on the forward stream, outside every CUDA graph."""

    def __init__(self, reset: Optional[Callable[[List[int]], None]]) -> None:
        self._reset = reset
        self._rows: set[int] = set()

    def mark(self, rows: List[int]) -> None:
        """``rows`` were handed out: reset them before their first forward."""
        if self._reset is not None:
            self._rows.update(rows)

    def apply(self) -> None:
        """Reset the marked rows, on the current stream."""
        if not self._rows:
            return
        rows = sorted(self._rows)
        self._rows.clear()
        self._reset(rows)


class RowState(enum.IntEnum):
    """Who holds a request row.

    - FREE: on the free list.
    - ACTIVE: a request's, running or waiting; a PD decode node's
      preallocated receive row is one too.
    - PARKED: a streaming session's between turns: no work runs on it, and it
      comes back only when the session closes.
    - HELD: bound to no request (beam search members, a retained document
      window); it comes back when its holder ends.
    """

    FREE = 0
    ACTIVE = 1
    PARKED = 2
    HELD = 3


_HOLDING = (RowState.ACTIVE, RowState.PARKED, RowState.HELD)


class RowUnits(msgspec.Struct, frozen=True, kw_only=True):
    """What binds the request sub-pools' units to request rows (device ids)
    and frees them: False from ``bind`` when they do not fit."""

    bind: Callable[[torch.Tensor], bool]
    free: Callable[[torch.Tensor], None]


class IndexPageMirror:
    """Non-blocking pinned CPU mirror of page-aligned physical page IDs.

    Decode allocations cross a 256-token full page boundary three decode steps
    before the first 4-token C4 group on that page becomes visible to the CSA
    indexer, so asynchronous 4-byte boundary copies complete well before the
    CPU DMA planner reads them.
    """

    def __init__(self, req_to_token: torch.Tensor, full_page_size: int) -> None:
        assert full_page_size > 0
        self.req_to_token = req_to_token
        self.full_page_size = full_page_size
        rows, width = req_to_token.shape
        self.max_pages = (width + full_page_size - 1) // full_page_size
        is_cuda = req_to_token.device.type == "cuda"
        self.host_pages = torch.zeros(
            (rows, self.max_pages),
            dtype=torch.int32,
            device="cpu",
            pin_memory=is_cuda,
        )
        self._device_module = (
            torch.get_device_module(req_to_token.device)
            if req_to_token.device.type != "cpu"
            else None
        )
        self._ready_event = (
            self._device_module.Event() if self._device_module is not None else None
        )
        self._pending_updates: List[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[object]]
        ] = []
        self.dirty = False
        self.refresh_all()

    def _record_ready(self) -> None:
        if self._ready_event is not None:
            self._ready_event.record(
                self._device_module.current_stream(self.req_to_token.device)
            )

    def refresh_all(self) -> None:
        self._pending_updates.clear()
        pages = torch.div(
            self.req_to_token[:, :: self.full_page_size],
            self.full_page_size,
            rounding_mode="floor",
        ).to(torch.int32)
        self.host_pages.copy_(pages, non_blocking=True)
        self._record_ready()
        self.dirty = False

    def mark_dirty(self) -> None:
        self.dirty = True
        self._pending_updates.clear()

    def sync_slice(self, row: int, start: int, stop: int) -> None:
        if self.dirty or stop <= start:
            return
        p0 = max(0, start) // self.full_page_size
        p1 = min(
            self.max_pages,
            (max(0, stop) + self.full_page_size - 1) // self.full_page_size,
        )
        if p1 <= p0:
            return
        pages = torch.div(
            self.req_to_token[
                row,
                p0 * self.full_page_size : p1
                * self.full_page_size : self.full_page_size,
            ],
            self.full_page_size,
            rounding_mode="floor",
        ).to(torch.int32)
        self.host_pages[row, p0:p1].copy_(pages, non_blocking=True)
        self._record_ready()

    def sync_rows(self, rows_cpu: torch.Tensor, seq_lens_cpu: torch.Tensor) -> None:
        if self.dirty:
            return
        if (
            rows_cpu.device.type != "cpu"
            or seq_lens_cpu.device.type != "cpu"
            or rows_cpu.numel() == 0
        ):
            self.mark_dirty()
            return
        updated = False
        for row, slen in zip(rows_cpu.tolist(), seq_lens_cpu.tolist()):
            p1 = min(
                self.max_pages,
                (max(0, int(slen)) + self.full_page_size - 1) // self.full_page_size,
            )
            if p1 <= 0:
                continue
            pages = torch.div(
                self.req_to_token[
                    int(row), : p1 * self.full_page_size : self.full_page_size
                ],
                self.full_page_size,
                rounding_mode="floor",
            ).to(torch.int32)
            self.host_pages[int(row), :p1].copy_(pages, non_blocking=True)
            updated = True
        if updated:
            self._record_ready()

    def sync_decode_append(
        self,
        values: torch.Tensor,
        rows_cpu: Optional[torch.Tensor],
        locs_cpu: Optional[torch.Tensor],
    ) -> None:
        if self.dirty:
            return
        if (
            rows_cpu is None
            or locs_cpu is None
            or rows_cpu.device.type != "cpu"
            or locs_cpu.device.type != "cpu"
            or values.numel() != rows_cpu.numel()
            or locs_cpu.numel() != rows_cpu.numel()
        ):
            self.mark_dirty()
            return
        if rows_cpu.numel() == 0:
            return
        crossing = (locs_cpu % self.full_page_size) == 0
        if not bool(crossing.any()):
            return
        idx = torch.nonzero(crossing, as_tuple=False).squeeze(-1)
        c_rows = rows_cpu[idx].to(torch.int64)
        c_pages = torch.div(
            locs_cpu[idx], self.full_page_size, rounding_mode="floor"
        ).to(torch.int64)
        valid = (c_pages >= 0) & (c_pages < self.max_pages)
        if not bool(valid.all()):
            idx = idx[valid]
            c_rows = c_rows[valid]
            c_pages = c_pages[valid]
            if idx.numel() == 0:
                return
        if values.device.type == "cpu":
            self.host_pages[c_rows, c_pages] = torch.div(
                values[idx], self.full_page_size, rounding_mode="floor"
            ).to(torch.int32)
            return
        idx_dev = idx.to(device=values.device, non_blocking=True)
        page_ids_dev = torch.div(
            values.index_select(0, idx_dev),
            self.full_page_size,
            rounding_mode="floor",
        ).to(torch.int32)
        staged = torch.empty(
            (idx.numel(),),
            dtype=torch.int32,
            device="cpu",
            pin_memory=(values.device.type == "cuda"),
        )
        staged.copy_(page_ids_dev, non_blocking=True)
        ev = self._device_module.Event() if self._device_module is not None else None
        if ev is not None:
            ev.record(self._device_module.current_stream(values.device))
        self._pending_updates.append((c_rows, c_pages, staged, ev))

    def try_resolve(
        self, required_pages_by_row: Optional[dict[int, int]] = None
    ) -> Optional[torch.Tensor]:
        if self.dirty:
            self.refresh_all()
        if self._ready_event is not None and not self._ready_event.query():
            return None
        while self._pending_updates:
            c_rows, c_pages, staged, ev = self._pending_updates[0]
            if ev is not None and not ev.query():
                break
            self.host_pages[c_rows, c_pages] = staged
            self._pending_updates.pop(0)
        if self._pending_updates:
            if required_pages_by_row is None:
                return None
            for c_rows, c_pages, _, _ in self._pending_updates:
                for r, p in zip(c_rows.tolist(), c_pages.tolist()):
                    if p < required_pages_by_row.get(r, 0):
                        return None
        return self.host_pages


class RequestTokenMapping:
    """Track changes that can rebind physical pages of a live request."""

    req_to_token: torch.Tensor
    _page_mapping_revision = 0
    _global_row_revision = 0
    _row_revision_deltas: Optional[dict[int, int]] = None
    _index_page_mirror: Optional[IndexPageMirror] = None

    @property
    def page_mapping_revision(self) -> Optional[int]:
        # A custom writer may change bindings without going through write().
        if type(self).write is RequestTokenMapping.write:
            return self._page_mapping_revision
        return None

    def row_mapping_revision(self, row: int) -> Optional[int]:
        if type(self).write is not RequestTokenMapping.write:
            return None
        deltas = self._row_revision_deltas
        return self._global_row_revision + (
            0 if deltas is None else deltas.get(int(row), 0)
        )

    def ensure_index_page_mirror(
        self, full_page_size: int
    ) -> Optional[IndexPageMirror]:
        if type(self).write is not RequestTokenMapping.write or full_page_size <= 0:
            return None
        mirror = self._index_page_mirror
        if mirror is None or mirror.full_page_size != full_page_size:
            mirror = IndexPageMirror(self.req_to_token, full_page_size)
            self._index_page_mirror = mirror
        return mirror

    def invalidate_page_mapping(
        self, *, keep_mirror: bool = False, rows: Optional[Sequence[int]] = None
    ) -> None:
        self._page_mapping_revision += 1
        if rows is None:
            self._global_row_revision += 1
            if self._row_revision_deltas is not None:
                self._row_revision_deltas.clear()
        else:
            deltas = self._row_revision_deltas
            if deltas is None:
                deltas = self._row_revision_deltas = {}
            for r in rows:
                ri = int(r)
                deltas[ri] = deltas.get(ri, 0) + 1
        if not keep_mirror and self._index_page_mirror is not None:
            self._index_page_mirror.mark_dirty()

    def sync_rows_to_page_mirror(
        self, rows_cpu: torch.Tensor, seq_lens_cpu: torch.Tensor
    ) -> None:
        if self._index_page_mirror is not None:
            self._index_page_mirror.sync_rows(rows_cpu, seq_lens_cpu)

    def write(self, indices, values) -> None:
        self.req_to_token[indices] = values
        if (
            isinstance(indices, tuple)
            and len(indices) == 2
            and isinstance(indices[1], slice)
            and (indices[1].step is None or indices[1].step == 1)
        ):
            row_idx, col_slice = indices
            if isinstance(row_idx, torch.Tensor):
                if row_idx.device.type == "cpu" and row_idx.numel() == 1:
                    row_idx = int(row_idx.item())
                else:
                    row_idx = None
            if isinstance(row_idx, int):
                self.invalidate_page_mapping(keep_mirror=True, rows=(row_idx,))
                mirror = self._index_page_mirror
                if mirror is not None:
                    start = 0 if col_slice.start is None else int(col_slice.start)
                    stop = (
                        self.req_to_token.shape[1]
                        if col_slice.stop is None
                        else int(col_slice.stop)
                    )
                    mirror.sync_slice(row_idx, start, stop)
                return
        self.invalidate_page_mapping()

    def append_decode_locations(
        self,
        indices,
        values,
        *,
        rows_cpu: Optional[torch.Tensor] = None,
        locs_cpu: Optional[torch.Tensor] = None,
    ) -> None:
        # The decode allocator only writes the next token. Visible prefix page
        # addresses stay valid; a newly visible page is tracked by its length.
        self.req_to_token[indices] = values
        mirror = self._index_page_mirror
        if mirror is not None:
            if (
                rows_cpu is None
                and locs_cpu is None
                and isinstance(indices, tuple)
                and len(indices) == 2
                and torch.is_tensor(indices[0])
                and torch.is_tensor(indices[1])
                and indices[0].device.type == indices[1].device.type == "cpu"
            ):
                rows_cpu, locs_cpu = indices
            mirror.sync_decode_append(values, rows_cpu, locs_cpu)


class RequestTable(RequestTokenMapping):
    """The rows requests hold, and in each row the ids of the plan's sub-pools."""

    def __init__(
        self,
        *,
        size: int,
        pre_alloc_size: int,
        row_width: int,
        state_sub_pool: Optional[str],
        tracking: Optional[StateTracking],
        device: str,
        enable_memory_saver: bool,
        reserved_rows: Optional[int] = None,
    ):
        assert (state_sub_pool is None) == (tracking is None), (
            "a state sub-pool comes with its tracking, and only then"
        )
        # Running requests; rows for preallocated transfers come on top.
        self.size = size
        self.pre_alloc_size = pre_alloc_size
        self._num_rows = (
            reserved_rows if reserved_rows is not None else size + pre_alloc_size + 1
        )
        assert self._num_rows >= size + pre_alloc_size + 1
        self.device = device
        self.state_sub_pool = state_sub_pool
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        with memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.req_to_token = torch.zeros(
                (self._num_rows, row_width), dtype=torch.int32, device=device
            )
        self._reset_rows()
        # Run by `clear`, after every row went back: what keeps per-row or
        # per-request state beside the table forgets it there.
        self._clear_hooks: List[Callable[[], None]] = []
        # Bumped on every hand-out: a reader detects a reused row by comparing
        # the generation it stored.
        self.req_generation = torch.zeros(self._num_rows, dtype=torch.int64)
        # Binds and frees the request sub-pools' units of rows, with the rows
        # (`bind_row_units`); None without request sub-pools.
        self._row_units: Optional[RowUnits] = None

        tracking = tracking or StateTracking(
            extra_buffer=False, lazy=False, track_slots=0, initial_slots=0
        )
        self.enable_mamba_extra_buffer = tracking.extra_buffer
        self.enable_mamba_extra_buffer_lazy = tracking.lazy
        self.mamba_ping_pong_track_buffer_size = tracking.track_slots
        self.mamba_initial_tracking_slots = tracking.initial_slots
        if state_sub_pool is not None:
            self.req_index_to_mamba_index_mapping = torch.zeros(
                self._num_rows, dtype=torch.int32, device=device
            )
            if tracking.extra_buffer:
                # int64, as the slot tensors written into it.
                self.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros(
                    (self._num_rows, tracking.track_slots),
                    dtype=torch.int64,
                    device=device,
                )

    def bind_row_units(self, units: RowUnits) -> None:
        """Every row handed out from now on holds a unit of each request
        sub-pool until it goes back."""
        assert self._row_units is None, "the table binds one unit owner"
        self._row_units = units

    @property
    def binds_row_units(self) -> bool:
        """Whether a row handed out takes a unit of every request sub-pool."""
        return self._row_units is not None

    @property
    def holds_state_slots(self) -> bool:
        """Whether a row names its request's state slot."""
        return self.state_sub_pool is not None

    @property
    def row_width(self) -> int:
        """See ReqToTokenPool.row_width."""
        return self.req_to_token.shape[1]

    # -- rows --

    def available_size(self) -> int:
        return len(self.free_slots)

    def count(self, state: RowState) -> int:
        """How many usable rows are in ``state``."""
        return self._state_counts[state]

    def state_of(self, row: int) -> RowState:
        return self._row_state[row]

    def _reset_rows(self) -> None:
        self.free_slots = list(range(1, self.size + self.pre_alloc_size + 1))
        self._row_state = [RowState.FREE] * self._num_rows
        self._state_counts = [0] * len(RowState)
        self._state_counts[RowState.FREE] = len(self.free_slots)

    def _move(self, row: int, sources: Tuple[RowState, ...], to: RowState) -> None:
        state = self._row_state[row]
        assert state in sources, (
            f"request row {row} is {state.name}, expected "
            + " or ".join(s.name for s in sources)
        )
        self._row_state[row] = to
        self._state_counts[state] -= 1
        self._state_counts[to] += 1

    def alloc(self, reqs: List[Req]) -> Optional[List[int]]:
        """Bind a row to each request that holds none; None when too few are
        free. A borrowed parked row stays parked until `unpark`."""
        reusing = [r for r in reqs if r.kv.holds_kv]
        assert all(r.kv.kv_allocated_len > 0 for r in reusing), (
            "a reused row must carry allocated KV"
        )
        rows = self.alloc_rows(len(reqs) - len(reusing))
        if rows is None:
            return None
        fresh = iter(rows)
        for r in reqs:
            if not r.kv.holds_kv:
                r.kv.req_pool_idx = next(fresh)
        return [r.kv.req_pool_idx for r in reqs]

    def alloc_rows(
        self, need_size: int, *, state: RowState = RowState.ACTIVE
    ) -> Optional[List[int]]:
        """Take rows from the tail of the free list into ``state``, with no
        request bound."""
        assert state is not RowState.FREE
        if need_size > len(self.free_slots):
            return None
        if need_size == 0:
            return []
        rows = self.free_slots[-need_size:]
        if self._row_units is not None and not self._row_units.bind(
            async_h2d(rows, dtype=torch.int64, device=self.device)
        ):
            return None
        del self.free_slots[-need_size:]
        for row in rows:
            self._move(row, (RowState.FREE,), state)
        self.req_generation[rows] += 1
        return rows

    def free_rows(self, rows: List[int]) -> None:
        """Give rows back, from any state but FREE: a second release of a row
        fails here instead of handing it out twice."""
        for row in rows:
            self._move(row, _HOLDING, RowState.FREE)
        if self._row_units is not None and rows:
            self._row_units.free(async_h2d(rows, dtype=torch.int64, device=self.device))
        self.free_slots.extend(rows)

    def free(self, req: Req) -> None:
        assert req.kv.holds_kv, "request must have req_pool_idx"
        self.free_rows([req.kv.req_pool_idx])
        req.kv.req_pool_idx = None

    def park(self, row: int) -> None:
        """A streaming session keeps the row between turns (a retracted turn
        parks it again)."""
        self._move(row, (RowState.ACTIVE, RowState.PARKED), RowState.PARKED)

    def unpark(self, row: int) -> None:
        """Work runs on the row again: the next turn was allocated (every
        chunk of it says so)."""
        self._move(row, (RowState.PARKED, RowState.ACTIVE), RowState.ACTIVE)

    def hold(self, row: int) -> None:
        """A request's row passes to a holder that is no request."""
        self._move(row, (RowState.ACTIVE,), RowState.HELD)

    def add_clear_hook(self, hook: Callable[[], None]) -> None:
        self._clear_hooks.append(hook)

    def clear(self) -> None:
        """Every row goes back, a session's parked row too (the cache reset
        forgets the session's record)."""
        logger.info("Reset the request table")
        self.invalidate_page_mapping()
        self._reset_rows()
        # The generation stays monotonic across a reset.
        if self.holds_state_slots:
            self.req_index_to_mamba_index_mapping.zero_()
            if self.enable_mamba_extra_buffer:
                self.req_index_to_mamba_ping_pong_track_buffer_mapping.zero_()
        for hook in self._clear_hooks:
            hook()

    # A unified table keeps no auxiliary per-row cache: the scheduler's
    # auxiliary-cache calls are identities here.

    def schedulable_token_capacity(self, physical_capacity: int) -> int:
        return physical_capacity

    def reset_aux_cache_allocator(self) -> None:
        pass

    def alloc_aux_to_lengths(
        self,
        *,
        req_pool_indices_cpu: torch.Tensor,
        target_seq_lens_cpu: torch.Tensor,
    ) -> None:
        pass

    # -- state slot columns --

    def get_mamba_indices(self, req_indices: torch.Tensor) -> torch.Tensor:
        return self.req_index_to_mamba_index_mapping[req_indices]

    def get_mamba_ping_pong_other_idx(self, mamba_next_track_idx: int) -> int:
        if self.mamba_ping_pong_track_buffer_size == 2:
            return 1 - mamba_next_track_idx
        return mamba_next_track_idx

    def get_mamba_ping_pong_keep_idx(self, req: Req) -> int:
        """The tracking slot holding the most recent tracked state."""
        return req.kv.mamba_last_track_idx

    def set_mamba_ping_pong_slot(self, req: Req, idx: int, value) -> None:
        """Set one tracking slot of the request (a slot tensor, or -1 to empty
        it) and keep its row in step: the track-save reads the row."""
        if torch.is_tensor(value):
            req.kv.mamba_ping_pong_track_buffer[idx] = value
        else:
            assert value == -1, f"expected a slot tensor or -1, got {value!r}"
            # fill_ stays on the device; assigning the int is a blocking host copy.
            req.kv.mamba_ping_pong_track_buffer[idx].fill_(-1)
        self.req_index_to_mamba_ping_pong_track_buffer_mapping[req.kv.req_pool_idx] = (
            req.kv.mamba_ping_pong_track_buffer
        )
        req.kv.mamba_ping_pong_empty[idx] = not torch.is_tensor(value)

    def donate_mamba_ping_pong_slot(
        self, req: Req, new_slot: torch.Tensor
    ) -> torch.Tensor:
        """Hand the tracked state's slot to the prefix cache and track on in
        ``new_slot``; returns the donated slot (shape [1])."""
        donate_idx = self.get_mamba_ping_pong_keep_idx(req)
        donated = req.kv.mamba_ping_pong_track_buffer[donate_idx].unsqueeze(-1).clone()
        if _MAMBA_DEBUG_ASSERTS:
            # .item() synchronizes the stream; only pay it when debugging.
            assert donated.item() != -1, (
                f"Donated mamba slot is -1: donate_idx={donate_idx}, "
                f"buf={req.kv.mamba_ping_pong_track_buffer.tolist()}, "
                f"next_track_idx={req.kv.mamba_next_track_idx}, "
                f"rid={req.rid}"
            )
        self.set_mamba_ping_pong_slot(req, donate_idx, new_slot[0])
        return donated

    def clone_with_new_mamba(self, **kwargs):
        raise ValueError(
            "--enable-unified-memory: a draft head with its own recurrent state "
            "binds it through the target's fused draft placement"
        )
