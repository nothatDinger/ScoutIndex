"""Fixed-address HBM blocks for paged DSV4 HiSparse.

Each stripe holds two SWA layers, one C4 layer or one C128 layer. A block
owns the same column in both halves of *every* stripe. Thus one free-list
transaction moves whole cross-layer pages without moving live bytes, changing
the layer pointers, or teaching attention kernels a new page table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from math import lcm

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SharedLayout:
    # Order throughout is Full (C128), SWA, C4.
    counts: tuple[int, int, int]
    layers: tuple[int, int, int]
    page_bytes: tuple[int, int, int]

    @property
    def unit(self):
        return lcm(*self.page_bytes)

    @property
    def stripes(self):
        full, swa, c4 = self.layers
        return max(full, (swa + 1) // 2, c4)

    @property
    def half(self):
        # One private header for the three padding sinks, one guard for
        # the extra global page exposed by DeepSeekV4SingleKVPool.
        return (sum(self.counts) + 2) * self.unit

    @property
    def nbytes(self):
        return self.stripes * 2 * self.half

    @property
    def pages_per_block(self):
        full, swa, c4 = self.page_bytes
        return 2 * self.unit // full, self.unit // swa, 2 * self.unit // c4

    @property
    def block_page_table_bytes(self):
        # Each role can borrow any block. Keep its page IDs for every block.
        return sum(self.counts) * sum(self.pages_per_block) * torch.int64.itemsize

    def first(self, role):
        # Place the padding sinks in disjoint bytes before the first data
        # column. Indices between a sink and the data are never handed out.
        return (1, 2, 2)[role]

    def spans(self, role, block):
        pages = self.unit // self.page_bytes[role]
        start = self.first(role) + block * pages
        yield range(start, start + pages)
        if role != 1:
            start += self.half // self.page_bytes[role]
            yield range(start, start + pages)

    def page_blocks(self, role: int, pages: torch.Tensor) -> torch.Tensor:
        """Map valid page IDs of ``role`` to their owning block indices ``[0, K)``."""
        per_half = self.unit // self.page_bytes[role]
        first = self.first(role)
        if role == 1:
            return torch.div(pages - first, per_half, rounding_mode="floor")
        half_span = self.half // self.page_bytes[role]
        half_idx = torch.div(pages, half_span, rounding_mode="floor")
        rel = pages - half_idx * half_span - first
        return torch.div(rel, per_half, rounding_mode="floor")

    def sort_pages(self, role: int, pages: torch.Tensor) -> torch.Tensor:
        """Fill partially used blocks before opening another whole block.

        A newly borrowed block can have a lower ID than the current tail.
        Sorting only by block ID would strand that tail after each loan.
        Within each block, ascending page IDs keep both halves together and
        preserve contiguous runs for RDMA.
        """
        if pages.numel() <= 1:
            return pages
        num_blocks = sum(self.counts)
        block = self.page_blocks(role, pages).long()
        free = block.new_zeros(num_blocks)
        free.scatter_add_(0, block, torch.ones_like(block))
        order = free[block] * num_blocks + block
        keys = order * (self.virtual_pages(role) + 1) + pages
        return pages[torch.argsort(keys)]

    def virtual_pages(self, role):
        return max(s.stop for s in self.spans(role, sum(self.counts) - 1)) - 1

    @classmethod
    def plan(cls, layers, page_bytes, demand_pages):
        layout = cls((0, 0, 0), layers, page_bytes)
        if page_bytes != (1728, 149760, 37440) or min(layers) < 1:
            raise ValueError(
                "Shared HiSparse requires paged V4 FlashMLA with C4 and C128 layers"
            )
        counts = tuple(
            (need + per - 1) // per
            for need, per in zip(demand_pages, layout.pages_per_block)
        )
        return cls(counts, layers, page_bytes)


class SharedKVBlocks:
    def __init__(self, layout: SharedLayout, device, live_limit=None):
        self.layout = layout
        self.live_limit = (
            live_limit
            if live_limit is not None
            else sum(layout.counts) * layout.pages_per_block[0] * 256
        )
        self.storage = torch.zeros(layout.nbytes, dtype=torch.uint8, device=device)
        self.transfers = 0
        num_blocks = sum(layout.counts)
        self._block_pages = tuple(
            torch.tensor(
                [list(self._ids(role, b)) for b in range(num_blocks)],
                dtype=torch.int64,
                device=device,
            )
            for role in range(3)
        )

    def views(self, role, layers, rows, row_bytes):
        layout = self.layout
        if (layers, row_bytes) != (layout.layers[role], layout.page_bytes[role]):
            raise ValueError("Shared HiSparse layer count or KV page layout changed")
        stride = layout.half if role == 1 else 2 * layout.half
        offset = layout.unit - layout.first(role) * row_bytes
        if offset < 0 or offset + rows * row_bytes > stride:
            raise ValueError("Shared HiSparse KV view exceeds its stripe")
        return [
            self.storage.narrow(0, i * stride + offset, rows * row_bytes).view(
                rows, row_bytes
            )
            for i in range(layers)
        ]

    def bind(self, logical, c4):
        self.pools = (logical.full_attn_allocator, logical.swa_attn_allocator, c4)
        for role, pool in enumerate(self.pools):
            pool.need_sort = True
            pool.page_sort_fn = partial(self.layout.sort_pages, role)
        self.reset()

    def capacity(self, role):
        return (
            self.owners.count(role)
            * self.layout.pages_per_block[role]
            * self.pools[role].page_size
        )

    def full_headroom(self):
        used = self.capacity(0) - self.pools[0].available_size()
        return self.live_limit - used

    def fits_empty(self, full, swa, c4):
        sizes = [
            p.page_size * count
            for p, count in zip(self.pools, self.layout.pages_per_block)
        ]
        return full <= self.live_limit and sum(
            (need + size - 1) // size for need, size in zip((full, swa, c4), sizes)
        ) <= len(self.owners)

    def _ids(self, role, block):
        for span in self.layout.spans(role, block):
            yield from span

    def reset(self):
        self.owners = [
            role for role, count in enumerate(self.layout.counts) for _ in range(count)
        ]
        for role, pool in enumerate(self.pools):
            # Check the highest ID a future loan can expose, including blocks
            # initially owned by the other pools. No device read is needed.
            if self.layout.virtual_pages(role) > pool.num_pages:
                raise ValueError("Shared HiSparse page ID exceeds allocator span")
            owned = [b for b, owner in enumerate(self.owners) if owner == role]
            pages = self._block_pages[role][owned].reshape(-1)
            pool.free_pages = pages.to(device=pool.device)
            if hasattr(pool, "staged_pages"):
                pool.staged_pages = []
                pool.num_staged_pages = 0
                pool._staged_guard_event = None

    def ensure(self, full=0, swa=0, c4=0):
        """Ensure simultaneous free slots. No device reads on the common path.

        Only move fully free blocks. Grouped frees stay unavailable and staged
        pages go through the normal reuse guard. The slow path runs between
        forwards, never inside a captured graph.
        """
        demand = (full, swa, c4)
        free = [pool.available_size() for pool in self.pools]
        if full > self.full_headroom():
            return False
        if all(need <= avail for need, avail in zip(demand, free)):
            return True
        per = self.layout.pages_per_block
        deficits = []
        surplus = []
        for i, pool in enumerate(self.pools):
            size = per[i] * pool.page_size
            spare = (free[i] - demand[i]) // size
            deficits.extend([i] * max(0, -spare))
            surplus.append(max(spare, 0))
        if sum(surplus) < len(deficits):
            return False

        if self.storage.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Cannot transfer HiSparse blocks during graph capture")

        num_blocks = len(self.owners)
        page_block_ids = []
        # Read only a fixed-size histogram and a duplicate flag per role in
        # one transfer. The merge hook already orders both halves by block.
        counts = self._block_pages[0].new_zeros((len(self.pools), num_blocks + 1))
        for role, pool in enumerate(self.pools):
            pool.merge_and_sort_free()
            fp = pool.free_pages
            blocks = self.layout.page_blocks(role, fp)
            counts[role, :-1].scatter_add_(0, blocks, torch.ones_like(blocks))
            counts[role, -1] = (fp[1:] == fp[:-1]).any()
            page_block_ids.append(blocks)
        free_counts = counts.tolist()
        if any(row[-1] for row in free_counts):
            raise RuntimeError("Duplicate free pages in shared HiSparse arena")

        updates = []
        for block in reversed(range(num_blocks)):
            donor = self.owners[block]
            if not surplus[donor] or free_counts[donor][block] != per[donor]:
                continue
            updates.append((block, donor, deficits.pop()))
            surplus[donor] -= 1
            if not deficits:
                break
        if deficits:
            return False

        # A new owner may write from another stream. Fence only on a real
        # ownership change, never on a failed probe or an ordinary token.
        if self.storage.is_cuda:
            torch.cuda.synchronize(self.storage.device)
        owners = self.owners.copy()
        donated = ([], [], [])
        received = ([], [], [])
        for block, old, new in updates:
            donated[old].append(block)
            received[new].append(block)
            owners[block] = new

        # Build all lists before publication. Packing by block leaves complete
        # idle blocks available to the next borrower.
        replacements = []
        for role, pool in enumerate(self.pools):
            fp = pool.free_pages
            if donated[role]:
                drop = torch.tensor(donated[role], dtype=torch.int64, device=fp.device)
                fp = fp[~torch.isin(page_block_ids[role], drop)]
            if received[role]:
                added = (
                    self._block_pages[role][received[role]]
                    .reshape(-1)
                    .to(device=pool.device)
                )
                fp = torch.cat((fp, added)) if fp.numel() else added
                fp = self.layout.sort_pages(role, fp)
            replacements.append(fp)

        for pool, pages in zip(self.pools, replacements):
            pool.free_pages = pages
        self.owners = owners
        self.transfers += len(updates)
        logger.debug("HiSparse transferred blocks (block, old, new): %s", updates)
        return True
