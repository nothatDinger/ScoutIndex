"""The unified request table hands out rows as the static request pool does."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import allocation
from sglang.srt.mem_cache.kv.requests import RequestTable, StateTracking
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _table(*, size=8, pre_alloc_size=0, state=False):
    return RequestTable(
        size=size,
        pre_alloc_size=pre_alloc_size,
        row_width=16,
        state_sub_pool="mamba" if state else None,
        tracking=(
            StateTracking(extra_buffer=True, lazy=False, track_slots=2, initial_slots=2)
            if state
            else None
        ),
        device="cpu",
        enable_memory_saver=False,
    )


class _Kv:
    def __init__(self):
        self.req_pool_idx = None
        self.kv_allocated_len = 1

    @property
    def holds_kv(self):
        return self.req_pool_idx is not None


def _req():
    return SimpleNamespace(kv=_Kv())


class TestRequestTable(CustomTestCase):
    def test_rows_follow_the_static_pool(self):
        """The same alloc/free/clear sequence takes the same rows with the same
        generations from both tables."""
        rng = random.Random(0)
        table = _table()
        static = ReqToTokenPool(
            size=8, row_width=16, device="cpu", enable_memory_saver=False
        )
        for _ in range(400):
            op = rng.random()
            if op < 0.5:
                n = rng.randint(0, 3)
                self.assertEqual(table.alloc_rows(n), static.alloc_rows(n))
            elif op < 0.95:
                taken = sorted(set(range(1, 9)) - set(static.free_slots))
                if taken:
                    rows = rng.sample(taken, rng.randint(1, len(taken)))
                    table.free_rows(rows)
                    static.free_rows(rows)
            else:
                table.clear()
                static.clear()
            self.assertEqual(table.free_slots, static.free_slots)
            self.assertTrue(torch.equal(table.req_generation, static.req_generation))

    def test_decode_append_preserves_page_mapping_revision(self):
        rows = torch.tensor([1])
        seq_lens = torch.tensor([2])
        new_slot = torch.tensor([9])
        for table in (_table(), ReqToTokenPool(8, 16, "cpu", False)):
            table.write((1, slice(0, 2)), torch.tensor([3, 4], dtype=torch.int32))
            revision = table.page_mapping_revision
            batch = SimpleNamespace(
                req_to_token_pool=table,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                req_pool_indices=rows,
                req_pool_indices_cpu=rows,
                model_config=SimpleNamespace(is_encoder_decoder=False),
                tree_cache=SimpleNamespace(
                    token_to_kv_pool_allocator=SimpleNamespace(
                        supports_fused_decode_write=False
                    )
                ),
                maybe_evict_swa=lambda: None,
                reqs=[],
            )
            with (
                self.subTest(table=type(table).__name__),
                patch.object(allocation, "_alloc_page_size", return_value=16),
                patch.object(
                    allocation, "alloc_paged_token_slots_decode", return_value=new_slot
                ),
            ):
                allocation.alloc_for_decode_default(batch, 1)
                self.assertEqual(table.req_to_token[1, :3].tolist(), [3, 4, 9])
                self.assertEqual(table.page_mapping_revision, revision)
                table.write((1, slice(0, 1)), torch.tensor([7], dtype=torch.int32))
                self.assertGreater(table.page_mapping_revision, revision)
                revision = table.page_mapping_revision
                table.clear()
                self.assertGreater(table.page_mapping_revision, revision)

    def test_alloc_binds_fresh_requests_only(self):
        table = _table()
        first, later = _req(), _req()
        rows = table.alloc([first])
        self.assertEqual(rows, [first.kv.req_pool_idx])
        rows = table.alloc([first, later])
        self.assertEqual(rows[0], first.kv.req_pool_idx)
        self.assertNotEqual(rows[1], rows[0])
        table.free(later)
        self.assertIsNone(later.kv.req_pool_idx)
        self.assertEqual(table.available_size(), 7)

    def test_preallocated_rows_extend_the_table_not_its_size(self):
        table = _table(size=4, pre_alloc_size=3)
        self.assertEqual(table.size, 4)
        self.assertEqual(table.available_size(), 7)
        self.assertEqual(table.req_to_token.shape, (8, 16))

    def test_state_columns_come_with_a_state_sub_pool(self):
        plain = _table()
        self.assertFalse(plain.holds_state_slots)
        with_state = _table(state=True)
        self.assertTrue(with_state.holds_state_slots)
        self.assertEqual(with_state.req_index_to_mamba_index_mapping.shape, (9,))
        self.assertEqual(
            with_state.req_index_to_mamba_ping_pong_track_buffer_mapping.shape, (9, 2)
        )
        with_state.req_index_to_mamba_index_mapping[3] = 5
        with_state.clear()
        self.assertEqual(int(with_state.req_index_to_mamba_index_mapping.sum()), 0)

    def test_donated_tracking_slot_leaves_the_row(self):
        table = _table(state=True)
        req = _req()
        table.alloc([req])
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([4, 6])
        req.kv.mamba_ping_pong_empty = [False, False]
        req.kv.mamba_last_track_idx = 1
        donated = table.donate_mamba_ping_pong_slot(req, torch.tensor([9]))
        self.assertEqual(donated.tolist(), [6])
        row = table.req_index_to_mamba_ping_pong_track_buffer_mapping[
            req.kv.req_pool_idx
        ]
        self.assertEqual(row.tolist(), [4, 9])

    def test_index_page_mirror_tracks_prefill_decode_and_per_row_revisions(self):
        for table in (
            RequestTable(
                size=4,
                pre_alloc_size=0,
                row_width=32,
                state_sub_pool=None,
                tracking=None,
                device="cpu",
                enable_memory_saver=False,
            ),
            ReqToTokenPool(4, 32, "cpu", False),
        ):
            with self.subTest(table=type(table).__name__):
                mirror = table.ensure_index_page_mirror(full_page_size=8)
                self.assertIsNotNone(mirror)
                rev1 = table.row_mapping_revision(1)
                rev2 = table.row_mapping_revision(2)

                # Writing row 1 updates mirror page IDs and bumps only row 1's revision.
                table.write(
                    (1, slice(0, 8)),
                    torch.arange(24, 32, dtype=torch.int32),
                )
                self.assertGreater(table.row_mapping_revision(1), rev1)
                self.assertEqual(table.row_mapping_revision(2), rev2)
                resolved = mirror.try_resolve({1: 1})
                self.assertEqual(int(resolved[1, 0]), 3)

                # Decode boundary append at token offset 8 (page 1) updates mirror
                # without bumping row_mapping_revision.
                rev1_after_prefill = table.row_mapping_revision(1)
                table.append_decode_locations(
                    (torch.tensor([1]), torch.tensor([8])),
                    torch.tensor([40], dtype=torch.int32),
                    rows_cpu=torch.tensor([1]),
                    locs_cpu=torch.tensor([8]),
                )
                self.assertEqual(table.row_mapping_revision(1), rev1_after_prefill)
                self.assertEqual(table.req_to_token[1, 8].item(), 40)
                self.assertEqual(mirror.try_resolve({1: 2})[1, :2].tolist(), [3, 5])

                # Simulate an in-flight async D2H event on page 2 (token offset 16):
                # lookahead steps needing only 2 pages resolve without blocking, while
                # steps needing page 2 wait until the event signals ready.
                pending_ev = SimpleNamespace(
                    ready=False, query=lambda: pending_ev.ready
                )
                mirror._pending_updates.append(
                    (
                        torch.tensor([1]),
                        torch.tensor([2]),
                        torch.tensor([6], dtype=torch.int32),
                        pending_ev,
                    )
                )
                self.assertIsNotNone(mirror.try_resolve({1: 2}))
                self.assertIsNone(mirror.try_resolve({1: 3}))
                pending_ev.ready = True
                self.assertEqual(mirror.try_resolve({1: 3})[1, :3].tolist(), [3, 5, 6])

                # Full invalidation bumps every row's revision and marks mirror dirty.
                rev2_before = table.row_mapping_revision(2)
                table.req_to_token[2, 0] = 56
                table.invalidate_page_mapping()
                self.assertTrue(mirror.dirty)
                self.assertGreater(table.row_mapping_revision(2), rev2_before)
                self.assertEqual(int(mirror.try_resolve({2: 1})[2, 0]), 7)


if __name__ == "__main__":
    unittest.main()
