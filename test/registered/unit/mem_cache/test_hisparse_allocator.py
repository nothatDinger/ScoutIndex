import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHiSparseDecodeRemap(CustomTestCase):
    def test_spec_scratch_is_charged_only_before_request_slot_allocation(self):
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        allocator.page_size = 64

        allocator.configure_spec_scratch(1024)

        self.assertEqual(allocator.request_slot_reserve(has_req_pool_slot=False), 1024)
        self.assertEqual(allocator.request_slot_reserve(has_req_pool_slot=True), 0)

    def test_page_size_one_reclaims_temporary_device_slot(self):
        """Decode remapping must reclaim its temporary slot without freeing the live slot."""
        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
        from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

        pool = MiniMaxSparseKVPool(
            size=8,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            idx_head_dim=16,
            dense_layer_ids=[0],
            sparse_layer_ids=[1],
            disable_value_sparse_layer_ids=[1],
            device="cpu",
            start_layer=0,
            end_layer=2,
            enable_hisparse=True,
        )
        allocator = HiSparseTokenToKVPoolAllocator(
            size=pool.size,
            page_size=1,
            dtype=pool.dtype,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
        coordinator = HiSparseCoordinator.__new__(HiSparseCoordinator)
        coordinator.is_dsv4_hisparse = False
        coordinator.mem_pool_device = pool.main_pool
        coordinator.token_to_kv_pool_allocator = allocator
        coordinator.device_buffer_size = 2
        coordinator.req_to_device_buffer = allocator.hisparse_attn_allocator.alloc(
            3
        ).reshape(1, 3)
        coordinator.req_device_buffer_size = torch.tensor([3])
        coordinator.req_device_buffer_token_locs = torch.zeros(
            (1, 1, 3), dtype=torch.int32
        )
        coordinator._skip_first_backup = [True]
        out_loc = allocator.alloc(1)
        with patch("sglang.srt.managers.hisparse_coordinator._is_hip", False):
            for _ in range(2):
                coordinator._skip_first_backup[0] = True
                coordinator.map_last_loc_to_buffer(
                    seq_lens=torch.tensor([3]),
                    out_cache_loc=out_loc,
                    req_pool_indices=torch.tensor([0]),
                    seq_lens_cpu=torch.tensor([3]),
                    req_pool_indices_cpu=torch.tensor([0]),
                )
                self.assertEqual(
                    allocator.hisparse_attn_allocator.available_size(), pool.size - 3
                )
                torch.testing.assert_close(
                    allocator.full_to_hisparse_device_index_mapping[out_loc],
                    coordinator.req_to_device_buffer[:, 2],
                )


class TestDeepSeekV4HiSparseAllocator(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _one_page_request(self):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        page_size, full_size = 256, 4 * 256
        override = get_context().override_server_args(page_size=page_size)
        override.install()
        self.addCleanup(override.restore)
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            swa_size=full_size,
            c4_size=full_size // 4,
            c128_size=0,
            c4_state_pool_size=16,
            c128_state_pool_size=0,
            page_size=page_size,
            swa_page_size=page_size,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[0, 4],
            full_size=full_size,
            enable_hisparse=True,
        )
        logical = PagedTokenToKVPoolAllocator(
            full_size, page_size, pool.dtype, "cpu", pool, need_sort=False
        )
        allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(logical)
        c4_free = allocator.hisparse_attn_allocator.available_size()

        # What alloc_extend leaves behind for a one-page request.
        locs = logical.alloc(page_size)
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        slots = allocator.hisparse_attn_allocator.alloc(len(compressed))
        allocator.full_to_hisparse_device_index_mapping[compressed] = slots

        return allocator, locs, compressed, c4_free

    def _assert_c4_slots_returned(self, allocator, compressed, c4_free):
        self.assertEqual(allocator.hisparse_attn_allocator.available_size(), c4_free)
        self.assertFalse(
            allocator.full_to_hisparse_device_index_mapping[compressed].any()
        )

    def test_decode_crosses_page_with_no_spare_c4(self):
        from sglang.srt.mem_cache.capacity import check_decode_capacity

        allocator, locs, _, _ = self._one_page_request()
        c4 = allocator.hisparse_attn_allocator
        c4.alloc(c4.available_size())
        self.assertEqual(c4.available_size(), 0)
        self.assertEqual(allocator.available_size(), 0)
        self.assertTrue(check_decode_capacity(None, allocator, num_tokens=256))
        lengths = torch.tensor([257])
        self.assertIsNotNone(allocator.alloc_decode(lengths, lengths, locs[-1:]))
        self.assertEqual(c4.available_size(), 0)
        logical = allocator.logical_attn_allocator
        logical.alloc(logical.available_size())
        self.assertFalse(check_decode_capacity(None, allocator, num_tokens=256))

    def _shared_allocator(self, limit=None, counts=(1, 2, 1)):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
        from sglang.srt.mem_cache.dsv4_shared_pool import SharedLayout

        override = get_context().override_server_args(
            page_size=256, disable_radix_cache=True
        )
        override.install()
        self.addCleanup(override.restore)
        layout = SharedLayout(counts, (1, 2, 1), (1728, 149760, 37440))
        full, swa, c4 = (
            layout.virtual_pages(i) * p for i, p in enumerate((256, 256, 64))
        )
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            full_size=full,
            swa_size=swa,
            c4_size=c4,
            c128_size=full // 128,
            c4_state_pool_size=swa // 256 * 16,
            c128_state_pool_size=640,
            page_size=256,
            swa_page_size=256,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[4, 128],
            enable_hisparse=True,
            hisparse_blocks=layout.counts,
            hisparse_live_limit=limit,
        )
        logical = SWATokenToKVPoolAllocator(
            full, swa, 256, pool.dtype, "cpu", pool, False
        )
        result = DeepSeekV4HiSparseTokenToKVPoolAllocator(logical)
        result.padded_buffer_size = 1088
        return result

    def test_shared_cross_pool_ownership(self):
        allocator = self._shared_allocator()
        arena = allocator.shared_blocks
        pool = allocator.get_kvcache()
        main, swa, c4 = arena.pools
        views = (
            pool.c128_kv_pool.kv_buffer,
            pool.swa_kv_pool.kv_buffer,
            pool.c4_kv_pool.kv_buffer,
        )
        pointers = [v.data_ptr() for layers in views for v in layers]
        for role, layers in enumerate(views):
            for buf in layers:
                self.assertTrue(buf.is_contiguous())
                self.assertEqual(
                    buf.untyped_storage().data_ptr(), arena.storage.data_ptr()
                )
                buf[0].fill_(role + 1)

        # Leave a live page in SWA, and borrow its other complete block.
        live = swa.alloc(256)
        row = int(live[0]) // 256
        for layer in views[1]:
            layer[row].fill_(91)
        self.assertTrue(arena.ensure(swa=256, c4=1600))
        self.assertEqual(arena.transfers, 1)
        self.assertEqual(arena.capacity(2), 3072)
        slots = c4.alloc(3072)
        views[2][0].index_fill_(0, slots[::64] // 64, 37)
        for layer in views[1]:
            self.assertTrue(torch.all(layer[row] == 91))
        for role, layers in enumerate(views):
            for buf in layers:
                self.assertTrue(torch.all(buf[0] == role + 1))
        # No transaction can take a partly occupied block.
        snapshot = [p.free_pages.clone() for p in arena.pools]
        self.assertFalse(arena.ensure(full=arena.capacity(0) + 256))
        for p, pages in zip(arena.pools, snapshot):
            torch.testing.assert_close(p.free_pages, pages)
        c4.free(slots)
        self.assertTrue(arena.ensure(full=arena.capacity(0) + 256))
        self.assertEqual(arena.transfers, 2)
        ids = main.alloc(main.available_size())
        views[0][0].index_fill_(0, ids[::256] // 256, 42)
        for layer in views[1]:
            self.assertTrue(torch.all(layer[row] == 91))
        self.assertEqual(pointers, [v.data_ptr() for layers in views for v in layers])
        allocator.clear()
        self.assertEqual(tuple(arena.owners), (0, 1, 1, 2))
        for role, p in enumerate(arena.pools):
            self.assertEqual(p.available_size(), arena.capacity(role))

    def test_shared_actual_decode_and_live_cap(self):
        from sglang.srt.mem_cache.capacity import check_decode_capacity

        allocator = self._shared_allocator(limit=512)
        arena = allocator.shared_blocks
        lens = torch.tensor([256])
        zero = torch.tensor([0])
        locs = allocator.alloc_extend(zero, zero, lens, lens, torch.tensor([-1]), 256)
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        buffer = allocator.alloc_device_buffer(compressed, 1088)
        self.assertEqual(len(torch.unique(buffer)), 1088)
        self.assertTrue(check_decode_capacity(None, allocator, num_tokens=256))
        self.assertIsNotNone(allocator.alloc_decode(lens + 1, lens + 1, locs[-1:]))
        self.assertEqual(arena.full_headroom(), 0)
        self.assertFalse(arena.ensure(full=256))
        self.assertEqual(arena.last_shortfall, "full_live_limit")
        self.assertFalse(check_decode_capacity(None, allocator, num_tokens=256))
        self.assertIsNone(allocator.alloc_decode(lens + 257, lens + 257, locs[-1:]))
        self.assertEqual(arena.transfers, 0)

    def test_shared_fragmented_and_deferred_frees_cannot_be_borrowed(self):
        allocator = self._shared_allocator()
        arena = allocator.shared_blocks
        main, swa, c4 = arena.pools
        # Four free SWA pages, split across two three-page blocks.
        taken = swa.alloc(6 * 256).reshape(6, 256)
        swa.free(taken[[1, 2, 4, 5]].flatten())
        demand = {"full": main.available_size(), "c4": c4.available_size() + 64}
        before = tuple(arena.owners)
        self.assertFalse(arena.ensure(**demand))
        self.assertEqual(arena.last_shortfall, "shared_fragmentation")
        swa.free_group_begin()
        swa.free(taken[0])
        self.assertFalse(arena.ensure(**demand))
        self.assertEqual(tuple(arena.owners), before)
        swa.free_group_end()
        self.assertTrue(arena.ensure(**demand))
        self.assertIsNone(arena.last_shortfall)
        self.assertEqual(arena.transfers, 1)
        used = allocator.swa_capacity_and_available(full_capacity=0, swa_capacity=0)
        self.assertEqual(used[1][0] - used[1][1], 256)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph replay requires CUDA")
    def test_shared_cuda_graph_reuses_borrowed_page(self):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.dsv4_shared_pool import SharedKVBlocks, SharedLayout

        layout = SharedLayout((1, 2, 1), (1, 2, 1), (1728, 149760, 37440))
        arena = SharedKVBlocks(layout, "cuda")
        main, swa, c4 = [
            PagedTokenToKVPoolAllocator(
                layout.virtual_pages(i) * p, p, torch.uint8, "cuda", None, False
            )
            for i, p in enumerate((256, 256, 64))
        ]
        arena.bind(
            SimpleNamespace(full_attn_allocator=main, swa_attn_allocator=swa), c4
        )
        view = arena.views(2, 1, layout.virtual_pages(2) + 4, 37440)[0]
        ptr = view.data_ptr()
        ids = c4.alloc(1536)
        idx = (ids[:1] // 64).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            view.index_fill_(0, idx, 73)
        self.assertTrue(arena.ensure(full=256, swa=256, c4=64))
        idx.copy_(c4.alloc(64)[:1] // 64)
        graph.replay()
        self.assertEqual(ptr, view.data_ptr())
        self.assertTrue(torch.all(view[idx] == 73).item())

    def test_shared_prefill_reserves_staging_and_short_buffers(self):
        allocator = self._shared_allocator(counts=(1, 3, 1))
        arena = allocator.shared_blocks
        tree = MagicMock(sliding_window_size=128)
        tree.window_evictable_size.return_value = 0
        budget = allocator.create_prefill_budget(tree)

        def fits(n):
            return budget.check_prefill(
                extend_input_len=n,
                input_tokens=n,
                max_new_tokens=256,
                total_tokens=n + 256,
                chunk_limit=256,
            )[0]

        self.assertTrue(fits(64))
        budget.reserve(256, 256)
        self.assertEqual(budget.c4_offset, 1088)
        self.assertTrue(fits(64))
        self.assertGreater(arena.transfers, 0)
        allocator.record_prefill(1, 256, 4096)
        self.assertEqual(allocator.pending_c4(), 1024)
        allocator.record_prefill(1, 4096, 4096)
        self.assertEqual(allocator.pending_c4(), 64)
        self.assertFalse(fits(65536))
        self.assertTrue(budget.unschedulable)
        allocator.clear()
        self.assertEqual(allocator.pending_c4(), 0)

    def test_long_prefill_holds_exactly_one_reserved_c4_page(self):
        allocator = self._shared_allocator(counts=(1, 1, 2))
        c4 = allocator.hisparse_attn_allocator
        for n in (1025, 1033, 1088, 1089, 1152, 1367):
            with self.subTest(compressed_tokens=n):
                allocator.clear()
                capacity = c4.available_size()
                physical = c4.alloc((n + 63) // 64 * 64)[:n]
                logical = torch.arange(64, 64 + n)
                allocator.full_to_hisparse_device_index_mapping[logical] = physical
                hot = allocator.alloc_device_buffer(logical, 1088)
                torch.testing.assert_close(hot[:1024], physical[:1024])
                self.assertEqual(hot[1024], physical[-1])
                self.assertEqual(len(hot.unique()), 1088)
                self.assertEqual((hot // 64).unique().numel(), 17)
                self.assertEqual(c4.available_size(), capacity - 1088)
                allocator.free_hisparse_indices(hot)
                self.assertEqual(c4.available_size(), capacity)

    def test_shared_pd_admission_reserves_inflight_host_transfers(self):
        from sglang.srt.disaggregation.decode import (
            DecodePreallocQueue,
            alloc_for_decode_prealloc_hisparse,
        )

        allocator = self._shared_allocator(limit=2048)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.token_to_kv_pool_allocator = allocator
        queue.scheduler = SimpleNamespace(enable_hisparse=True, last_batch=None)
        queue._need_space_for_single_req = lambda _: 0
        budget = queue._allocatable_token_budgets(
            reserved_tokens=256, count_retracted=False
        )
        self.assertEqual(budget, -256)
        self.assertEqual(queue._window_footprint(256, 1), 257)
        self.assertEqual(queue._window_footprint(256, 4096), 768)
        (window,) = allocator.window_pool_names()
        queue.scheduler.running_batch = SimpleNamespace(reqs=[])
        queue.tree_cache = MagicMock()
        queue.tree_cache.window_evictable_size.return_value = 0
        queue._storage = MagicMock()
        queue._storage.return_value.retained_window_lengths.return_value = {window: 128}
        windows = queue._window_allocatable_token_budgets(
            n_active=1, reserved_tokens=256, count_retracted=False
        )
        self.assertEqual(windows, {window: -128})
        demand = KVDemand(512, {window: 256})
        self.assertTrue(allocator.prealloc_ceiling_fits(demand))
        self.assertFalse(allocator.prealloc_ceiling_fits(KVDemand(2304, {window: 256})))

        def fits():
            return allocator.prealloc_fits(
                demand,
                evictable={},
                full_budget_tokens=budget,
                window_budget_tokens=windows,
            )

        arena = allocator.shared_blocks
        for i in range(2):
            self.assertTrue(fits())
            req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=i))
            locs = alloc_for_decode_prealloc_hisparse(
                allocator, req=req, fill_len=512, uses_swa_tail=True, swa_tail_len=256
            )
            self.assertEqual(len(locs), 512)
            self.assertEqual(allocator.pending_c4(), (i + 1) * 1088)
        # Only one C4 block was initially available. Both transfers have
        # destinations in host memory and both must still get a hot buffer.
        self.assertEqual(arena.transfers, 1)
        self.assertFalse(fits())
        self.assertFalse(
            allocator.check_decode_capacity(num_tokens=512, tree_cache=None)
        )
        for i in range(2):
            indices = torch.empty(0, dtype=torch.int64)
            self.assertEqual(len(allocator.alloc_device_buffer(indices, 1088)), 1088)
            del allocator.prefill_claims[i]
        self.assertEqual(allocator.pending_c4(), 0)

    def test_shared_pd_registration_keeps_layer_bases(self):
        from sglang.srt.disaggregation.mooncake.buffers import (
            BufferKind,
            MooncakeBufferKey,
        )
        from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport

        allocator = self._shared_allocator()
        pool = allocator.get_kvcache()
        backing = allocator.shared_blocks.storage
        engine = MagicMock()
        engine.batch_transfer_sync.return_value = 0
        transport = MooncakeTransport(
            engine=engine, shared_region=(backing.data_ptr(), backing.nbytes)
        )
        kv = MooncakeBufferKey(BufferKind.KV, 0)
        state = MooncakeBufferKey(BufferKind.STATE, 0)
        full = pool.c128_kv_pool.kv_buffer[0]
        swa = pool.swa_kv_pool.kv_buffer[0]
        transport.register(kv, full.data_ptr(), full.nbytes, 0)
        transport.register(state, swa.data_ptr(), swa.nbytes, 0)
        engine.batch_register.assert_called_once_with(
            [backing.data_ptr()], [backing.nbytes]
        )
        remote = transport.import_registration(session_id="peer", bases={state: 9000})
        transport.write(remote, state, state, np.array([[4, 8, 16]], dtype=np.uint64))
        self.assertEqual(
            engine.batch_transfer_sync.call_args.args[1:4],
            ([swa.data_ptr() + 4], [9008], [16]),
        )
        transport.deregister([kv])
        engine.batch_deregister.assert_not_called()
        transport.deregister([state])
        engine.batch_deregister.assert_called_once_with([backing.data_ptr()])

    def test_shared_sort_keeps_two_half_blocks_borrowable_above_half_occupancy(self):
        """Merged frees must pack Half 0 and Half 1 per block so >50% donor
        occupancy still leaves complete trailing blocks available to borrow."""
        allocator = self._shared_allocator(counts=(3, 1, 1))
        arena = allocator.shared_blocks
        pool = allocator.get_kvcache()
        main, swa, c4 = arena.pools
        live_swa = swa.alloc(256)
        self.assertIsNotNone(live_swa)

        # Exhaust and free all 3 Full blocks so staged pages go through
        # merge_and_sort_free(), then re-allocate 2 full blocks (66.7% > 50%).
        block_tokens = arena.layout.pages_per_block[0] * main.page_size
        all_full = main.alloc(3 * block_tokens)
        main.free(all_full)
        live_full = main.alloc(2 * block_tokens)
        self.assertIsNotNone(live_full)
        pool.c128_kv_pool.kv_buffer[0].index_fill_(0, live_full[::256] // 256, 77)

        # SWA is pinned, so C4 must borrow Full's 3rd block.
        self.assertTrue(arena.ensure(c4=arena.capacity(2) + 64))
        self.assertEqual(arena.transfers, 1)
        self.assertEqual(arena.capacity(0), 2 * block_tokens)
        borrowed_c4 = c4.alloc(arena.capacity(2))
        pool.c4_kv_pool.kv_buffer[0].index_fill_(0, borrowed_c4[::64] // 64, 19)
        self.assertTrue(
            torch.all(pool.c128_kv_pool.kv_buffer[0][live_full[::256] // 256] == 77)
        )

        # Return C4 pages out of order and retain 17 pages (1088 slots, one hot
        # buffer); Full must reclaim the other whole C4 block.
        chunks = borrowed_c4.reshape(-1, 64)
        c4.free(chunks[17:].flatten())
        c4.free(chunks[:17].flatten())
        kept_hot = c4.alloc(17 * 64)
        self.assertIsNotNone(kept_hot)
        self.assertTrue(arena.ensure(full=main.available_size() + 256))
        self.assertEqual(arena.transfers, 2)
        self.assertEqual(arena.capacity(0), 3 * block_tokens)

    def test_shared_chunked_continuation_borrows_swa_and_blocks_second_chunked_req(
        self,
    ):
        """Reproduce the shared-mode chunked prefill crash:
        1) A continuing chunk whose current SWA free list has < chunk_limit tokens
           must borrow SWA blocks via fit_chunk() and run the full chunk.
        2) Even when chunked_req_limit leaves rem_chunk_tokens > 0 on an unfinished
           chunk, an ignore_eos waiting prompt must NOT create a second new_chunked_req.
        3) When all blocks are busy, fit_chunk() parks if other requests hold memory,
           and shrinks onto the page grid when the chunked request is alone.
        """
        from array import array
        from contextlib import contextmanager

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
        from sglang.srt.sampling.sampling_params import SamplingParams

        allocator = self._shared_allocator(counts=(10, 1, 14))
        arena = allocator.shared_blocks
        main, swa, c4 = arena.pools

        # Consume 256 of the single 768-token SWA block so free SWA is 512
        # (available - page_size = 256 < 4096), matching the premature cut trigger.
        held_swa = swa.alloc(256)
        self.assertIsNotNone(held_swa)
        self.assertEqual(swa.available_size(), 512)

        @contextmanager
        def noop_lock(*_args, **_kwargs):
            yield None

        cache = SimpleNamespace(
            disable=True,
            sliding_window_size=128,
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda _name: 0,
            supports_mamba=lambda: False,
            supports_prefix_sharing=lambda: False,
            supports_swa=lambda: True,
            buffer_pipeline=None,
            req_to_token_pool=SimpleNamespace(size=16, available_size=lambda: 15),
        )

        resumed = Req(
            "resumed",
            None,
            array("q", [1] * 32768),
            SamplingParams(max_new_tokens=512, ignore_eos=True),
        )
        resumed.init_next_round_input()
        resumed.prefix_len = 4096
        resumed.extend_end = 4096
        resumed.kv.req_pool_idx = 1
        resumed.kv.kv_allocated_len = 4096
        allocator.record_prefill(1, 4096, 32768)

        adder = PrefillAdder(
            page_size=256,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=SimpleNamespace(
                reqs=[], batch_size=lambda: 0, is_empty=lambda: True
            ),
            new_token_ratio=1.0,
            rem_input_tokens=32768,
            rem_chunk_tokens=4096,
        )
        adder._lock_node = noop_lock

        # 1) Continuation borrows SWA blocks from Full/C4 and runs the full 4096 chunk.
        self.assertIs(adder.add_chunked_req(resumed), resumed)
        self.assertIn(resumed, adder.can_run_list)
        self.assertEqual(resumed.extend_len, 4096)
        self.assertEqual(adder.rem_chunk_tokens, 0)
        self.assertGreater(arena.transfers, 0)

        # 2) With chunked_req_limit < rem_chunk_tokens, rem_chunk_tokens > 0 remains
        # while resumed is still unfinished; ignore_eos waiting req must stop with OTHER
        # and leave new_chunked_req as None.
        resumed.prefix_len = 8192
        resumed.extend_end = 8192
        resumed.kv.kv_allocated_len = 8192
        allocator.record_prefill(1, 8192, 32768)

        adder2 = PrefillAdder(
            page_size=256,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=SimpleNamespace(
                reqs=[], batch_size=lambda: 0, is_empty=lambda: True
            ),
            new_token_ratio=1.0,
            rem_input_tokens=32768,
            rem_chunk_tokens=4096,
        )
        adder2._lock_node = noop_lock
        adder2.chunked_req_limit = 2048
        self.assertIs(adder2.add_chunked_req(resumed), resumed)
        self.assertEqual(resumed.extend_len, 2048)
        self.assertEqual(adder2.rem_chunk_tokens, 2048)

        waiting = Req(
            "waiting",
            None,
            array("q", [2] * 32768),
            SamplingParams(max_new_tokens=512, ignore_eos=True),
        )
        waiting.init_next_round_input()
        res = adder2.add_one_req(
            waiting, has_chunked_req=True, truncation_align_size=None
        )
        self.assertEqual(res, AddReqResult.OTHER)
        self.assertIsNone(adder2.new_chunked_req)
        self.assertEqual(adder2.can_run_list, [resumed])

        # 3) Exhaust donor blocks: parks when another request holds memory, shrinks when alone.
        tight = self._shared_allocator(counts=(1, 2, 1))
        tight.record_prefill(1, 4096, 8192)
        resumed_tight = Req(
            "tight",
            None,
            array("q", [3] * 8192),
            SamplingParams(max_new_tokens=256, ignore_eos=True),
        )
        resumed_tight.init_next_round_input()
        resumed_tight.prefix_len = 4096
        resumed_tight.extend_end = 4096
        resumed_tight.kv.req_pool_idx = 1
        resumed_tight.kv.kv_allocated_len = 4096

        # Another request holds a row -> fit_chunk parks (returns None).
        cache_busy = SimpleNamespace(
            **{
                **cache.__dict__,
                "req_to_token_pool": SimpleNamespace(
                    size=16, available_size=lambda: 14
                ),
            }
        )
        budget_busy = tight.create_prefill_budget(cache_busy)
        self.assertIsNone(
            budget_busy.fit_chunk(
                resumed_tight,
                extend_input_len=4096,
                max_new_tokens=256,
                chunk_limit=4096,
            )
        )

        # Lone request -> fit_chunk shrinks onto 256-token page grid and makes progress.
        budget_alone = tight.create_prefill_budget(cache)
        shrunk = budget_alone.fit_chunk(
            resumed_tight,
            extend_input_len=4096,
            max_new_tokens=256,
            chunk_limit=4096,
        )
        self.assertIsNotNone(shrunk)
        self.assertGreater(shrunk, 0)
        self.assertLess(shrunk, 4096)
        self.assertEqual(shrunk % 256, 0)

    def test_shared_budget_accounts_staged_decode_and_oscillating_swa_pages(self):
        from array import array

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.sampling.sampling_params import SamplingParams

        allocator = self._shared_allocator(counts=(2, 2, 2))
        sub_pool = BaseSWAKVPool.WINDOW_SUB_POOL

        def make_req(rid, allocated_len, evicted_len, max_new=512, decoded=0):
            req = Req(
                rid,
                None,
                array("q", [1] * allocated_len),
                SamplingParams(max_new_tokens=max_new, ignore_eos=True),
            )
            req.output_ids.extend([1] * decoded)
            req.kv.req_pool_idx = 1
            req.kv.kv_allocated_len = allocated_len
            req.kv.set_evicted_seqlen(sub_pool, evicted_len)
            return req

        # Staged request holding 1 SWA page (256 tokens) -> +256 SWA, +512 Full.
        staged_single_page = make_req("staged", 4096, 3840, max_new=512)
        # Running request already holding 2 SWA pages (512 tokens) -> +0 SWA.
        running_peak = make_req("peak", 4097, 3840, max_new=512, decoded=1)
        # Running request finishing inside its current page -> +0 SWA.
        running_done_soon = make_req("soon", 3850, 3584, max_new=10, decoded=0)

        allocator.ack_staging_queue = [staged_single_page]
        tree = SimpleNamespace(
            sliding_window_size=128,
            window_evictable_size=lambda _name: 0,
            full_evictable_size=lambda: 0,
        )
        budget = allocator.create_prefill_budget(tree)
        budget.account_running_requests(
            [running_peak, running_done_soon],
            lambda r: max(0, r.sampling_params.max_new_tokens - len(r.output_ids)),
        )
        self.assertEqual(budget.total_offset, 512)
        self.assertEqual(budget.swa_offset, 256)

    def test_hisparse_prefill_completion_retires_out_of_window_swa_pages(self):
        from array import array

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.allocation import retire_window
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.sampling.sampling_params import SamplingParams

        # CPU paged allocator must never activate Triton kernels even if platform reports support.
        with patch(
            "sglang.srt.mem_cache.allocator.paged.current_platform"
        ) as mock_platform:
            mock_platform.capabilities.supports_triton = True
            cpu_paged = PagedTokenToKVPoolAllocator(
                512, 256, torch.uint8, "cpu", None, False
            )
            self.assertFalse(cpu_paged.use_triton_kernels)

        allocator = self._shared_allocator(counts=(1, 6, 2))
        arena = allocator.shared_blocks
        _, swa, c4 = arena.pools
        req_to_token_pool = ReqToTokenPool(
            size=4,
            row_width=8192,
            device="cpu",
            enable_memory_saver=False,
        )
        storage = kv_storage_of(req_to_token_pool, allocator)
        storage.bind_window_retention(128, None)

        req = Req(
            "prefill-done",
            None,
            array("q", [1] * 4096),
            SamplingParams(max_new_tokens=512, ignore_eos=True),
        )
        req_to_token_pool.alloc([req])
        zero = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([4096], dtype=torch.int64)
        locs = allocator.alloc_extend(
            zero, zero, seq, seq, torch.tensor([-1], dtype=torch.int64), 4096
        )
        self.assertIsNotNone(locs)
        req_to_token_pool.write((req.kv.req_pool_idx, slice(0, 4096)), locs)
        req.kv.kv_allocated_len = 4096
        req.kv.kv_committed_len = 4096
        req.extend_end = 4096

        swa_before = swa.available_size()
        tree_cache = SimpleNamespace(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            supports_swa=lambda: True,
            supports_prefix_sharing=lambda: False,
            window_retention=lambda _r: ((BaseSWAKVPool.WINDOW_SUB_POOL, 128, None),),
        )
        retire_window(req, req.extend_end, tree_cache)
        # 15 of the 16 prefill SWA pages (3840 tokens = 5 complete 3-page SWA blocks)
        # are immediately retired, leaving only the single trailing page [3840, 4096).
        self.assertEqual(swa.available_size() - swa_before, 15 * 256)
        self.assertEqual(req.kv.get_evicted_seqlen(BaseSWAKVPool.WINDOW_SUB_POOL), 3840)
        # Reclaimed complete SWA blocks are immediately borrowable by C4/Full.
        self.assertTrue(arena.ensure(c4=c4.available_size() + 5 * 1536))
        self.assertEqual(arena.transfers, 5)

    def test_free_returns_c4_slots(self):
        """Freeing a request's logical row must return the C4 HiSparse slots its
        compressed tokens were mapped to."""
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free(locs)
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_free_full_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_full(locs)
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_free_full_segments_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_full_segments([(locs, 0)])
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_grouped_free_full_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_group_begin()
        allocator.free_full(locs)
        allocator.free_group_end()
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_forwards_swa_tail_allocation_to_logical_allocator(self):
        allocator = object.__new__(DeepSeekV4HiSparseTokenToKVPoolAllocator)
        logical_allocator = MagicMock(spec=["alloc_extend_swa_tail"])
        allocator.logical_attn_allocator = logical_allocator

        expected = torch.tensor([8, 9, 10], dtype=torch.int64)
        logical_allocator.alloc_extend_swa_tail.return_value = expected

        prefix_lens = torch.tensor([0], dtype=torch.int64)
        prefix_lens_cpu = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([512], dtype=torch.int64)
        seq_lens_cpu = torch.tensor([512], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        result = allocator.alloc_extend_swa_tail(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=512,
            swa_tail_len=128,
        )

        self.assertIs(result, expected)
        logical_allocator.alloc_extend_swa_tail.assert_called_once()
        _, kwargs = logical_allocator.alloc_extend_swa_tail.call_args
        self.assertIs(kwargs["prefix_lens"], prefix_lens)
        self.assertIs(kwargs["prefix_lens_cpu"], prefix_lens_cpu)
        self.assertIs(kwargs["seq_lens"], seq_lens)
        self.assertIs(kwargs["seq_lens_cpu"], seq_lens_cpu)
        self.assertIs(kwargs["last_loc"], last_loc)
        self.assertEqual(kwargs["extend_num_tokens"], 512)
        self.assertEqual(kwargs["swa_tail_len"], 128)

    def test_forwards_prealloc_reclaim_to_logical_allocator(self):
        """PD decode preallocation must not crash on the HiSparse composite."""
        allocator = object.__new__(DeepSeekV4HiSparseTokenToKVPoolAllocator)
        logical_allocator = MagicMock(spec=["reclaim_for_prealloc"])
        allocator.logical_attn_allocator = logical_allocator
        logical_allocator.reclaim_for_prealloc.return_value = None

        tree_cache = object()
        demand = KVDemand(512, {"swa": 256})
        self.assertIsNone(allocator.reclaim_for_prealloc(tree_cache, demand))
        logical_allocator.reclaim_for_prealloc.assert_called_once_with(
            tree_cache, demand
        )

        logical_allocator.reclaim_for_prealloc.return_value = "SWA eviction short"
        self.assertEqual(
            allocator.reclaim_for_prealloc(tree_cache, demand),
            "SWA eviction short",
        )

    def test_hisparse_budget_uses_full_logical_capacity_for_swa_tail(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        logical_allocator = SimpleNamespace(
            available_size=MagicMock(return_value=32),
            full_available_size=MagicMock(return_value=512),
        )
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            logical_attn_allocator=logical_allocator,
            storage=None,
            pools_share_memory=False,
        )
        queue.scheduler = SimpleNamespace(enable_hisparse=True, last_batch=None)
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 0
        queue._uses_swa_tail_prealloc = MagicMock(return_value=True)
        queue._need_space_for_single_req = MagicMock(return_value=0)
        queue._active_reserved_tokens = MagicMock(return_value=0)

        budget = queue._allocatable_token_budgets()

        self.assertEqual(budget, 512)
        logical_allocator.full_available_size.assert_called_once_with()
        logical_allocator.available_size.assert_not_called()

    def test_hisparse_prealloc_uses_swa_tail_for_direct_host_path(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        fill_len = 512
        sliding_window_size = 200
        # The window tail floors the window start to a page boundary:
        # floor_align(512 - 200, 256) = 256, so the tail is one whole page.
        swa_tail_len = 256
        kv_loc = torch.arange(512, 512 + fill_len, dtype=torch.int64)
        host_indices = torch.arange(1000, 1128, dtype=torch.int64)

        req = SimpleNamespace(
            rid="req-0",
            origin_input_ids=list(range(fill_len)),
            output_ids=[],
            kv=ReqKvInfo(),
        )

        class ReqToTokenPool:
            def __init__(self):
                self.writes = []

            def alloc(self, reqs):
                for item in reqs:
                    item.kv.req_pool_idx = 0
                return torch.tensor([0], dtype=torch.int64)

            def write(self, indices, values):
                self.writes.append((indices, values))

        req_to_token_pool = ReqToTokenPool()
        allocator = SimpleNamespace(
            state=None,
            storage=None,
            pools_share_memory=False,
            # The window pool, keeping the scheduler's window.
            window_pool_names=lambda: ("swa",),
            target_window_pool=lambda: "swa",
            get_kvcache=lambda: SimpleNamespace(request_window=None),
            device=torch.device("cpu"),
            page_size=256,
            available_size=MagicMock(return_value=fill_len),
            swa_available_size=MagicMock(return_value=swa_tail_len),
            alloc_extend_swa_tail=MagicMock(return_value=kv_loc),
            alloc_logical_only=MagicMock(return_value=kv_loc),
        )
        # The window pool keeps the scheduler's window.
        kv_storage_of(req_to_token_pool, allocator).bind_window_retention(
            sliding_window_size, None
        )
        regular_host_alloc = MagicMock(return_value=host_indices)
        coordinator = SimpleNamespace(
            mem_pool_host=SimpleNamespace(alloc_paged_token_slots=regular_host_alloc),
            req_to_host_pool=object(),
            req_to_host_pool_allocated_len=object(),
            host_token_len=MagicMock(side_effect=lambda token_len: token_len // 4),
        )
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.req_to_token_pool = req_to_token_pool
        queue.token_to_kv_pool_allocator = allocator
        queue.tree_cache = SimpleNamespace(
            evictable_size=MagicMock(return_value=0),
            protected_size=MagicMock(return_value=0),
            maybe_hand_to_session=lambda req: None,
        )
        queue.scheduler = SimpleNamespace(
            enable_hisparse=True,
            hisparse_coordinator=coordinator,
            server_args=SimpleNamespace(disaggregation_decode_enable_radix_cache=False),
            sliding_window_size=sliding_window_size,
        )
        queue._uses_swa_tail_prealloc = MagicMock(return_value=True)

        result = queue._pre_alloc(req)

        self.assertTrue(torch.equal(result, host_indices))
        allocator.alloc_extend_swa_tail.assert_called_once()
        allocator.alloc_logical_only.assert_not_called()
        _, kwargs = allocator.alloc_extend_swa_tail.call_args
        self.assertEqual(kwargs["extend_num_tokens"], fill_len)
        self.assertEqual(kwargs["swa_tail_len"], swa_tail_len)
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), fill_len - swa_tail_len)
        self.assertEqual(req.kv.kv_allocated_len, fill_len)
        self.assertEqual(req.kv.kv_committed_len, fill_len)
        self.assertEqual(req.extend_end, fill_len)
        self.assertEqual(len(req_to_token_pool.writes), 1)
        coordinator.host_token_len.assert_called_once_with(fill_len)
        regular_host_alloc.assert_called_once_with(
            coordinator.req_to_host_pool,
            coordinator.req_to_host_pool_allocated_len,
            req.kv.req_pool_idx,
            0,
            len(host_indices),
        )
        self.assertTrue(torch.equal(req_to_token_pool.writes[0][1], kv_loc))

        # C4 indexer/C128 use the logical allocator's full-page IDs. They do not
        # use either the independently allocated host pages or C4 sparse slots.
        np.testing.assert_array_equal(
            np.unique(kv_loc.numpy() // allocator.page_size),
            np.array([2, 3]),
        )

    def test_mooncake_uses_separate_host_and_device_page_indices(self):
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        manager = object.__new__(MooncakeKVManager)
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        writes = MagicMock(return_value=0)
        attach_mooncake_transport(
            manager,
            engine_writes(writes),
            kv=[1000, 2000, 3000],
            peer_kv=[10000, 20000, 30000],
        )

        with ThreadPoolExecutor(max_workers=1) as executor:
            ret = manager._send_kvcache_generic(
                mooncake_session_id="session",
                item_lens=[100, 100, 100],
                prefill_data_indices=np.array([1, 2], dtype=np.int32),
                dst_data_indices=np.array([7, 8], dtype=np.int32),
                executor=executor,
                dst_device_data_indices=np.array([21, 22], dtype=np.int32),
                dst_device_entries={1, 2},
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )

        self.assertEqual(ret, 0)
        writes.assert_called_once_with(
            "session",
            [
                (1100, 10700, 200),
                (2100, 22100, 200),
                (3100, 32100, 200),
            ],
        )

    def test_mooncake_derives_device_buffers_from_local_pp_layout(self):
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[1000, 2000, 3000],
            kv_item_lens=[100, 100, 100],
            kv_layer_ids=[],
            mla_compression_ratios=[4, 128, 4, 128],
            prefill_start_layer=0,
            prefill_end_layer=2,
        )
        manager._send_kvcache_generic = MagicMock(return_value=0)
        attach_mooncake_transport(
            manager,
            engine_writes(MagicMock(return_value=0)),
            kv=manager.kv_args.kv_data_ptrs,
            peer_kv=[10000, 20000, 30000],
        )
        executor = MagicMock()

        # send_kvcache reads the memory bag (the unified-memory envelope-layout
        # check), so the context has to be published. This is the non-unified
        # path -- pin that explicitly rather than leaning on the default.
        with get_context().override_server_args(enable_unified_memory=False):
            manager.send_kvcache(
                "session",
                np.array([1], dtype=np.int32),
                [10000, 20000, 30000],
                np.array([7], dtype=np.int32),
                executor,
                dst_device_kv_indices=np.array([21], dtype=np.int32),
            )

        kwargs = manager._send_kvcache_generic.call_args.kwargs
        self.assertEqual(kwargs["dst_device_entries"], {1, 2})

    def test_mooncake_transfer_metadata_carries_device_page_indices(self):
        from sglang.srt.disaggregation.mooncake.conn import TransferInfo

        host_pages = np.array([7, 8], dtype=np.int32)
        device_pages = np.array([21, 22], dtype=np.int32)
        info = TransferInfo.from_zmq(
            [
                b"9",
                b"127.0.0.1",
                b"12345",
                b"session",
                host_pages.tobytes(),
                b"0",
                b"",
                b"1",
                b"0",
                device_pages.tobytes(),
            ]
        )

        np.testing.assert_array_equal(info.dst_kv_indices, host_pages)
        np.testing.assert_array_equal(info.dst_device_kv_indices, device_pages)


class TestHiSparseRetraction(CustomTestCase):
    def test_retraction_rebootstraps_instead_of_host_backup(self):
        from sglang.srt.mem_cache.common import retraction_needs_rebootstrap

        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        self.assertTrue(retraction_needs_rebootstrap(allocator))


if __name__ == "__main__":
    unittest.main()
