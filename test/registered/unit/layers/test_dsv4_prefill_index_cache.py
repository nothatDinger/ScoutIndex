"""HiSparse C4 index keys stay in HBM across prefill chunks and survive on the host."""

import gc
import pickle
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsv4 import metadata_kernel
from sglang.kernels.ops.kvcache import dsv4_index_k_cache as copy_kernel
from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.layers.attention.dsv4 import decode_index_cache
from sglang.srt.layers.attention.dsv4.compressor_v2 import CompressorBackendMixin
from sglang.srt.layers.attention.dsv4.cpu_indexer import cpu_index_topk
from sglang.srt.layers.attention.dsv4.decode_index_cache import DecodeIndexCache
from sglang.srt.layers.attention.dsv4.indexer import FP8_DTYPE, C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.prefill_index_cache import request_index_caches
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")
register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.fixture(params=["cpu", "accelerator"])
def device(request):
    if request.param == "cpu":
        # Exercise the same strided copies and sentinel masks on CPU CI.
        with (
            patch.object(
                copy_kernel,
                "_copy_index_rows",
                InterpretedFunction(copy_kernel._copy_index_rows.fn),
            ),
            patch.object(
                copy_kernel,
                "_collect_index_pages",
                InterpretedFunction(copy_kernel._collect_index_pages.fn),
            ),
            patch.object(
                copy_kernel,
                "_load_index_pages",
                InterpretedFunction(copy_kernel._load_index_pages.fn),
            ),
            patch.object(
                metadata_kernel,
                "_init_compressed_attn_metadata_kernel",
                InterpretedFunction(
                    metadata_kernel._init_compressed_attn_metadata_kernel.fn
                ),
            ),
        ):
            yield torch.device("cpu")
        return
    for kind in ("cuda", "xpu"):
        module = getattr(torch, kind, None)
        if module is not None and module.is_available():
            yield torch.device(kind, module.current_device())
            return
    pytest.skip("requires a CUDA, ROCm or XPU accelerator")


class IndexFixture:
    page = 64
    layer = (1, 3)
    physical = [[7, 2, 11, 4, 8, 1], [9, 6, 12, 3, 10, 5]]

    def __init__(self, device, fp4=False, shuffle=False, split=False):
        self.device, self.fp4, self.shuffle = device, fp4, shuffle
        self.requests = [
            SimpleNamespace(kv=ReqKvInfo()),
            SimpleNamespace(kv=ReqKvInfo()),
        ]
        full_page = 4 * self.page
        self.req_to_token = (
            torch.tensor(self.physical, device=device)[:, :, None] * full_page
            + torch.arange(full_page, device=device)
        ).flatten(1)
        shapes = (
            [(13, 1, 4, self.page, 16), (13, 1, 4, self.page)]
            if split
            else [(13, self.page * (68 if fp4 else 132))]
        )
        host, mapped = [], []
        for shape in shapes:
            if device.type == "cpu":
                cpu = view = torch.zeros(shape, dtype=torch.uint8)
            else:
                from sglang.srt.mem_cache.pool_host.common import (
                    alloc_mapped_host_buffer,
                )

                cpu, view = alloc_mapped_host_buffer(shape, torch.uint8, device)
            host.append(cpu)
            mapped.append(view)
        if split:
            mapped[0] = mapped[0].view(torch.float4_e2m1fn_x2)
        self.host, self.mapped = tuple(host), tuple(mapped)

    def batch(self, ids, ends, extends, finals, *, padding=0, query_index=None):
        owners = request_index_caches([self.requests[i] for i in ids], finals)
        indices = torch.tensor(ids, device=self.device)
        locs, lengths = [], []
        for req, end, extend in zip(ids, ends, extends):
            pos = torch.arange(end - extend, end, device=self.device)
            lengths.append(pos + 1)
            locs.append(torch.where(pos % 4 == 3, self.req_to_token[req, pos] // 4, 0))
        locs.append(torch.zeros(padding, device=self.device, dtype=torch.int64))
        lengths.append(locs[-1])
        out_loc = torch.cat(locs)
        backend = C4IndexerBackendMixin()
        backend.req_to_token = self.req_to_token
        backend.token_to_kv_pool = SimpleNamespace(offload_c4_indexer=True)
        metadata = SimpleNamespace(
            compressed_page_size=self.page, page_table=self.req_to_token[:, ::256]
        )
        backend._prepare_prefill_index_cache(
            SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                hisparse_prefill_caches=owners,
                extend_is_final_cpu=finals,
            ),
            metadata,
            physical_out_loc=out_loc,
            seq_lens=ends,
            extend_lens=extends,
            req_pool_indices=indices,
            causal_seq_lens=torch.cat(lengths),
            query_index=query_index,
        )
        return metadata.prefill_index

    def views(self, buffers):
        return index_key_views(
            buffers[0].view(torch.uint8),
            buffers[1] if len(buffers) == 2 else None,
            self.page,
            self.fp4,
            self.shuffle,
        )

    def rows(self, buffers, slots):
        return [
            v[slots // self.page, slots % self.page // 16, slots % 16].cpu()
            for v in self.views(buffers)
        ]

    def write(self, buffers, slots, values):
        for view in self.views(buffers):
            cols = torch.arange(view[0, 0, 0].numel(), device=view.device)
            data = (values.to(view.device)[:, None] * 3 + cols) % 251 + 1
            view[slots // self.page, slots % self.page // 16, slots % 16] = (
                data.reshape(-1, *view.shape[3:]).to(view.dtype)
            )

    def append(self, batch):
        buffers = batch.begin_layer(self.layer, self.mapped)
        new = batch.out_loc > 0
        self.write(buffers, batch.out_loc[new], batch.host_out_loc[new])
        batch.publish(self.layer, self.mapped, fp4=self.fp4, preshuffle=self.shuffle)
        scoring = batch.take_for_scoring(self.layer)
        assert buffers is scoring
        batch.finish_layer(self.layer)
        if self.device.type != "cpu":
            # Only the scoring stream is synchronized, to check the backup join.
            torch.get_device_module(self.device).current_stream(
                self.device
            ).synchronize()
        return scoring


@pytest.mark.parametrize(
    "fp4,shuffle,split",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, False, True),
    ],
)
def test_chunked_prefill_two_copies_and_independent_eviction(
    device, fp4, shuffle, split
):
    f = IndexFixture(device, fp4, shuffle, split)
    a, b = f.requests
    first = f.batch([0], [1030], [1030], [False])
    gpu = f.append(first)
    assert gpu[0].data_ptr() != f.mapped[0].data_ptr()
    positive = first.out_loc > 0
    first_host = first.host_out_loc[positive].cpu()
    first_gpu = first.out_loc[positive]
    saved = f.rows(gpu, first_gpu)
    for cpu, dev in zip(f.rows(f.host, first_host), saved):
        torch.testing.assert_close(cpu, dev)

    # Poison one old host key. Reading it back for the next chunk would spoil
    # HBM history; backing up a whole shared page would overwrite it on CPU.
    f.write(f.host, first_host[-1:], torch.tensor([999]))
    poisoned = f.rows(f.host, first_host[-1:])
    second = f.batch([0], [1311], [281], [False])
    continued = f.append(second)
    assert continued[0].data_ptr() == gpu[0].data_ptr()
    for actual, expected in zip(f.rows(continued, first_gpu), saved):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(f.rows(f.host, first_host[-1:]), poisoned):
        torch.testing.assert_close(actual, expected)
    f.write(f.host, first_host[-1:], first_host[-1:])

    # B starts from a host-cached prefix, in the same forward as A's last chunk.
    b_prefix = torch.arange(64) + f.physical[1][0] * f.page
    f.write(f.host, b_prefix, b_prefix)
    batch = f.batch(
        [0, 1],
        [1317, 268],
        [6, 11],
        [True, False],
        padding=3,
        query_index=slice(1, None, 2),
    )
    assert a.kv.prefill_index_cache is None
    assert b.kv.prefill_index_cache is batch.caches[1]
    scoring = f.append(batch)
    assert batch.caches[0].layers == {}
    assert not batch.active_layers and not batch.backups
    assert batch.page_table[:, 0].tolist() == [1] * 3 + [batch.starts[1]] * 5 + [0] * 2
    for actual, expected in zip(f.rows(scoring, first_gpu), saved):
        torch.testing.assert_close(actual, expected)
    b_slots = torch.arange(64, device=device) + batch.starts[1] * f.page
    for actual, expected in zip(f.rows(scoring, b_slots), f.rows(f.host, b_prefix)):
        torch.testing.assert_close(actual, expected)
    retained = b.kv.prefill_index_cache.layers[f.layer][1]
    assert retained[0].size(0) == 1 + batch.pages[1]
    assert retained[0].data_ptr() != scoring[0].data_ptr()
    old = weakref.ref(scoring[0])
    del scoring
    gc.collect()
    assert old() is not None
    ForwardBatch.release_finished_prefill_index_pages(
        SimpleNamespace(
            hisparse_prefill_caches=batch.caches, extend_is_final_cpu=batch.finals
        )
    )
    assert old() is None

    # A final chunk that does not complete another group of four still scores
    # its retained prefix and releases the last request's pages.
    host_before = [buf.clone() for buf in f.host]
    last = f.batch([1], [270], [2], [True])
    scoring = f.append(last)
    assert b.kv.prefill_index_cache is None and last.caches[0].layers == {}
    assert scoring[0].data_ptr() == retained[0].data_ptr()
    assert last.caches[0].final_layers[0] is scoring
    for after, before in zip(f.host, host_before):
        torch.testing.assert_close(after, before)


def test_retract_and_request_row_reuse(device):
    f = IndexFixture(device)
    batch = f.batch([0], [256], [256], [False])
    gpu = f.append(batch)
    owner = batch.caches[0]
    assert pickle.loads(pickle.dumps(owner)).layers == {}
    old = weakref.ref(gpu[0])
    del gpu
    f.requests[0].kv.reset_for_retract()
    gc.collect()
    assert not owner.layers and old() is None
    next_req = f.batch([0], [3], [3], [True])
    assert next_req.caches[0] is not owner
    assert torch.count_nonzero(f.append(next_req)[0][0]) == 0


def test_all_layers_live_until_final_prefill_and_host_backups_can_be_scored(device):
    pools = [IndexFixture(device), IndexFixture(device)]
    refs = []
    for end, size, final in ((253, 253, False), (264, 11, True)):
        batch = pools[0].batch([0], [end], [size], [final])
        for index, pool in enumerate(pools):
            layer = (0, index)
            hbm = batch.begin_layer(layer, pool.mapped)
            slots = batch.out_loc[batch.out_loc > 0]
            row = (slots // pool.page, slots % pool.page // 16, slots % 16)
            logical = slots - pool.page
            keys, scales = pool.views(hbm)
            values = torch.zeros((len(slots), 8, 16), device=device)
            values[:, 0, 0] = 1
            keys[row] = values.to(FP8_DTYPE).view(torch.uint8)
            scales[row] = (logical + 1 if index == 0 else 66 - logical).float()[:, None]
            batch.publish(layer, pool.mapped, fp4=False, preshuffle=False)
            assert batch.take_for_scoring(layer) is hbm
            batch.finish_layer(layer)
            if final:
                refs.append(weakref.ref(hbm[0]))
            del keys, scales, hbm
    assert all(ref() is not None for ref in refs)
    ForwardBatch.release_finished_prefill_index_pages(
        SimpleNamespace(
            hisparse_prefill_caches=batch.caches, extend_is_final_cpu=[True]
        )
    )
    assert all(ref() is None for ref in refs)
    if device.type != "cpu":
        torch.get_device_module(device).current_stream(device).synchronize()
    q = torch.zeros(1, 1, 128)
    q[0, 0, 0] = 1
    for pool, expected in zip(pools, ([62, 63, 64, 65], [0, 1, 2, 3])):
        positions = cpu_index_topk(
            q.to(FP8_DTYPE),
            torch.ones(1, 1),
            (pool.host[0], None),
            torch.tensor([pool.physical[0]], dtype=torch.int32),
            [66],
            (1, 4),
            page_size=pool.page,
            fp8_dtype=FP8_DTYPE,
            preshuffle=False,
            weight_scale=1,
        )
        assert positions[0].sort().values.tolist() == expected


def test_compressor_appends_to_the_scoring_buffer_and_updates_host(device):
    f = IndexFixture(device)
    batch = f.batch([0], [12], [12], [True])
    compressor = Mock(is_in_indexer=True, ratio=4)
    backend = CompressorBackendMixin()
    backend.token_to_kv_pool = Mock(offload_c4_indexer=True, uniform_fp8=False)
    pool = backend.token_to_kv_pool
    pool.sources_by_ratio = {4: [3]}
    pool.layer_mapping = {3: SimpleNamespace(compress_layer_id=0)}
    staging = DecodeIndexCache([f.mapped], f.page)
    backend.token_to_kv_pool.get_index_k_page_size.return_value = f.page
    backend.token_to_kv_pool.get_index_k_with_scale_buffer.return_value = f.mapped[0]
    backend.enable_deepseek_v4_fp4_indexer = False
    backend.forward_metadata = SimpleNamespace(
        core_metadata=SimpleNamespace(c4_out_loc=batch.host_out_loc),
        indexer_metadata=SimpleNamespace(prefill_index=batch, decode_index=None),
    )

    def compress(**kwargs):
        dest = kwargs["out_loc"]
        mask = dest > 0
        f.write((kwargs["kv_cache"],), dest[mask], batch.host_out_loc[mask])

    backend._forward_compress_all_in_one = Mock(side_effect=compress)
    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
        backend.forward_indexer_compressor(
            torch.empty(0), SimpleNamespace(forward_mode=mode), 3, compressor
        )
        written = backend._forward_compress_all_in_one.call_args.kwargs
        if mode.is_decode():
            assert written["out_loc"] is batch.host_out_loc
            assert written["kv_cache"].data_ptr() == staging.buffers(0)[0].data_ptr()
            torch.get_device_module(device).synchronize()
            dest = batch.host_out_loc[batch.host_out_loc > 0]
            for actual, expected in zip(
                f.rows(f.host, dest.cpu()), f.rows(staging.buffers(0), dest)
            ):
                torch.testing.assert_close(actual, expected)
        else:
            layer = (id(backend.token_to_kv_pool), 3)
            scored = batch.take_for_scoring(layer)
            assert written["out_loc"] is batch.out_loc
            assert (
                written["kv_cache"].data_ptr()
                == scored[0].data_ptr()
                != f.mapped[0].data_ptr()
            )
            batch.finish_layer(layer)
            meta = backend.forward_metadata.indexer_metadata
            meta.prefill_index = None
            meta.decode_index = staging
            table = torch.tensor([[f.physical[0][0]]], device=device, dtype=torch.int32)
            # The write must restore rows to their canonical host addresses.
            f.mapped[0].view(torch.uint8).zero_()
            staging.start_step(pool, table, table.new_tensor([3]))


def test_tail_layer_writes_survive_three_steps_without_compression(device):
    layers = [IndexFixture(device) for _ in range(3)]
    staging = DecodeIndexCache([f.mapped for f in layers], 64)
    backend = CompressorBackendMixin()
    pool = Mock(offload_c4_indexer=True, uniform_fp8=False)
    pool.sources_by_ratio = {4: [1, 3, 5]}
    pool.layer_mapping = {
        layer_id: SimpleNamespace(compress_layer_id=i)
        for i, layer_id in enumerate(pool.sources_by_ratio[4])
    }
    pool.get_index_k_page_size.return_value = 64
    backend.token_to_kv_pool = pool
    backend.enable_deepseek_v4_fp4_indexer = False
    compressor = Mock(is_in_indexer=True, ratio=4)
    compressor.compute_kv_score.side_effect = lambda x, _: x
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    core = SimpleNamespace()
    backend.forward_metadata = SimpleNamespace(
        core_metadata=core,
        indexer_metadata=SimpleNamespace(prefill_index=None, decode_index=staging),
    )

    def store(kv_cache, out_loc, kv_score_input, **_):
        valid = out_loc > 0
        layers[0].write((kv_cache,), out_loc[valid], kv_score_input[valid])

    backend._forward_compress_all_in_one = store
    table = torch.tensor([[7]], device=device, dtype=torch.int32)
    for length in (4, 5, 6, 7):
        seq = table.new_tensor([length])
        locs = table.new_tensor([7 * 256 + length - 1])
        core.c4_out_loc = metadata_kernel.init_compression_metadata(
            seq, seq - 1, locs, compute_page_indices=False
        )[0]
        staging.start_step(pool, table, seq, lengths_in_full_tokens=True)
        for i, layer_id in enumerate(pool.sources_by_ratio[4]):
            backend.forward_indexer_compressor(
                seq + layer_id, batch, layer_id, compressor
            )
            staging.release(pool, i)

    if device.type != "cpu":
        torch.get_device_module(device).current_stream(device).synchronize()
    for f, layer_id in zip(layers, pool.sources_by_ratio[4]):
        expected = tuple(torch.zeros_like(b) for b in f.host)
        f.write(expected, torch.tensor([7 * 64]), torch.tensor([4 + layer_id]))
        for actual, want in zip(f.host, expected):
            torch.testing.assert_close(actual, want)


def test_prefill_reusing_physical_page_is_visible_to_next_decode(device):
    f = IndexFixture(device)
    staging = DecodeIndexCache([f.mapped], f.page)
    pool = SimpleNamespace(sources_by_ratio={4: [3]}, wait_layer_transfer=Mock())
    table = torch.tensor([[f.physical[0][0]]], device=device, dtype=torch.int32)
    lengths = table.new_tensor([5])
    owners = frozenset({(1, 7)})
    staging.prepare_forward(owners)
    staging.start_step(pool, table, lengths, lengths_in_full_tokens=True)
    staging.acquire(0)  # Old request's page contains zeros.
    staging.release(pool, 0)
    staging.finish_layer(0)

    module = torch.get_device_module(device)
    forward = module.current_stream(device)
    staging.prepare_forward(None)  # An intervening eager prefill breaks the chain.
    producer = module.Stream()
    producer.wait_stream(forward)
    with module.stream(producer):
        batch = f.batch([0], [4], [4], [True])
        mirror = batch.begin_layer(f.layer, f.mapped)
        f.write(mirror, batch.out_loc[-1:], batch.host_out_loc[-1:])
        batch.publish(f.layer, f.mapped, fp4=False, preshuffle=False)
        batch.take_for_scoring(f.layer)
        batch.finish_layer(f.layer)  # Joins the actual backup event on this stream.
    forward.wait_stream(producer)  # MQALayer's join of the indexer stream.
    staging.prepare_forward(owners)
    staging.start_step(pool, table, lengths, lengths_in_full_tokens=True)
    actual = f.rows(staging.acquire(0), batch.host_out_loc[-1:])
    staging.release(pool, 0)
    staging.finish_layer(0)
    expected = tuple(torch.zeros_like(b) for b in f.host)
    loc = torch.tensor([f.physical[0][0] * f.page])
    f.write(expected, loc, loc)
    for got, want in zip(actual, f.rows(expected, loc)):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_penultimate_prefetch_and_first_layer_misses(device, depth):
    layers = [IndexFixture(device) for _ in range(depth)]
    pool = SimpleNamespace(
        sources_by_ratio={4: list(range(depth))}, wait_layer_transfer=Mock()
    )
    cache = DecodeIndexCache([f.mapped for f in layers], 64)
    table = torch.tensor([[7, 2], [7, 3]], device=device, dtype=torch.int32)
    lengths = table.new_tensor([259, 4])
    owners = frozenset({(1, 7), (2, 9)})
    for i, f in enumerate(layers):
        f.mapped[0][7].fill_(10 + i)
        f.mapped[0][2].fill_(20 + i)

    def step(owners, *, append=False):
        cache.prepare_forward(owners)
        cache.start_step(pool, table, lengths, lengths_in_full_tokens=True)
        observations = []
        with (
            patch.object(cache, "_load_host", wraps=cache._load_host) as load_host,
            patch.object(
                decode_index_cache,
                "load_index_pages",
                wraps=copy_kernel.load_index_pages,
            ) as copy_device,
        ):
            for i, f in enumerate(layers):
                slot = cache.acquire(i)
                observations.append(slot[0][[7, 2], 0].clone())
                if i == 0 and append:
                    loc = table.new_tensor([7 * 64])
                    f.write(slot, loc, table.new_tensor([17]))
                    cache.back_up(i, loc, fp4=False, preshuffle=False)
                load_host.reset_mock()
                copy_device.reset_mock()
                cache.release(pool, i)
                copy_device.assert_not_called()
                if depth > 2 and i == cache.tail_layer:
                    source_layer, dst = load_host.call_args.args
                    assert source_layer == 0 and dst is cache.slots[0]
                    assert load_host.call_args.kwargs["enabled"] is cache.track_step
                cache.finish_layer(i)
        missing = cache.missing_pages[: cache.missing_count.item()].tolist()
        return sorted(missing), torch.stack(observations).cpu().tolist()

    missing, seen = step(owners, append=True)
    assert missing == [7]
    assert [row[0] for row in seen] == [10 + i for i in range(depth)]
    # Both requests share page 7. One first exposes page 2 at length 260.
    lengths[0] = 260
    missing, seen = step(owners)
    assert missing == [2]
    assert seen[0] == [17 * 3 + 1, 20]
    assert seen[1:] == [[10 + i, 20 + i] for i in range(1, depth)]
    lengths.add_(1)
    assert step(owners)[0] == []

    # Same slots and physical pages, but a new allocation generation owns row 1.
    layers[0].mapped[0][7].fill_(91)
    owners = frozenset({(1, 8), (2, 9)})
    missing, seen = step(owners)
    assert missing == [2, 7] and seen[0] == [91, 20]

    if depth > 2:
        # A partial forward that misses the tail release cannot publish a hit.
        cache.prepare_forward(owners)
        cache.start_step(pool, table, lengths, lengths_in_full_tokens=True)
        for i in range(depth):
            cache.acquire(i)
            if i != cache.tail_layer:
                cache.release(pool, i)
            cache.finish_layer(i)
        assert step(owners)[0] == [2, 7]


@pytest.mark.parametrize(
    "fp4,shuffle,split",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, False, True),
    ],
)
def test_decode_stages_only_live_pages_and_reuses_two_slots(
    device, fp4, shuffle, split
):
    layers = [IndexFixture(device, fp4, shuffle, split) for _ in range(5)]
    global_ids = [2, 5, 6, 8, 11]
    pool = SimpleNamespace(sources_by_ratio={4: global_ids}, wait_layer_transfer=Mock())
    staging = DecodeIndexCache([f.mapped for f in layers], 64)
    assert len(staging.slots) == 2
    table = torch.tensor(
        [[7, 2, -1], [7, 12, 10], [4, -1, -1]], dtype=torch.int32, device=device
    )
    lengths = table.new_tensor([260, 259, 3])
    # Page 7 is shared. The tail of each row can contain valid but unrelated
    # page IDs. Only pages 2 and 7 may transfer this step.
    for i, f in enumerate(layers):
        for buf in f.mapped:
            buf.view(torch.uint8).fill_(i + 1)
    owners = frozenset({(1, 2), (2, 4), (3, 1)})
    staging.prepare_forward(owners)
    staging.start_step(pool, table, lengths, lengths_in_full_tokens=True)
    assert pool.wait_layer_transfer.call_args_list == [call(2), call(5)]

    loc = table.new_tensor([2 * 64, 0])
    observations = []
    for layer, f in enumerate(layers):
        slot = staging.acquire(layer)
        assert slot is staging.slots[layer % 2]
        observations.append([buf.view(torch.uint8)[[2, 7, 12]].clone() for buf in slot])
        f.write(slot, loc[:1], loc[:1] + layer)
        staging.back_up(layer, loc, fp4=fp4, preshuffle=shuffle)
        staging.release(pool, layer)
        staging.finish_layer(layer)
    assert pool.wait_layer_transfer.call_args_list == [call(i) for i in global_ids]
    torch.get_device_module(device).synchronize()
    assert sorted(staging.pages[: staging.count.item()].tolist()) == [2, 7]
    for layer, (f, parts) in enumerate(zip(layers, observations)):
        for observed, host in zip(parts, f.host):
            assert torch.all(observed[:2] == layer + 1)
            assert torch.all(observed[2] == 0)
            assert torch.all(host[0] == layer + 1)
            assert torch.all(host[7] == layer + 1)
        # Compare the entire page, including untouched rows and adjacent scales.
        ref = tuple(torch.full_like(buf, layer + 1) for buf in f.host)
        f.write(ref, loc[:1].cpu(), loc[:1].cpu() + layer)
        for actual, expected in zip(f.host, ref):
            torch.testing.assert_close(actual, expected)

    # The odd stage has already copied both packed payload and scales into slot zero.
    staging.prepare_forward(owners)
    staging.start_step(pool, table, lengths, lengths_in_full_tokens=True)
    for layer, f in enumerate(layers):
        slot = staging.acquire(layer)
        for got, want in zip(slot, f.mapped, strict=True):
            torch.testing.assert_close(
                got.view(torch.uint8)[[2, 7]], want.view(torch.uint8)[[2, 7]]
            )
        staging.release(pool, layer)
        staging.finish_layer(layer)
    assert staging.missing_count.item() == 0

    # A new batch reuses physical page 12 and sees its own live host contents.
    table[0, 0] = 12
    lengths.copy_(lengths.new_tensor([4, 0, 0]))
    staging.prepare_forward(frozenset({(1, 3)}))
    staging.start_step(pool, table, lengths, lengths_in_full_tokens=True)
    for layer, f in enumerate(layers):
        slot = staging.acquire(layer)
        assert torch.all(slot[0][12].view(torch.uint8) == layer + 1)
        staging.release(pool, layer)
        staging.finish_layer(layer)
    assert staging.count.item() == 1


def test_prefill_async_double_buffered_prefix_restore_and_selective_decode_invalidation(
    device,
):
    from sglang.srt.layers.attention.dsv4.prefill_index_cache import (
        PREFILL_PREFETCH_WINDOW,
    )
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4LayerItem

    layers = [IndexFixture(device) for _ in range(4)]
    prefix_slots = torch.arange(64) + layers[0].physical[0][0] * layers[0].page
    for idx, f in enumerate(layers):
        f.write(f.host, prefix_slots, prefix_slots + idx * 11)

    staging = DecodeIndexCache([f.mapped for f in layers], layers[0].page)
    # Mark page 7 (physical[0][0]), page 2 (physical[0][1]), and unrelated page 9 warm.
    staging.warm_pages[[2, 7, 9]] = 1

    c4_pool = SimpleNamespace(
        uses_aiter_fp4_layout=False,
        decode_index=staging,
        get_index_k_with_scale_buffer=lambda local_id: layers[local_id].mapped[0],
    )
    global_ids = [1, 3, 5, 7]
    layer_mapping = {
        gid: DeepSeekV4LayerItem(4, idx) for idx, gid in enumerate(global_ids)
    }
    pool = SimpleNamespace(
        offload_c4_indexer=True,
        c4_indexer_kv_pool=c4_pool,
        sources_by_ratio={4: global_ids},
        layer_mapping=layer_mapping,
        layer_transfer_counter=SimpleNamespace(consumer_index=-1),
    )

    req = SimpleNamespace(kv=ReqKvInfo())
    owners = request_index_caches([req], [False])
    # Request starts with a 256-token matched prefix (page 7) and extends by 12 tokens (into page 2).
    end, extend = 268, 12
    pos = torch.arange(end - extend, end, device=device)
    out_loc = torch.where(pos % 4 == 3, layers[0].req_to_token[0, pos] // 4, 0)
    backend = C4IndexerBackendMixin()
    backend.req_to_token = layers[0].req_to_token
    backend.token_to_kv_pool = pool
    metadata = SimpleNamespace(
        compressed_page_size=layers[0].page,
        page_table=layers[0].req_to_token[:1, ::256],
    )
    backend._prepare_prefill_index_cache(
        SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            hisparse_prefill_caches=owners,
            extend_is_final_cpu=[False],
        ),
        metadata,
        physical_out_loc=out_loc,
        seq_lens=[end],
        extend_lens=[extend],
        req_pool_indices=torch.tensor([0], device=device),
        causal_seq_lens=pos + 1,
    )
    batch = metadata.prefill_index
    # Exactly 2 layers prefetched upfront; remaining 2 layers stay queued.
    assert len(batch._prefetched_buffers) == PREFILL_PREFETCH_WINDOW
    assert [gid for (_, gid) in batch._prefetched_buffers] == global_ids[:2]
    assert len(batch._prefetch_queue) == 2

    for idx, (gid, f) in enumerate(zip(global_ids, layers)):
        key = (id(pool), gid)
        buffers = batch.begin_layer(key, f.mapped)
        # Rolling window keeps up to 2 future layers staged as each layer begins.
        expected_prefetched = min(PREFILL_PREFETCH_WINDOW, len(global_ids) - idx - 1)
        assert len(batch._prefetched_buffers) == expected_prefetched
        restored_slots = torch.arange(64, device=device) + batch.starts[0] * f.page
        for actual, want in zip(
            f.rows(buffers, restored_slots), f.rows(f.host, prefix_slots)
        ):
            torch.testing.assert_close(actual, want)
        new = batch.out_loc > 0
        f.write(buffers, batch.out_loc[new], batch.host_out_loc[new] + idx)
        batch.publish(key, f.mapped, fp4=False, preshuffle=False)
        batch.take_for_scoring(key)
        batch.finish_layer(key)

    # Publishing new keys on page 2 invalidates page 2 in decode_index, while
    # leaving unrelated warm decode pages (7 and 9) intact!
    assert staging.warm_pages[2].item() == 0
    assert staging.warm_pages[7].item() == 1
    assert staging.warm_pages[9].item() == 1

    # Continuing chunk 2 already owns matching HBM buffers, so prime_layers is a no-op.
    owners2 = request_index_caches([req], [True])
    pos2 = torch.arange(end, end + 8, device=device)
    out_loc2 = torch.where(pos2 % 4 == 3, layers[0].req_to_token[0, pos2] // 4, 0)
    backend._prepare_prefill_index_cache(
        SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            hisparse_prefill_caches=owners2,
            extend_is_final_cpu=[True],
        ),
        metadata,
        physical_out_loc=out_loc2,
        seq_lens=[end + 8],
        extend_lens=[8],
        req_pool_indices=torch.tensor([0], device=device),
        causal_seq_lens=pos2 + 1,
    )
    assert len(metadata.prefill_index._prefetched_buffers) == 0
    assert len(metadata.prefill_index._prefetch_queue) == 0
