"""Request-sharded DMA decode with rank-local pages and real TP collectives."""

from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsv4 import metadata_kernel
from sglang.kernels.ops.kvcache import dsv4_index_k_cache as copy_kernel
from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend as v4
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4 import decode_index_dma as dma
from sglang.srt.layers.attention.dsv4 import indexer as c4
from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="2-gpu-large")


def _cpu_copy(src, dst, ranges):
    for start, end in ranges.tolist():
        dst[start:end].copy_(src[start:end])


def _check_decode(rank, world, device, stack):
    # An uneven capture bucket exercises the padded gather. Each request owns
    # nine pages, at different physical addresses on each rank.
    bs, pages, layers, page, topk = 2 * world - 1, 9, 3, 64, 512
    num_pages = bs * pages + 1
    tokens = torch.arange(pages * page)
    table = 1 + ((torch.arange(bs) + rank) % bs)[:, None] * pages
    table = table + torch.arange(pages)
    native = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] in (
        9,
        10,
    )
    if device.type == "cpu":
        for module, name in (
            (copy_kernel, "_collect_index_pages"),
            (copy_kernel, "_load_index_pages"),
            (copy_kernel, "_copy_index_rows"),
            (metadata_kernel, "_init_compressed_attn_metadata_kernel"),
        ):
            stack.enter_context(
                patch.object(
                    module, name, InterpretedFunction(getattr(module, name).fn)
                )
            )
        stack.enter_context(
            patch.object(
                torch.cpu.Stream, "synchronize", lambda self: None, create=True
            )
        )
        stack.enter_context(
            patch.object(
                dma,
                "_dma_module",
                return_value=SimpleNamespace(copy_index_page_ranges=_cpu_copy),
            )
        )
    stack.enter_context(envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(not native))
    stack.enter_context(
        patch.object(c4, "get_platform", return_value=SimpleNamespace(is_sm120=False))
    )
    stack.enter_context(
        patch.object(v4, "_create_flashmla_metadata", return_value=None)
    )
    stack.enter_context(
        patch.object(v4, "create_paged_compressor_data", return_value=None)
    )

    hosts, views, originals = [], [], []
    for layer in range(layers):
        shape = (num_pages, page * 132)
        if device.type == "cuda":
            host, view = alloc_mapped_host_buffer(shape, torch.uint8, device)
        else:
            host = view = torch.empty(shape, dtype=torch.uint8)
        host.zero_()
        keys = host[:, : page * 128].view(c4.FP8_DTYPE).view(num_pages, page, 128)
        keys[..., 0] = 1
        keys[..., 1] = torch.where(torch.arange(page) % 2 == 0, 1, -1)
        # Distinct per-layer, per-request selections with a unique top-k cutoff.
        scales = (tokens + torch.arange(bs)[:, None] * 31 + layer * 71) % tokens.numel()
        scales = (scales.float() + 128) / 512
        scales[:, -1] = 0  # The compressor appends this row in the first live step.
        host[:, page * 128 :].view(torch.float32)[table.flatten()] = scales.view(
            -1, page
        )
        hosts.append(host)
        views.append((view,))
        originals.append(host.clone())
    cache = dma.DMADecodeIndexCache(views, page, hosts)
    dma_ranges, device_plans = [], []

    def track_ranges(submit):
        def record(src, dst, ranges, *args):
            dma_ranges.append(ranges)
            submit(src, dst, ranges, *args)

        return record

    gather = cache._load_pages

    def track_gather(src, dst, ids, count, *, enabled):
        device_plans.append((ids, count))
        gather(src, dst, ids, count, enabled=enabled)

    cache.copy_ranges = track_ranges(cache.copy_ranges)
    if cache._prefetch_ranges is not None:
        cache._prefetch_ranges = track_ranges(cache._prefetch_ranges)
    cache._load_pages = track_gather
    backend = object.__new__(v4.DeepseekV4AttnBackend)
    backend.present_ratios, backend.low_ratios = (4,), ()
    backend.has_c4, backend.has_c128 = True, False
    backend.page_size, backend.max_kv_len, backend.index_topk = 256, pages * 256, topk
    backend.enable_deepseek_v4_fp4_indexer = False
    backend._early_verify_metadata_ids = set()
    backend.cuda_int32_kwargs = dict(device=device, dtype=torch.int32)
    backend.dsa_topk_backend = (
        DSATopKBackend.SGL_KERNEL if native else DSATopKBackend.TORCH
    )
    backend.req_to_token = (
        (table[:, :, None] * 256 + torch.arange(256)).flatten(1).to(device)
    )
    backend.token_to_kv_pool = SimpleNamespace(
        offload_c4_indexer=True,
        c4_indexer_kv_pool=SimpleNamespace(decode_index=cache),
        sources_by_ratio={4: range(layers)},
        wait_layer_transfer=lambda layer: None,
        layer_mapping=[SimpleNamespace(compress_layer_id=i) for i in range(layers)],
        request_window=None,
        full_to_swa_index_mapping=torch.arange(num_pages * 256, device=device),
    )
    order = torch.arange(bs, device=device)
    lengths = torch.full((bs,), pages * 256, dtype=torch.int32, device=device)
    append_loc = torch.zeros_like(order)
    heads = 64 if native else 2
    q = torch.zeros(bs, heads, 128, device=device)
    # Alternate the preferred key group between rows and between TP shards.
    q[..., 0] = 1.125
    row_ids = torch.arange(bs, device=device)
    owners = row_ids // ((bs + world - 1) // world)
    q[..., 1] = torch.where((row_ids + owners) % 2 == 0, 1, -1)[:, None]
    q = q.to(c4.FP8_DTYPE)
    weights = torch.full((bs, heads, 1), 1 / heads, device=device)
    key = q[0, 0].view(torch.uint8)
    raw = torch.empty((bs, topk), dtype=torch.int32, device=device)
    swap_output = torch.empty_like(raw)
    logical = torch.empty((layers, bs, topk), dtype=torch.int32, device=device)
    physical = torch.empty_like(logical)

    def project_weights(x, skip_scale):
        expected = q[projection_rows()]
        assert (
            skip_scale
            and x.shape == expected.shape
            and x.data_ptr() == expected.data_ptr()
        )
        return weights[projection_rows()].squeeze(2).clone()

    def project_query(x, positions, projected_weights, quant):
        expected = q[projection_rows()]
        assert x.shape == expected.shape and x.data_ptr() == expected.data_ptr()
        pos = backend.forward_metadata.core_metadata.positions[projection_rows()]
        assert positions.data_ptr() == pos.data_ptr() and positions.shape == pos.shape
        assert quant is (full_quant if cached_quant else None)
        return x.clone(), projected_weights.unsqueeze(2)

    def compress(x, layer_id, **kwargs):
        assert x.shape == q.shape and x.data_ptr() == q.data_ptr()
        if overlap:
            joined[layer_id].copy_(side_outputs)
        (slot,) = cache.acquire(layer_id)
        p, k = append_loc // page, append_loc % page
        slot[:, : page * 128].view(num_pages, page, 128)[p, k] = key
        slot[:, page * 128 :].view(torch.float32)[p, k] = 8
        cache.back_up(layer_id, append_loc, fp4=False, preshuffle=False)

    def swap(layer_id, top_k_result, **kwargs):
        logical[layer_id].copy_(top_k_result)
        local_table = backend.forward_metadata.indexer_metadata.page_table
        offsets = top_k_result.clamp_min(0)
        slots = local_table.gather(1, offsets.long() // page) * page + offsets % page
        swap_output.copy_(torch.where(top_k_result >= 0, slots, -1))
        physical[layer_id].copy_(swap_output)
        return swap_output

    backend.forward_indexer_compressor = compress
    backend.hisparse_coordinator = SimpleNamespace(
        raw_indices_buffer=raw, swap_in_selected_pages=swap
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=order,
        positions=order,
        _forward_num_tokens=order.numel,
        spec_info=None,
        tbo_parent_token_range=None,
        attn_tp_sequence_sharded=False,
        out_cache_loc=None,
    )
    raw_meta = v4.DSV4RawDecodeMetadata(order, lengths, append_loc)
    full_quant = object()
    # TP sharding, local projection flag, stream overlap, cached packed input.
    modes = [
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, True, False, True),
    ]
    if device.type == "cuda":
        from sglang.srt.models.deepseek_v4 import MQALayer

        modes.extend(((True, False, True, False), (True, True, True, False)))
        streams = [torch.cuda.Stream(device) for _ in range(3)]
        # GPU writes on all three side streams must be visible before acquire
        # on capture and on each replay as the batch and append locations change.
        side_outputs = order.new_empty((3, bs))
        joined = order.new_empty((layers, 3, bs))
        backend.forward_core_compressor = lambda *args: side_outputs[1].copy_(lengths)

    def projection_rows():
        if project_locally and sharded and not cached_quant:
            return backend.forward_metadata.indexer_metadata.hisparse_shard.rows
        return slice(0, bs)

    def step():
        backend.forward_metadata = raw_meta
        backend.init_forward_metadata_in_graph(batch)
        for layer in range(layers):
            indexer = SimpleNamespace(
                layer_id=layer,
                use_fp4_indexer=False,
                compressor=None,
                alt_streams=None,
                supports_sharded_projections=True,
                compute_q=project_query,
                compute_weights=project_weights,
            )
            if overlap:
                attention = SimpleNamespace(
                    layer_id=layer,
                    fuse_wqa_wkv=False,
                    alt_streams=streams,
                    indexer=partial(c4.C4Indexer.forward, indexer),
                    compressor=object(),
                    _compute_q_a=lambda x, **kw: (x, x),
                    _compute_q_b=lambda *args: side_outputs[2].copy_(append_loc),
                    _compute_kv_to_cache=lambda *args, **kw: side_outputs[0].copy_(
                        order
                    ),
                )
                MQALayer._forward_prepare_multi_stream(
                    attention, q, order, batch, backend, overlap_dma_prepare=True
                )
            else:
                backend.forward_c4_indexer(
                    q,
                    q,
                    indexer,
                    batch,
                    q_lora_quant=full_quant if cached_quant else None,
                )

    def prepare_forward(live):
        rows = order[:live].cpu()
        cache.prepare_forward(
            frozenset((i, 1) for i in rows.tolist()),
            rows=rows,
            full_lengths=lengths[:live].cpu(),
            mapping_revision=0,
        )

    ref = []
    for sharded, project_locally, overlap, cached_quant in modes:
        with (
            envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD.override(sharded),
            envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD_Q.override(project_locally),
        ):
            for host, original in zip(hosts, originals, strict=True):
                host.copy_(original)
            cache.prepare_forward(None)
            order.copy_(torch.arange(bs, device=device))
            lengths.fill_(pages * 256)
            append_loc.zero_()
            step()  # Warm up all kernels and collectives before capture.
            shard = backend.forward_metadata.indexer_metadata.hisparse_shard
            assert (shard is not None) == sharded
            rows = shard.rows if sharded else slice(0, bs)
            run = step
            if device.type == "cuda":
                torch.cuda.synchronize()
                graph = bcg.BreakableCUDAGraph()
                with bcg.BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
                    step()
                assert len(graph._break_fns) == 2 + layers
                run = graph.replay

            for i, live in enumerate((bs, bs, bs, bs - 1)):
                if i == 0:
                    append_loc.copy_((table[:, -1] * page + page - 1).to(device))
                else:
                    append_loc.zero_()
                if i == 2:
                    order.copy_(
                        order.roll(2)
                    )  # Same owners and lengths, new shard membership.
                lengths[live:].fill_(1)  # The last rank can have only padding.
                prepare_forward(live)
                dma_ranges.clear()
                device_plans.clear()
                run()
                result = (logical.cpu().sort().values, physical.cpu().sort().values)
                if overlap:
                    expected = torch.stack((order, lengths, append_loc))
                    torch.testing.assert_close(joined, expected.expand_as(joined))
                expected_pages = table[
                    order.cpu()[rows.start : min(rows.stop, live)]
                ].flatten()
                # Read device plans only after replay so collecting the test
                # evidence cannot force an early switch from gather to DMA.
                copied_pages = [
                    p
                    for runs in dma_ranges
                    for a, b in runs.tolist()
                    for p in range(a, b)
                ]
                for ids, count in device_plans:
                    copied_pages.extend(ids[: count.item()].tolist())
                assert set(copied_pages) == set(expected_pages.tolist())
                if i == 1:
                    assert not device_plans
                    assert len(copied_pages) == layers * expected_pages.numel()
                # Every rank retained every new host row before ownership moved.
                for host in hosts:
                    assert torch.all(
                        host[:, page * 128 :].view(torch.float32)[table[:, -1], -1] == 8
                    )
                assert (result[0][:, :live] == tokens[-1]).any(dim=-1).all()
                assert (result[0][:, live:] == -1).all()
                if sharded:
                    for actual, expected in zip(result, ref[i], strict=True):
                        torch.testing.assert_close(actual, expected)
                else:
                    ref.append(result)


def _rank(rank, world, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    try:
        group = SimpleNamespace(
            world_size=world, all_gather_into_tensor=all_gather_single
        )
        with (
            ExitStack() as stack,
            get_parallel().override(
                attn_tp_size=world,
                attn_tp_rank=rank,
                attn_cp_size=1,
                attn_tp_group=group,
            ),
        ):
            _check_decode(rank, world, device, stack)
    finally:
        dist.destroy_process_group()


def test_dma_decode_tp4(tmp_path):
    mp.spawn(_rank, args=(4, str(tmp_path / "gloo"), "gloo"), nprocs=4)


def test_decode_shard_eligibility():
    backend = c4.C4IndexerBackendMixin()
    backend.enable_deepseek_v4_fp4_indexer = False
    backend.hisparse_coordinator = object()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        tbo_parent_token_range=None,
        attn_tp_sequence_sharded=False,
        positions=torch.arange(64),
        _forward_num_tokens=lambda: 64,
    )
    cache = SimpleNamespace(needs_eager_transfers=True)
    parallel = SimpleNamespace(
        attn_tp_size=4, attn_tp_rank=0, attn_cp_size=1, attn_tp_group=object()
    )

    def partition(rows=64):
        return backend._hisparse_decode_partition(batch, cache, rows)

    with patch.object(c4, "get_parallel", return_value=parallel):
        with envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD.override(False):
            assert partition() is None
        with envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD.override(True):
            assert partition().local_rows(64) == slice(0, 16)
            assert partition(63) is None
            with patch.object(batch, "_forward_num_tokens", return_value=1):
                assert partition(1) is None
            for obj, field, value in (
                (cache, "needs_eager_transfers", False),
                (backend, "enable_deepseek_v4_fp4_indexer", True),
                (parallel, "attn_tp_size", 1),
                (parallel, "attn_cp_size", 2),
                (batch, "attn_tp_sequence_sharded", True),
                (batch, "spec_info", object()),
                (batch, "tbo_parent_token_range", (0, 32)),
                (batch, "forward_mode", ForwardMode.EXTEND),
            ):
                with patch.object(obj, field, value):
                    assert partition() is None


def test_decode_projection_accepts_row_independent_linears():
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    def linear(method):
        layer = ReplicatedLinear.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(layer)
        layer.quant_method = method
        return layer

    indexer = c4.C4Indexer.__new__(c4.C4Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.wq_b = linear(Fp8LinearMethod.__new__(Fp8LinearMethod))
    indexer.weights_proj = linear(UnquantizedLinearMethod())
    assert indexer.supports_sharded_projections
    indexer.weights_proj.quant_method = object()
    assert not indexer.supports_sharded_projections
    indexer.weights_proj = torch.nn.Identity()
    assert not indexer.supports_sharded_projections


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or torch.version.hip is not None,
    reason="requires two NVIDIA GPUs",
)
def test_dma_decode_tp_breakable_replay(tmp_path):
    mp.spawn(_rank, args=(2, str(tmp_path / "nccl"), "nccl"), nprocs=2)
