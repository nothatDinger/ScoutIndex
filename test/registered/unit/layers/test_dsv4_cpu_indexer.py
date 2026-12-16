import unittest
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.kvcache import dsv4_index_k_cache as copy_kernel
from sglang.kernels.ops.kvcache import hisparse as hisparse_kernel
from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.arg_groups.deepseek_v4_hook import apply_deepseek_v4_defaults
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import (
    get_dsv4_index_h2d_backend,
    supports_dsv4_indexer_offload,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4 import decode_index_dma
from sglang.srt.layers.attention.dsv4 import indexer as c4
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    _cpu_kernel,
    _CPUIndexQuery,
    _dequantize_query,
    _value_table,
    cpu_index_topk,
)
from sglang.srt.layers.attention.dsv4.decode_index_cache import DecodeIndexCache
from sglang.srt.layers.attention.dsv4.indexer import FP8_DTYPE, C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4LayerItem,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


class TestC4CPUIndexer(unittest.TestCase):
    def test_graph_resolution_for_hisparse_flash(self):
        arch = "DeepseekV4ForCausalLM"
        for (
            device,
            hisparse,
            hidden_size,
            pause_graph,
            disable_offload,
            requested,
            expected,
        ) in (
            ("cuda", True, 4096, False, False, Backend.FULL, Backend.FULL),
            ("cuda", True, 4096, True, False, Backend.FULL, Backend.FULL),
            ("cuda", True, 4096, False, False, Backend.BREAKABLE, Backend.BREAKABLE),
            ("cuda", True, 4096, False, False, Backend.DISABLED, Backend.DISABLED),
            ("cuda", True, 4096, False, True, Backend.FULL, Backend.FULL),
            ("cuda", False, 4096, False, False, Backend.FULL, Backend.FULL),
            ("cuda", True, 7168, False, False, Backend.FULL, Backend.FULL),
            ("xpu", True, 4096, False, False, Backend.FULL, Backend.FULL),
            ("xpu", True, 4096, True, False, Backend.FULL, Backend.FULL),
        ):
            hf = SimpleNamespace(
                architectures=[arch], model_type="deepseek_v4", hidden_size=hidden_size
            )
            cfg = SimpleNamespace(
                _model_config=SimpleNamespace(hf_config=hf),
                device=device,
                enable_hisparse=hisparse,
                enable_memory_saver=True,
                engram_config=None,
                cuda_graph_config=CudaGraphConfig.from_dict(
                    {
                        "decode": {"backend": requested, "bs": [1, 4]},
                        "prefill": {"backend": Backend.BREAKABLE, "bs": [512]},
                    }
                ),
                kv_cache_dtype="fp8_e4m3",
                dsv4_attn_backend="flashmla",
                max_running_requests=32,
                speculative_algorithm=None,
            )
            with (
                self.subTest(
                    device=device,
                    hisparse=hisparse,
                    hidden_size=hidden_size,
                    pause_graph=pause_graph,
                    disable_offload=disable_offload,
                    requested=requested,
                ),
                envs.SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD.override(disable_offload),
                envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
                envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.override(pause_graph),
            ):
                if device == "cuda" and torch.version.hip is None:
                    with envs.SGLANG_DSV4_C4_INDEX_H2D_BACKEND.override("dma"):
                        dma_cfg = deepcopy(cfg)
                        apply_deepseek_v4_defaults(dma_cfg, arch)
                        dma_backend = resolved_view(
                            dma_cfg
                        ).cuda_graph_config.decode.backend
                        self.assertEqual(
                            dma_backend,
                            Backend.BREAKABLE
                            if hisparse
                            and hidden_size == 4096
                            and not disable_offload
                            and requested == Backend.FULL
                            else requested,
                        )
                apply_deepseek_v4_defaults(cfg, arch)
                resolved = resolved_view(cfg).cuda_graph_config
                self.assertEqual(resolved.decode.backend, expected)
                self.assertEqual(resolved.decode.bs, [1, 4])
                self.assertEqual(
                    resolved.prefill.backend,
                    Backend.DISABLED
                    if hisparse and hidden_size == 4096 and not disable_offload
                    else Backend.BREAKABLE,
                )
                self.assertEqual(resolved.prefill.bs, [512])

    def test_flash_model_gate(self):
        config = dict(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            hidden_size=4096,
        )
        with envs.SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD.override(False):
            self.assertTrue(supports_dsv4_indexer_offload(config, "cuda:1"))
            self.assertTrue(supports_dsv4_indexer_offload(config, "xpu"))
            self.assertFalse(supports_dsv4_indexer_offload(config, "npu"))
            self.assertFalse(
                supports_dsv4_indexer_offload(dict(config, hidden_size=7168), "cuda")
            )
            self.assertFalse(
                supports_dsv4_indexer_offload(
                    dict(config, model_type="deepseek_v41"), "cuda"
                )
            )
        with envs.SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD.override(True):
            self.assertFalse(supports_dsv4_indexer_offload(config, "cuda:1"))

    def test_fp8_paged_scores_and_topk(self):
        torch.manual_seed(37)
        lengths = [133, 0, 11, 13, 4]
        topk = 11
        table = torch.tensor(
            [[3, 1, 2], [-1] * 3, [2, -1, -1], [1, -1, -1], [0, -1, -1]],
            dtype=torch.int32,
        )
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            q = torch.randn(5, 7, 128).to(dtype)
            k = torch.randn(4, 64, 128).to(dtype)
            scales = torch.rand(4, 64, 1) + 0.1
            weights = torch.randn(5, 7)
            for preshuffle in (False, True):
                with self.subTest(dtype=dtype, preshuffle=preshuffle):
                    payload = k.view(torch.uint8)
                    if preshuffle:
                        payload = payload.reshape(4, 4, 16, 8, 16).transpose(2, 3)
                    fused = torch.cat(
                        (
                            payload.reshape(4, -1),
                            scales.view(torch.uint8).reshape(4, -1),
                        ),
                        dim=1,
                    )
                    result = cpu_index_topk(
                        q,
                        weights,
                        (fused, None),
                        table,
                        lengths,
                        (6, topk),
                        page_size=64,
                        fp8_dtype=dtype,
                        preshuffle=preshuffle,
                        weight_scale=1,
                    )
                    keys, sf = index_key_views(fused, None, 64, False, preshuffle)
                    for row, length in enumerate(lengths):
                        if length <= topk:
                            self.assertEqual(
                                result[row].tolist(),
                                list(range(length)) + [-1] * (topk - length),
                            )
                            continue
                        ids = table[row, : (length + 63) // 64].long()
                        dense = k.float()[ids].flatten(0, 1)[:length]
                        ref = (
                            (dense @ q[row].float().T).relu() @ weights[row]
                        ) * scales[ids].flatten()[:length]
                        logits = _cpu_kernel().fp8_scores(
                            q[row].float(),
                            weights[row],
                            keys,
                            sf,
                            table[row],
                            length,
                            _value_table(dtype),
                        )
                        torch.testing.assert_close(logits, ref, atol=2e-4, rtol=1e-5)
                        self.assertEqual(
                            set(result[row].tolist()),
                            set(ref.topk(topk).indices.tolist()),
                        )
                    self.assertTrue(result[-1].eq(-1).all())

    def test_fp4_packed_and_split_layouts(self):
        torch.manual_seed(83)
        heads = 32
        # Construct the logical operands first, then write the cache and Q ABI.
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )

        def operands(shape):
            nibbles = torch.randint(16, (*shape, 128), dtype=torch.uint8)
            exp = torch.randint(124, 130, (*shape, 4), dtype=torch.uint8)
            dense = lut[nibbles.long()] * (2.0 ** (exp.int() - 127)).repeat_interleave(
                32, dim=-1
            )
            return nibbles[..., ::2] | (nibbles[..., 1::2] << 4), exp, dense

        k, kexp, kd = operands((3, 64))
        q, qexp, qd = operands((1, heads))
        w = torch.randn(1, heads)
        table = torch.tensor([[2, 0]], dtype=torch.int32)
        length = 107
        ref = (
            (kd[table[0].long()].reshape(-1, 128)[:length] @ qd[0].T).relu() @ w[0]
        ) * 0.125
        for split in (False, True):
            with self.subTest(split=split):
                if split:
                    payload = (
                        k.view(3, 64, 4, 16).transpose(1, 2).contiguous().unsqueeze(1)
                    )
                    scales = torch.empty(3, 1, 4, 64, dtype=torch.uint8)
                    slots = torch.arange(64)
                    scales[:, 0, :, (slots % 16) * 4 + slots // 16] = kexp.transpose(
                        1, 2
                    )
                    scale_q = torch.zeros(1, 1, 4, 16, 4, dtype=torch.uint8)
                    scale_q[:, 0, :, :, : heads // 16] = qexp.reshape(
                        1, heads // 16, 16, 4
                    ).permute(0, 3, 2, 1)
                else:
                    payload = torch.cat((k.flatten(1), kexp.flatten(1)), dim=1)
                    scales = None
                    scale_q = qexp.view(torch.int32).squeeze(-1)
                torch.testing.assert_close(
                    _dequantize_query((q, scale_q), FP8_DTYPE, split), qd
                )
                keys, sf = index_key_views(payload, scales, 64, True, False)
                logits = _cpu_kernel().fp4_scores(
                    qd[0], w[0] * 0.125, keys, sf, table[0], length, _value_table(None)
                )
                torch.testing.assert_close(logits, ref, atol=1e-4, rtol=2e-5)
                result = cpu_index_topk(
                    (q, scale_q),
                    w if split else w * 0.125,
                    (payload, scales),
                    table,
                    [length],
                    (1, 17),
                    page_size=64,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=0.125,
                )
                self.assertEqual(
                    set(result[0].tolist()), set(ref.topk(17).indices.tolist())
                )
                pending = _CPUIndexQuery(
                    (q, scale_q),
                    w if split else w * 0.125,
                    (payload, scales),
                    [length],
                    (1, 17),
                )
                writer = Mock()
                writer.query.return_value = False
                overlapped = pending.topk(
                    table,
                    page_size=64,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=0.125,
                    stable_lengths=[64],
                    writes_done=writer,
                )
                writer.synchronize.assert_called_once()
                torch.testing.assert_close(overlapped, result)

    def test_scores_history_before_new_host_keys_are_visible(self):
        # Page 1 is being written. It is a suffix of the first request and a
        # shared prefix of the fourth. The second and third requests are stable.
        table = torch.tensor(
            [[2, 1, 3], [2, 3, -1], [2, -1, -1], [1, 2, -1], [-1] * 3],
            dtype=torch.int32,
        )
        lengths = torch.tensor([130, 70, 64, 88, 0], dtype=torch.int32)
        scorer = CPUDecodeIndexer(64)
        scorer.prepare(table, lengths, torch.tensor([67]))
        self.assertEqual(scorer.stable_lengths, [64, 70, 64, 0, 0])
        fused = torch.zeros(4, 64 * 132, dtype=torch.uint8)
        keys = fused[:, : 64 * 128].view(FP8_DTYPE).reshape(4, 64, 128)
        fused[:, 64 * 128 :].view(torch.float32).fill_(1)
        keys[2, 11, 0], keys[3, 2, 0] = 5, 7
        q = torch.zeros(5, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(5, 1)
        pending = _CPUIndexQuery(q, weights, (fused, None), scorer.lengths, (5, 1))
        pending.query_ready = Mock()
        pending.query_ready.synchronize.side_effect = lambda: q[..., 0].fill_(1)
        history_pages = []
        writer = Mock()
        writer.query.return_value = False

        def publish_key():
            self.assertEqual(history_pages, [[2], [2, 3], [2]])
            keys[1, 3, 0] = 20

        writer.synchronize.side_effect = publish_key
        native_score = _cpu_kernel().fp8_scores

        def score(q, w, k, s, pages, length, values, num_threads):
            if not writer.synchronize.called:
                visible = pages[: (length + 63) // 64].tolist()
                self.assertNotIn(1, visible)
                history_pages.append(visible)
            return native_score(q, w, k, s, pages, length, values, num_threads)

        with patch(
            "sglang.srt.layers.attention.dsv4.cpu_indexer._cpu_kernel",
            return_value=SimpleNamespace(fp8_scores=score),
        ):
            result = pending.topk(
                table,
                page_size=64,
                fp8_dtype=FP8_DTYPE,
                preshuffle=False,
                weight_scale=1,
                stable_lengths=scorer.stable_lengths,
                writes_done=writer,
            )
        writer.synchronize.assert_called_once()
        pending.query_ready.synchronize.assert_called_once()
        self.assertEqual(result[:, 0].tolist(), [67, 66, 11, 3, -1])

    def test_offloaded_pool_uses_host_storage_for_every_cache_view(self):
        def allocate(shape, dtype, device):
            self.assertEqual(device, "cuda")
            host = torch.empty(shape, dtype=dtype, device="cpu")
            return host, host.view_as(host)

        for fp4, split in ((False, False), (True, False), (True, True)):
            with (
                self.subTest(fp4=fp4, split=split),
                patch("sglang.srt.mem_cache.deepseek_v4_memory_pool._is_hip", split),
                patch(
                    "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                    side_effect=allocate,
                ) as alloc,
            ):
                pool = DeepSeekV4IndexerPool(
                    256,
                    64,
                    torch.uint8,
                    128,
                    2,
                    "cuda",
                    False,
                    use_fp4_indexer=fp4,
                    offload_to_cpu=True,
                )
                self.assertEqual(alloc.call_count, 4 if split else 2)
                for layer in range(2):
                    host, host_scales = pool.get_host_buffers(layer)
                    if split:
                        keys = pool.get_index_k_fp4_payload_buffer(layer)
                        scales = pool.get_index_k_fp4_scale_buffer(layer)
                        self.assertEqual(scales.data_ptr(), host_scales.data_ptr())
                    else:
                        keys = pool.get_index_k_with_scale_buffer(layer)
                        self.assertIsNone(host_scales)
                    self.assertEqual(keys.data_ptr(), host.data_ptr())

    def test_decode_swaps_logical_indices_for_the_local_csa_layer(self):
        table = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32)
        lengths = torch.tensor([65, 2], dtype=torch.int32)
        with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
            meta = PagedIndexerMetadata(256, 64, table, lengths, False)
        # A low logits budget can split decode scoring across two kernel launches.
        meta.deep_gemm_metadata = [None, None]
        meta.rows_per_chunk = 1
        fused = torch.zeros(3, 64 * 132, dtype=torch.uint8)
        keys = fused[:, : 64 * 128].view(FP8_DTYPE).view(3, 64, 128)
        fused[:, 64 * 128 :].view(torch.float32).fill_(1)
        q = torch.zeros(2, 1, 128).to(FP8_DTYPE)
        q[..., 0] = 1
        keys[2, 3, 0] = 1
        keys[0, 0, 0] = 2
        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool.wait_layer_transfer = Mock()
        pool.layer_mapping = {19: DeepSeekV4LayerItem(4, 1)}
        pool.sources_by_ratio = {4: [7, 19]}
        pool.offload_c4_indexer = True
        staging = DecodeIndexCache([(torch.zeros_like(fused),), (fused,)], 64)
        pool.c4_indexer_kv_pool = SimpleNamespace(decode_index=staging)
        backend = C4IndexerBackendMixin()
        backend.dsa_topk_backend = DSATopKBackend.TORCH
        backend.token_to_kv_pool = pool
        page_indices = torch.full((2, 2), -1, dtype=torch.int32)
        core = SimpleNamespace(
            positions=torch.arange(2),
            c4_sparse_page_indices=page_indices,
            c4_sparse_raw_indices=None,
        )
        backend.forward_metadata = SimpleNamespace(
            indexer_metadata=meta, core_metadata=core
        )
        backend._forward_prepare_normal = Mock(return_value=(q, torch.ones(2, 1, 1)))

        coordinator = Mock(raw_indices_buffer=page_indices.clone())
        coordinator.swap_in_selected_pages.return_value = torch.tensor(
            [[5, 7], [12, 9]], dtype=torch.int32
        )
        backend.hisparse_coordinator = coordinator
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([13, 8])
        )
        indexer = SimpleNamespace(
            use_fp4_indexer=False, layer_id=19, weight_scale=1.0, compressor=object()
        )

        with (
            patch(
                "sglang.srt.layers.attention.dsv4.indexer.get_global_indexer_capturer"
            ) as capture,
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True),
            patch.object(c4, "is_hip", return_value=False),
            patch.object(
                c4, "get_platform", return_value=SimpleNamespace(is_sm120=False)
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
                c4, "fp8_paged_mqa_logits_torch", wraps=c4.fp8_paged_mqa_logits_torch
            ) as score,
            patch.object(
                c4,
                "topk_transform_pytorch_vectorized",
                wraps=c4.topk_transform_pytorch_vectorized,
            ) as topk,
            patch.object(staging, "release", wraps=staging.release) as release,
        ):
            submitted = Mock()
            submitted.attach_mock(score, "score")
            submitted.attach_mock(topk, "topk")
            submitted.attach_mock(release, "release")
            for slot, capturer in ((3, None), (6, Mock())):
                submitted.reset_mock()
                capture.return_value = capturer
                keys[2, slot, 0] = 4
                meta.decode_index = backend._get_decode_index_cache(batch.forward_mode)
                meta.decode_index.start_step(pool, table, lengths)
                backend.forward_c4_indexer(
                    torch.empty(2, 1), torch.empty(2, 1), indexer, batch
                )
                self.assertEqual(
                    [name for name, _, _ in submitted.mock_calls],
                    ["score", "topk", "score", "release", "topk"],
                )
                kwargs = coordinator.swap_in_selected_pages.call_args.kwargs
                self.assertEqual(kwargs["layer_id"], 1)
                self.assertIs(kwargs["req_pool_indices"], batch.req_pool_indices)
                self.assertIs(kwargs["compressed_seq_lens"], lengths)
                self.assertEqual(set(kwargs["top_k_result"][0].tolist()), {slot, 64})
                self.assertEqual(kwargs["top_k_result"][1].tolist(), [0, 1])
                if capturer is None:
                    self.assertEqual(
                        kwargs["top_k_result"].data_ptr(),
                        coordinator.raw_indices_buffer.data_ptr(),
                    )
                else:
                    capturer.capture.assert_called_with(1, kwargs["top_k_result"])
                self.assertIs(
                    core.c4_sparse_page_indices,
                    coordinator.swap_in_selected_pages.return_value,
                )
                keys[2, slot, 0] = 0
        pool.wait_layer_transfer.assert_called_with(19)

    def test_multistream_decode_runs_indexer_on_its_side_stream(self):
        from sglang.srt.models.deepseek_v4 import MQALayer

        main, kv, compressor, indexer = (Mock() for _ in range(4))
        layer = Mock(fuse_wqa_wkv=False, alt_streams=[kv, compressor, indexer])
        x = torch.empty(1)
        layer._compute_q_a.return_value = (x, x)
        backend = Mock()

        def run_indexer(**kwargs):
            main.wait_stream.assert_not_called()
            indexer.wait_stream.assert_called_once_with(main)
            self.assertTrue(kwargs["enable_multi_stream"])

        layer.indexer.side_effect = run_indexer
        with (
            patch.object(torch.cuda, "current_stream", return_value=main),
            patch.object(
                torch.cuda, "stream", return_value=nullcontext()
            ) as use_stream,
        ):
            MQALayer._forward_prepare_multi_stream(
                layer, x, x, SimpleNamespace(forward_mode=ForwardMode.DECODE), backend
            )
        layer.indexer.assert_called_once()
        self.assertEqual(
            use_stream.call_args_list, [call(indexer), call(kv), call(compressor)]
        )
        self.assertEqual(
            main.wait_stream.call_args_list, [call(kv), call(compressor), call(indexer)]
        )

    def test_c4_prepare_overlap_dispatch(self):
        from sglang.srt.models import deepseek_v4 as model

        x = torch.empty(64, 1)
        layer = Mock(
            use_mega_attention=True, n_local_heads=16, _multi_stream_bs_limit=64
        )
        layer._forward_prepare.return_value = (x, None)
        backend = Mock(forward_metadata=None)
        dma = SimpleNamespace(needs_eager_transfers=True)
        with (
            patch.multiple(
                model,
                _is_cuda=True,
                _is_hip=False,
                _is_npu=False,
                get_platform=lambda: SimpleNamespace(is_blackwell=False),
                get_is_capture_mode=lambda: True,
                is_cp_active=lambda _: False,
                get_attn_tp_context=lambda: SimpleNamespace(input_scattered=False),
                get_attn_backend=lambda: backend,
            ),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
        ):
            for staging, flag, ratio, breakable, mode, expected in (
                (None, None, 4, True, ForwardMode.DECODE, "multi"),
                (None, False, 4, True, ForwardMode.DECODE, "serial"),
                (None, True, 4, True, ForwardMode.DECODE, "multi"),
                (dma, None, 4, True, ForwardMode.DECODE, "serial"),
                (dma, False, 4, True, ForwardMode.DECODE, "serial"),
                (dma, True, 4, True, ForwardMode.DECODE, "dma"),
                (dma, False, 128, True, ForwardMode.DECODE, "multi"),
                (None, False, 4, False, ForwardMode.DECODE, "multi"),
                (None, False, 4, True, ForwardMode.EXTEND, "multi"),
            ):
                layer.reset_mock()
                layer.compress_ratio = ratio
                backend._get_decode_index_cache.return_value = staging
                batch = SimpleNamespace(forward_mode=mode, spec_info=None)
                with (
                    self.subTest(
                        staging=staging,
                        flag=flag,
                        ratio=ratio,
                        mode=mode,
                        bcg=breakable,
                    ),
                    envs.SGLANG_DSV4_C4_DECODE_PREPARE_OVERLAP.override(flag),
                    patch.object(
                        model, "is_in_breakable_cuda_graph", return_value=breakable
                    ),
                ):
                    model.MQALayer.forward(layer, x, x, batch)
                    if expected == "serial":
                        layer._forward_prepare.assert_called_once()
                        layer._forward_prepare_multi_stream.assert_not_called()
                    else:
                        layer._forward_prepare_multi_stream.assert_called_once()
                        self.assertEqual(
                            layer._forward_prepare_multi_stream.call_args.kwargs[
                                "overlap_dma_prepare"
                            ],
                            expected == "dma",
                        )

    def test_dma_overlap_joins_before_each_capture_break(self):
        from sglang.srt.models.deepseek_v4 import MQALayer

        main, kv, core, attn_q = (Mock() for _ in range(4))
        active = main

        @contextmanager
        def use_stream(stream):
            nonlocal active
            previous, active = active, stream
            try:
                yield
            finally:
                active = previous

        x = torch.ones(64, 1)
        cache = object.__new__(decode_index_dma.DMADecodeIndexCache)
        cache.host_views = [(x,)] * 21
        cache.slots = cache.host_views[:2]
        cache.ready = [Mock(), Mock()]
        cache.device = x.device
        cache.module = SimpleNamespace(current_stream=lambda _: active)
        backend = C4IndexerBackendMixin()
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        layer = Mock(fuse_wqa_wkv=True, alt_streams=[kv, core, attn_q])
        layer.wqkv_a.return_value = (x, None)
        layer._compute_q_a.return_value = (x, x)

        def on_stream(stream, result=None):
            def run(*args, **kwargs):
                self.assertIs(active, stream)
                return result

            return run

        q = Mock()
        layer._compute_q_b.side_effect = on_stream(attn_q, q)
        layer._compute_kv_to_cache.side_effect = on_stream(kv)
        backend.forward_core_compressor = on_stream(core)
        indexer = Mock()
        indexer.compute_weights.side_effect = on_stream(main, x)
        indexer.compute_q.side_effect = on_stream(main, (x, x))

        def compress(**kwargs):
            self.assertIs(active, main)
            self.assertEqual(
                main.wait_stream.call_args_list, [call(kv), call(core), call(attn_q)]
            )
            cache.acquire(layer.layer_id)

        def run_indexer(attention_prep_streams, **kwargs):
            main.wait_stream.assert_not_called()
            backend._forward_prepare_normal(
                x,
                x,
                indexer,
                x,
                batch,
                compressor_input=x,
                attention_prep_streams=attention_prep_streams,
            )
            cache.release(None, layer.layer_id)
            cache.finish_layer(layer.layer_id)

        backend.forward_indexer_compressor = compress
        layer.indexer.side_effect = run_indexer
        recorder = Mock(
            retain_for_replay=lambda obj: obj,
            end_current_segment=on_stream(main),
            begin_next_segment=on_stream(main),
        )
        with (
            patch.object(torch.cuda, "current_stream", side_effect=lambda: active),
            patch.object(torch.cuda, "stream", side_effect=use_stream),
            bcg.use_breakable_capture_recorder(recorder),
        ):
            cache.start_step(None, x, x)
            for i in range(len(cache.host_views)):
                layer.layer_id = i
                main.wait_stream.reset_mock()
                self.assertIs(
                    MQALayer._forward_prepare_multi_stream(
                        layer, x, x, batch, backend, overlap_dma_prepare=True
                    ),
                    q,
                )
        # Acquire records the wait inside the consumer graph. Only start,
        # one release per CSA layer, and the final join remain eager.
        self.assertEqual(recorder.register_eager_call.call_count, 23)
        self.assertEqual(
            main.wait_event.call_args_list,
            [call(cache.ready[i % 2]) for i in range(21)],
        )
        q.record_stream.assert_called_with(main)

    def test_cpu_topk_uses_live_inputs_on_each_replay(self):
        table = torch.full((2, 2), -1, dtype=torch.int32)
        lengths = torch.zeros(2, dtype=torch.int32)
        write_locs = torch.zeros(1, dtype=torch.int64)
        q = torch.zeros(2, 2, 128).to(FP8_DTYPE)
        q[:, 0, 0] = 1
        q[:, 1, 1] = 1
        weights = torch.zeros(2, 2)
        buffers = []
        outs = []
        for layer in range(2):
            fused = torch.zeros(3, 64 * 132, dtype=torch.uint8)
            keys = fused[:, : 64 * 128].view(FP8_DTYPE).view(3, 64, 128)
            fused[:, 64 * 128 :].view(torch.float32).fill_(1)
            keys[1, 6 + layer, 0] = 3
            keys[1, 8 + layer, 1] = 4
            keys[2, layer, 1] = 8
            keys[2, 2 + layer, 0] = 9
            buffers.append((fused, None))
            outs.append(torch.full((2, 1), -99, dtype=torch.int32))
        pool = Mock(get_host_index_k_buffers=Mock(side_effect=buffers.__getitem__))
        graph = bcg.BreakableCUDAGraph()
        recorder = Mock(
            retain_for_replay=bcg._weak_ref_if_tensor,
            register_eager_call=graph._break_fns.append,
            end_current_segment=lambda: graph._segments.append(Mock()),
        )
        with bcg.use_breakable_capture_recorder(recorder):
            scorer = CPUDecodeIndexer(64)
            scorer.prepare(table, lengths, write_locs)
            for layer, out in enumerate(outs):
                scorer.stage_query(q, weights, pool, layer, 2, out.shape)
                scorer.write_topk(
                    out,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=1,
                )
        recorder.end_current_segment()
        self.assertEqual(
            len(graph._break_fns), 5
        )  # Metadata and two breaks per CSA layer.
        pool.get_host_index_k_buffers.assert_not_called()
        self.assertTrue(all(out.eq(-99).all() for out in outs))

        for pages, lens, write, stable, head, query_dim, expected in (
            ([[1, -1], [-1, -1]], [12, 0], 0, [12, 0], 0, 0, [[6, -1], [7, -1]]),
            ([[1, 2], [1, -1]], [66, 1], 129, [64, 1], 1, 1, [[64, 0], [65, 0]]),
            ([[2, -1], [1, -1]], [4, 12], 75, [4, 0], 1, 0, [[2, 6], [3, 7]]),
        ):
            table.copy_(torch.tensor(pages))
            lengths.copy_(torch.tensor(lens))
            write_locs.fill_(write)
            weights.zero_()
            weights[:, head] = 1
            q[:, head, :].zero_()
            q[:, head, query_dim] = 1
            with patch.object(bcg, "get_device_module", return_value=torch.cpu):
                graph.replay()
            self.assertEqual(scorer.stable_lengths, stable)
            self.assertEqual([out[:, 0].tolist() for out in outs], expected)

    def test_double_buffered_topk_with_changing_pages(self):
        def mapped(shape, dtype, device):
            host = torch.zeros(shape, dtype=dtype)
            return host, host

        def copy_hisparse(src, dst, pages, count, enabled):
            if enabled is None or enabled.item():
                ids = pages[: count.item()].long()
                dst[ids] = src[ids]

        def copy_dma(src, dst, ranges):
            for start, end in ranges.tolist():
                dst[start:end].copy_(src[start:end])

        with (
            patch(
                "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                side_effect=mapped,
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
                copy_kernel,
                "_copy_index_rows",
                InterpretedFunction(copy_kernel._copy_index_rows.fn),
            ),
            patch.object(
                hisparse_kernel,
                "_jit_index_page_copy_module",
                return_value=Mock(copy_index_pages=Mock(side_effect=copy_hisparse)),
            ) as jit_hisparse,
            patch.object(
                decode_index_dma,
                "_dma_module",
                return_value=Mock(copy_index_page_ranges=Mock(side_effect=copy_dma)),
            ) as jit_dma,
            patch.object(
                torch.cpu.Stream, "synchronize", lambda self: None, create=True
            ),
        ):
            for backend in ("triton", "hisparse", "dma"):
                if backend == "dma" and torch.version.hip is not None:
                    continue
                with (
                    self.subTest(backend=backend),
                    envs.SGLANG_DSV4_C4_INDEX_H2D_BACKEND.override(backend),
                ):
                    self._check_double_buffered_topk("cpu")
            self.assertTrue(jit_hisparse.return_value.copy_index_pages.called)
            if torch.version.hip is None:
                self.assertTrue(jit_dma.return_value.copy_index_page_ranges.called)

    def test_dma_replans_page_addresses_on_breakable_replay(self):
        # The capture-time list is empty. All replay inputs keep their addresses.
        host = torch.arange(8 * 32, dtype=torch.uint8).reshape(8, 32)
        table = torch.zeros((2, 3), dtype=torch.int32)
        lengths = torch.zeros(2, dtype=torch.int32)
        copies = []
        rows = torch.tensor([1, 2])
        sync = Mock()

        def copy_ranges(src, dst, ranges):
            copies.append(ranges.tolist())
            for first, end in copies[-1]:
                dst[first:end].copy_(src[first:end])

        pool = SimpleNamespace(
            sources_by_ratio={4: [0]}, wait_layer_transfer=lambda _: None
        )
        with (
            patch.object(
                copy_kernel,
                "_collect_index_pages",
                InterpretedFunction(copy_kernel._collect_index_pages.fn),
            ),
            patch.object(
                decode_index_dma,
                "_dma_module",
                return_value=SimpleNamespace(copy_index_page_ranges=copy_ranges),
            ),
            patch.object(torch.cpu.Stream, "synchronize", sync, create=True),
            patch.object(bcg, "get_device_module", return_value=torch.cpu),
        ):
            cache = decode_index_dma.DMADecodeIndexCache([(host,)], 64, [host])
            cache.plan_ready = Mock(wraps=cache.plan_ready)
            plans = cache.plan_ready.record

            def capture(plan_rows=None):
                graph = bcg.BreakableCUDAGraph()
                recorder = Mock(
                    retain_for_replay=bcg._weak_ref_if_tensor,
                    register_eager_call=graph._break_fns.append,
                    end_current_segment=lambda: graph._segments.append(Mock()),
                )
                with bcg.use_breakable_capture_recorder(recorder):
                    cache.start_step(
                        pool,
                        table,
                        lengths,
                        lengths_in_full_tokens=True,
                        rows=plan_rows,
                    )
                    cache.acquire(0)
                    cache.release(pool, 0)
                    cache.finish_layer(0)
                recorder.end_current_segment()
                return graph

            graph = capture()
            self.assertEqual(copies, [])

            table.copy_(table.new_tensor([[7, 3, 2], [7, -1, 1]]))
            lengths.copy_(lengths.new_tensor([514, 256]))

            def replay(generation=1, revision=0):
                cache.prepare_forward(
                    frozenset({(1, generation), (2, 1)}),
                    rows=rows,
                    full_lengths=lengths,
                    mapping_revision=revision,
                )
                graph.replay()

            replay()
            self.assertEqual(copies, [[[3, 4], [7, 8]]])
            first_ranges = cache.ranges
            lengths.add_(1)  # 515 full tokens still expose just 128 C4 rows.
            replay()
            self.assertIs(cache.ranges, first_ranges)
            self.assertEqual((plans.call_count, len(copies)), (1, 1))

            # Reordering the batch preserves each owner's visible page count.
            rows.copy_(rows.flip(0))
            table.copy_(table.flip(0))
            lengths.copy_(lengths.flip(0))
            replay()
            self.assertEqual((plans.call_count, len(copies)), (1, 1))

            lengths.add_(1)  # At 516 tokens the first row on the new page exists.
            replay()
            self.assertEqual(plans.call_count, 2)
            self.assertEqual(copies[-1], [[2, 3]])  # Only the newly visible page.
            replay()
            self.assertEqual((plans.call_count, len(copies)), (2, 2))

            # Rewriting an existing prefix can change both page IDs and bytes.
            table[1, 1] = 5
            host[7].fill_(99)
            replay(revision=1)
            self.assertEqual(plans.call_count, 3)
            self.assertEqual(copies[-1], [[2, 3], [5, 6], [7, 8]])
            self.assertTrue(cache.slots[0][0][7].eq(99).all())

            # A recycled row at the same lengths must reload its first layer.
            host[7].fill_(11)
            replay(generation=2, revision=1)
            self.assertEqual(plans.call_count, 4)
            self.assertEqual(copies[-1], [[2, 3], [5, 6], [7, 8]])
            self.assertTrue(cache.slots[0][0][7].eq(11).all())

            cache.prepare_forward(None)  # An intervening prefill skips the indexer.
            replay(generation=2, revision=1)
            self.assertEqual(plans.call_count, 5)
            self.assertEqual(copies[-1], [[2, 3], [5, 6], [7, 8]])

            # Abandon a started step before release. Its cleared warm mask
            # must not be mistaken for a completed first-layer prefetch.
            cache.prepare_forward(
                frozenset({(1, 2), (2, 1)}),
                rows=rows,
                full_lengths=lengths,
                mapping_revision=1,
            )
            cache.start_step(pool, table, lengths, lengths_in_full_tokens=True)
            host[7].fill_(33)
            replay(generation=2, revision=1)
            self.assertEqual(plans.call_count, 6)
            self.assertTrue(cache.slots[0][0][7].eq(33).all())

            # With no scheduler snapshot, live GPU metadata remains authoritative.
            table[1, 1] = 6
            graph.replay()
            self.assertEqual(plans.call_count, 7)
            self.assertEqual(copies[-1], [[2, 3], [6, 8]])
            self.assertTrue(cache.slots[0][0][1].eq(0).all())

            # The captured TP slice is static, its request and physical pages
            # are live. Only a count change on this rank can change its plan.
            graph = capture(slice(1, 2))
            cache.prepare_forward(None)
            rows.copy_(rows.new_tensor([1, 2]))
            lengths.fill_(256)
            table.copy_(table.new_tensor([[7, 6, 0], [3, 5, 0]]))
            replay()
            self.assertEqual(copies[-1], [[3, 4]])
            local_plan = cache.ranges
            lengths[0] = 260
            replay()
            self.assertIs(cache.ranges, local_plan)
            rows.copy_(rows.flip(0))
            table.copy_(table.flip(0))
            lengths.copy_(lengths.flip(0))
            replay()
            self.assertEqual(copies[-1], [[6, 8]])
            self.assertEqual(cache.count.item(), 2)
            sync.assert_not_called()

    def test_dma_release_reuses_slot_handles_and_respects_restore_fence(self):
        hosts = [torch.zeros((8, 16), dtype=torch.uint8) for _ in range(6)]
        pool = SimpleNamespace(
            sources_by_ratio={4: range(1, 13, 2)},
            layer_transfer_counter=None,
            wait_layer_transfer=Mock(),
        )
        with patch.object(decode_index_dma, "_dma_module"):
            cache = decode_index_dma.DMADecodeIndexCache(
                [(h,) for h in hosts], 64, hosts
            )
        cache.ranges = torch.tensor([[1, 2], [6, 7]])
        cache._prefetch_ranges = Mock()
        cache._transfer_stream = 10
        cache._slot_handles = [(cache.slots[i][0], 20 + i, 30 + i) for i in range(2)]
        for layer in range(3):
            cache.release(pool, layer)
            i = layer % 2
            cache._prefetch_ranges.assert_called_with(
                hosts[layer + 2], cache.slots[i][0], cache.ranges, 10, 20 + i, 30 + i
            )
        pool.wait_layer_transfer.assert_not_called()
        pool.layer_transfer_counter = object()
        cache.release(pool, 3)
        pool.wait_layer_transfer.assert_called_once_with(11)
        self.assertEqual(cache._prefetch_ranges.call_count, 3)
        cache.copy_ranges.assert_called_once()
        self.assertIs(cache.copy_ranges.call_args.args[0], hosts[5])

    def test_dma_pending_plan_uses_live_pages_until_readback_finishes(self):
        # Never publish the first plan. A row is recycled while the CPU is
        # still behind, then the second plan becomes usable in mid-forward.
        hosts = [
            torch.arange(8 * 16, dtype=torch.uint8).reshape(8, 16) + i for i in range(4)
        ]
        pool = SimpleNamespace(
            sources_by_ratio={4: range(4)}, wait_layer_transfer=Mock()
        )
        rows = torch.tensor([1])
        table = torch.tensor([[2, 4]], dtype=torch.int32)
        lengths = torch.tensor([512], dtype=torch.int32)

        def copy_ranges(src, dst, ranges):
            for first, end in ranges.tolist():
                dst[first:end].copy_(src[first:end])

        with (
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
                decode_index_dma,
                "_dma_module",
                return_value=SimpleNamespace(copy_index_page_ranges=copy_ranges),
            ),
        ):
            cache = decode_index_dma.DMADecodeIndexCache(
                [(h,) for h in hosts], 64, hosts
            )
            cache.plan_ready = Mock()
            cache.plan_ready.query.return_value = False
            cache._load_pages = Mock(wraps=cache._load_pages)

            def step(generation, ready_at=None):
                cache.prepare_forward(
                    frozenset({(1, generation)}),
                    rows=rows,
                    full_lengths=lengths,
                    mapping_revision=0,
                )
                cache.start_step(pool, table, lengths, lengths_in_full_tokens=True)
                for layer, host in enumerate(hosts):
                    (slot,) = cache.acquire(layer)
                    torch.testing.assert_close(slot[table], host[table])
                    if layer == ready_at:
                        cache.plan_ready.query.return_value = True
                    cache.release(pool, layer)
                    cache.finish_layer(layer)

            step(1)
            self.assertIsNone(cache.ranges)
            self.assertEqual(cache._load_pages.call_count, 5)
            table.copy_(torch.tensor([[1, 6]]))
            step(2, ready_at=0)
            self.assertEqual(cache._load_pages.call_count, 7)
            self.assertEqual(cache.ranges.tolist(), [[1, 2], [6, 7]])
            step(2)
            self.assertEqual(cache.plan_ready.record.call_count, 2)
            self.assertEqual(cache._load_pages.call_count, 7)
            cache.plan_ready.synchronize.assert_not_called()

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA DMA"
    )
    def test_dma_native_submissions_on_nondefault_stream(self):
        module = decode_index_dma._dma_module()
        host = torch.empty((8, 8448), dtype=torch.uint8, pin_memory=True)
        host.copy_(torch.arange(1, 9)[:, None])
        compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
        released, ready = torch.cuda.Event(), torch.cuda.Event(external=True)
        released.record(transfer)
        ready.record(transfer)
        actual, expected = [], []
        with torch.cuda.stream(compute):
            slot = torch.empty_like(host, device="cuda")
            # Reuse both events and the slot without synchronizing between loads.
            for runs in ([[0, 2], [4, 5], [6, 8]], [], [[1, 4]]):
                ranges = torch.tensor(runs, dtype=torch.int64).reshape(-1, 2)
                slot.zero_()
                module.prefetch_index_page_ranges(
                    host,
                    slot,
                    ranges,
                    transfer.cuda_stream,
                    released.cuda_event,
                    ready.cuda_event,
                )
                compute.wait_event(ready)
                actual.append(slot.clone())
                ref = torch.zeros_like(host)
                for first, end in runs:
                    ref[first:end].copy_(host[first:end])
                expected.append(ref)
            torch.testing.assert_close(torch.stack(actual).cpu(), torch.stack(expected))
            for invalid in ([[0, 2], [1, 3]], [[1, 2], [6, 9]]):
                with self.assertRaisesRegex(RuntimeError, "index DMA"):
                    module.copy_index_page_ranges(host, slot, torch.tensor(invalid))

    def test_dma_ranges_and_backend_validation(self):
        for mask, expected in (
            ([], []),
            ([0, 0], []),
            ([1, 1, 1], [[0, 3]]),
            ([1, 0, 1, 1, 0, 1], [[0, 1], [2, 4], [5, 6]]),
        ):
            ranges = decode_index_dma._page_ranges(
                torch.tensor(mask, dtype=torch.bool).numpy()
            )
            self.assertEqual(ranges.tolist(), expected)
            self.assertEqual(ranges.shape, (len(expected), 2))
        with (
            envs.SGLANG_DSV4_C4_INDEX_H2D_BACKEND.override("unknown"),
            self.assertRaisesRegex(ValueError, "choose triton"),
        ):
            get_dsv4_index_h2d_backend("cuda")
        with (
            envs.SGLANG_DSV4_C4_INDEX_H2D_BACKEND.override("hisparse"),
            self.assertRaises(ValueError),
        ):
            get_dsv4_index_h2d_backend("xpu")

    @unittest.skipUnless(
        torch.cuda.is_available() or torch.xpu.is_available(),
        "requires accelerator graphs and a mapped host allocation",
    )
    def test_decode_graph_replays_double_buffered_topk(self):
        device = "cuda" if torch.cuda.is_available() else "xpu"
        backends = ["triton"]
        if device == "cuda":
            backends.append("hisparse")
            if torch.version.hip is None:
                backends.append("dma")
        for backend in backends:
            with (
                self.subTest(backend=backend),
                envs.SGLANG_DSV4_C4_INDEX_H2D_BACKEND.override(backend),
            ):
                self._check_double_buffered_topk(device)

    def _check_double_buffered_topk(self, device):
        device_module = torch.get_device_module(device)
        pool = DeepSeekV4IndexerPool(
            size=256,
            page_size=64,
            dtype=torch.uint8,
            index_head_dim=128,
            layer_num=3,
            device="cuda" if device == "cpu" else device,
            enable_memory_saver=False,
            use_fp4_indexer=False,
            offload_to_cpu=True,
        )
        self.assertEqual(len(pool.decode_index.slots), 2)
        self.assertIs(pool.decode_index.buffers(0), pool.decode_index.buffers(2))
        self.assertTrue(
            all(
                buf.device.type == "cpu" and (device == "cpu" or buf.is_pinned())
                for buf in pool.host_buffers
            )
        )
        keys = torch.ones(2, 128, device=device).to(FP8_DTYPE)
        scales = torch.ones(2, device=device)
        q = torch.zeros(2, 2, 128, device=device)
        q[:, :, 0] = 1
        weights = torch.zeros(2, 2, device=device)
        weights[:, 0] = 1
        second_head_key = torch.zeros(1, 128, device=device)
        second_head_key[:, 1] = 4

        def store(buf, slots, k, scale):
            p, row = slots // 64, slots % 64
            buf[:, : 64 * 128].view(-1, 64, 128)[p, row] = k.view(torch.uint8)
            buf[:, 64 * 128 :].view(torch.float32)[p, row] = scale

        # Use the same linear FP8 layout as the reference paged MQA backend.
        for layer, slots in enumerate(([133, 73], [145, 76], [151, 80])):
            mapped = pool.get_index_k_with_scale_buffer(layer)
            store(
                mapped,
                torch.tensor(slots, device=device),
                keys,
                torch.tensor([1.0, 2.0], device=device),
            )
            store(
                mapped,
                torch.tensor([64 + 13 + layer], device=device),
                second_head_key.to(FP8_DTYPE),
                scales[:1],
            )
        locations = torch.tensor([64, 0], device=device)
        table = torch.tensor([[2, 1], [3, 0]], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([260, 1], dtype=torch.int32, device=device)
        outputs = torch.empty((3, 2, 2), dtype=torch.int32, device=device)
        raw_indices = torch.empty_like(outputs[0])
        device_indices = torch.empty_like(raw_indices)
        core = SimpleNamespace(
            positions=torch.arange(2, device=device),
            c4_sparse_page_indices=device_indices,
            c4_sparse_raw_indices=None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=core.positions
        )
        backend = C4IndexerBackendMixin()
        backend.dsa_topk_backend = DSATopKBackend.TORCH
        backend.token_to_kv_pool = SimpleNamespace(
            layer_mapping=[DeepSeekV4LayerItem(4, i) for i in range(3)],
            sources_by_ratio={4: [0, 1, 2]},
            offload_c4_indexer=True,
            c4_indexer_kv_pool=pool,
            wait_layer_transfer=lambda layer: None,
        )

        def swap(layer_id, top_k_result, **_):
            outputs[layer_id].copy_(top_k_result)
            return device_indices

        backend.hisparse_coordinator = SimpleNamespace(
            raw_indices_buffer=raw_indices,
            swap_in_selected_pages=swap,
        )

        def prepare(c4_indexer, skip_compressor, **_):
            self.assertFalse(skip_compressor)
            layer = c4_indexer.layer_id
            (buf,) = pool.decode_index.acquire(layer)
            store(buf, locations, keys, scales)
            pool.decode_index.back_up(layer, locations, fp4=False, preshuffle=False)
            return q.to(FP8_DTYPE), weights.unsqueeze(-1)

        backend._forward_prepare_normal = prepare

        def prepare_step(owners):
            if pool.decode_index.needs_eager_transfers:
                pool.decode_index.prepare_forward(
                    owners,
                    rows=torch.tensor([1, 2]),
                    full_lengths=seq_lens.cpu(),
                    mapping_revision=0,
                )
            else:
                pool.decode_index.prepare_forward(owners)

        def step():
            page_table = table.clone()
            staging = backend._get_decode_index_cache(batch.forward_mode)
            staging.start_step(
                backend.token_to_kv_pool,
                page_table,
                seq_lens,
                lengths_in_full_tokens=True,
            )
            backend.forward_metadata = SimpleNamespace(
                core_metadata=core,
                indexer_metadata=PagedIndexerMetadata(
                    256,
                    64,
                    page_table,
                    seq_lens // 4,
                    False,
                ),
            )
            backend.forward_metadata.indexer_metadata.decode_index = staging
            for layer in range(3):
                indexer = SimpleNamespace(
                    use_fp4_indexer=False,
                    layer_id=layer,
                    weight_scale=1,
                    compressor=object(),
                )
                backend.forward_c4_indexer(q, q, indexer, batch)

        with (
            patch.object(c4, "get_global_indexer_capturer", return_value=None),
            patch.object(c4, "is_hip", return_value=False),
            patch.object(
                c4, "get_platform", return_value=SimpleNamespace(is_sm120=False)
            ),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True),
        ):
            owners = frozenset({(1, 4), (2, 1)})
            prepare_step(owners)
            step()  # Warm the index store and verify eager execution.
            eager = outputs.cpu().sort(dim=-1).values.tolist()
            self.assertEqual(
                eager, [[[5, 64], [-1, -1]], [[17, 64], [-1, -1]], [[23, 64], [-1, -1]]]
            )
            seq_lens.zero_()
            prepare_step(None)
            if device == "cpu":
                run = step
            elif pool.decode_index.needs_eager_transfers:
                device_module.synchronize()
                graph = bcg.BreakableCUDAGraph()
                with bcg.BreakableCUDAGraphCapture(
                    graph,
                    pool=device_module.graph_pool_handle(),
                    stream=device_module.Stream(),
                ):
                    step()
                run = graph.replay
            else:
                device_module.synchronize()
                graph = (
                    device_module.CUDAGraph()
                    if device == "cuda"
                    else device_module.XPUGraph()
                )
                with device_module.graph(graph):
                    step()
                run = graph.replay

            # First replay grows beyond the dummy capture lengths. The next replay
            # swaps physical pages, appends different keys, and activates a padded row.
            seq_lens.copy_(torch.tensor([260, 1]))
            prepare_step(owners)
            run()
            self.assertEqual(outputs.cpu().sort(dim=-1).values.tolist(), eager)
            locations.copy_(torch.tensor([129, 192]))
            scales.fill_(3)
            table[0].copy_(torch.tensor([1, 2]))
            seq_lens.copy_(torch.tensor([264, 4]))
            owners = frozenset({(1, 5), (2, 1)})
            prepare_step(owners)
            run()
            self.assertEqual(
                outputs.cpu().sort(dim=-1).values.tolist(),
                [[[9, 65], [-1, 0]], [[12, 65], [-1, 0]], [[16, 65], [-1, 0]]],
            )
            # Only Q and the head weights change on this replay.
            q[:, 1, 0] = 0
            q[:, 1, 1] = 1
            weights[:, 0] = 0
            weights[:, 1] = 1
            prepare_step(owners)
            run()
            self.assertEqual(
                outputs.cpu().sort(dim=-1).values.tolist(),
                [[[13, 65], [-1, 0]], [[14, 65], [-1, 0]], [[15, 65], [-1, 0]]],
            )
            self.assertEqual(pool.decode_index.missing_count.item(), 0)

    def test_dma_cpu_mirror_eliminates_replan_fallback_and_prefetches_early(self):
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        hosts = [
            (torch.arange(12 * 16, dtype=torch.uint8).reshape(12, 16) + i * 17)
            for i in range(5)
        ]
        # Idle LayerDoneCounter (consumer_index = -1) must not trigger wait_layer_transfer
        # or disable CPU-mirrored DMA planning and warm-page retention.
        pool = SimpleNamespace(
            sources_by_ratio={4: list(range(5))},
            layer_transfer_counter=SimpleNamespace(consumer_index=-1),
            wait_layer_transfer=Mock(),
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=768, device="cpu", enable_memory_saver=False
        )
        req_pool.alloc_rows(3)  # allocates rows 1, 2, 3 with generation 1
        # Row 1: page 3 (0..256); Row 2: page 7 (0..256)
        req_pool.write(
            (1, slice(0, 256)),
            torch.arange(3 * 256, 4 * 256, dtype=torch.int32),
        )
        req_pool.write(
            (2, slice(0, 256)),
            torch.arange(7 * 256, 8 * 256, dtype=torch.int32),
        )

        copies: list[tuple[int, list[list[int]]]] = []

        def copy_ranges(src, dst, ranges):
            layer_idx = next(i for i, h in enumerate(hosts) if h is src)
            runs = ranges.tolist()
            copies.append((layer_idx, runs))
            for first, end in runs:
                dst[first:end].copy_(src[first:end])

        with (
            patch.object(
                decode_index_dma,
                "_dma_module",
                return_value=SimpleNamespace(copy_index_page_ranges=copy_ranges),
            ),
            envs.SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD.override(False),
        ):
            cache = decode_index_dma.DMADecodeIndexCache(
                [(h,) for h in hosts], 64, hosts
            )
            cache._load_pages = Mock(side_effect=AssertionError("unexpected SM gather"))
            cache.plan_ready = Mock()
            cache.plan_ready.query.return_value = False

            def run_decode(row_list, len_list):
                rows_cpu = torch.tensor(row_list, dtype=torch.int64)
                lens_cpu = torch.tensor(len_list, dtype=torch.int64)
                row_owners = tuple(
                    (r, int(req_pool.req_generation[r].item())) for r in row_list
                )
                fb = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    c4_index_decode_owners=frozenset(row_owners),
                    c4_index_decode_row_owners=row_owners,
                    tbo_split_seq_index=None,
                    tbo_parent_token_range=None,
                    spec_info=None,
                    req_pool_indices_cpu=rows_cpu,
                    seq_lens_cpu=lens_cpu,
                )
                copies.clear()
                cache.prepare_batch(fb, pool=pool, req_to_token_pool=req_pool)
                # Early pre-graph DMA prefetch already staged layer 0 and layer 1!
                self.assertTrue(cache._step_prefetched_early)
                early_count = len(copies)
                self.assertGreaterEqual(early_count, 1)
                page_table = (req_pool.req_to_token[rows_cpu, ::256] // 256).to(
                    torch.int32
                )
                cache.start_step(
                    pool, page_table, lens_cpu, lengths_in_full_tokens=True
                )
                # start_step is a no-op after early prefetch.
                self.assertEqual(len(copies), early_count)
                cache.begin_model_forward()
                for layer, host in enumerate(hosts):
                    (slot,) = cache.acquire(layer)
                    for r_idx, length in zip(row_list, len_list):
                        n_pages = (length // 4 + 63) // 64
                        vis_pages = (
                            req_pool.req_to_token[r_idx, : n_pages * 256 : 256] // 256
                        ).long()
                        torch.testing.assert_close(slot[vis_pages], host[vis_pages])
                    cache.release(pool, layer)
                    cache.finish_layer(layer)
                cache.finish_model_forward()
                return list(copies)

            # 1. Cold step for rows [1, 2] at 256 tokens (pages 3 and 7).
            step1 = run_decode([1, 2], [256, 256])
            self.assertEqual(
                step1[0], (0, [[3, 4], [7, 8]])
            )  # layer 0 loaded on cold step
            # Odd depth (5 layers): tail_layer == 4 loads layer 0 directly into slot 0.
            self.assertEqual(step1[-1], (0, [[3, 4], [7, 8]]))

            # 2. Row 1 crosses 256-token boundary at token 257 (allocates page 9),
            # then reaches 260 tokens (page 9 becomes visible to C4). Zero fallback!
            req_pool.append_decode_locations(
                (torch.tensor([1]), torch.tensor([256])),
                torch.tensor([9 * 256], dtype=torch.int32),
                rows_cpu=torch.tensor([1]),
                locs_cpu=torch.tensor([256]),
            )
            step2 = run_decode([1, 2], [260, 257])
            # Pages 3 and 7 stayed warm in slot 0; layer 0 copies ONLY new page 9!
            self.assertEqual(step2[0], (0, [[9, 10]]))

            # 3. Intervening prefill on row 3 (page 5) writes row 3 without invalidating
            # continuing rows 1 and 2's warm pages (3, 7, 9).
            req_pool.write(
                (3, slice(0, 256)),
                torch.arange(5 * 256, 6 * 256, dtype=torch.int32),
            )
            prefill_fb = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                out_cache_loc=torch.arange(5 * 256, 6 * 256, dtype=torch.int64),
                req_pool_indices_cpu=torch.tensor([3]),
                seq_lens_cpu=torch.tensor([256]),
                extend_seq_lens_cpu=torch.tensor([256]),
            )
            cache.prepare_batch(prefill_fb, pool=pool, req_to_token_pool=req_pool)

            # 4. Row 3 joins rows 1 and 2 in decode: layer 0 copies ONLY row 3's page 5!
            step4 = run_decode([1, 2, 3], [261, 258, 256])
            self.assertEqual(step4[0], (0, [[5, 6]]))

            # 5. Row 2 finishes; rows [1, 3] continue with zero layer-0 missing copies!
            step5 = run_decode([1, 3], [262, 257])
            self.assertEqual(step5[0][0], 1)  # layer 0 skipped completely!

            # 6. In-place prefix rewrite of continuing row 1 reloads updated host bytes.
            hosts[0][3].fill_(222)
            req_pool.write(
                (1, slice(0, 256)),
                torch.arange(3 * 256, 4 * 256, dtype=torch.int32),
            )
            step6 = run_decode([1, 3], [263, 258])
            self.assertEqual(step6[0][0], 0)
            self.assertTrue(cache.slots[0][0][3].eq(222).all())

            cache._load_pages.assert_not_called()
            cache.plan_ready.record.assert_not_called()
            pool.wait_layer_transfer.assert_not_called()

    def test_high_priority_transfer_stream_and_deferred_model_forward_join(self):
        from sglang.srt.layers.attention.dsv4.decode_index_cache import (
            _make_transfer_stream,
        )

        # 1. Verify high-priority stream selection when priority_range exposes < 0.
        created_kwargs = []

        class FakeStream:
            @staticmethod
            def priority_range():
                return (0, -2)

            def __init__(self, **kwargs):
                created_kwargs.append(kwargs)

        fake_mod = SimpleNamespace(Stream=FakeStream)
        _make_transfer_stream(fake_mod, torch.device("cuda"))
        self.assertEqual(created_kwargs, [{"priority": -2}])

        # 2. Verify begin_model_forward / finish_model_forward defers transfer stream join
        # past finish_layer(last_layer) until finish_model_forward().
        hosts = [(torch.zeros((4, 16), dtype=torch.uint8),) for _ in range(3)]
        pool = SimpleNamespace(
            sources_by_ratio={4: [0, 1, 2]}, wait_layer_transfer=Mock()
        )
        with (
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
        ):
            cache = DecodeIndexCache(hosts, 64)
            table = torch.tensor([[1]], dtype=torch.int32)
            lengths = torch.tensor([8], dtype=torch.int32)
            with patch.object(
                cache, "_join_transfer_stream", wraps=cache._join_transfer_stream
            ) as join_mock:
                cache.prepare_forward(frozenset({(1, 1)}))
                cache.begin_model_forward()
                cache.start_step(pool, table, lengths, lengths_in_full_tokens=True)
                for layer in range(3):
                    cache.acquire(layer)
                    cache.release(pool, layer)
                    cache.finish_layer(layer)
                # Must NOT join inside finish_layer(2) when deferred to model forward end!
                join_mock.assert_not_called()
                cache.finish_model_forward()
                join_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
