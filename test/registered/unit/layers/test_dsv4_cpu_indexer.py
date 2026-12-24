import gc
import json
import os
import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.arg_groups.deepseek_v4_hook import apply_deepseek_v4_defaults
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import supports_dsv4_indexer_offload
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    IndexPrediction,
    _amx_backend,
    _cpu_kernel,
    _CPUIndexQuery,
    _dequantize_query,
    _physical_core_count,
    _scoring_threads,
    _value_table,
    cpu_index_topk,
    link_index_prediction_layers,
)
from sglang.srt.layers.attention.dsv4.indexer import FP8_DTYPE, C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4LayerItem,
    DeepSeekV4TokenToKVPool,
    use_first_csa_gpu,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.model_executor.runner_utils import c4_timing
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


class _FakeEvent:
    """A device clock with no synchronization method."""

    clock = 0
    complete = True

    def record(self):
        _FakeEvent.clock += 1
        self.time = _FakeEvent.clock

    def query(self):
        return self.complete

    def elapsed_time(self, other):
        assert self.query() and other.query()
        return other.time - self.time


class TestC4CPUIndexer(unittest.TestCase):
    def test_dual_socket_plan_shares_only_with_peers_and_respects_quota(self):
        from sglang.srt.layers.attention.dsv4.cpu_numa import (
            _placement,
            _plan_placement,
        )

        nodes = (0, 1, 0, 1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu in range(16):
                path = root / f"cpu{cpu}" / "topology"
                path.mkdir(parents=True)
                (path / "thread_siblings_list").write_text(f"{cpu % 8},{cpu % 8 + 8}")

            def plan(rank, threads=0, quota=16, allowed=None):
                local = {c for c in range(16) if c % 8 // 4 == nodes[rank]}
                return _plan_placement(
                    nodes,
                    rank,
                    threads,
                    local if allowed is None else allowed,
                    local,
                    root,
                    quota,
                )

            self.assertEqual(
                [plan(i).cpus for i in range(4)], [(0, 1), (4, 5), (2, 3), (6, 7)]
            )
            self.assertEqual(plan(3, quota=4).cpus, (5,))
            self.assertEqual(plan(2, threads=1, allowed={1, 2, 9, 10}).cpus, (2,))
            with self.assertRaisesRegex(ValueError, "physical cores"):
                plan(2, threads=3)
            with self.assertRaisesRegex(ValueError, "cpuset"):
                plan(3, allowed={0, 1})
            for bad in ("0,1", "0,0,-1,1", "0,,1,1"):
                with self.assertRaisesRegex(ValueError, "local rank"):
                    _placement(bad, 0, 4, 1)

    def test_explicit_placement_is_shared_by_pool_and_worker(self):
        from sglang.srt.layers.attention.dsv4 import cpu_indexer, cpu_numa

        placement = cpu_numa.IndexPlacement(1, (4, 5))
        host = torch.empty(320, 132, dtype=torch.uint8)
        with (
            envs.SGLANG_DSV4_CPU_INDEXER_NUMA_NODES.override("1"),
            envs.SGLANG_INDEX_LAYER_AHEAD.override(False),
            envs.SGLANG_DSV4_CPU_INDEXER_PIN_CORES.override(True),
            envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override("in_graph"),
            envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(False),
            patch.object(cpu_numa, "_placement", return_value=placement),
            patch(
                "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                return_value=(host, host.view_as(host)),
            ) as allocate,
        ):
            DeepSeekV4IndexerPool(
                256,
                64,
                torch.uint8,
                128,
                1,
                "cuda",
                False,
                use_fp4_indexer=False,
                offload_to_cpu=True,
            )
            self.assertEqual(allocate.call_args.kwargs["placement"], placement)
            indexer = CPUDecodeIndexer(64)
            self.assertEqual(indexer.num_threads, 2)
            self.assertEqual(
                cpu_indexer._resolve_worker_core_affinity(0, 2, 0, 1), (4, 5)
            )

    def test_pd_prefill_ignores_inherited_decode_placement(self):
        from sglang.srt.layers.attention.dsv4 import cpu_indexer, cpu_numa
        from sglang.srt.runtime_context import get_context

        host = torch.empty(320, 132, dtype=torch.uint8)
        with (
            get_context().override_server_args(disaggregation_mode="prefill"),
            envs.SGLANG_DSV4_CPU_INDEXER_NUMA_NODES.override("0,0,1,1"),
            envs.SGLANG_DSV4_CPU_INDEXER_PIN_CORES.override(True),
            envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(1),
            envs.SGLANG_INDEX_LAYER_AHEAD.override(False),
            envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override("in_graph"),
            envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True),
            envs.SGLANG_DSV4_C4_TIMING_DIR.override("/unused"),
            patch.object(cpu_numa, "_placement") as resolve,
            patch.object(
                cpu_indexer, "_cached_worker_core_affinity", return_value=(7,)
            ),
            patch(
                "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                return_value=(host, host.view_as(host)),
            ) as allocate,
        ):
            # An existing prefill host pool must retain its original allocator,
            # even when the inherited decode map cannot be used by this rank.
            pool = DeepSeekV4IndexerPool(
                256,
                64,
                torch.uint8,
                128,
                1,
                "cuda",
                False,
                use_fp4_indexer=False,
                offload_to_cpu=True,
            )
            self.assertEqual(pool.gpu_prefix, 0)
            self.assertEqual(len(pool.host_buffers), 1)
            self.assertNotIn("placement", allocate.call_args.kwargs)
            indexer = CPUDecodeIndexer(64)
            self.assertEqual(indexer.num_threads, 1)
            self.assertEqual(
                cpu_indexer._resolve_worker_core_affinity(0, 1, 0, 1), (7,)
            )
            indexer.mark_gpu_first_done()
            resolve.assert_not_called()

    def test_pd_first_csa_pool_and_query_source_follow_role(self):
        from sglang.srt.layers.attention.dsv4.decode_config import (
            c4_in_graph_enabled,
            c4_layer_ahead_enabled,
        )
        from sglang.srt.runtime_context import get_context

        for ahead in (False, True):
            with (
                self.subTest(ahead=ahead),
                envs.SGLANG_INDEX_LAYER_AHEAD.override(ahead),
                envs.SGLANG_DSV4_CPU_INDEXER_NUMA_NODES.override(None),
                envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override("target_main"),
                envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override("in_graph"),
                envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True),
                patch("sglang.srt.mem_cache.deepseek_v4_memory_pool._is_hip", False),
            ):
                for role in ("decode", "prefill", "decode"):
                    with get_context().override_server_args(disaggregation_mode=role):
                        decode = role == "decode"
                        self.assertEqual(c4_in_graph_enabled(), decode)
                        self.assertEqual(use_first_csa_gpu("cuda"), decode)
                        self.assertEqual(c4_layer_ahead_enabled(), decode and ahead)
                        self.assertEqual(
                            CPUDecodeIndexer(64).layer_ahead, decode and ahead
                        )

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux affinity")
    def test_numa_mapping_first_touch_and_registration_lifetime(self):
        from sglang.srt.layers.attention.dsv4.cpu_numa import IndexPlacement
        from sglang.srt.mem_cache.pool_host import common

        original = os.sched_getaffinity(0)
        placement = IndexPlacement(0, (min(original),))
        calls = []
        real_memset = common.ctypes.memset

        def touch(ptr, fill, size):
            calls.append(("touch", os.sched_getaffinity(0)))
            return real_memset(ptr, fill, size)

        with (
            patch.object(
                common,
                "_bind_index_pages",
                side_effect=lambda p, n, node: calls.append(("bind", node)),
            ),
            patch.object(common.ctypes, "memset", side_effect=touch),
            patch.object(
                common,
                "_cuda_host_register",
                side_effect=lambda raw: calls.append(("register", raw.sum().item())),
            ),
            patch.object(
                common,
                "_cuda_host_unregister",
                side_effect=lambda raw: calls.append(("unregister", raw[0].item())),
            ),
        ):
            host = common._alloc_numa_index((256, 132), torch.uint8, placement)
            self.assertEqual(os.sched_getaffinity(0), original)
            self.assertEqual(
                calls, [("bind", 0), ("touch", set(placement.cpus)), ("register", 0)]
            )
            alias = host[0]
            alias[0] = 23
            del host
            gc.collect()
            self.assertEqual(len(calls), 3)
            del alias
            gc.collect()
            self.assertEqual(calls[-1], ("unregister", 23))

    @unittest.skipUnless(
        torch.cuda.is_available()
        and not torch.version.hip
        and hasattr(os, "sched_getaffinity"),
        "requires Linux and NVIDIA CUDA",
    )
    def test_numa_index_cuda_mapping(self):
        from sglang.srt.layers.attention.dsv4.cpu_numa import IndexPlacement
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        affinity = os.sched_getaffinity(0)
        cpu = min(affinity)
        nodes = list(Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*"))
        if not nodes:
            self.skipTest("No NUMA topology in sysfs")
        placement = IndexPlacement(int(nodes[0].name[4:]), (cpu,))
        host, view = alloc_mapped_host_buffer(
            (256, 132), torch.uint8, "cuda", placement=placement
        )
        self.assertEqual(os.sched_getaffinity(0), affinity)
        self.assertTrue(host.is_pinned())
        host.fill_(17)
        self.assertEqual(view.sum().item(), 17 * host.numel())
        view.fill_(29)
        torch.cuda.synchronize()
        self.assertEqual(host.sum().item(), 29 * host.numel())

    def test_decode_opts_do_not_leak_to_pd_prefill(self):
        from sglang.srt.layers.attention.dsv4.decode_config import (
            C4DecodeOptions,
            c4_decode_options,
            c4_kv_prefetch_enabled,
        )
        from sglang.srt.runtime_context import get_context

        with (
            envs.SGLANG_DSV4_C4_LOCAL_PREDICTION.override(True),
            envs.SGLANG_DSV4_C4_KV_PREFETCH.override(True),
            envs.SGLANG_DSV4_C4_MODEL_TIMING.override(True),
            envs.SGLANG_DSV4_C4_TIMING_DIR.override("/unused"),
            envs.SGLANG_DSV4_CPU_INDEXER_SHORT_LUT.override(True),
            envs.SGLANG_DSV4_CPU_INDEXER_PIPELINE.override(True),
            envs.SGLANG_DSV4_CPU_INDEXER_FUSED_QUERY.override(True),
        ):
            with get_context().override_server_args(disaggregation_mode="prefill"):
                self.assertEqual(c4_decode_options(), C4DecodeOptions())
                self.assertFalse(c4_kv_prefetch_enabled())
            with get_context().override_server_args(disaggregation_mode="decode"):
                self.assertTrue(all(c4_decode_options()))
                self.assertTrue(c4_kv_prefetch_enabled())
                with envs.SGLANG_DSV4_C4_KV_PREFETCH.override(False):
                    self.assertFalse(c4_kv_prefetch_enabled())
                with envs.SGLANG_DSV4_C4_TIMING_DIR.override(None):
                    self.assertFalse(c4_decode_options().model_timing)

    def test_model_probe_separates_nested_main_stream_intervals(self):
        mark = c4_timing.ModelMark
        host = torch.zeros(8 + len(mark) * 3, dtype=torch.int64)
        with patch(
            "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
            return_value=(host, host),
        ):
            timers = c4_timing.C4ModelTiming(3, torch.device("cpu"))
        sample = SimpleNamespace()
        timers.begin(sample)
        timers.ratios[2] = 4
        self.assertEqual(host[1], 1)
        stamps = host[8:].view(3, -1)
        stamps[2] = torch.tensor([1, 2, 8, 9, 12, 13, 3, 4, 0, 0, 5, 7]) * 1000000
        # An intervening unprobed replay must not erase the pending sample.
        timers.begin(None)
        self.assertEqual(host[1], 0)
        (record,) = sample.model_reader()
        self.assertEqual(record["attention_ms"], 6)
        self.assertEqual(record["mlp_ms"], 3)
        self.assertEqual(record["predict_ms"], 1)
        self.assertEqual(record["index_query_ms"], 2)
        self.assertNotIn("index_compress_ms", record)

    def test_tp_local_prediction_stages_and_merges_each_row_once(self):
        from sglang.srt.layers.attention.dsv4 import cpu_indexer
        from sglang.srt.layers.attention.dsv4.row_shard import RowShard

        with envs.SGLANG_DSV4_C4_LOCAL_PREDICTION.override(True):
            cpu = CPUDecodeIndexer(64)
        group = Mock()
        ws = Mock(
            num_layers=2,
            projection_rows=[0],
            hist_indices_dev=[None],
            hist_scores_dev=[None],
            kv_payload_dev=[None],
            effective_weight_scale=[1.0],
        )
        cpu._in_graph_ws = ws
        self.assertIsNone(cpu.local_prediction_slice(288))
        for size in (288, 290):
            expected = torch.arange(size).view(-1, 1)
            seen = []
            for rank in range(4):
                cpu.row_shard = RowShard(group=group, rank=rank, world=4, row_align=1)
                cpu._gpu_first_spec = None
                self.assertIsNone(cpu.local_prediction_slice(size))
                cpu._gpu_first_spec = (0, size, 1)
                self.assertIsNone(cpu.local_prediction_slice(3))
                self.assertIsNone(cpu.local_prediction_slice(5))
                rows = cpu.local_prediction_slice(size)
                q = expected[rows]
                seen.append(q)
                batch = SimpleNamespace()
                cpu.predict_in_graph(
                    batch,
                    2,
                    q,
                    q,
                    (size, 1),
                    num_reqs=size,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=1.0,
                    slot_idx=0,
                    stage_in_graph=True,
                    local_projection=True,
                )
                self.assertEqual(ws.projection_rows[0], len(q))
                self.assertEqual(ws.stage_query_d2h.call_args.args[3], slice(0, len(q)))
                prediction = IndexPrediction.take(batch, 2)
                self.assertEqual(prediction.global_rows, size)
                out = torch.empty_like(expected)
                with (
                    patch.object(cpu_indexer, "get_current_stream"),
                    patch(
                        "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_wait_and_tail_merge"
                    ) as merge,
                ):
                    cpu.write_topk_in_graph(out, prediction=prediction)
                self.assertIs(merge.call_args.kwargs["q"], q)
                self.assertIs(merge.call_args.kwargs["weights"], q)
                gathered, local = group.all_gather_into_tensor.call_args.args
                self.assertEqual(len(local), (size + 3) // 4)
                self.assertEqual(len(gathered), 4 * len(local))
            self.assertTrue(torch.equal(torch.cat(seen), expected))

    def test_current_layer_local_projection_keeps_global_writer_and_gather(self):
        from sglang.srt.layers.attention.dsv4 import cpu_indexer
        from sglang.srt.layers.attention.dsv4.indexer import C4Indexer
        from sglang.srt.layers.attention.dsv4.row_shard import RowShard
        from sglang.srt.layers.linear import ReplicatedLinear

        # Last TP rank gets two real rows and one padding row in the gather.
        rows = 11
        positions = torch.arange(rows)
        x = positions[:, None].float()
        q_lora = x + 100
        raw = torch.empty(rows, 1, dtype=torch.int32)
        with (
            envs.SGLANG_INDEX_LAYER_AHEAD.override(False),
            envs.SGLANG_DSV4_C4_LOCAL_PREDICTION.override(True),
        ):
            meta = PagedIndexerMetadata(
                256,
                64,
                raw,
                torch.zeros(rows, dtype=torch.int32),
                True,
                cpu_decode=True,
            )
        cpu = meta.cpu_indexer
        group = Mock()
        cpu.row_shard = RowShard(group=group, rank=3, world=4, row_align=1)
        cpu._gpu_first_spec = (7, rows, 1)
        cpu._in_graph_ws = Mock(
            layer_ids=(13, 15),
            num_layers=2,
            projection_rows=[rows, rows],
            hist_indices_dev=[None],
            hist_scores_dev=[None],
            kv_payload_dev=[None],
            effective_weight_scale=[1.0],
        )
        backend = C4IndexerBackendMixin()
        backend.token_to_kv_pool = cpu._in_graph_pool = SimpleNamespace(
            gpu_csa_layer_id=7, layer_mapping={13: DeepSeekV4LayerItem(4, 1)}
        )
        backend.forward_metadata = SimpleNamespace(
            indexer_metadata=meta,
            core_metadata=SimpleNamespace(
                positions=positions,
                c4_sparse_page_indices=raw,
                c4_sparse_raw_indices=None,
            ),
        )
        backend.hisparse_coordinator = Mock(
            raw_indices_buffer=raw, c4_prefetch_stream=None
        )
        indexer = Mock(
            spec=C4Indexer,
            layer_id=13,
            use_fp4_indexer=False,
            weight_scale=1.0,
            compressor=object(),
            wq_b=Mock(spec=ReplicatedLinear),
            weights_proj=Mock(spec=ReplicatedLinear),
        )
        indexer.compute_weights.side_effect = lambda x, **_: x
        indexer.compute_q.side_effect = lambda q, pos, w, quant: (q, w)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=positions
        )
        stream = Mock()
        calls = Mock()
        event = object()
        cpu._in_graph_ws.stage_query_d2h = calls.copy_query
        calls.copy_query.return_value = event
        backend.forward_indexer_compressor = calls.write_keys
        stream.wait_event = calls.join_copy
        with (
            patch.object(cpu_indexer, "get_current_stream", return_value=stream),
            patch(
                "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_wait_and_tail_merge"
            ) as merge,
        ):
            backend.forward_c4_indexer(x, q_lora, indexer, batch)
        self.assertEqual(
            [c[0] for c in calls.mock_calls], ["copy_query", "write_keys", "join_copy"]
        )
        stream.wait_event.assert_called_once_with(event)
        self.assertIs(backend.forward_indexer_compressor.call_args.kwargs["x"], x)
        torch.testing.assert_close(indexer.compute_q.call_args.args[1], positions[9:])
        torch.testing.assert_close(merge.call_args.kwargs["q"], q_lora[9:])
        torch.testing.assert_close(merge.call_args.kwargs["weights"], x[9:])
        self.assertEqual(
            cpu._in_graph_ws.stage_query_d2h.call_args.args[3], slice(0, 2)
        )
        self.assertEqual(cpu._in_graph_ws.projection_rows[0], 2)
        self.assertEqual(group.all_gather_into_tensor.call_args.args[0].shape, (12, 1))
        self.assertEqual(
            backend.hisparse_coordinator.swap_in_selected_pages.call_args.kwargs[
                "top_k_result"
            ].shape,
            raw.shape,
        )

    def test_stage_clocks_leave_absent_stages_zero(self):
        stage = c4_timing.C4Stage
        stamps = [0] * 32
        for slot in (-1, 0, 1):
            for pair in stage:
                stamps[pair.offset(slot)] = 100
                stamps[pair.offset(slot, True)] = 100 + (slot + 2) * 1000000
        stamps[stage.GATHER.offset(0)] = 0
        self.assertEqual(c4_timing.stage_intervals(stamps, -1)["swap_ms"], 1)
        self.assertEqual(c4_timing.stage_intervals(stamps, 0)["tp_gather_ms"], 0)
        self.assertEqual(c4_timing.stage_intervals(stamps, 1)["d2h_wait_ms"], 3)

    def test_sample_only_consecutive_decode_and_defer_readout(self):
        with TemporaryDirectory() as tmp, patch.object(c4_timing, "_event", _FakeEvent):
            timing = c4_timing.C4Timing(tmp, 5, 0)
            key = SimpleNamespace(size=32)
            batch = SimpleNamespace(batch_size=32, seq_lens_sum=1000)
            backend = Mock()
            backend.replay.return_value = object()

            def run(fid):
                value = timing.replay(backend, key, batch, fid)
                self.assertIs(value, backend.replay.return_value)
                self.assertIsNone(c4_timing.current_c4_sample.get())

            run(5)
            run(7)  # Forward 6 was a prefill.
            run(10)
            batch.batch_size = 30  # Same padded bucket.
            run(11)
            run(12)
            self.assertIsNone(timing.pending)
            for fid in (15, 16, 17):
                run(fid)
            timing.probe_end.complete = False
            run(18)
            self.assertFalse(timing.path.exists())
            timing.probe_end.complete = True
            run(19)
            saved = json.loads(timing.path.read_text())
            self.assertEqual(saved["forward"], 17)
            self.assertEqual(saved["bs"], 30)
            self.assertEqual(saved["period_ms"], 2)
            self.assertEqual(saved["graph_ms"], 1)
            self.assertEqual(saved["probe_ms"], 1)
            self.assertNotIn("layers", saved)
            self.assertEqual(backend.replay.call_count, 10)
            run(20)
            run(21)
            backend.replay.side_effect = RuntimeError("failed replay")
            with self.assertRaisesRegex(RuntimeError, "failed replay"):
                run(22)
            self.assertIsNone(c4_timing.current_c4_sample.get())
            self.assertIsNone(timing.pending)

    def test_automatic_budget_counts_only_allowed_physical_cores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu in range(88):
                node = root / f"cpu{cpu}/topology"
                node.mkdir(parents=True)
                core = cpu % 44
                (node / "thread_siblings_list").write_text(f"{core},{core + 44}\n")
            cpus = set(range(88))
            cores = _physical_core_count(cpus, root)
            self.assertEqual(cores, 44)
            self.assertEqual(_scoring_threads(0, cores, 4, 4), 11)
            self.assertEqual(_scoring_threads(22, cores, 4, 4), 22)
            self.assertEqual(_physical_core_count({0, 44, 45}, root), 2)
            self.assertEqual(_physical_core_count({0, 44, 45}, root / "absent"), 3)

    def test_predict_next_csa_skips_hca_and_scores_live_target_keys(self):
        from sglang.srt.models.deepseek_v4 import MQALayer

        # Two nonadjacent CSA layers, with a real first-layer Q and a
        # different predicted query for the target. Row 64 is written late.
        layers = []
        for layer_id, ratio in enumerate([0, 4, 128, 128, 4]):
            attention = torch.nn.Module()
            attention.layer_id, attention.compress_ratio = layer_id, ratio
            attention.indexer = (
                SimpleNamespace(
                    layer_id=layer_id,
                    use_fp4_indexer=False,
                    weight_scale=1.0,
                    compressor=object(),
                )
                if ratio == 4
                else None
            )
            layers.append(SimpleNamespace(self_attn=attention))
        link_index_prediction_layers(layers)
        source, target = layers[1].self_attn, layers[4].self_attn
        self.assertIs(source.indexer.next_index_attention(), target)
        self.assertFalse(hasattr(target.indexer, "next_index_attention"))

        q = torch.zeros(1, 1, 128).to(FP8_DTYPE)
        q[..., 0] = 1
        predicted_q = torch.zeros_like(q)
        predicted_q[..., 1] = 1
        weights = torch.ones(1, 1)
        target.fuse_wqa_wkv = True
        target.q_lora_rank = 1
        target.wqkv_a = lambda x: (torch.cat((2 * x, 23 * x), dim=-1), None)
        target._normalize_q_lora = lambda q: (q, q)
        target._compute_q_a = partial(MQALayer._compute_q_a, target)
        target.indexer.compute_weights = Mock(return_value=weights)
        target.indexer.compute_q = Mock(return_value=(predicted_q, weights))
        target.predict_index_query = partial(MQALayer.predict_index_query, target)
        table = torch.tensor([[1, 2]], dtype=torch.int32)
        with envs.SGLANG_INDEX_LAYER_AHEAD.override(True):
            meta = PagedIndexerMetadata(
                256,
                64,
                table,
                torch.tensor([65]),
                True,
                cpu_decode=True,
                cpu_write_locs=torch.tensor([128]),
            )
        buffers = {i: torch.zeros(3, 64 * 132, dtype=torch.uint8) for i in (1, 4)}
        for buf in buffers.values():
            buf[:, 64 * 128 :].view(torch.float32).fill_(1)
        keys = buffers[4][:, : 64 * 128].view(FP8_DTYPE).view(3, 64, 128)
        keys[1, 3, 1], keys[1, 11, 0] = 8, 12
        raw = torch.empty(1, 2, dtype=torch.int32)
        positions = torch.tensor([259])
        backend = C4IndexerBackendMixin()
        backend.forward_metadata = SimpleNamespace(
            indexer_metadata=meta,
            core_metadata=SimpleNamespace(
                positions=positions,
                c4_sparse_page_indices=raw,
                c4_sparse_raw_indices=raw,
            ),
        )
        backend.token_to_kv_pool = SimpleNamespace(
            layer_mapping={i: DeepSeekV4LayerItem(4, n) for n, i in enumerate(buffers)},
            get_host_index_k_buffers=lambda layer_id: (buffers[layer_id], None),
        )
        backend.hisparse_coordinator = Mock()
        backend.hisparse_coordinator.swap_in_selected_pages.return_value = raw
        backend._forward_prepare_normal = Mock(return_value=(q, weights))

        def write_key(x, layer_id, **_):
            if layer_id == target.layer_id:
                keys[2, 0, 1] = x.item()

        backend.forward_indexer_compressor = Mock(side_effect=write_key)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([0])
        )
        source_x, target_x = torch.tensor([[1.0]]), torch.tensor([[16.0]])
        backend.forward_c4_indexer(source_x, q, source.indexer, batch)
        target.indexer.compute_weights.assert_called_once_with(
            source_x, skip_scale=True
        )
        target.indexer.compute_q.assert_called_once_with(
            2 * source_x, positions, weights
        )
        self.assertIsNone(IndexPrediction.take(batch, 2))
        # Waiting here proves the worker can finish scoring history before
        # the target layer even enqueues its compressor.
        if meta.cpu_indexer.ahead_scoring == "early_worker":
            batch.index_prediction.history.result(timeout=60)
        backend.forward_c4_indexer(target_x, q, target.indexer, batch)
        self.assertEqual(set(raw[0].tolist()), {3, 64})
        self.assertEqual(backend._forward_prepare_normal.call_count, 1)
        self.assertEqual(backend.forward_indexer_compressor.call_count, 2)
        self.assertIsNone(batch.index_prediction)

    def test_csa_query_handoff_shares_the_source_topk_break(self):
        count = 21
        table = torch.tensor([[1, 2]], dtype=torch.int32)
        lengths = torch.zeros(1, dtype=torch.int32)
        inputs = torch.zeros(count, 1, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(1, 1)
        outputs = torch.full((count, 1, 1), -99, dtype=torch.int32)
        buffers = torch.zeros(count, 3, 64 * 132, dtype=torch.uint8)
        buffers[:, :, 64 * 128 :].view(torch.float32).fill_(1)
        keys = buffers[:, :, : 64 * 128].view(FP8_DTYPE).view(count, 3, 64, 128)
        layers = []
        for i in range(count):
            keys[i, 1, i, 0] = 4
            keys[i, 1, i + 1, 1] = 5
            layers.append(
                SimpleNamespace(
                    layer_id=2 * i,
                    use_fp4_indexer=False,
                    weight_scale=1,
                    compressor=object(),
                )
            )
            if i:
                target = SimpleNamespace(
                    layer_id=2 * i,
                    indexer=layers[i],
                    predict_index_query=lambda x, pos, i=i: (inputs[i], weights),
                )
                layers[i - 1].next_index_attention = lambda target=target: target

        backend = C4IndexerBackendMixin()
        backend._forward_prepare_normal = Mock(return_value=(inputs[0], weights))
        backend.forward_indexer_compressor = Mock()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_mapping={2 * i: DeepSeekV4LayerItem(4, i) for i in range(count)},
            get_host_index_k_buffers=lambda layer: (buffers[layer // 2], None),
        )
        backend.hisparse_coordinator = SimpleNamespace(
            swap_in_selected_pages=lambda top_k_result, **_: top_k_result
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([0])
        )
        core = SimpleNamespace(
            positions=torch.tensor([259]), c4_sparse_page_indices=outputs[0]
        )
        for mode in ("baseline", "split", "fused"):
            graph = bcg.BreakableCUDAGraph()
            recorder = Mock(
                retain_for_replay=bcg._weak_ref_if_tensor,
                register_eager_call=graph._break_fns.append,
                end_current_segment=lambda: graph._segments.append(Mock()),
            )
            lengths.zero_()
            with (
                envs.SGLANG_INDEX_LAYER_AHEAD.override(True),
                envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override(mode),
                envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override("target_main"),
                bcg.use_breakable_capture_recorder(recorder),
            ):
                backend.forward_metadata = SimpleNamespace(
                    core_metadata=core,
                    indexer_metadata=PagedIndexerMetadata(
                        256,
                        64,
                        table,
                        lengths,
                        True,
                        cpu_decode=True,
                        cpu_write_locs=torch.tensor([128]),
                    ),
                )
                for i, indexer in enumerate(layers):
                    core.c4_sparse_raw_indices = outputs[i]
                    backend.forward_c4_indexer(weights, weights, indexer, batch)
            recorder.end_current_segment()
            self.assertIsNone(batch.index_prediction)
            self.assertEqual(
                len(graph._break_fns), count + 2 if mode == "fused" else 2 * count + 1
            )
            self.assertEqual(len(graph._segments), len(graph._break_fns) + 1)

            # Replay with new queries, a newly written K, then an empty row.
            for dim, length in ((0, 64), (1, 65), (0, 0)):
                inputs.zero_()
                inputs[..., dim] = 1
                lengths.fill_(length)
                keys[-1, 2, 0, 1] = 8
                outputs.fill_(-99)
                with patch.object(bcg, "get_device_module", return_value=torch.cpu):
                    graph.replay()
                expected = [i + dim for i in range(count)] if length else [-1] * count
                if length == 65:
                    expected[-1] = 64
                self.assertEqual(outputs.flatten().tolist(), expected)

            # Reuse the 21-CSA capture, including zero-row and nonempty
            # samples. Timing must leave the graph and all selections intact.
            with (
                TemporaryDirectory() as tmp,
                patch.object(c4_timing, "_event", _FakeEvent),
                patch.object(bcg, "get_device_module", return_value=torch.cpu),
            ):
                probe = c4_timing.C4Timing(tmp, 5, 0)
                wrapper = SimpleNamespace(replay=lambda key, fb: graph.replay())
                key = SimpleNamespace(size=1)
                for base, length in ((5, 64), (10, 0)):
                    lengths.fill_(length)
                    for fid in range(base, base + 4):
                        probe.replay(
                            wrapper,
                            key,
                            SimpleNamespace(batch_size=1, seq_lens_sum=length * 4),
                            fid,
                        )
                        self.assertEqual(
                            outputs.flatten().tolist(),
                            list(range(count)) if length else [-1] * count,
                        )
                samples = [
                    json.loads(line) for line in probe.path.read_text().splitlines()
                ]
                self.assertEqual(len(samples), 2)
                for sample, slots in zip(samples, (64, 0), strict=True):
                    self.assertEqual(len(sample["layers"]), count)
                    self.assertEqual(
                        sample["probe_ms"],
                        sample["head_ms"]
                        + sample["prepare_gap_ms"]
                        + sum(
                            layer["preceding_ms"] + layer["gap_ms"] + layer["h2d_ms"]
                            for layer in sample["layers"]
                        )
                        + sample["tail_ms"],
                    )
                    for i, layer in enumerate(sample["layers"]):
                        self.assertEqual(layer["layer"], 2 * i)
                        self.assertEqual(layer["predicted"], i > 0)
                        self.assertEqual(
                            layer["staged_next"], mode != "baseline" and i < count - 1
                        )
                        self.assertEqual(layer["slots"], slots)
                        self.assertEqual(layer["gap_ms"], 1)
                        self.assertEqual(layer["h2d_ms"], 1)
                        self.assertEqual(layer["d2h_ms"], 0)
                        self.assertEqual(layer["k_wait_ms"], 0)
                        self.assertEqual(layer["select_ms"] > 0, bool(slots))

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
            ("cuda", True, 4096, False, False, Backend.FULL, Backend.BREAKABLE),
            ("cuda", True, 4096, True, False, Backend.FULL, Backend.BREAKABLE),
            ("cuda", True, 4096, False, False, Backend.BREAKABLE, Backend.BREAKABLE),
            ("cuda", True, 4096, False, False, Backend.DISABLED, Backend.DISABLED),
            ("cuda", True, 4096, False, True, Backend.FULL, Backend.FULL),
            ("cuda", False, 4096, False, False, Backend.FULL, Backend.FULL),
            ("cuda", True, 7168, False, False, Backend.FULL, Backend.FULL),
            ("xpu", True, 4096, False, False, Backend.FULL, Backend.BREAKABLE),
            ("xpu", True, 4096, True, False, Backend.FULL, Backend.DISABLED),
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

    def test_amx_opt_in_and_safe_fallback(self):
        self.addCleanup(_amx_backend.cache_clear)
        table = torch.tensor([[0]], dtype=torch.int32)
        pool = SimpleNamespace(
            get_host_index_k_buffers=lambda _: (
                torch.zeros(1, 64 * 132, dtype=torch.uint8),
                None,
            )
        )
        for enabled, heads, reason, selected in (
            (False, 64, "", False),
            (True, 7, "", False),
            (True, 64, "XTILEDATA unavailable", False),
            (True, 64, RuntimeError("optional build failed"), False),
            (True, 64, "", True),
        ):
            _amx_backend.cache_clear()
            default = SimpleNamespace(
                fp8_scores=Mock(return_value=torch.arange(18, dtype=torch.float32)),
            )
            accelerated = SimpleNamespace(
                amx_unavailable_reason=Mock(return_value=reason),
                fp8_scores=Mock(return_value=torch.arange(18, dtype=torch.float32)),
            )

            def load_kernel(*, amx=False):
                if amx and isinstance(reason, Exception):
                    raise reason
                return accelerated if amx else default

            with (
                self.subTest(enabled=enabled, heads=heads, reason=reason),
                envs.SGLANG_DSV4_CPU_INDEXER_AMX.override(enabled),
                patch(
                    "sglang.srt.layers.attention.dsv4.cpu_indexer._cpu_kernel",
                    side_effect=load_kernel,
                ) as loader,
            ):
                idx = PagedIndexerMetadata(
                    256, 64, table, torch.tensor([18]), True, cpu_decode=True
                ).cpu_indexer
                self.assertFalse(CPUDecodeIndexer(64).use_amx)
                out = torch.empty((1, 2), dtype=torch.int32)
                for _ in range(2):
                    idx.stage_query(
                        torch.zeros(1, heads, 128).to(FP8_DTYPE),
                        torch.ones(1, heads),
                        pool,
                        0,
                        1,
                        out.shape,
                    )
                    idx.write_topk(
                        out, fp8_dtype=FP8_DTYPE, preshuffle=False, weight_scale=1
                    )
                    self.assertEqual(set(out[0].tolist()), {16, 17})
                self.assertEqual(
                    accelerated.fp8_scores.call_count, 2 if selected else 0
                )
                self.assertEqual(default.fp8_scores.call_count, 0 if selected else 2)
                self.assertEqual(
                    loader.call_args_list.count(call(amx=True)),
                    int(enabled and heads == 64),
                )
                self.assertEqual(
                    accelerated.amx_unavailable_reason.call_count,
                    int(enabled and heads == 64 and not isinstance(reason, Exception)),
                )

    def test_late_amx_worker_failure_replaces_partial_scores(self):
        _amx_backend.cache_clear()
        self.addCleanup(_amx_backend.cache_clear)
        default = _cpu_kernel()
        unavailable = _cpu_kernel(amx=True).AMXUnavailable

        def partial_write(*args):
            args[-1][:16].fill_(float("inf"))
            raise unavailable("OpenMP worker 1 denied XTILEDATA")

        accelerated = SimpleNamespace(
            AMXUnavailable=unavailable,
            amx_unavailable_reason=lambda: "",
            fp8_scores=Mock(side_effect=partial_write),
        )
        keys = torch.ones(2, 64 * 128).to(FP8_DTYPE).view(torch.uint8)
        scales = torch.arange(128, dtype=torch.float32).reshape(2, 64)
        payload = torch.cat((keys, scales.view(torch.uint8)), dim=1)
        with patch(
            "sglang.srt.layers.attention.dsv4.cpu_indexer._cpu_kernel",
            side_effect=lambda *, amx=False: accelerated if amx else default,
        ):
            for _ in range(2):
                pending = _CPUIndexQuery(
                    torch.ones(1, 64, 128).to(FP8_DTYPE),
                    torch.ones(1, 64),
                    (payload, None),
                    [80],
                    (1, 2),
                    use_amx=True,
                )
                data = dict(score_ms=0, select_ms=0, k_wait_ms=0)
                pending.timing = SimpleNamespace(data=data)
                writer = Mock()
                writer.query.return_value = False
                result = pending.topk(
                    torch.tensor([[0, 1]], dtype=torch.int32),
                    page_size=64,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=1,
                    stable_lengths=[64],
                    writes_done=writer,
                )
                self.assertEqual(set(result[0].tolist()), {78, 79})
                self.assertFalse(data["amx"])
                writer.synchronize.assert_called_once()
            accelerated.fp8_scores.assert_called_once()

    def test_native_amx_refuses_silent_fallback(self):
        kernel = _cpu_kernel(amx=True)
        q = torch.zeros(64, 128)
        args = (
            torch.ones(64),
            torch.zeros(1, 4, 16, 8, 16, dtype=torch.uint8),
            torch.ones(1, 4, 16, 1),
            torch.tensor([0], dtype=torch.int32),
            16,
            _value_table(FP8_DTYPE),
        )
        with self.assertRaisesRegex(RuntimeError, "32 or 64 heads") as ctx:
            kernel.fp8_scores(q[:7], args[0][:7], *args[1:])
        self.assertNotIsInstance(ctx.exception, kernel.AMXUnavailable)
        if kernel.amx_unavailable_reason():
            with self.assertRaisesRegex(kernel.AMXUnavailable, "AMX unavailable"):
                kernel.fp8_scores(q, *args)
        self.assertTrue(_cpu_kernel().fp8_scores(q, *args).eq(0).all())

    def test_amx_request_returns_logical_topk_with_or_without_hardware(self):
        self.addCleanup(_amx_backend.cache_clear)
        # The first physical page appears last and has the largest scales.
        # Only its first 21 keys are valid. The second request skips scoring.
        scales = torch.arange(1, 129, dtype=torch.float32).reshape(2, 64).flip(0)
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            with self.subTest(dtype=dtype):
                keys = torch.ones(2, 64 * 128).to(dtype).view(torch.uint8)
                payload = torch.cat((keys, scales.view(torch.uint8)), dim=1)
                result = cpu_index_topk(
                    torch.ones(2, 64, 128).to(dtype),
                    torch.ones(2, 64),
                    (payload, None),
                    torch.tensor([[1, 0], [1, -1]], dtype=torch.int32),
                    [85, 2],
                    (2, 4),
                    page_size=64,
                    fp8_dtype=dtype,
                    preshuffle=False,
                    weight_scale=1,
                    use_amx=True,
                )
                self.assertEqual(sorted(result[0].tolist()), [81, 82, 83, 84])
                self.assertEqual(result[1].tolist(), [0, 1, -1, -1])

    def test_amx_paged_logits(self):
        kernel = _cpu_kernel(amx=True)
        reason = kernel.amx_unavailable_reason()
        if reason:
            self.skipTest(reason)
        baseline = _cpu_kernel()
        torch.manual_seed(291)
        # Integer queries and dyadic keys make the reduction exact. Check
        # every logit, including a page-aligned suffix and partial last tiles.
        table = torch.tensor([3, 0, 1, 4, 2], dtype=torch.int32)
        for heads in (32, 64):
            q = torch.randint(-3, 4, (heads, 128)).float()
            weights = torch.randint(-2, 3, (heads,)).float()
            for fp4 in (False, True):
                if fp4:
                    keys = torch.randint(256, (5, 4, 16, 4, 16), dtype=torch.uint8)
                    scales = torch.randint(125, 130, (5, 4, 16, 4), dtype=torch.uint8)
                    score, lut = kernel.fp4_scores, _value_table(None)
                else:
                    keys = (
                        torch.randint(-7, 8, (5, 4, 16, 8, 16))
                        .float()
                        .to(FP8_DTYPE)
                        .view(torch.uint8)
                    )
                    scales = torch.rand(5, 4, 16, 1)
                    score, lut = kernel.fp8_scores, _value_table(FP8_DTYPE)
                original = baseline.fp4_scores if fp4 else baseline.fp8_scores
                ref = original(q, weights, keys, scales, table, 301, lut)
                for alternate in (False, True):
                    if alternate and fp4:
                        keys = (
                            keys.permute(0, 3, 1, 2, 4)
                            .contiguous()
                            .permute(0, 2, 3, 1, 4)
                        )
                        scales = (
                            scales.permute(0, 3, 2, 1).contiguous().permute(0, 3, 2, 1)
                        )
                    elif alternate:
                        keys = keys.transpose(2, 3).contiguous().transpose(2, 3)
                    for offset, length in (
                        (0, 0),
                        (0, 1),
                        (0, 15),
                        (0, 16),
                        (0, 17),
                        (0, 301),
                        (64, 237),
                    ):
                        with self.subTest(
                            heads=heads,
                            fp4=fp4,
                            alternate=alternate,
                            offset=offset,
                            length=length,
                        ):
                            storage = torch.full((length + 2,), -torch.inf)
                            score(
                                q,
                                weights,
                                keys,
                                scales,
                                table[offset // 64 :],
                                length,
                                lut,
                                2,
                                storage[1:-1],
                            )
                            torch.testing.assert_close(
                                storage[1:-1],
                                ref[offset : offset + length],
                                rtol=0,
                                atol=0,
                            )
                            self.assertTrue(storage[[0, -1]].isneginf().all())

    def test_avx512_topk_exact_values_and_first_ties(self):
        kernel = _cpu_kernel()
        available = kernel.avx512_topk_available()
        torch.manual_seed(807)
        for n, k in ((1, 1), (15, 3), (16, 16), (17, 9), (97, 33), (8653, 512)):
            tied = torch.zeros(n)
            tied[-1] = 10  # An early tie must never displace a later winner.
            special = torch.randint(-3, 4, (n,)).float()
            special[::7] = float("nan")
            special[1::5] = torch.inf
            special[2::11] = -torch.inf
            for scores in (
                torch.randn(n),
                tied,
                special,
                torch.full((n,), torch.nan),
                torch.arange(n).float(),
                torch.full((n,), -torch.inf),
            ):
                with self.subTest(n=n, k=k):
                    storage = torch.full((k + 2,), -1, dtype=torch.int32)
                    used = kernel.select_topk(scores, storage[1:-1])
                    self.assertEqual(used, available)
                    if used:
                        # A stable descending sort ranks NaNs first and
                        # breaks cutoff ties by original logical position.
                        expected = scores.argsort(descending=True, stable=True)[:k]
                        expected = expected.sort().values
                    else:
                        expected = scores.topk(k, sorted=False).indices
                    self.assertEqual(storage[1:-1].tolist(), expected.tolist())
                    self.assertEqual(storage[[0, -1]].tolist(), [-1, -1])

    def test_batch_topk_ragged_paged_inputs(self):
        torch.manual_seed(2533)
        kernels = [_cpu_kernel()]
        amx = _cpu_kernel(amx=True)
        if not amx.amx_unavailable_reason():
            kernels.append(amx)
        rows = [(0, 865), (2, 513), (3, 641)]
        table = torch.randint(0, 17, (5, 30), dtype=torch.int32)[:, ::2]
        for r, n in rows:
            table[r, (n + 63) // 64 :] = -1
        table[1].fill_(-1)
        table[4].fill_(-1)
        for kernel in kernels:
            for fp4 in (False, True):
                heads = 32 if fp4 else 64
                q = torch.randint(-3, 4, (5, heads, 128)).float()
                q[2].zero_()
                w = torch.randn(5, heads)
                if fp4:
                    keys = torch.randint(
                        256, (17, 4, 4, 16, 16), dtype=torch.uint8
                    ).permute(0, 2, 3, 1, 4)
                    sf = torch.randint(
                        124, 130, (17, 4, 16, 4), dtype=torch.uint8
                    ).permute(0, 3, 2, 1)
                    score, batch = kernel.fp4_scores, kernel.fp4_batch_topk
                else:
                    keys = (
                        torch.randn(17, 4, 8, 16, 16)
                        .to(FP8_DTYPE)
                        .view(torch.uint8)
                        .transpose(2, 3)
                    )
                    sf = torch.rand(17, 4, 16, 1)
                    score, batch = kernel.fp8_scores, kernel.fp8_batch_topk
                lut = _value_table(None if fp4 else FP8_DTYPE)
                for simd in (False, True):
                    expected = torch.full((5, 512), -77, dtype=torch.int32)
                    for r, n in rows:
                        logits = score(q[r], w[r], keys, sf, table[r], n, lut)
                        if simd and kernel.avx512_topk_available():
                            ids = (
                                logits.argsort(descending=True, stable=True)[:512]
                                .sort()
                                .values
                            )
                        else:
                            ids = logits.topk(512, sorted=False).indices
                        expected[r].copy_(ids)
                    for threads in (1, 4):
                        with self.subTest(fp4=fp4, simd=simd, threads=threads):
                            out = torch.full_like(expected, -77)
                            hits, ns = batch(
                                q,
                                w,
                                keys,
                                sf,
                                table,
                                rows,
                                lut,
                                threads,
                                out,
                                simd,
                                True,
                            )
                            self.assertEqual(
                                hits,
                                len(rows)
                                if simd and kernel.avx512_topk_available()
                                else 0,
                            )
                            self.assertGreaterEqual(ns, 0)
                            torch.testing.assert_close(out, expected)
                for invalid in (
                    [(1, 513)],
                    [(3, 641), (3, 641)],
                    [(0, 512)],
                    [(5, 513)],
                ):
                    with self.assertRaises(RuntimeError):
                        batch(q, w, keys, sf, table, invalid, lut, 4, out, True)

    def test_batch_and_deferred_rows_observe_writer(self):
        table = torch.tensor([[0, 1], [2, -1], [3, -1], [4, -1]], dtype=torch.int32)
        lengths = [70, 64, 33, 2]
        payload = torch.zeros(5, 64 * 132, dtype=torch.uint8)
        payload[:, : 64 * 128].view(FP8_DTYPE).fill_(1)
        scales = payload[:, 64 * 128 :].view(torch.float32)
        scales.copy_(torch.arange(64).float())
        scales[1].zero_()
        q = torch.ones(4, 64, 128).to(FP8_DTYPE)
        weights = torch.ones(4, 64)
        pending = _CPUIndexQuery(
            q,
            weights,
            (payload, None),
            lengths,
            (5, 3),
            use_batch=True,
            use_avx512_topk=True,
        )
        data = dict(score_ms=0, select_ms=0, k_wait_ms=0)
        pending.timing = SimpleNamespace(data=data)
        writer = Mock()
        writer.query.return_value = False
        writer.synchronize.side_effect = lambda: scales[1, 4].fill_(999)
        out = pending.topk(
            table,
            page_size=64,
            fp8_dtype=FP8_DTYPE,
            preshuffle=False,
            weight_scale=1,
            stable_lengths=[64, 64, 33, 2],
            writes_done=writer,
            num_threads=2,
        )
        writer.synchronize.assert_called_once()
        self.assertEqual(data["batch_rows"], 2)
        self.assertEqual(data["batch_calls"], 1)
        self.assertEqual(data["deferred"], 1)
        self.assertEqual(
            data["avx512_topk_rows"], 3 if _cpu_kernel().avx512_topk_available() else 0
        )
        self.assertEqual(
            out[:3].sort(dim=1).values.tolist(),
            [[62, 63, 68], [61, 62, 63], [30, 31, 32]],
        )
        self.assertEqual(out[3:].tolist(), [[0, 1, -1], [-1, -1, -1]])

    def test_batch_amx_failure_retries_all_rows(self):
        _amx_backend.cache_clear()
        self.addCleanup(_amx_backend.cache_clear)
        original = _cpu_kernel()
        unavailable = _cpu_kernel(amx=True).AMXUnavailable

        def fail(*args):
            args[8].fill_(99)
            raise unavailable("worker denied")

        accelerated = SimpleNamespace(
            AMXUnavailable=unavailable,
            amx_unavailable_reason=lambda: "",
            fp8_scores=Mock(),
            fp8_batch_topk=Mock(side_effect=fail),
        )
        payload = torch.zeros(2, 64 * 132, dtype=torch.uint8)
        payload[:, : 64 * 128].view(FP8_DTYPE).fill_(1)
        payload[:, 64 * 128 :].view(torch.float32).copy_(torch.arange(64).float())
        with (
            envs.SGLANG_DSV4_CPU_INDEXER_BATCH.override(True),
            envs.SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK.override(True),
            envs.SGLANG_DSV4_CPU_INDEXER_AMX.override(True),
            patch(
                "sglang.srt.layers.attention.dsv4.cpu_indexer._cpu_kernel",
                side_effect=lambda *, amx=False: accelerated if amx else original,
            ),
        ):
            idx = PagedIndexerMetadata(
                256,
                64,
                torch.tensor([[0], [1]], dtype=torch.int32),
                torch.tensor([37, 64]),
                True,
                cpu_decode=True,
            ).cpu_indexer
            self.assertTrue(idx.use_batch and idx.use_avx512_topk)
            self.assertFalse(CPUDecodeIndexer(64).use_batch)
            for _ in range(2):
                result = torch.empty(2, 2, dtype=torch.int32)
                idx.stage_query(
                    torch.ones(2, 64, 128).to(FP8_DTYPE),
                    torch.ones(2, 64),
                    SimpleNamespace(get_host_index_k_buffers=lambda _: (payload, None)),
                    0,
                    2,
                    result.shape,
                )
                idx.write_topk(
                    result, fp8_dtype=FP8_DTYPE, preshuffle=False, weight_scale=1
                )
                self.assertEqual(
                    result.sort(dim=1).values.tolist(), [[35, 36], [62, 63]]
                )
        accelerated.fp8_batch_topk.assert_called_once()
        accelerated.fp8_scores.assert_not_called()

    def test_tiled_scores_match_single_keys_bit_for_bit(self):
        torch.manual_seed(109)
        q = torch.randn(64, 128)
        weights = torch.randn(64)
        pages = torch.tensor([2, 0], dtype=torch.int32)
        for fp4 in (False, True):
            with self.subTest(fp4=fp4):
                if fp4:
                    keys = torch.randint(256, (3, 4, 16, 4, 16), dtype=torch.uint8)
                    scales = torch.randint(122, 132, (3, 4, 16, 4), dtype=torch.uint8)
                    score, values = _cpu_kernel().fp4_scores, _value_table(None)
                else:
                    keys = torch.randn(3, 4, 16, 8, 16).to(FP8_DTYPE).view(torch.uint8)
                    scales = torch.rand(3, 4, 16, 1)
                    score, values = _cpu_kernel().fp8_scores, _value_table(FP8_DTYPE)

                # Give each physical key its own page. A length of one uses the
                # single-key implementation even on an AVX-512 host.
                single_keys = keys.flatten(0, 2)[:, None, None].expand(
                    -1, 1, 16, -1, -1
                )
                single_scales = scales.flatten(0, 2)[:, None, None].expand(
                    -1, 1, 16, -1
                )
                slots = (
                    pages[:, None] * 64 + torch.arange(64, dtype=torch.int32)
                ).flatten()
                reference = torch.cat(
                    [
                        score(
                            q,
                            weights,
                            single_keys,
                            single_scales,
                            slots[i : i + 1],
                            1,
                            values,
                        )
                        for i in range(83)
                    ]
                )
                for length in (0, 15, 16, 17, 64, 83):
                    storage = torch.full((length + 2,), -torch.inf)
                    score(
                        q,
                        weights,
                        keys,
                        scales,
                        pages,
                        length,
                        values,
                        2,
                        storage[1:-1],
                    )
                    self.assertTrue(
                        torch.equal(
                            storage[1:-1].view(torch.int32),
                            reference[:length].view(torch.int32),
                        )
                    )
                    self.assertTrue(storage[[0, -1]].isneginf().all())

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
        meta = PagedIndexerMetadata(
            256,
            64,
            table,
            lengths,
            True,
            cpu_decode=True,
            cpu_write_locs=torch.tensor([67]),
        )
        self.assertEqual(meta.cpu_indexer.stable_lengths, [64, 70, 64, 0, 0])
        fused = torch.zeros(4, 64 * 132, dtype=torch.uint8)
        keys = fused[:, : 64 * 128].view(FP8_DTYPE).reshape(4, 64, 128)
        fused[:, 64 * 128 :].view(torch.float32).fill_(1)
        keys[2, 11, 0], keys[3, 2, 0] = 5, 7
        q = torch.zeros(5, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(5, 1)
        pending = _CPUIndexQuery(
            q, weights, (fused, None), meta.cpu_indexer.lengths, (5, 1)
        )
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

        def score(q, w, k, s, pages, length, values, num_threads, out=None):
            if not writer.synchronize.called:
                visible = pages[: (length + 63) // 64].tolist()
                self.assertNotIn(1, visible)
                history_pages.append(visible)
            return native_score(q, w, k, s, pages, length, values, num_threads, out)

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
                stable_lengths=meta.cpu_indexer.stable_lengths,
                writes_done=writer,
            )
        writer.synchronize.assert_called_once()
        pending.query_ready.synchronize.assert_called_once()
        self.assertEqual(result[:, 0].tolist(), [67, 66, 11, 3, -1])

    def test_prediction_observes_target_writes_between_rows(self):
        with envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override("early_worker"):
            indexer = CPUDecodeIndexer(64)
        table = torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.int32)
        indexer.prepare(table, torch.tensor([65, 65, 0]), torch.tensor([128, 256]))
        buffer = torch.zeros(5, 64 * 132, dtype=torch.uint8)
        buffer[:, 64 * 128 :].view(torch.float32).fill_(1)
        keys = buffer[:, : 64 * 128].view(FP8_DTYPE).view(5, 64, 128)
        keys[1, 0, 0] = keys[3, 0, 0] = 4
        pool = SimpleNamespace(get_host_index_k_buffers=lambda _: (buffer, None))
        q = torch.ones(3, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(3, 1)
        batch = SimpleNamespace(req_pool_indices=torch.arange(3))
        opts = dict(fp8_dtype=FP8_DTYPE, preshuffle=False, weight_scale=1)
        out = torch.empty(3, 1, dtype=torch.int32)
        device_out = SimpleNamespace(device=torch.device("cuda"), copy_=out.copy_)
        native_score = _cpu_kernel().fp8_scores

        def write_keys():
            keys[2, 0, 0] = keys[4, 0, 0] = 12

        for ready in (False, True):
            keys[2, 0, 0] = keys[4, 0, 0] = 0
            started, resume = Event(), Event()
            self.addCleanup(resume.set)
            lengths = []
            writer = Mock()
            writer.query.return_value = ready
            writer.synchronize.side_effect = write_keys
            stream = Mock()
            stream.record_event.return_value = writer

            def score(*args, **kwargs):
                lengths.append(args[5])
                if len(lengths) == 1:
                    started.set()
                    self.assertTrue(resume.wait(30))
                return native_score(*args, **kwargs)

            with (
                self.subTest(ready=ready),
                patch(
                    "sglang.srt.layers.attention.dsv4.cpu_indexer.detailed_annotations_enabled",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.dsv4.cpu_indexer.forward_nvtx_range",
                    side_effect=lambda _: nullcontext(),
                ) as spans,
                patch(
                    "sglang.srt.layers.attention.dsv4.cpu_indexer._cpu_kernel",
                    return_value=SimpleNamespace(fp8_scores=score),
                ),
            ):
                indexer.predict(batch, 1, q, weights, pool, out.shape, **opts)
                prediction = IndexPrediction.take(batch, 1)
                self.assertTrue(started.wait(30))
                if ready:
                    write_keys()
                wait_history = prediction.history.result

                def join():
                    # The target has submitted its writer. Let the worker
                    # finish the first prefix and pick how to score row 1.
                    resume.set()
                    return wait_history(timeout=30)

                with (
                    patch.object(prediction.history, "result", side_effect=join),
                    patch.object(
                        torch,
                        "get_device_module",
                        return_value=SimpleNamespace(current_stream=lambda _: stream),
                    ),
                ):
                    indexer._write_local_topk(device_out, prediction=prediction, **opts)
                stream.record_event.assert_called_once()
                spans.assert_any_call(
                    f"c4_index.finish layer=1 deferred={1 if ready else 2}"
                )
                self.assertEqual(
                    call("c4_index.wait_key_writes") in spans.call_args_list, not ready
                )
                self.assertEqual(lengths, [64, 65, 1] if ready else [64, 64, 1, 1])
                self.assertEqual(writer.synchronize.call_count, int(not ready))
                self.assertEqual(out[:, 0].tolist(), [64, 64, -1])

    def test_predicted_query_scoring_controls(self):
        q = torch.ones(1, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(1, 1)
        buf = torch.zeros(3, 64 * 132, dtype=torch.uint8)
        buf[:, 64 * 128 :].view(torch.float32).fill_(1)
        keys = buf[:, : 64 * 128].view(FP8_DTYPE).view(3, 64, 128)
        keys[1, 3, 0] = 4
        pool = SimpleNamespace(get_host_index_k_buffers=lambda _: (buf, None))
        batch = SimpleNamespace(req_pool_indices=torch.tensor([0]))
        out = torch.empty(1, 1, dtype=torch.int32)
        opts = dict(fp8_dtype=FP8_DTYPE, preshuffle=False, weight_scale=1)
        score = _CPUIndexQuery.score_history
        for mode in ("auto", "early_worker", "target_worker", "target_main"):
            threads = []

            def record_thread(*args, **kwargs):
                threads.append(get_ident())
                return score(*args, **kwargs)

            with (
                self.subTest(mode=mode),
                envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override(mode),
                patch.object(_CPUIndexQuery, "score_history", record_thread),
            ):
                idx = CPUDecodeIndexer(64)
                expected = "target_main" if mode == "auto" else mode
                self.assertEqual(idx.ahead_scoring, expected)
                idx.prepare(
                    torch.tensor([[1, 2]]), torch.tensor([65]), torch.tensor([128])
                )
                keys[2, 0, 0] = 0
                idx.predict(batch, 4, q, weights, pool, out.shape, **opts)
                pred = IndexPrediction.take(batch, 4)
                if mode == "early_worker":
                    pred.history.result(timeout=30)
                else:
                    self.assertEqual(threads, [])
                keys[2, 0, 0] = 12
                idx.write_topk(out, prediction=pred, **opts)
                self.assertEqual(len(threads), 1)
                self.assertEqual(threads[0] == get_ident(), expected == "target_main")
                self.assertEqual(out.item(), 64)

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
        meta = PagedIndexerMetadata(256, 64, table, lengths, True, cpu_decode=True)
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
        pool.c4_indexer_kv_pool = object.__new__(DeepSeekV4IndexerPool)
        pool.c4_indexer_kv_pool.uses_aiter_fp4_layout = False
        pool.c4_indexer_kv_pool.host_buffers = [torch.zeros_like(fused), fused]
        backend = C4IndexerBackendMixin()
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

        def write_key(**_):
            self.assertTrue(
                backend._forward_prepare_normal.call_args.kwargs["skip_compressor"]
            )
            self.assertIsNotNone(meta.cpu_indexer.pending)

        backend.forward_indexer_compressor = Mock(side_effect=write_key)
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
            patch(
                "sglang.srt.layers.attention.dsv4.indexer.aiter_can_use_preshuffle_paged_mqa",
                return_value=False,
            ),
        ):
            for slot, capturer in ((3, None), (6, Mock())):
                capture.return_value = capturer
                keys[2, slot, 0] = 4
                backend.forward_c4_indexer(
                    torch.empty(2, 1), torch.empty(2, 1), indexer, batch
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
        self.assertEqual(backend.forward_indexer_compressor.call_count, 2)

    def test_multistream_decode_joins_before_cpu_indexer(self):
        from sglang.srt.models.deepseek_v4 import MQALayer

        main, kv, compressor, indexer = (Mock() for _ in range(4))
        layer = Mock(fuse_wqa_wkv=False, alt_streams=[kv, compressor, indexer])
        x = torch.empty(1)
        layer._compute_q_a.return_value = (x, x)
        backend = Mock()
        backend.forward_metadata.indexer_metadata.cpu_decode = True

        def run_indexer(**kwargs):
            self.assertEqual(
                main.wait_stream.call_args_list, [call(kv), call(compressor)]
            )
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
        self.assertEqual(use_stream.call_args_list, [call(kv), call(compressor)])

    def test_cpu_topk_uses_live_inputs_on_each_replay(self):
        self._check_live_inputs_on_replay(False)
        for mode in ("early_worker", "target_worker", "target_main"):
            with (
                self.subTest(mode=mode),
                envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override(mode),
            ):
                self._check_live_inputs_on_replay(True)

    def _check_live_inputs_on_replay(self, layer_ahead):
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
            meta = PagedIndexerMetadata(
                256,
                64,
                table,
                lengths,
                True,
                cpu_decode=True,
                cpu_write_locs=write_locs,
            )
            batch = SimpleNamespace(req_pool_indices=torch.arange(2))
            for layer, out in enumerate(outs):
                prediction = IndexPrediction.take(batch, layer)
                if prediction is None:
                    meta.cpu_indexer.stage_query(q, weights, pool, layer, 2, out.shape)
                meta.cpu_indexer.write_topk(
                    out,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=1,
                    prediction=prediction,
                )
                if layer_ahead and layer == 0:
                    meta.cpu_indexer.predict(
                        batch,
                        1,
                        q,
                        weights,
                        pool,
                        out.shape,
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
            self.assertEqual(meta.cpu_indexer.stable_lengths, stable)
            self.assertEqual([out[:, 0].tolist() for out in outs], expected)

    @unittest.skipUnless(
        torch.cuda.is_available() or torch.xpu.is_available(),
        "requires accelerator graphs and a mapped host allocation",
    )
    def test_decode_graph_replays_index_store_cpu_topk_and_gpu_consumer(self):
        schedules = [
            (mode, True) for mode in ("baseline", "split", "fused", "in_graph")
        ]
        if torch.cuda.is_available() and not torch.version.hip:
            schedules.append(("in_graph", False))
        for mode, layer_ahead in schedules:
            with (
                self.subTest(mode=mode, layer_ahead=layer_ahead),
                envs.SGLANG_INDEX_LAYER_AHEAD.override(layer_ahead),
                envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override(mode),
                envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override("target_main"),
            ):
                self._check_decode_graph_replay(mode)

    def _check_decode_graph_replay(self, mode):
        device = "cuda" if torch.cuda.is_available() else "xpu"
        device_module = torch.get_device_module(device)
        before_pool = device_module.memory_allocated()
        pool = DeepSeekV4IndexerPool(
            size=256,
            page_size=64,
            dtype=torch.uint8,
            index_head_dim=128,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
            use_fp4_indexer=False,
            offload_to_cpu=True,
        )
        self.assertEqual(device_module.memory_allocated(), before_pool)
        self.assertTrue(
            all(
                buf.device.type == "cpu" and buf.is_pinned()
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
        for layer, slots in enumerate(([133, 73], [145, 76])):
            pool.set_index_k_scale_buffer(
                layer,
                torch.tensor(slots, device=device),
                keys,
                torch.tensor([1.0, 2.0], device=device),
            )
            pool.set_index_k_scale_buffer(
                layer,
                torch.tensor([64 + 13 + layer], device=device),
                second_head_key.to(FP8_DTYPE),
                scales[:1],
            )
        locations = torch.tensor([64, 0], device=device)
        table = torch.tensor([[2, 1], [3, 0]], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([260, 1], dtype=torch.int32, device=device)
        outputs = torch.empty((2, 2, 2), dtype=torch.int32, device=device)
        raw_indices = torch.empty_like(outputs[0])
        core = SimpleNamespace(
            positions=torch.arange(2, device=device),
            c4_sparse_page_indices=raw_indices,
            c4_sparse_raw_indices=None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=core.positions
        )
        backend = C4IndexerBackendMixin()
        backend.token_to_kv_pool = SimpleNamespace(
            sources_by_ratio={4: [0, 1]},
            layer_mapping=[DeepSeekV4LayerItem(4, i) for i in range(2)],
            get_host_index_k_buffers=pool.get_host_buffers,
        )
        backend.hisparse_coordinator = SimpleNamespace(
            raw_indices_buffer=raw_indices,
            swap_in_selected_pages=lambda layer_id, top_k_result, **_: outputs[
                layer_id
            ].copy_(top_k_result),
        )

        def prepare(skip_compressor, x, q_lora, **_):
            self.assertTrue(skip_compressor)
            return q_lora.to(FP8_DTYPE), x.clone()

        backend._forward_prepare_normal = prepare
        backend.forward_indexer_compressor = lambda layer_id, **_: (
            pool.set_index_k_scale_buffer(layer_id, locations, keys, scales)
        )
        indexers = [
            SimpleNamespace(
                use_fp4_indexer=False, layer_id=i, weight_scale=1, compressor=object()
            )
            for i in range(2)
        ]
        target = SimpleNamespace(
            layer_id=1,
            indexer=indexers[1],
            predict_index_query=lambda x, positions: (q.to(FP8_DTYPE), weights.clone()),
        )
        layer_ahead = envs.SGLANG_INDEX_LAYER_AHEAD.get()
        if layer_ahead:
            indexers[0].next_index_attention = lambda: target
        second_q = q if layer_ahead else q.clone()
        second_weights = weights if layer_ahead else weights.clone()

        def step():
            backend.forward_metadata = SimpleNamespace(
                core_metadata=core,
                indexer_metadata=PagedIndexerMetadata(
                    256,
                    64,
                    table.clone(),
                    seq_lens // 4,
                    True,
                    cpu_decode=True,
                    cpu_write_locs=locations,
                ),
            )
            # Both the same-layer and predicted writer events must belong to
            # the current replay, including replays after empty capture rows.
            backend.forward_c4_indexer(weights, q, indexers[0], batch)
            backend.forward_c4_indexer(second_weights, second_q, indexers[1], batch)

        with patch(
            "sglang.srt.layers.attention.dsv4.indexer.get_global_indexer_capturer",
            return_value=None,
        ):
            step()  # Warm the index store and verify eager execution.
            eager = outputs.cpu().sort(dim=-1).values.tolist()
            self.assertEqual(eager, [[[5, 64], [-1, -1]], [[17, 64], [-1, -1]]])
            seq_lens.zero_()
            device_module.synchronize()
            graph = bcg.BreakableCUDAGraph()
            with bcg.BreakableCUDAGraphCapture(
                graph,
                pool=device_module.graph_pool_handle(),
                stream=device_module.Stream(),
            ):
                step()
            expected_breaks = (
                3
                if mode == "in_graph" and device == "cuda"
                else 4
                if mode in ("fused", "in_graph")
                else 5
            )
            self.assertEqual(len(graph._break_fns), expected_breaks)

        # First replay grows beyond the dummy capture lengths. The next replay
        # swaps physical pages, appends different keys, and activates a padded row.
        seq_lens.copy_(torch.tensor([260, 1]))
        graph.replay()
        self.assertEqual(outputs.cpu().sort(dim=-1).values.tolist(), eager)
        locations.copy_(torch.tensor([129, 192]))
        scales.fill_(3)
        table[0].copy_(torch.tensor([1, 2]))
        seq_lens.copy_(torch.tensor([264, 4]))
        graph.replay()
        self.assertEqual(
            outputs.cpu().sort(dim=-1).values.tolist(),
            [[[9, 65], [-1, 0]], [[12, 65], [-1, 0]]],
        )
        if not layer_ahead:
            # Changing only the second CSA's input must leave the first TopK intact.
            second_q[:, 1, 0] = 0
            second_q[:, 1, 1] = 1
            second_weights[:, 0] = 0
            second_weights[:, 1] = 1
            graph.replay()
            self.assertEqual(
                outputs.cpu().sort(dim=-1).values.tolist(),
                [[[9, 65], [-1, 0]], [[14, 65], [-1, 0]]],
            )
        # Only Q and the head weights change on this replay.
        q[:, 1, 0] = 0
        q[:, 1, 1] = 1
        weights[:, 0] = 0
        weights[:, 1] = 1
        graph.replay()
        self.assertEqual(
            outputs.cpu().sort(dim=-1).values.tolist(),
            [[[13, 65], [-1, 0]], [[14, 65], [-1, 0]]],
        )
        if device == "cuda":
            with TemporaryDirectory() as tmp:
                probe = c4_timing.C4Timing(tmp, 5, 0)
                wrapper = SimpleNamespace(replay=lambda key, fb: graph.replay())
                key = SimpleNamespace(size=2)
                batch.batch_size, batch.seq_lens_sum = 2, 268
                for fid in (5, 6, 7):
                    probe.replay(wrapper, key, batch, fid)
                self.assertEqual(
                    outputs.cpu().sort(dim=-1).values.tolist(),
                    [[[13, 65], [-1, 0]], [[14, 65], [-1, 0]]],
                )
                probe.replay(wrapper, key, batch, 8)
                saved = json.loads(probe.path.read_text())
                self.assertEqual(len(saved["layers"]), 2)
                for layer in saved["layers"]:
                    self.assertGreaterEqual(layer["d2h_ms"], 0)
                    self.assertGreaterEqual(layer["gap_ms"], 0)
                    self.assertGreaterEqual(layer["h2d_ms"], 0)

    def test_compact_tail_matches_full_merge_and_handles_ties(self):
        kernel = _cpu_kernel()
        # Tail, interior, two dirty slots, no dirty slots, short, exactly K
        # clean, all NaN. More than one SIMD vector of cutoff ties.
        rows, k = 7, 17
        lengths = torch.tensor([63, 56, 53, 45, 5, 18, 54], dtype=torch.int32)
        pages = torch.arange(rows, dtype=torch.int32)[:, None]
        writes = torch.tensor([62, 65, 128, 130, 256, 337, 437])
        payload = torch.zeros((rows, 64 * 132), dtype=torch.uint8)
        payload[:, : 64 * 128].view(FP8_DTYPE).view(rows, 64, 128)[:, :, 0] = 1
        sf = payload[:, 64 * 128 :].view(torch.float32)
        sf.fill_(1)
        sf[0, [1, 35, 44, 62]] = 3
        sf[1, 1] = 2
        sf[-1].fill_(float("nan"))
        keys, scales = index_key_views(payload, None, 64, False, False)
        q = torch.ones(rows, 1, 128)
        w = torch.ones(rows, 1)
        lut = _value_table(FP8_DTYPE)
        for batch, simd in ((True, True), (True, False), (False, True)):
            for compact in (False, True):
                dirty = torch.empty(rows, 10, dtype=torch.int32)
                kernel.build_dirty_meta(
                    pages, lengths, writes, 64, k, 0, rows, dirty, compact
                )
                idx = torch.empty(rows, k, dtype=torch.int32)
                scores = torch.full((rows, k), -42.0)
                kernel.fp8_hist_topk(
                    q,
                    w,
                    keys,
                    scales,
                    pages,
                    dirty,
                    lut,
                    2,
                    idx,
                    scores,
                    False,
                    simd,
                    batch,
                )
                if compact:
                    self.assertEqual(dirty[:, 3].tolist(), [1, 1, 0, 0, 0, 1, 1])
                    # Poison unused values, including the old worst slot.
                    scores[dirty[:, 3].bool(), 2:] = -1e7
                merged = torch.empty_like(idx)
                kernel.fp8_tail_merge(
                    idx, scores, dirty, q, w, keys, scales, lut, 0, 0, merged
                )
                if not compact:
                    reference = merged
                else:
                    self.assertTrue(torch.equal(reference, merged))
                    self.assertIn(62, merged[0].tolist())
                    self.assertEqual(sorted(merged[-1].tolist()), list(range(k)))
        kernel.build_dirty_meta(pages, lengths, writes, 64, 1, 0, rows, dirty, True)
        self.assertFalse(dirty[:, 3].any())

    def test_dirty_slot_hist_topk_and_tail_merge_exact_parity(self):
        import math

        from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _cpu_kernel,
            _dequantize_query,
            _value_table,
            cpu_index_topk,
        )

        def deterministic_ref_topk(
            scores_row: list[float], length: int, k: int
        ) -> list[int]:
            if length <= k:
                return sorted(list(range(length)) + [-1] * (k - length))
            ranked = sorted(
                range(length),
                key=lambda p: (
                    0 if math.isnan(scores_row[p]) else 1,
                    0.0 if math.isnan(scores_row[p]) else -scores_row[p],
                    p,
                ),
            )
            return sorted(ranked[:k])

        def random_finite_fp8_bytes(shape: tuple[int, ...]) -> torch.Tensor:
            t = torch.randint(0, 254, shape, dtype=torch.uint8)
            # In float8_e4m3fn, 0x7F (127) and 0xFF (255) encode NaN.
            t = torch.where(t == 0x7F, torch.tensor(0x7E, dtype=torch.uint8), t)
            return t

        torch.manual_seed(2026)
        kernel = _cpu_kernel()
        page_size = 64
        num_pages = 10
        rows = 5
        heads = 32
        topk = 8

        page_table = torch.tensor(
            [
                [1, 2, 3],
                [2, 4, 5],
                [6, 0, 0],
                [7, 8, 9],
                [3, 1, 6],
            ],
            dtype=torch.int32,
        )
        lengths = torch.tensor([145, 9, 5, 0, 129], dtype=torch.int32)
        write_locs = torch.tensor(
            [
                3 * 64 + 16,  # row 0 tail (pos 144) & row 4 interior (pos 16)
                2 * 64 + 8,  # row 1 tail (pos 8) & row 0 interior (pos 72)
                6 * 64 + 0,  # row 4 tail (pos 128) & row 2 pos 0
                1 * 64 + 3,  # row 0 interior (pos 3) & row 4 interior (pos 67)
            ],
            dtype=torch.int64,
        )
        dirty_meta = torch.empty((rows, 4 + 2 * 16), dtype=torch.int32)
        has_scored = kernel.build_dirty_meta(
            page_table, lengths, write_locs, page_size, topk, 0, rows, dirty_meta
        )
        self.assertTrue(has_scored)
        self.assertEqual(dirty_meta[1, 0].item(), 9)
        self.assertEqual(dirty_meta[1, 1].item(), 1)
        self.assertEqual(dirty_meta[1, 2].item(), 1)
        self.assertEqual(dirty_meta[0, 2].item(), 0)
        self.assertGreaterEqual(dirty_meta[0, 1].item(), 2)

        for is_fp4 in (False, True):
            for preshuffle in (False, True) if not is_fp4 else (False,):
                page_bytes = page_size * (68 if is_fp4 else 132)
                payload = random_finite_fp8_bytes((num_pages, page_bytes))
                keys_v, scales_v = index_key_views(
                    payload, None, page_size, is_fp4, preshuffle
                )
                if is_fp4:
                    scales_v.random_(124, 130)
                    q_raw = (
                        torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8),
                        torch.randint(125, 129, (rows, heads, 4), dtype=torch.uint8),
                    )
                    values = _value_table(None)
                    score_fn = kernel.fp4_scores
                else:
                    scales_v.fill_(1.0)
                    # Force exact boundary ties and two explicit NaN slots (one historical,
                    # one live dirty slot at 3*64+16) to verify NaN & ascending-pos tie order.
                    for dup in range(2, 14):
                        keys_v[1, 0, dup].copy_(keys_v[1, 0, 1])
                    keys_v[1, 0, 5].fill_(0x7F)
                    keys_v[3, 1, 0].fill_(0x7F)
                    q_raw = random_finite_fp8_bytes((rows, heads, 128)).view(FP8_DTYPE)
                    values = _value_table(FP8_DTYPE)
                    score_fn = kernel.fp8_scores

                q_f32 = _dequantize_query(q_raw, FP8_DTYPE, False)
                w_f32 = (
                    torch.rand((rows, heads), dtype=torch.float32) + 0.2
                ).contiguous()

                full_scores = []
                for r in range(rows):
                    ln = int(lengths[r].item())
                    if ln > 0:
                        s_r = score_fn(
                            q_f32[r],
                            w_f32[r],
                            keys_v,
                            scales_v,
                            page_table[r],
                            ln,
                            values,
                            1,
                        ).tolist()
                    else:
                        s_r = []
                    full_scores.append(s_r)

                saved_slots = {}
                for slot in write_locs.tolist():
                    pg, sl = slot // page_size, slot % page_size
                    saved_slots[slot] = (
                        keys_v[pg, sl // 16, sl % 16].clone(),
                        scales_v[pg, sl // 16, sl % 16].clone(),
                    )

                for use_batch in (False, True):
                    for use_simd in (False, True):
                        for n_init, n_local in ((0, 0), (2, 2)):
                            for slot in saved_slots:
                                pg, sl = slot // page_size, slot % page_size
                                keys_v[pg, sl // 16, sl % 16].fill_(0xFF)

                            hist_idx = torch.empty((rows, topk), dtype=torch.int32)
                            hist_val = torch.empty((rows, topk), dtype=torch.float32)
                            hist_fn = (
                                kernel.fp4_hist_topk if is_fp4 else kernel.fp8_hist_topk
                            )
                            hist_fn(
                                q_f32,
                                w_f32,
                                keys_v,
                                scales_v,
                                page_table,
                                dirty_meta,
                                values,
                                2,
                                hist_idx,
                                hist_val,
                                False,
                                use_simd,
                                use_batch,
                                n_init,
                                n_local,
                            )

                            for slot, (k_bak, s_bak) in saved_slots.items():
                                pg, sl = slot // page_size, slot % page_size
                                keys_v[pg, sl // 16, sl % 16].copy_(k_bak)
                                scales_v[pg, sl // 16, sl % 16].copy_(s_bak)

                            merged = torch.empty((rows, topk), dtype=torch.int32)
                            merge_fn = (
                                kernel.fp4_tail_merge
                                if is_fp4
                                else kernel.fp8_tail_merge
                            )
                            merge_fn(
                                hist_idx,
                                hist_val,
                                dirty_meta,
                                q_f32,
                                w_f32,
                                keys_v,
                                scales_v,
                                values,
                                n_init,
                                n_local,
                                merged,
                            )

                            expected = []
                            for r in range(rows):
                                ln = int(lengths[r].item())
                                sr = list(full_scores[r])
                                if n_init > 0:
                                    for p in range(min(ln, n_init)):
                                        sr[p] = float("inf")
                                if n_local > 0:
                                    for p in range(max(0, ln - n_local), ln):
                                        sr[p] = float("inf")
                                expected.append(deterministic_ref_topk(sr, ln, topk))
                            self.assertEqual(
                                merged.sort(dim=-1).values.tolist(), expected
                            )
                            if (
                                n_init == 0
                                and n_local == 0
                                and kernel.avx512_topk_available()
                            ):
                                ref = cpu_index_topk(
                                    q_raw,
                                    w_f32,
                                    (payload, None),
                                    page_table,
                                    lengths.tolist(),
                                    (rows, topk),
                                    page_size=page_size,
                                    fp8_dtype=FP8_DTYPE,
                                    preshuffle=preshuffle,
                                    weight_scale=1.0,
                                    num_threads=2,
                                    use_avx512_topk=True,
                                    use_batch=False,
                                )
                                self.assertEqual(
                                    merged.sort(dim=-1).values.tolist(),
                                    ref.sort(dim=-1).values.tolist(),
                                )

    def test_fp8_mailbox_optimizations_match_baseline(self):
        from itertools import product

        kernel = _cpu_kernel(amx=True)
        amx = not kernel.amx_unavailable_reason()
        generator = torch.Generator().manual_seed(472)
        rows, topk, page = 4, 512, 64
        lengths = torch.tensor([601, 576, 515, 7], dtype=torch.int32)
        pages = torch.arange(1, 41, dtype=torch.int32).view(rows, 10)
        payload = (
            torch.randn(41, page * 132, generator=generator)
            .to(FP8_DTYPE)
            .view(torch.uint8)
        )
        keys, scales = index_key_views(payload, None, page, False, False)
        scales.uniform_(0.02, 0.1, generator=generator)
        values = _value_table(FP8_DTYPE).clone()
        worker = kernel.C4MailboxWorker()
        try:

            def run(flags, heads, q, w, dirty):
                ctrl = torch.zeros(8, dtype=torch.int64)
                sync = torch.zeros((1, 16), dtype=torch.int64)
                meta = torch.zeros(rows, 20, dtype=torch.int32)
                self.assertTrue(
                    kernel.build_dirty_meta(
                        pages, lengths, dirty, page, topk, 0, rows, meta
                    )
                )
                indices = torch.full((rows, topk), -2, dtype=torch.int32)
                scores = torch.zeros(rows, topk, dtype=torch.float32)
                plan = kernel.C4MailboxPlan(1, rows, topk, heads, page, False, *flags)
                plan.bind_control(ctrl, sync, meta)
                plan.configure_layer(
                    0,
                    22,
                    keys,
                    scales,
                    values,
                    0.375,
                    True,
                    q,
                    None,
                    w,
                    indices,
                    scores,
                )
                seq = worker.allocate_step_seq()
                ctrl[:3] = torch.tensor([seq, 1, 1])
                sync[0, 0] = seq
                worker.kick_plan(plan, seq, pages, 3, True, True, True, 0, 0, True)
                worker.wait_step(seq)
                return indices, scores, plan.layer_stats()[0]

            dirty = torch.tensor(
                [page + int(lengths[0]) - 1, 21 * page + int(lengths[2]) - 1],
                dtype=torch.int64,
            )
            for heads, dtype in (
                (32, torch.float16),
                (64, torch.bfloat16),
                (64, torch.float),
            ):
                q = (
                    torch.randn(rows, heads, 128, generator=generator)
                    .to(FP8_DTYPE)
                    .view(torch.uint8)
                )
                w = torch.randn(rows, heads, generator=generator).to(dtype)
                baseline = run((False,) * 3, heads, q, w, dirty)
                for flags in product((False, True), repeat=3):
                    with self.subTest(heads=heads, dtype=dtype, flags=flags):
                        indices, scores, stats = run(flags, heads, q, w, dirty)
                        self.assertEqual(stats["amx"], amx)
                        for name, enabled in zip(
                            ("short_lut", "pipelined", "fused_query"), flags
                        ):
                            self.assertEqual(stats[name], enabled and amx)
                        self.assertTrue(torch.equal(indices, baseline[0]))
                        self.assertTrue(torch.equal(scores, baseline[1]))

            # Interior writes force the general scorer and FP32 fallback on
            # the mixed batch. A non-symmetric table must disable short LUT.
            dirty[0] = page + 17
            values[128] = 0.5
            baseline = run((False,) * 3, heads, q, w, dirty)
            indices, scores, stats = run((True,) * 3, heads, q, w, dirty)
            self.assertFalse(stats["short_lut"])
            self.assertFalse(stats["fused_query"])
            self.assertTrue(torch.equal(indices, baseline[0]))
            self.assertTrue(torch.equal(scores, baseline[1]))
        finally:
            worker.close()

    def test_mailbox_worker_multi_layer_and_multi_plan_concurrency(self):
        from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _cpu_kernel,
            _dequantize_query,
            _value_table,
            cpu_index_topk,
        )

        def random_finite_fp8_bytes(shape: tuple[int, ...]) -> torch.Tensor:
            t = torch.randint(0, 254, shape, dtype=torch.uint8)
            return torch.where(t == 0x7F, torch.tensor(0x7E, dtype=torch.uint8), t)

        torch.manual_seed(99)
        kernel = _cpu_kernel()
        page_size = 64
        num_layers = 4
        heads = 32
        topk = 8
        worker = kernel.C4MailboxWorker()
        try:
            for local_rows in (2, 4):
                num_pages = 8
                page_table = (
                    torch.arange(1, 1 + local_rows * 2, dtype=torch.int32).reshape(
                        local_rows, 2
                    )
                    % num_pages
                )
                lengths = torch.full((local_rows,), 100, dtype=torch.int32)
                lengths[-1] = 4
                write_locs = torch.tensor(
                    [int(page_table[0, 1].item()) * page_size + 35], dtype=torch.int64
                )

                step_ctrl = torch.zeros((8,), dtype=torch.int64)
                mailbox_sync = torch.zeros((num_layers, 16), dtype=torch.int64)
                dirty_meta = torch.zeros((local_rows, 4 + 2 * 8), dtype=torch.int32)
                has_scored = kernel.build_dirty_meta(
                    page_table,
                    lengths,
                    write_locs,
                    page_size,
                    topk,
                    0,
                    local_rows,
                    dirty_meta,
                )
                self.assertTrue(has_scored)

                plan = kernel.C4MailboxPlan(
                    num_layers, local_rows, topk, heads, page_size, False
                )
                plan.bind_control(step_ctrl, mailbox_sync, dirty_meta)

                layer_assets = []
                values = _value_table(FP8_DTYPE)
                for p in range(num_layers):
                    payload = random_finite_fp8_bytes((num_pages, page_size * 132))
                    keys_v, scales_v = index_key_views(
                        payload, None, page_size, False, False
                    )
                    scales_v.copy_(torch.rand_like(scales_v) + 0.25)
                    in_q = random_finite_fp8_bytes((local_rows, heads, 128))
                    in_w = (torch.rand((local_rows, heads)) + 0.1).to(torch.bfloat16)
                    out_idx = torch.empty((local_rows, topk), dtype=torch.int32)
                    out_val = torch.empty((local_rows, topk), dtype=torch.float32)
                    plan.configure_layer(
                        p,
                        2 * p + 1,
                        keys_v,
                        scales_v,
                        values,
                        1.0,
                        False,
                        in_q,
                        None,
                        in_w,
                        out_idx,
                        out_val,
                    )
                    layer_assets.append(
                        (payload, keys_v, scales_v, in_q, in_w, out_idx, out_val)
                    )

                seq = worker.allocate_step_seq()
                step_ctrl[0] = seq
                step_ctrl[1] = 1
                step_ctrl[2] = 1
                worker.kick_plan(
                    plan, seq, page_table, 2, False, True, True, 0, 0, True
                )
                for p in range(num_layers):
                    mailbox_sync[p, 0] = seq
                worker.wait_step(seq)

                stats = plan.layer_stats()
                self.assertEqual(len(stats), num_layers)
                for p, (
                    payload,
                    keys_v,
                    scales_v,
                    in_q,
                    in_w,
                    out_idx,
                    out_val,
                ) in enumerate(layer_assets):
                    self.assertEqual(mailbox_sync[p, 8].item(), seq)
                    self.assertEqual(stats[p]["layer"], 2 * p + 1)
                    self.assertEqual(stats[p]["rows"], local_rows - 1)
                    q_fp8 = in_q.view(FP8_DTYPE)
                    q_f32 = _dequantize_query(q_fp8, FP8_DTYPE, False)
                    w_f32 = in_w.float()
                    merged = torch.empty_like(out_idx)
                    kernel.fp8_tail_merge(
                        out_idx,
                        out_val,
                        dirty_meta,
                        q_f32,
                        w_f32,
                        keys_v,
                        scales_v,
                        values,
                        0,
                        0,
                        merged,
                    )
                    ref = cpu_index_topk(
                        q_fp8,
                        w_f32,
                        (payload, None),
                        page_table,
                        lengths.tolist(),
                        (local_rows, topk),
                        page_size=page_size,
                        fp8_dtype=FP8_DTYPE,
                        preshuffle=False,
                        weight_scale=1.0,
                        use_avx512_topk=True,
                    )
                    self.assertEqual(
                        merged.sort(dim=-1).values.tolist(),
                        ref.sort(dim=-1).values.tolist(),
                    )
        finally:
            worker.close()

    def test_hybrid_decode_builds_device_plan_and_cpu_metadata(self):
        pages = torch.tensor([[0, 1]], dtype=torch.int32)
        lengths = torch.tensor([79], dtype=torch.int32)
        plan = torch.tensor([123], dtype=torch.int32)
        with (
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True),
            patch(
                "sglang.kernels.ops.attention.dsv4.plan_topk_v2", return_value=plan
            ) as make_plan,
        ):
            metadata = PagedIndexerMetadata(
                256,
                64,
                pages,
                lengths,
                True,
                cpu_decode=True,
                gpu_first_csa=True,
            )
        make_plan.assert_called_once_with(lengths)
        self.assertIs(metadata.topk_metadata, plan)
        self.assertEqual(metadata.cpu_indexer.lengths, [79])

    def test_first_csa_gpu_keeps_host_indices_for_remaining_layers(self):
        def allocate(shape, dtype, device):
            host = torch.empty(shape, dtype=dtype)
            return host, host.view_as(host)

        with (
            patch(
                "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                allocate,
            ),
            patch(
                "torch.zeros",
                side_effect=lambda shape, **kw: torch.empty(shape, dtype=kw["dtype"]),
            ),
            envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True),
            envs.SGLANG_INDEX_LAYER_AHEAD.override(False),
        ):
            pool = DeepSeekV4IndexerPool(
                256,
                64,
                torch.uint8,
                128,
                3,
                "cuda",
                False,
                use_fp4_indexer=False,
                offload_to_cpu=True,
            )
        self.assertEqual(pool.gpu_prefix, 1)
        self.assertEqual(len(pool.host_buffers), 2)
        with self.assertRaisesRegex(ValueError, "no host"):
            pool.get_host_buffers(0)
        for i in (1, 2):
            self.assertEqual(
                pool.get_host_buffers(i)[0].data_ptr(),
                pool.get_index_k_with_scale_buffer(i).data_ptr(),
            )

    def test_in_graph_21_csa_uses_three_breaks_and_reports_timing(self):
        self._check_in_graph_21_csa(gpu_first=False)

    def test_in_graph_gpu_first_uses_one_break_and_reports_timing(self):
        self._check_in_graph_21_csa(gpu_first=True)

    def test_in_graph_prefetch_preserves_both_graph_schedules(self):
        for gpu_first in (False, True):
            with self.subTest(gpu_first=gpu_first):
                self._check_in_graph_21_csa(gpu_first=gpu_first, prefetch=True)

    def test_current_layer_queries_preserve_mailbox_graph(self):
        for gpu_first in (False, True):
            for prefetch in (False, True):
                with self.subTest(gpu_first=gpu_first, prefetch=prefetch):
                    self._check_in_graph_21_csa(
                        gpu_first=gpu_first, prefetch=prefetch, layer_ahead=False
                    )

    def _check_in_graph_21_csa(self, *, gpu_first, prefetch=False, layer_ahead=True):
        import sglang.srt.layers.attention.dsv4.cpu_indexer as cpu_idx_mod
        from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _cpu_kernel,
            _dequantize_query,
            _value_table,
        )

        count = 21
        table = torch.tensor([[1, 2]], dtype=torch.int32)
        lengths = torch.zeros(1, dtype=torch.int32)
        inputs = torch.zeros(count, 1, 1, 128).to(FP8_DTYPE)
        weights = torch.ones(1, 1)
        outputs = torch.full((count, 1, 1), -99, dtype=torch.int32)
        buffers = torch.zeros(count, 3, 64 * 132, dtype=torch.uint8)
        buffers[:, :, 64 * 128 :].view(torch.float32).fill_(1)
        keys = buffers[:, :, : 64 * 128].view(FP8_DTYPE).view(count, 3, 64, 128)
        layers = []
        for i in range(count):
            keys[i, 1, i, 0] = 4
            keys[i, 1, i + 1, 1] = 5
            layers.append(
                SimpleNamespace(
                    layer_id=2 * i,
                    use_fp4_indexer=False,
                    weight_scale=1,
                    compressor=object(),
                )
            )
            if i and layer_ahead:
                target = SimpleNamespace(
                    layer_id=2 * i,
                    indexer=layers[i],
                    predict_index_query=lambda x, pos, i=i: (inputs[i], weights),
                )
                layers[i - 1].next_index_attention = lambda target=target: target

        backend = C4IndexerBackendMixin()

        def first_gpu_score(indexer, fb, q, w, pages, raw):
            self.assertEqual(indexer.layer_id, 0)
            self.assertIs(q, inputs0)
            enqueue_or_run(
                lambda: raw.fill_(int(q[0, 0, 1].float()) if lengths[0] else -1)
            )

        pending_prefetch = {}
        prefetched = []

        def prefetch_history(**kw):
            layer = kw["layer_id"]
            self.assertEqual(layer, kw["slot_idx"] + 1)
            self.assertEqual(kw["rows"], slice(0, 1))
            self.assertEqual(
                kw["q_ready"] is None, layer_ahead and layer == 1 and not gpu_first
            )
            prefetched.append(layer)
            event = _FakeEvent()
            pending_prefetch[event] = layer
            return event

        inputs0 = inputs[0]
        backend._forward_prepare_normal = Mock(
            side_effect=lambda x, q_lora, **_: (q_lora, x)
        )
        backend._score_c4_indexer_on_device = Mock(side_effect=first_gpu_score)
        backend.forward_indexer_compressor = Mock()
        backend.token_to_kv_pool = SimpleNamespace(
            gpu_csa_layer_id=0 if gpu_first else None,
            sources_by_ratio={4: [layer.layer_id for layer in layers]},
            layer_mapping={2 * i: DeepSeekV4LayerItem(4, i) for i in range(count)},
            get_host_index_k_buffers=lambda layer: (buffers[layer // 2], None),
            get_index_k_with_scale_buffer=lambda layer: buffers[layer // 2],
        )
        backend.hisparse_coordinator = SimpleNamespace(
            swap_in_selected_pages=lambda top_k_result, **_: top_k_result
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([0]),
            index_prediction=None,
        )
        core = SimpleNamespace(
            positions=torch.tensor([259]), c4_sparse_page_indices=outputs[0]
        )

        if prefetch:
            backend.hisparse_coordinator.c4_prefetch_stream = object()
            backend.hisparse_coordinator.prefetch_c4_history = prefetch_history

        # Emulate GPU stream/segment capture and %globaltimer on CPU so all 21 CSAs
        # run through the real C4MailboxPlan + C4MailboxWorker + C4Timing path.
        active_seg_ops: list[list] = []
        capturing = False
        fake_timer_ns = [1_000_000_000]

        def next_timer_ns() -> int:
            fake_timer_ns[0] += 1_000_000  # +1.0 ms per GPU timestamp
            return fake_timer_ns[0]

        def enqueue_or_run(fn):
            if capturing:
                active_seg_ops[-1].append(fn)
            else:
                fn()

        def fake_alloc_mapped(shape, dtype, target_device):
            del target_device
            t = torch.zeros(shape, dtype=dtype, device="cpu")
            return t, t

        class _FakeCPUStream:
            def wait_stream(self, other):
                del other

            def wait_event(self, event):
                pending_prefetch.pop(event, None)

            def record_event(self):
                return _FakeEvent()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        fake_stream = _FakeCPUStream()
        fake_dev_mod = SimpleNamespace(
            current_device=lambda: 0,
            current_stream=lambda dev=None: fake_stream,
            Stream=lambda device=None: fake_stream,
            stream=lambda s: s,
        )

        def fake_record_q_begin(step_ctrl, mailbox_sync, slot_idx):
            def op():
                if int(step_ctrl[1].item()) != 0:
                    mailbox_sync[slot_idx, 1] = next_timer_ns()

            enqueue_or_run(op)

        def fake_publish_q_ready(step_ctrl, mailbox_sync, slot_idx):
            # When capturing Segment 2, capture the host destination copy too!
            def op():
                seq = int(step_ctrl[0].item())
                if int(step_ctrl[1].item()) != 0:
                    mailbox_sync[slot_idx, 2] = next_timer_ns()
                mailbox_sync[slot_idx, 0] = seq

            enqueue_or_run(op)

        def fake_record_step_timer(step_ctrl, field_idx):
            def op():
                if int(step_ctrl[1].item()) != 0:
                    step_ctrl[field_idx] = next_timer_ns()

            enqueue_or_run(op)

        kernel = _cpu_kernel()
        values = _value_table(FP8_DTYPE)

        def fake_wait_and_tail_merge(
            *,
            step_ctrl,
            mailbox_sync,
            hist_indices,
            hist_scores,
            dirty_meta,
            q,
            weights,
            kv_payload,
            out_indices,
            slot_idx,
            page_size,
            fp8_dtype,
            preshuffle=False,
            weight_scale=1.0,
            num_init_tokens=0,
            num_local_tokens=0,
        ):
            def op():
                sample = int(step_ctrl[1].item()) != 0
                has_scored = int(step_ctrl[2].item()) != 0
                seq = int(step_ctrl[0].item())
                if sample:
                    mailbox_sync[slot_idx, 9] = next_timer_ns()
                if has_scored:
                    while int(mailbox_sync[slot_idx, 8].item()) < seq:
                        pass
                if sample:
                    mailbox_sync[slot_idx, 10] = next_timer_ns()
                q_f32 = _dequantize_query(q, fp8_dtype, False)
                w_f32 = (
                    weights.float().reshape(q_f32.shape[:2]) * weight_scale
                ).contiguous()
                k_v, s_v = index_key_views(
                    kv_payload, None, page_size, False, preshuffle
                )
                kernel.fp8_tail_merge(
                    hist_indices,
                    hist_scores,
                    dirty_meta,
                    q_f32,
                    w_f32,
                    k_v,
                    s_v,
                    values,
                    num_init_tokens,
                    num_local_tokens,
                    out_indices,
                )
                if sample:
                    mailbox_sync[slot_idx, 11] = next_timer_ns()

            enqueue_or_run(op)

        orig_stage_d2h = cpu_idx_mod._C4MailboxWorkspace.stage_query_d2h

        def capturable_stage_d2h(self_ws, slot_idx, q, w, row_slice, **kw):
            if not capturing:
                return orig_stage_d2h(
                    self_ws,
                    slot_idx,
                    q,
                    w,
                    row_slice,
                    record_stream=False,
                    emit_event=kw["emit_event"],
                )

            def copy_op():
                orig_stage_d2h(
                    self_ws,
                    slot_idx,
                    q,
                    w,
                    row_slice,
                    record_stream=False,
                    emit_event=False,
                )

            active_seg_ops[-1].append(copy_op)
            return _FakeEvent() if kw["emit_event"] else None

        graph = bcg.BreakableCUDAGraph()

        def begin_seg():
            nonlocal capturing
            active_seg_ops.append([])
            capturing = True

        def end_seg():
            nonlocal capturing
            ops = list(active_seg_ops[-1])
            capturing = False
            seg = Mock()
            seg.replay = lambda ops=ops: [fn() for fn in ops]
            graph._segments.append(seg)

        recorder = Mock(
            retain_for_replay=bcg._weak_ref_if_tensor,
            register_eager_call=graph._break_fns.append,
            begin_next_segment=begin_seg,
            end_current_segment=end_seg,
        )

        with (
            envs.SGLANG_INDEX_LAYER_AHEAD.override(layer_ahead),
            envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override("in_graph"),
            envs.SGLANG_DSV4_C4_TIMING_DIR.override("test"),
            envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override("target_main"),
            patch(
                "sglang.srt.mem_cache.pool_host.common.alloc_mapped_host_buffer",
                fake_alloc_mapped,
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_record_q_begin",
                fake_record_q_begin,
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_publish_q_ready",
                fake_publish_q_ready,
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_record_step_timer",
                fake_record_step_timer,
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.c4_tail_merge.c4_wait_and_tail_merge",
                fake_wait_and_tail_merge,
            ),
            patch.object(
                cpu_idx_mod._C4MailboxWorkspace, "stage_query_d2h", capturable_stage_d2h
            ),
            patch.object(cpu_idx_mod, "get_current_stream", return_value=fake_stream),
            patch.object(cpu_idx_mod, "_query_copy_stream", return_value=fake_stream),
            patch.object(torch, "get_device_module", return_value=fake_dev_mod),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "Event", _FakeEvent),
            patch.object(bcg, "get_device_module", return_value=torch.cpu),
        ):
            begin_seg()
            with (
                bcg.use_breakable_capture_recorder(recorder),
                patch.object(
                    cpu_idx_mod.CPUDecodeIndexer, "can_use_in_graph", return_value=True
                ),
                patch.object(
                    cpu_idx_mod,
                    "_get_mailbox_workspace",
                    side_effect=lambda **kw: cpu_idx_mod._C4MailboxWorkspace(
                        **{k: v for k, v in kw.items() if k != "use_amx"},
                        kernel_mod=kernel,
                        worker=cpu_idx_mod._shared_mailbox_worker(0, kernel),
                    ),
                ),
            ):
                backend.forward_metadata = SimpleNamespace(
                    core_metadata=core,
                    indexer_metadata=PagedIndexerMetadata(
                        256,
                        64,
                        table,
                        lengths,
                        True,
                        cpu_decode=True,
                        cpu_write_locs=torch.tensor([128]),
                    ),
                )
                for i, indexer in enumerate(layers):
                    core.c4_sparse_raw_indices = outputs[i]
                    backend.forward_c4_indexer(
                        weights, inputs[i] if i else inputs0, indexer, batch
                    )
                    if not layer_ahead:
                        self.assertIsNone(batch.index_prediction)
                    self.assertNotIn(i, pending_prefetch.values())
            end_seg()

            self.assertEqual(
                backend._forward_prepare_normal.call_count, 1 if layer_ahead else count
            )
            self.assertEqual(prefetched, list(range(1, count)) if prefetch else [])
            self.assertFalse(pending_prefetch)
            self.assertIsNone(batch.index_prediction)
            self.assertEqual(
                backend._score_c4_indexer_on_device.call_count, int(gpu_first)
            )
            self.assertEqual(len(graph._break_fns), 3 - 2 * int(gpu_first))
            self.assertEqual(len(graph._segments), 4 - 2 * int(gpu_first))

            for dim, length in ((0, 64), (1, 65), (0, 0)):
                inputs.zero_()
                # Adjacent CSAs must disagree on TopK. Flip their live queries
                # on the next replay without re-capturing the graph.
                inputs[::2, ..., dim] = 1
                inputs[1::2, ..., 1 - dim] = 1
                lengths.fill_(length)
                keys[-1, 2, 0, 1] = 8
                outputs.fill_(-99)
                graph.replay()
                expected = [
                    i + (dim if i % 2 == 0 else 1 - dim) if length else -1
                    for i in range(count)
                ]
                if length == 65:
                    expected[-1] = 64
                self.assertEqual(outputs.flatten().tolist(), expected)

            with (
                TemporaryDirectory() as tmp,
                patch.object(c4_timing, "_event", _FakeEvent),
            ):
                probe = c4_timing.C4Timing(tmp, 5, 0)
                key = ShapeKey(size=1)
                wrapper = SimpleNamespace(
                    replay=lambda key, fb: graph.replay(), _graphs={key: graph}
                )
                for base, length in ((5, 64), (10, 0)):
                    inputs.zero_()
                    inputs[..., 0] = 1
                    lengths.fill_(length)
                    for fid in range(base, base + 4):
                        probe.replay(
                            wrapper,
                            key,
                            SimpleNamespace(batch_size=1, seq_lens_sum=length * 4),
                            fid,
                        )
                        self.assertEqual(
                            outputs.flatten().tolist(),
                            list(range(count)) if length else [-1] * count,
                        )
                samples = [
                    json.loads(line) for line in probe.path.read_text().splitlines()
                ]
                self.assertEqual(len(samples), 2)
                for sample, slots in zip(samples, (64, 0), strict=True):
                    self.assertEqual(len(sample["layers"]), count)
                    self.assertEqual(sample["graph_breaks"], 3 - 2 * int(gpu_first))
                    self.assertEqual(sample["graph_segments"], 4 - 2 * int(gpu_first))
                    self.assertIn("observed_cpus", sample)
                    self.assertGreaterEqual(sample["worker_idle_wait_ms"], 0)
                    self.assertGreaterEqual(sample["previous_step_wait_ms"], 0)
                    if gpu_first:
                        first = sample["layers"][0]
                        self.assertTrue(first["gpu_resident"])
                        self.assertGreater(first["gpu_segment_ms"], 0)
                        self.assertIsNone(first["submit_ns"])
                    for i, layer in enumerate(sample["layers"]):
                        self.assertEqual(layer["layer"], 2 * i)
                        self.assertGreater(layer["swap_ms"], 0)
                        if i:
                            self.assertEqual(layer["tp_gather_ms"], 0)
                            self.assertEqual(layer["prefetch_join_ms"] > 0, prefetch)
                            self.assertGreaterEqual(layer["d2h_wait_ms"], 0)
                            self.assertEqual(layer["tail_merge_ms"], layer["h2d_ms"])
                        self.assertEqual(layer["predicted"], layer_ahead and i > 0)
                        self.assertEqual(
                            layer["staged_next"], layer_ahead and i < count - 1
                        )
                        self.assertEqual(layer["slots"], slots)
                        self.assertEqual(layer["k_wait_ms"], 0)
                        self.assertEqual(layer["deferred"], 0)

    def test_prepare_synchronizes_async_device_d2h_at_long_context(self):
        """Regression test for async pinned D2H race in CPUDecodeIndexer.prepare.

        Simulates downstream's 36,998 context / 36,864-token (9,216 C4 slots) /
        top_k=512 / bs=32 / TP=4 workload where non_blocking=True D2H copies
        remain zeroed in freshly allocated pinned host memory until the device
        stream is explicitly synchronized.
        """
        kernel = _cpu_kernel(amx=False)
        fake_dev = torch.device("cuda", 0)
        pending_dma: list = []
        sync_count = 0

        class _FakeAsyncStream:
            def synchronize(self):
                nonlocal sync_count
                sync_count += 1
                callbacks = list(pending_dma)
                pending_dma.clear()
                for cb in callbacks:
                    cb()

        fake_stream = _FakeAsyncStream()
        fake_dev_mod = SimpleNamespace(current_stream=lambda dev=None: fake_stream)

        class _DeferredCudaTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, cpu_backing: torch.Tensor):
                return torch.Tensor._make_subclass(
                    cls, cpu_backing.detach().clone(), require_grad=False
                )

            @property
            def device(self):  # type: ignore[override]
                return fake_dev

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else dict(kwargs)
                if func is torch.Tensor.copy_:
                    dst, src = args[0], args[1]
                    non_blocking = bool(
                        args[2] if len(args) > 2 else kwargs.get("non_blocking", False)
                    )
                    raw_src = (
                        src.as_subclass(torch.Tensor) if isinstance(src, cls) else src
                    )
                    if isinstance(src, cls) and not isinstance(dst, cls):
                        if non_blocking:
                            # Simulate zeroed cudaHostAlloc memory prior to DMA completion.
                            dst.zero_()
                            snap = raw_src.detach().clone()
                            pending_dma.append(lambda d=dst, s=snap: d.copy_(s))
                            return dst
                        fake_stream.synchronize()
                        dst.copy_(raw_src)
                        return dst
                unwrapped_args = tuple(
                    a.as_subclass(torch.Tensor) if isinstance(a, cls) else a
                    for a in args
                )
                if func is torch.Tensor.to:
                    target_dev = kwargs.get("device")
                    if target_dev is None and len(unwrapped_args) > 1:
                        if isinstance(unwrapped_args[1], (str, torch.device)):
                            target_dev = unwrapped_args[1]
                    if target_dev is not None and str(target_dev) == "cpu":
                        fake_stream.synchronize()
                        return func(*unwrapped_args, **kwargs)
                    res = func(*unwrapped_args, **kwargs)
                    return cls(res) if isinstance(res, torch.Tensor) else res
                res = func(*unwrapped_args, **kwargs)
                if isinstance(res, torch.Tensor):
                    return cls(res)
                return res

        real_empty = torch.empty

        def _cpu_safe_empty(*args, **kwargs):
            if not torch.cuda.is_available() and kwargs.get("pin_memory"):
                kwargs = dict(kwargs, pin_memory=False)
            return real_empty(*args, **kwargs)

        bs = 32
        tp_world = 4
        local_rows = bs // tp_world
        page_size = 64  # compressed_page_size = 256 // 4
        topk = 512

        # Test both <= 1024 page_table columns (145 cols for context_length=36998)
        # and > 1024 columns (1200 cols for 307K context).
        for total_pt_cols in (145, 1200):
            pending_dma.clear()
            sync_count = 0
            # 32K prompt + 4096 output = 36,864 raw tokens -> 9,216 C4 slots (144 pages).
            c4_lens_raw = torch.tensor(
                [9216 - (r % 5) for r in range(bs)], dtype=torch.int32
            )
            pt_raw = torch.arange(1, 1 + bs * total_pt_cols, dtype=torch.int32).reshape(
                bs, total_pt_cols
            )
            # Active write_loc at the last compressed slot of each request.
            write_locs_raw = torch.tensor(
                [
                    int(pt_raw[r, (int(c4_lens_raw[r]) - 1) // page_size]) * page_size
                    + ((int(c4_lens_raw[r]) - 1) % page_size)
                    for r in range(bs)
                ],
                dtype=torch.int64,
            )

            indexer = CPUDecodeIndexer(page_size)
            with (
                patch.object(torch, "get_device_module", return_value=fake_dev_mod),
                patch.object(torch, "empty", side_effect=_cpu_safe_empty),
            ):
                indexer.prepare(
                    _DeferredCudaTensor(pt_raw),
                    _DeferredCudaTensor(c4_lens_raw),
                    _DeferredCudaTensor(write_locs_raw),
                )

            self.assertGreaterEqual(sync_count, 1)
            self.assertEqual(len(pending_dma), 0)
            self.assertEqual(indexer.lengths, c4_lens_raw.tolist())
            self.assertEqual(indexer.page_table.shape, (bs, 144))
            self.assertTrue(torch.equal(indexer.page_table, pt_raw[:, :144]))

            # Verify all 4 TP shards build dirty_meta cleanly without column overflow.
            for tp_rank in range(tp_world):
                dirty_meta = torch.zeros(
                    (local_rows, 4 + 2 * 128), dtype=torch.int32, device="cpu"
                )
                row_start = tp_rank * local_rows
                has_scored = kernel.build_dirty_meta(
                    indexer.page_table,
                    indexer._lengths_cpu,
                    indexer._write_locs_cpu,
                    page_size,
                    topk,
                    row_start,
                    row_start + local_rows,
                    dirty_meta,
                )
                self.assertTrue(has_scored)
                for lr in range(local_rows):
                    gr = row_start + lr
                    self.assertEqual(int(dirty_meta[lr, 0]), int(c4_lens_raw[gr]))
                    self.assertEqual(int(dirty_meta[lr, 1]), 1)
                    self.assertEqual(int(dirty_meta[lr, 4]), int(c4_lens_raw[gr]) - 1)
                    self.assertEqual(int(dirty_meta[lr, 5]), int(write_locs_raw[gr]))

    def test_mailbox_worker_bucket_switch_after_unscored_step(self):
        """Ensure switching plans right after an unscored step cannot race on step_cfg_."""
        kernel = _cpu_kernel(amx=False)
        page_size = 64
        heads = 32
        topk = 16
        num_pages = 8
        values = _value_table(FP8_DTYPE)
        g = torch.Generator(device="cpu").manual_seed(20261217)

        raw_k = torch.randint(
            0, 254, (num_pages, page_size * 128), generator=g, dtype=torch.uint8
        )
        raw_k = torch.where((raw_k & 0x7F) == 0x7F, raw_k - 1, raw_k)
        raw_s = (
            torch.rand((num_pages, page_size), generator=g, dtype=torch.float32) + 0.25
        ).view(torch.uint8)
        payload = torch.cat([raw_k, raw_s.reshape(num_pages, page_size * 4)], dim=1)
        keys_view, scales_view = index_key_views(payload, None, page_size, False, False)

        worker = kernel.C4MailboxWorker()
        try:
            # Bucket A: unscored short requests (length <= topk), where GPU skips waiting.
            rows_a = 2
            plan_a = kernel.C4MailboxPlan(2, rows_a, topk, heads, page_size, False)
            ctrl_a = torch.zeros((8,), dtype=torch.int64)
            sync_a = torch.zeros((2, 16), dtype=torch.int64)
            dirty_a = torch.zeros((rows_a, 12), dtype=torch.int32)
            plan_a.bind_control(ctrl_a, sync_a, dirty_a)
            pt_a = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
            for p in range(2):
                plan_a.configure_layer(
                    p,
                    p,
                    keys_view,
                    scales_view,
                    values,
                    1.0,
                    False,
                    torch.zeros((rows_a, heads, 128), dtype=torch.uint8),
                    None,
                    torch.ones((rows_a, heads), dtype=torch.float32),
                    torch.empty((rows_a, topk), dtype=torch.int32),
                    torch.empty((rows_a, topk), dtype=torch.float32),
                )

            # Bucket B: scored long requests (length > topk).
            rows_b = 3
            plan_b = kernel.C4MailboxPlan(2, rows_b, topk, heads, page_size, False)
            ctrl_b = torch.zeros((8,), dtype=torch.int64)
            sync_b = torch.zeros((2, 16), dtype=torch.int64)
            dirty_b = torch.zeros((rows_b, 12), dtype=torch.int32)
            plan_b.bind_control(ctrl_b, sync_b, dirty_b)
            pt_b = torch.tensor([[1, 2, 3], [2, 4, 5], [3, 6, 7]], dtype=torch.int32)
            q_b = []
            w_b = []
            idx_b = []
            val_b = []
            for p in range(2):
                qb = torch.randint(
                    0, 120, (rows_b, heads, 128), generator=g, dtype=torch.uint8
                )
                wb = torch.rand((rows_b, heads), generator=g, dtype=torch.float32) + 0.1
                ib = torch.empty((rows_b, topk), dtype=torch.int32)
                vb = torch.empty((rows_b, topk), dtype=torch.float32)
                plan_b.configure_layer(
                    p,
                    p,
                    keys_view,
                    scales_view,
                    values,
                    1.0,
                    False,
                    qb,
                    None,
                    wb,
                    ib,
                    vb,
                )
                q_b.append(qb)
                w_b.append(wb)
                idx_b.append(ib)
                val_b.append(vb)

            lens_a = torch.tensor([8, 12], dtype=torch.int32)
            lens_b = torch.tensor([150, 160, 170], dtype=torch.int32)

            for _ in range(16):
                # Step on Bucket A (unscored): do NOT call wait_step(seq_a), mimicking
                # GPU fast-forwarding past c4_wait_mailbox_kernel when has_scored == 0.
                worker.wait_idle()
                has_a = kernel.build_dirty_meta(
                    pt_a, lens_a, None, page_size, topk, 0, rows_a, dirty_a
                )
                self.assertFalse(has_a)
                seq_a = worker.allocate_step_seq()
                ctrl_a[0] = seq_a
                ctrl_a[2] = 0
                worker.kick_plan(plan_a, seq_a, pt_a, 2, False, True, True, 0, 0, False)

                # Immediately switch to Bucket B: wait_idle() must serialize cleanly.
                worker.wait_idle()
                has_b = kernel.build_dirty_meta(
                    pt_b, lens_b, None, page_size, topk, 0, rows_b, dirty_b
                )
                self.assertTrue(has_b)
                seq_b = worker.allocate_step_seq()
                ctrl_b[0] = seq_b
                ctrl_b[2] = 1
                sync_b[0, 0] = seq_b
                sync_b[1, 0] = seq_b
                worker.kick_plan(plan_b, seq_b, pt_b, 2, False, True, True, 0, 0, False)
                worker.wait_step(seq_b)
                self.assertEqual(int(sync_b[0, 8]), seq_b)
                self.assertEqual(int(sync_b[1, 8]), seq_b)

            # Check exact Top-K output on Bucket B.
            for p in range(2):
                qf = values[q_b[p].long()]
                for r in range(rows_b):
                    length = int(lens_b[r])
                    scores = kernel.fp8_scores(
                        qf[r],
                        w_b[p][r],
                        keys_view,
                        scales_view,
                        pt_b[r],
                        length,
                        values,
                        1,
                    )
                    ref = torch.topk(
                        scores, topk, largest=True, sorted=True
                    ).indices.to(torch.int32)
                    self.assertEqual(sorted(idx_b[p][r].tolist()), sorted(ref.tolist()))
        finally:
            worker.close()

    def test_hist_topk_skips_out_scores_writes_when_dcount_zero(self):
        """Verify dcount==0 and short rows skip out_scores writes while preserving tail-merge parity."""
        kernel = _cpu_kernel(amx=False)
        page_size = 64
        heads = 32
        topk = 8
        num_pages = 8
        g = torch.Generator(device="cpu").manual_seed(20261218)

        raw_k = torch.randint(
            0, 254, (num_pages, page_size * 128), generator=g, dtype=torch.uint8
        )
        raw_k = torch.where((raw_k & 0x7F) == 0x7F, raw_k - 1, raw_k)
        raw_s = (
            torch.rand((num_pages, page_size), generator=g, dtype=torch.float32) + 0.25
        ).view(torch.uint8)
        payload = torch.cat([raw_k, raw_s.reshape(num_pages, page_size * 4)], dim=1)
        keys_view, scales_view = index_key_views(payload, None, page_size, False, False)
        values = _value_table(FP8_DTYPE)

        # Row 0: short row (length <= topk)
        # Row 1: dcount == 0 (length > topk, no dirty slot on page 1 or 2)
        # Row 2: dcount == 1, compact tail (meta[3] == 1, write to page 4 slot 2 -> pos 66)
        # Row 3: dcount == 2, interior + tail (shared page 3 slot 5 + page 5 slot 0)
        page_table = torch.tensor([[1, 2], [1, 2], [2, 4], [3, 5]], dtype=torch.int32)
        lengths = torch.tensor([6, 120, 67, 65], dtype=torch.int32)
        write_locs = torch.tensor(
            [6 * 64, 6 * 64 + 1, 4 * 64 + 2, 3 * 64 + 5, 5 * 64 + 0],
            dtype=torch.int64,
        )
        dirty_meta = torch.zeros((4, 16), dtype=torch.int32)
        has_scored = kernel.build_dirty_meta(
            page_table,
            lengths,
            write_locs,
            page_size,
            topk,
            0,
            4,
            dirty_meta,
            True,
        )
        self.assertTrue(has_scored)
        self.assertEqual(dirty_meta[:, 1].tolist(), [0, 0, 1, 2])
        self.assertEqual(dirty_meta[:, 3].tolist(), [0, 0, 1, 0])

        q_u8 = torch.randint(0, 120, (4, heads, 128), generator=g, dtype=torch.uint8)
        q_f32 = values[q_u8.long()]
        w_f32 = torch.rand((4, heads), generator=g, dtype=torch.float32) + 0.1

        sentinel = -12345.0
        for use_batch in (True, False):
            for use_simd in (True, False):
                out_idx = torch.full((4, topk), -99, dtype=torch.int32)
                out_val = torch.full((4, topk), sentinel, dtype=torch.float32)
                kernel.fp8_hist_topk(
                    q_f32,
                    w_f32,
                    keys_view,
                    scales_view,
                    page_table,
                    dirty_meta,
                    values,
                    2,
                    out_idx,
                    out_val,
                    False,
                    use_simd,
                    use_batch,
                )
                # Row 0 (short) and Row 1 (dcount == 0) must not touch out_scores.
                self.assertTrue(torch.all(out_val[0] == sentinel))
                self.assertTrue(torch.all(out_val[1] == sentinel))
                # Row 2 (compact dcount == 1) writes only [cutoff, worst_slot].
                self.assertNotEqual(float(out_val[2, 0]), sentinel)
                self.assertNotEqual(float(out_val[2, 1]), sentinel)
                self.assertTrue(torch.all(out_val[2, 2:] == sentinel))
                # Row 3 (dcount == 2) populates all topk scores.
                self.assertTrue(torch.all(out_val[3] != sentinel))

                merged = torch.full((4, topk), -99, dtype=torch.int32)
                kernel.fp8_tail_merge(
                    out_idx,
                    out_val,
                    dirty_meta,
                    q_f32,
                    w_f32,
                    keys_view,
                    scales_view,
                    values,
                    0,
                    0,
                    merged,
                )
                for r in range(4):
                    length = int(lengths[r])
                    if length <= topk:
                        expected = list(range(length)) + [-1] * (topk - length)
                        self.assertEqual(merged[r].tolist(), expected)
                    else:
                        scores = kernel.fp8_scores(
                            q_f32[r],
                            w_f32[r],
                            keys_view,
                            scales_view,
                            page_table[r],
                            length,
                            values,
                            1,
                        )
                        ref = torch.topk(scores, topk, largest=True).indices.tolist()
                        self.assertEqual(sorted(merged[r].tolist()), sorted(ref))

    def test_predict_index_query_narrow_wqkv_a_parity_and_fallback(self):
        """Verify fused wqkv_a slices only :q_lora_rank rows without reading unused KV rows."""
        import sglang.srt.models.deepseek_v4 as dsv4_mod
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        AttnCls = dsv4_mod.MQALayer
        q_lora_rank = 256
        head_dim = 128
        hidden_size = 128
        g = torch.Generator(device="cpu").manual_seed(20261219)

        class _FakeLinear(SimpleNamespace):
            def __call__(self, inp):
                return self._call_fn(inp)

        # 1. UnquantizedLinearMethod: exact parity and immunity to NaNs in KV rows.
        unquant_method = UnquantizedLinearMethod()
        w_full = torch.randn(
            (q_lora_rank + head_dim, hidden_size), generator=g, dtype=torch.float32
        )
        wqkv_unquant = _FakeLinear(
            weight=torch.nn.Parameter(w_full.clone(), requires_grad=False),
            bias=None,
            quant_method=unquant_method,
            params_dtype=torch.float32,
            orig_dtype=torch.float32,
            input_size_per_partition=hidden_size,
            output_size_per_partition=q_lora_rank + head_dim,
            small_m_tiled_weight=None,
            small_m_rowmajor=False,
        )
        wqkv_unquant._call_fn = lambda inp: (
            unquant_method.apply(wqkv_unquant, inp, None),
            None,
        )

        attn = SimpleNamespace(
            fuse_wqa_wkv=True,
            q_lora_rank=q_lora_rank,
            wqkv_a=wqkv_unquant,
            _normalize_q_lora=lambda q: (q * 0.5, q * 0.5),
            indexer=SimpleNamespace(
                compute_weights=lambda inp, skip_scale=True: inp[:, :4],
                compute_q=lambda ql, pos, w: (ql + pos.unsqueeze(-1).float(), w),
            ),
        )
        attn._build_narrow_wqkv_q_view = AttnCls._build_narrow_wqkv_q_view.__get__(attn)
        attn._predict_q_a_fused = AttnCls._predict_q_a_fused.__get__(attn)
        attn.predict_index_query = AttnCls.predict_index_query.__get__(attn)

        x = torch.randn((3, hidden_size), generator=g, dtype=torch.float32)
        pos = torch.tensor([10, 20, 30])
        with (
            patch.object(dsv4_mod, "_is_hip", False),
            patch.object(dsv4_mod, "_is_npu", False),
            patch.object(dsv4_mod, "_is_xpu", False),
            patch("sglang.srt.utils.use_intel_amx_backend", return_value=False),
        ):
            view = attn._build_narrow_wqkv_q_view()
            self.assertIsNotNone(view)
            self.assertEqual(tuple(view.weight.shape), (q_lora_rank, hidden_size))
            self.assertEqual(view.weight.data_ptr(), wqkv_unquant.weight.data_ptr())

            ref_q = torch.nn.functional.linear(x, w_full[:q_lora_rank])
            out_q, out_w = attn.predict_index_query(x, pos)
            self.assertTrue(
                torch.allclose(out_q, ref_q * 0.5 + pos.unsqueeze(-1).float())
            )
            self.assertTrue(torch.equal(out_w, x[:, :4]))

            # Poisoning unused KV rows must not affect the narrow projection!
            wqkv_unquant.weight.data[q_lora_rank:].fill_(float("nan"))
            out_q_poisoned, _ = attn.predict_index_query(x, pos)
            self.assertFalse(torch.isnan(out_q_poisoned).any())
            self.assertTrue(torch.equal(out_q, out_q_poisoned))

            # 2. Fp8LinearMethod (block_quant=[128, 128]) slice & scale attr preservation.
            fp8_cfg = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
            fp8_method = Fp8LinearMethod(fp8_cfg)
            fp8_method.use_marlin = False
            fp8_method.use_mxfp8 = False
            fp8_method.block_fp8_as_mxfp8 = False
            seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

            def fake_fp8_apply(layer_arg, inp, bias=None):
                del bias
                seen_shapes.append(
                    (
                        tuple(layer_arg.weight.shape),
                        tuple(layer_arg.weight_scale_inv.shape),
                    )
                )
                self.assertTrue(getattr(layer_arg.weight_scale_inv, "power_of_two"))
                return inp.new_zeros((inp.shape[0], layer_arg.weight.shape[0]))

            fp8_method.apply = fake_fp8_apply
            fp8_w = torch.zeros(
                (q_lora_rank + head_dim, hidden_size), dtype=torch.uint8
            )
            fp8_s = torch.ones((3, 1), dtype=torch.float32)
            fp8_s.power_of_two = True
            wqkv_fp8 = _FakeLinear(
                weight=torch.nn.Parameter(fp8_w, requires_grad=False),
                weight_scale_inv=torch.nn.Parameter(fp8_s, requires_grad=False),
                bias=None,
                quant_method=fp8_method,
                params_dtype=torch.bfloat16,
                orig_dtype=torch.bfloat16,
                input_size_per_partition=hidden_size,
                output_size_per_partition=q_lora_rank + head_dim,
                block_fp8_mxfp8_ready=False,
                aiter_bpreshuffled=False,
            )
            wqkv_fp8.weight_scale_inv.power_of_two = True
            attn.wqkv_a = wqkv_fp8
            _ = attn._predict_q_a_fused(x)
            self.assertEqual(seen_shapes, [((q_lora_rank, hidden_size), (2, 1))])

            # 3. Fallback when weight layout is preshuffled.
            wqkv_fp8.aiter_bpreshuffled = True
            wqkv_fp8._call_fn = lambda inp: (
                torch.ones((inp.shape[0], q_lora_rank + head_dim)),
                None,
            )
            fallback_out = attn._predict_q_a_fused(x)
            self.assertEqual(tuple(fallback_out.shape), (3, q_lora_rank))
            self.assertTrue(torch.all(fallback_out == 1.0))

    def test_select_rank_physical_cpus_and_live_worker_pinning(self):
        """Verify NUMA physical-core partitioning, live sched_getcpu() pinning, and parallel dequant."""
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _select_rank_physical_cpus,
        )

        # 1. Synthetic dual-socket 2x44-core Sapphire Rapids topology (176 logical CPUs).
        with TemporaryDirectory() as tmp:
            cpu_root = Path(tmp)
            for core in range(88):
                sib = core + 88
                text = f"{core},{sib}\n"
                for c in (core, sib):
                    topo = cpu_root / f"cpu{c}" / "topology"
                    topo.mkdir(parents=True, exist_ok=True)
                    (topo / "thread_siblings_list").write_text(text)

            all_cpus = set(range(176))
            numa0 = set(range(0, 44)) | set(range(88, 132))
            numa1 = set(range(44, 88)) | set(range(132, 176))

            assigned_0 = [
                _select_rank_physical_cpus(
                    all_cpus,
                    num_threads=11,
                    rank_in_group=r,
                    group_world=4,
                    numa_cpus=numa0,
                    cpu_root=cpu_root,
                )
                for r in range(4)
            ]
            self.assertEqual(
                assigned_0,
                [
                    list(range(0, 11)),
                    list(range(11, 22)),
                    list(range(22, 33)),
                    list(range(33, 44)),
                ],
            )
            assigned_1 = [
                _select_rank_physical_cpus(
                    all_cpus,
                    num_threads=11,
                    rank_in_group=r,
                    group_world=4,
                    numa_cpus=numa1,
                    cpu_root=cpu_root,
                )
                for r in range(4)
            ]
            self.assertEqual(
                assigned_1,
                [
                    list(range(44, 55)),
                    list(range(55, 66)),
                    list(range(66, 77)),
                    list(range(77, 88)),
                ],
            )
            # Insufficient cores -> safe empty fallback.
            self.assertEqual(
                _select_rank_physical_cpus(
                    set(range(8)),
                    num_threads=4,
                    rank_in_group=0,
                    group_world=4,
                    cpu_root=cpu_root,
                ),
                [],
            )

        # 2. Live C4MailboxWorker Linux sched_setaffinity + sched_getcpu() + parallel FP8/FP4 dequant.
        if not hasattr(os, "sched_getaffinity"):
            return
        avail = sorted(os.sched_getaffinity(0))
        if len(avail) < 2:
            return
        target_pair = [avail[-1], avail[0]]

        kernel = _cpu_kernel(amx=False)
        page_size = 64
        heads = 64
        topk = 16
        local_rows = 4
        num_pages = 12
        g = torch.Generator(device="cpu").manual_seed(20261220)

        for fp4 in (False, True):
            key_cols = 64 if fp4 else 128
            raw_k = torch.randint(
                0,
                254,
                (num_pages, page_size * key_cols),
                generator=g,
                dtype=torch.uint8,
            )
            if not fp4:
                raw_k = torch.where((raw_k & 0x7F) == 0x7F, raw_k - 1, raw_k)
                raw_s = (
                    torch.rand((num_pages, page_size), generator=g, dtype=torch.float32)
                    + 0.25
                ).view(torch.uint8)
            else:
                raw_s = torch.randint(
                    124,
                    130,
                    (num_pages, page_size * 4),
                    generator=g,
                    dtype=torch.uint8,
                )
            payload = torch.cat([raw_k, raw_s.reshape(num_pages, page_size * 4)], dim=1)
            keys_view, scales_view = index_key_views(
                payload, None, page_size, fp4, False
            )
            values = _value_table(None if fp4 else FP8_DTYPE)

            worker = kernel.C4MailboxWorker()
            try:
                plan = kernel.C4MailboxPlan(1, local_rows, topk, heads, page_size, fp4)
                ctrl = torch.zeros((8,), dtype=torch.int64)
                sync = torch.zeros((1, 16), dtype=torch.int64)
                dirty = torch.zeros((local_rows, 12), dtype=torch.int32)
                plan.bind_control(ctrl, sync, dirty)

                # Span 10 pages (640 slots >= 512 slots -> 2-thread OpenMP team + paged prefetch).
                pt = torch.tensor(
                    [
                        [1, 3, 5, 7, 9, 2, 4, 6, 8, 10],
                        [2, 4, 6, 8, 10, 1, 3, 5, 7, 9],
                        [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
                        [5, 1, 9, 3, 7, 2, 8, 4, 10, 6],
                    ],
                    dtype=torch.int32,
                )
                lengths = torch.tensor([600, 580, 620, 590], dtype=torch.int32)
                q_u8 = torch.randint(
                    0,
                    120,
                    (local_rows, heads, key_cols),
                    generator=g,
                    dtype=torch.uint8,
                )
                qs_u8 = (
                    torch.randint(
                        125,
                        129,
                        (local_rows, heads, 4),
                        generator=g,
                        dtype=torch.uint8,
                    )
                    if fp4
                    else None
                )
                w_bf16 = (
                    torch.rand((local_rows, heads), generator=g, dtype=torch.float32)
                    + 0.1
                ).to(torch.bfloat16)
                out_idx = torch.empty((local_rows, topk), dtype=torch.int32)
                out_val = torch.empty((local_rows, topk), dtype=torch.float32)
                plan.configure_layer(
                    0,
                    0,
                    keys_view,
                    scales_view,
                    values,
                    1.0,
                    False,
                    q_u8,
                    qs_u8,
                    w_bf16,
                    out_idx,
                    out_val,
                )

                worker.set_core_affinity(target_pair)
                self.assertEqual(worker.pinned_cores(), target_pair)
                has_scored = kernel.build_dirty_meta(
                    pt, lengths, None, page_size, topk, 0, local_rows, dirty
                )
                self.assertTrue(has_scored)
                seq = worker.allocate_step_seq()
                ctrl[0] = seq
                ctrl[2] = 1
                sync[0, 0] = seq
                worker.kick_plan(plan, seq, pt, 2, False, True, True, 0, 0, False)
                worker.wait_step(seq)
                self.assertEqual(worker.observed_cpus(), target_pair)

                # Clear affinity and re-run to verify restoration and output parity.
                worker.set_core_affinity([])
                self.assertEqual(worker.pinned_cores(), [])
                seq2 = worker.allocate_step_seq()
                ctrl[0] = seq2
                ctrl[2] = 1
                sync[0, 0] = seq2
                worker.kick_plan(plan, seq2, pt, 2, False, True, True, 0, 0, False)
                worker.wait_step(seq2)

                q_ref = (q_u8, qs_u8) if fp4 else q_u8.view(FP8_DTYPE)
                ref = cpu_index_topk(
                    q_ref,
                    w_bf16,
                    (payload, None),
                    pt,
                    lengths.tolist(),
                    (local_rows, topk),
                    page_size=page_size,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=1.0,
                    use_avx512_topk=True,
                )
                self.assertEqual(
                    out_idx.sort(dim=-1).values.tolist(),
                    ref.sort(dim=-1).values.tolist(),
                )
            finally:
                worker.close()


if __name__ == "__main__":
    unittest.main()
