import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.decode_config import c4_timing_dir
from sglang.srt.managers.scheduler_components.c4_decode_stats import C4DecodeStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestC4DecodeStats(unittest.TestCase):
    def test_pd_prefill_does_not_create_decode_logs(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            get_context().override_server_args(disaggregation_mode="prefill"),
            get_parallel().override(attn_tp_rank=0, attn_cp_rank=0, pp_rank=0),
            envs.SGLANG_DSV4_C4_TIMING_DIR.override(f"{tmp}/layers"),
            envs.SGLANG_DSV4_C4_DECODE_STATS_DIR.override(f"{tmp}/stats"),
        ):
            self.assertIsNone(c4_timing_dir())
            self.assertIsNone(C4DecodeStats.maybe_create())
            self.assertEqual(list(Path(tmp).iterdir()), [])
            get_context().override("test", disaggregation_mode="decode")
            self.assertEqual(c4_timing_dir(), f"{tmp}/layers")
            self.assertEqual(
                C4DecodeStats.maybe_create().path.parent, Path(tmp, "stats")
            )
            with envs.SGLANG_DSV4_C4_DECODE_STATS_DIR.override(None):
                self.assertEqual(
                    C4DecodeStats.maybe_create().path.parent, Path(tmp, "layers")
                )
                get_context().override("test", disaggregation_mode="prefill")
                self.assertIsNone(C4DecodeStats.maybe_create())

    def test_launch_counts_the_batch_sent_and_clears_pressure(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats = C4DecodeStats(tmp)
            slots = NS(available_size=lambda: 5)
            blocks = NS(full_headroom=lambda: 500, transfers=9, sync_ns=2_000_000)
            scheduler = NS(
                running_batch=NS(reqs=[1, 2]),
                max_running_requests=192,
                waiting_queue=[3, 4],
                req_to_token_pool=slots,
                disagg_decode_prealloc_queue=NS(
                    queue=[1],
                    retracted_queue=[],
                    req_to_metadata_buffer_idx_allocator=slots,
                ),
                disagg_decode_transfer_queue=NS(queue=[1, 2, 3]),
                hisparse_coordinator=NS(
                    is_dsv4_hisparse=True,
                    mem_pool_host=slots,
                    token_to_kv_pool_allocator=NS(
                        logical_attn_allocator=NS(
                            full_available_size=lambda: 5000,
                            swa_available_size=lambda: 77,
                        ),
                        hisparse_attn_allocator=slots,
                        shared_blocks=blocks,
                    ),
                ),
            )
            stats.blocked["metadata"] += 2
            with patch("time.monotonic_ns", side_effect=[0, 50_000_000, 120_000_000]):
                for i in range(3):
                    batch = NS(reqs=[1, 2, 3], forward_iter=i, after_idle_gap=i == 2)
                    stats.launch(scheduler, batch)
            rows = list(map(json.loads, stats.path.read_text().splitlines()))
            self.assertEqual(rows[0]["decode_bs"], 3)
            self.assertEqual(rows[0]["running_bs"], 2)
            self.assertEqual(rows[0]["transferring"], 3)
            self.assertEqual(rows[0]["full_live_headroom"], 500)
            self.assertEqual(rows[0]["block_sync_ms_total"], 2)
            self.assertEqual(rows[0]["admission_stops"], {"metadata": 2})
            self.assertEqual(rows[1]["admission_stops"], {})
            self.assertEqual(rows[1]["launch_interval_ms"], 50)
            self.assertNotIn("launch_interval_ms", rows[2])

    def test_admission_skips_missing_bootstrap_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats = C4DecodeStats(tmp)
            times = dict(
                decode_prealloc_queue_entry_time=1,
                decode_transfer_queue_entry_time=3,
                wait_queue_entry_time=3.5,
                last_forward_entry_time=3.75,
            )
            stats.admitted(
                [NS(time_stats=NS(bootstrap_done_time=t, **times)) for t in (2, 0)]
            )
            first, second = json.loads(stats.path.read_text())["waits"]
            self.assertEqual(first["pd_prealloc_ms"], 2000)
            self.assertEqual(first["pd_bootstrap_ms"], 1000)
            self.assertEqual(first["pd_after_bootstrap_ms"], 1000)
            self.assertEqual(second["pd_transfer_queue_ms"], 500)
            self.assertEqual(second["pd_waiting_ms"], 250)
            self.assertNotIn("pd_bootstrap_ms", second)
            self.assertNotIn("pd_after_bootstrap_ms", second)
