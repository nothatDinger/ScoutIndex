"""Exercise the Stage G plans, captured trials and offline pairing without a GPU."""

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scoutindex_g_ab as ab
import scoutindex_p1_g as g

MASK = "7,2,5,1"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class TestLayerAheadAB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "ab"

    def invoke(self, *flags):
        args = ["ab", "run", "--out", str(self.out), "--model", "fake", *flags]
        with (
            patch.dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=MASK,
                D_GPUS="invalid",
                SGLANG_DSV4_CPU_INDEXER_PIN_CORES="0",
                SGLANG_DSV4_C4_KV_PREFETCH="1",
            ),
            patch.object(sys, "argv", args),
            redirect_stdout(io.StringIO()),
        ):
            return ab.main()

    def test_paired_plans(self):
        plans = []
        with patch.object(g, "run", side_effect=lambda a: plans.append(g.make_plan(a))):
            self.assertEqual(self.invoke("--dry-run"), 0)
        self.assertFalse(self.out.exists())
        self.assertEqual(len(plans), 10)
        for i, bs in enumerate((64, 128, 192, 256, 304)):
            on, off = plans[2 * i : 2 * i + 2]
            for plan, ahead in ((on, 1), (off, 0)):
                self.assertEqual(plan["cap"], bs)
                self.assertEqual(
                    [j["seed"] for j in plan["jobs"]], [11000, 11001, 11002]
                )
                self.assertTrue(
                    all(
                        j["target"] == bs and "--fake-prefill" in j["cmd"]
                        for j in plan["jobs"]
                    )
                )
                (server,) = plan["services"]
                self.assertEqual(server["name"], "D")
                env = server["env"]
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], MASK)
                self.assertEqual(env["SGLANG_DSV4_CPU_INDEXER_PIN_CORES"], "1")
                self.assertEqual(env["SGLANG_DSV4_CPU_INDEXER_NUMA_NODES"], "0,0,1,1")
                self.assertEqual(env["SGLANG_DSV4_CPU_INDEXER_THREADS"], "20")
                self.assertEqual(env["SGLANG_DSV4_C4_KV_PREFETCH"], "0")
                self.assertEqual(env["SGLANG_INDEX_LAYER_AHEAD"], str(ahead))
            self.assertEqual(on["services"][0]["cmd"], off["services"][0]["cmd"])
            x, y = (p["services"][0]["env"] for p in (on, off))
            self.assertEqual(
                {k for k in x if x[k] != y[k]},
                {"SGLANG_INDEX_LAYER_AHEAD", "SGLANG_DSV4_C4_DECODE_STATS_DIR"},
            )

    def test_reverse_layers_and_numa(self):
        plans = []
        with patch.object(g, "run", side_effect=lambda a: plans.append(g.make_plan(a))):
            self.invoke("--dry-run", "--reverse", "--layers", "--node-map", "1,0,1,0")
        off, on = plans
        self.assertEqual([off["layer_ahead"], on["layer_ahead"]], [0, 1])
        for plan in (off, on):
            self.assertTrue(plan["model_timing"])
            self.assertEqual(plan["trace"], "layers")
            self.assertEqual(plan["node_map"], "1,0,1,0")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.invoke("--dry-run", "--node-map", "0,0,0,0")

    @staticmethod
    def fake_trial(a, plan, job, children):
        # A and B medians differ by 10 ms, but the paired deltas are 1, 10, 2.
        tpot = ((11, 30, 32), (10, 20, 30))[a.layer_ahead][job["rep"] - 1]
        bs = job["target"]
        wave = a.out / job["case"]
        wave.mkdir()
        (wave / "client.ok").touch()
        result = dict(
            completed=bs,
            total_input_tokens=bs * g.IL,
            total_output_tokens=bs * 512,
            duration=10,
            concurrency=bs,
            output_throughput=2000,
            mean_ttft_ms=12,
            mean_tpot_ms=tpot,
            p95_tpot_ms=tpot + 1,
        )
        (wave / "bench.jsonl").write_text(json.dumps(result) + "\n")
        events = [
            dict(event="admit", waits=[{}], time_ns=0),
            dict(event="admit", waits=[{}] * bs, time_ns=1),
        ]
        events.extend(
            dict(
                event="decode",
                limit=bs,
                decode_bs=bs,
                time_ns=fid * tpot * 1000000,
                scheduler_forward=fid,
                waiting=0,
                prealloc=0,
                transferring=0,
                retracted=0,
            )
            for fid in range(1, 201)
        )
        (wave / "decode-pid1.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events)
        )

    def test_pair_by_seed_and_refuse_missing_or_mixed_trials(self):
        with (
            patch.object(g, "preflight"),
            patch.object(g, "start"),
            patch.object(g.signal, "signal"),
            patch.object(g, "run_trial", self.fake_trial),
        ):
            self.assertEqual(self.invoke("--bs", "64"), 0)
        folder = ab.arm_dir(self.out, 64, 0)
        trials = folder / "trials.csv"
        rows = csv_rows(trials)
        g.write_csv(trials, list(reversed(rows)))
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(ab.report(self.out), 0)
            (summary,) = csv_rows(self.out / "summary.csv")
            self.assertEqual(float(summary["delta_tpot_mean_ms"]), 2)
            self.assertEqual(float(summary["tpot_delta_pct"]), 10)
            self.assertEqual(summary["qualified"], "3")
            self.assertLess(float(summary["throughput_delta_pct"]), 0)
            self.assertEqual(
                [
                    float(row["delta_step_ms"])
                    for row in csv_rows(self.out / "paired.csv")
                ],
                [1, 10, 2],
            )

            rows[0]["d_tok_s"] = ""
            g.write_csv(trials, rows[:2])
            self.assertEqual(ab.report(self.out), 1)
            (summary,) = csv_rows(self.out / "summary.csv")
            self.assertEqual(summary["qualified"], "1")
            self.assertNotIn("delta_tpot_mean_ms", summary)
            g.write_csv(trials, rows + rows[:1])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ab.report(self.out)
            plan = g.read(folder / "plan.json")
            plan["services"][0]["env"]["CUDA_VISIBLE_DEVICES"] = "1,5,2,7"
            g.dump(folder / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "settings"):
                ab.report(self.out)

    def test_layer_report_checks_the_recorded_query_source(self):
        self.out.mkdir()
        for ahead in (0, 1):
            # Plans predating the CLI stored the switch only in the service env.
            env = {"SGLANG_INDEX_LAYER_AHEAD": str(ahead)}
            plan = dict(variant="p1", model_timing=True, services=[dict(env=env)])
            marker = "predict_ms" if ahead else "index_query_ms"
            model = [dict(layer=i, ratio=4, **{marker: 0.1}) for i in range(20)]
            layers = [
                dict(
                    rows=16,
                    projection_rows=16,
                    gpu_resident=i == 0,
                    predicted=bool(ahead and i > 0),
                    staged_next=bool(ahead and i < 20),
                    amx=True,
                    short_lut=True,
                    fused_query=True,
                    pipelined=True,
                )
                for i in range(21)
            ]
            group = [
                dict(
                    rank=r,
                    bucket=64,
                    layers=layers,
                    model_layers=model,
                    graph_breaks=1,
                    graph_segments=2,
                )
                for r in range(4)
            ]
            analyzer = SimpleNamespace(
                read_groups=lambda *args: ([group], 0),
                step_metrics=lambda rows: {"period_ms": 25},
            )
            stats = g.check_layers(analyzer, self.out, plan, 64)
            self.assertEqual(stats["graph_breaks_max"], 1)
            self.assertEqual(stats["graph_segments_max"], 2)
            self.assertEqual(stats["predicted_layers"], 20 * ahead)
            model[0]["index_query_ms" if ahead else "predict_ms"] = 0.2
            with self.assertRaisesRegex(ValueError, "model markers"):
                g.check_layers(analyzer, self.out, plan, 64)

    def test_check_affinity(self):
        group = [
            dict(
                rank=r,
                pinned_cpus=[2 * r, 2 * r + 1],
                observed_cpus=[2 * r],
                layers=[dict(threads=2)],
            )
            for r in range(4)
        ]
        g.check_affinity([group], 2)
        for pinned, observed in (([0, 1], [2]), ([2, 3], [2]), ([], [])):
            group[0].update(pinned_cpus=pinned, observed_cpus=observed)
            with self.assertRaisesRegex(ValueError, "affinity"):
                g.check_affinity([group], 2)


if __name__ == "__main__":
    unittest.main()
