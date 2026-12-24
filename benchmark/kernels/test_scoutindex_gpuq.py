"""Check ScoutIndex Decode launch settings without importing CUDA."""

import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import scoutindex_p1_g as runner

MASK = "7,2,5,1"
AHEAD = "SGLANG_INDEX_LAYER_AHEAD"
PREFETCH = "SGLANG_DSV4_C4_KV_PREFETCH"
LAUNCHER = Path(__file__).resolve().with_name("launch_scoutindex_p0.sh")


class TestStageGAllocation(unittest.TestCase):
    def test_gpuq_mask(self):
        uuids = [f"GPU-{uuid.UUID(int=i)}" for i in range(10, 14)]
        for mask in (MASK, ",".join(uuids)):
            with patch.dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=mask,
                D_GPUS="invalid",
                DECODE_GPUS="invalid",
            ):
                self.assertEqual(runner.allocation(), mask)
        same_uuid = ",".join(uuids[:3] + [uuids[0].upper()])
        for bad in ("", "1,2", "1,2,2,3", "-1,2,3,4", "1,2,3,4,5", "1,2,3,", same_uuid):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=bad),
                self.assertRaises(ValueError),
            ):
                runner.allocation()

    def test_stage_g_prefetch(self):
        args = ["runner", "run", "G", "--out", "unused", "--model", "fake", "--variant"]
        env = {
            "CUDA_VISIBLE_DEVICES": MASK,
            "D_GPUS": "invalid",
            PREFETCH: "1",
            AHEAD: "1",
        }
        for variant in ("p0", "p1"):
            for flags, expected in (([], 0), (["--kv-prefetch", "1"], 1)):
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch.object(sys, "argv", [*args, variant, *flags]),
                ):
                    plan = runner.make_plan(runner.options())
                    self.assertEqual(plan["kv_prefetch"], expected)
                    (service,) = plan["services"]
                    self.assertEqual(service["env"][PREFETCH], str(expected))
                    self.assertEqual(service["env"][AHEAD], "0")
                    self.assertEqual(
                        service["env"]["SGLANG_DSV4_C4_INDEX_GRAPH_MODE"], "in_graph"
                    )
                    self.assertEqual(service["env"]["CUDA_VISIBLE_DEVICES"], MASK)

    def test_changed_allocation(self):
        services = [{"env": {"CUDA_VISIBLE_DEVICES": MASK}}]
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,5,2,7"),
            self.assertRaisesRegex(ValueError, "allocation changed"),
        ):
            runner.preflight(services)


class TestDecodeLauncher(unittest.TestCase):
    def launch(self, *args, **overrides):
        # Substitute the server module while exercising the real shell and validator.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "python").symlink_to(sys.executable)
            package = root / "sglang"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "launch_server.py").write_text(
                "import os\n"
                f"print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['{PREFETCH}'], os.environ['{AHEAD}'])\n"
            )
            return subprocess.run(
                ["bash", str(LAUNCHER), *args],
                check=False,
                cwd=tmp,
                env={
                    "PATH": tmp + os.pathsep + os.defpath,
                    "PYTHONPATH": tmp,
                    "MODEL_PATH": "fake",
                    "DECODE_GPUS": "invalid",
                    AHEAD: "1",
                    **overrides,
                },
                text=True,
                capture_output=True,
            )

    def test_mask_and_prefetch(self):
        for extra, expected in (({}, 0), ({PREFETCH: "1"}, 1)):
            proc = self.launch(CUDA_VISIBLE_DEVICES=MASK, **extra)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), f"{MASK} {expected} 0")

    def test_reject_invalid_launch_before_server(self):
        for env in ({}, {"CUDA_VISIBLE_DEVICES": "1,2,2,3"}):
            proc = self.launch(**env)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("CUDA_VISIBLE_DEVICES", proc.stderr)
            self.assertEqual(proc.stdout, "")
        proc = self.launch("--disaggregation-mode=prefill", CUDA_VISIBLE_DEVICES=MASK)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")


if __name__ == "__main__":
    unittest.main()
