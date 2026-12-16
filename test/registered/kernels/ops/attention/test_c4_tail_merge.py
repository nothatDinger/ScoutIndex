from __future__ import annotations

import shutil
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import CompileArch
from sglang.kernels.ops.attention.dsv4 import (
    c4_publish_q_ready,
    c4_record_q_begin,
    c4_record_step_timer,
    c4_wait_and_tail_merge,
)
from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    _cpu_kernel,
    _value_table,
    cpu_index_topk,
)
from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestC4TailMergeKernel(CustomTestCase):
    def test_jit_compile_all_instantiations(self):
        if shutil.which("nvcc") is None and not torch.cuda.is_available():
            self.skipTest("nvcc or CUDA runtime required")

        wrappers = [
            ("record_q_begin", "C4MailboxOps::record_q_begin"),
            ("stage_prefetch", "C4MailboxOps::stage_prefetch"),
            ("publish_q_ready", "C4MailboxOps::publish_q_ready"),
            ("record_step_timer", "C4MailboxOps::record_step_timer"),
        ]
        idx = 0
        for is_fp4 in (False, True):
            for w_dt in (torch.float32, torch.bfloat16, torch.float16):
                for is_fnuz in (False, True):
                    args = make_cpp_args(is_fp4, w_dt, is_fnuz)
                    wrappers.append((f"run_{idx}", f"C4TailMergeKernel<{args}>::run"))
                    idx += 1

        if torch.cuda.is_available():
            mod = load_jit(
                "test_c4_tail_merge_all",
                cuda_files=["attention/c4_tail_merge.cuh"],
                cuda_wrappers=wrappers,
            )
            self.assertTrue(hasattr(mod, "publish_q_ready"))
            self.assertTrue(hasattr(mod, "run_0"))
        else:
            from pathlib import Path
            from tempfile import TemporaryDirectory

            import sglang.kernels.jit.utils.compile.loader as jit_loader

            site_pkgs = Path(torch.__file__).resolve().parent.parent
            cudart_candidates = sorted(site_pkgs.glob("nvidia/*/lib/libcudart.so*"))
            for major, minor in ((8, 0), (9, 0)):
                ca = CompileArch.for_capability(major, minor)
                with (
                    TemporaryDirectory() as tmp,
                    patch.object(jit_loader, "resolve_compile_arch", return_value=ca),
                ):
                    extra_ldflags = []
                    if cudart_candidates:
                        cu_so = cudart_candidates[0]
                        (Path(tmp) / "libcudart.so").symlink_to(cu_so)
                        extra_ldflags = [f"-L{tmp}", f"-Wl,-rpath,{cu_so.parent}"]
                    mod = load_jit(
                        f"test_c4_tail_merge_all_{ca.target_name}",
                        cuda_files=["attention/c4_tail_merge.cuh"],
                        cuda_wrappers=wrappers,
                        extra_ldflags=extra_ldflags,
                    )
                    self.assertTrue(hasattr(mod, "publish_q_ready"))
                    self.assertTrue(hasattr(mod, "stage_prefetch"))
                    self.assertTrue(hasattr(mod, f"run_{idx - 1}"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp8_and_fp4_mailbox_tail_merge_parity(self):
        torch.manual_seed(7)
        device = torch.device("cuda", torch.cuda.current_device())
        kernel = _cpu_kernel()
        page_size = 64
        num_pages = 8
        local_rows = 4
        heads = 32

        for topk, is_fp4 in ((8, False), (8, True), (7, False), (7, True)):
            for preshuffle in (False, True) if not is_fp4 else (False,):
                for w_dtype in (torch.float32, torch.bfloat16):
                    page_bytes = page_size * (68 if is_fp4 else 132)
                    kv_host, kv_dev = alloc_mapped_host_buffer(
                        (num_pages, page_bytes), torch.uint8, device
                    )
                    kv_host.random_(0, 250)
                    if not is_fp4:
                        _, sc_view = index_key_views(
                            kv_host, None, page_size, False, preshuffle
                        )
                        sc_view.copy_(
                            torch.rand_like(sc_view, dtype=torch.float32) * 1.5 + 0.1
                        )
                    else:
                        _, sc_view = index_key_views(
                            kv_host, None, page_size, True, False
                        )
                        sc_view.random_(124, 130)

                    page_table = torch.tensor(
                        [
                            [1, 2, 3],
                            [4, 5, 0],
                            [2, 6, 7],
                            [3, 1, 5],
                        ],
                        dtype=torch.int32,
                    )
                    lengths = torch.tensor([140, 5, 65, 9], dtype=torch.int32)
                    # Physical write slots include row 0 tail (2*64+11=139 -> page 3 slot 11),
                    # shared page 2 slot 3 (affects row 0 interior & row 2 interior), and row 3 tail.
                    write_locs = torch.tensor(
                        [3 * 64 + 11, 2 * 64 + 3, 4 * 64 + 4, 3 * 64 + 8],
                        dtype=torch.int64,
                    )

                    step_ctrl_h, step_ctrl_d = alloc_mapped_host_buffer(
                        (8,), torch.int64, device
                    )
                    sync_h, sync_d = alloc_mapped_host_buffer(
                        (1, 16), torch.int64, device
                    )
                    dirty_h, dirty_d = alloc_mapped_host_buffer(
                        (local_rows, 4 + 2 * 8), torch.int32, device
                    )
                    hist_idx_h, hist_idx_d = alloc_mapped_host_buffer(
                        (local_rows, topk), torch.int32, device
                    )
                    hist_val_h, hist_val_d = alloc_mapped_host_buffer(
                        (local_rows, topk), torch.float32, device
                    )

                    has_scored = kernel.build_dirty_meta(
                        page_table,
                        lengths,
                        write_locs,
                        page_size,
                        topk,
                        0,
                        local_rows,
                        dirty_h,
                        compact_tail=w_dtype == torch.bfloat16,
                    )
                    self.assertTrue(has_scored)

                    fp8_dtype = torch.float8_e4m3fn
                    if is_fp4:
                        q_packed = torch.randint(
                            0,
                            256,
                            (local_rows, heads, 64),
                            dtype=torch.uint8,
                            device=device,
                        )
                        q_scales = torch.randint(
                            125,
                            129,
                            (local_rows, heads, 4),
                            dtype=torch.uint8,
                            device=device,
                        )
                        q_dev = (q_packed.view(torch.int8), q_scales.view(torch.int32))
                        q_cpu = (q_packed.cpu(), q_scales.cpu())
                        in_q_h, _ = alloc_mapped_host_buffer(
                            (local_rows, heads, 64), torch.uint8, device
                        )
                        in_qs_h, _ = alloc_mapped_host_buffer(
                            (local_rows, heads, 4), torch.uint8, device
                        )
                    else:
                        q_u8 = torch.randint(
                            0,
                            240,
                            (local_rows, heads, 128),
                            dtype=torch.uint8,
                            device=device,
                        )
                        q_dev = q_u8.view(fp8_dtype)
                        q_cpu = q_dev.cpu()
                        in_q_h, _ = alloc_mapped_host_buffer(
                            (local_rows, heads, 128), torch.uint8, device
                        )
                        in_qs_h = None

                    w_dev = (
                        torch.randn((local_rows, heads), device=device) * 0.5 + 0.6
                    ).to(w_dtype)
                    in_w_h, _ = alloc_mapped_host_buffer(
                        (local_rows, heads), w_dtype, device
                    )

                    keys_v, scales_v = index_key_views(
                        kv_host, None, page_size, is_fp4, preshuffle
                    )
                    vals = _value_table(None if is_fp4 else fp8_dtype)
                    worker = kernel.C4MailboxWorker(
                        1, local_rows, topk, heads, page_size, is_fp4
                    )
                    try:
                        worker.bind_control(step_ctrl_h, sync_h, dirty_h)
                        worker.configure_layer(
                            0,
                            1,
                            keys_v,
                            scales_v,
                            vals,
                            1.0,
                            False,
                            in_q_h,
                            in_qs_h,
                            in_w_h,
                            hist_idx_h,
                            hist_val_h,
                        )

                        step_ctrl_h[0] = 1
                        step_ctrl_h[1] = 1
                        step_ctrl_h[2] = int(has_scored)
                        worker.kick_step(
                            1,
                            page_table,
                            2,
                            False,
                            True,
                            True,
                            0,
                            0,
                            True,
                        )

                        copy_stream = torch.cuda.Stream(device=device)
                        copy_stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(copy_stream):
                            c4_record_q_begin(step_ctrl_d, sync_d, 0)
                            if is_fp4:
                                in_q_h.copy_(
                                    q_dev[0].view(torch.uint8), non_blocking=True
                                )
                                in_qs_h.copy_(
                                    q_dev[1]
                                    .view(torch.uint8)
                                    .reshape(local_rows, heads, 4),
                                    non_blocking=True,
                                )
                            else:
                                in_q_h.copy_(q_dev.view(torch.uint8), non_blocking=True)
                            in_w_h.copy_(w_dev, non_blocking=True)
                            c4_publish_q_ready(step_ctrl_d, sync_d, 0)

                        c4_record_step_timer(step_ctrl_d, 4)
                        out_gpu = torch.empty(
                            (local_rows, topk), dtype=torch.int32, device=device
                        )
                        c4_wait_and_tail_merge(
                            step_ctrl=step_ctrl_d,
                            mailbox_sync=sync_d,
                            hist_indices=hist_idx_d,
                            hist_scores=hist_val_d,
                            dirty_meta=dirty_d,
                            q=q_dev,
                            weights=w_dev,
                            kv_payload=kv_dev,
                            out_indices=out_gpu,
                            slot_idx=0,
                            page_size=page_size,
                            fp8_dtype=fp8_dtype,
                            preshuffle=preshuffle,
                        )
                        torch.cuda.synchronize(device)
                        worker.wait_step(1)
                    finally:
                        worker.close()

                    ref = cpu_index_topk(
                        q_cpu,
                        w_dev.cpu(),
                        (kv_host, None),
                        page_table,
                        lengths.tolist(),
                        (local_rows, topk),
                        page_size=page_size,
                        fp8_dtype=fp8_dtype,
                        preshuffle=preshuffle,
                        weight_scale=1.0,
                        use_avx512_topk=True,
                    )
                    self.assertEqual(
                        out_gpu.cpu().sort(dim=-1).values.tolist(),
                        ref.sort(dim=-1).values.tolist(),
                    )
                    self.assertGreater(int(sync_h[0, 2]), 0)
                    self.assertGreater(int(sync_h[0, 11]), 0)


if __name__ == "__main__":
    unittest.main()
