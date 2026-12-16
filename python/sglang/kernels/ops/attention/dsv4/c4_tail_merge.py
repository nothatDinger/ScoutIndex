"""CUDA Graph-capturable host-mailbox synchronization and live-slot tail-merge
for DeepSeek-V4 HiSparse C4 CPU lookahead decode indexing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_c4_mailbox_ops_module() -> Module:
    return load_jit(
        make_name("c4_mailbox_ops"),
        cuda_files=["attention/c4_tail_merge.cuh"],
        cuda_wrappers=[
            ("record_q_begin", "C4MailboxOps::record_q_begin"),
            ("stage_prefetch", "C4MailboxOps::stage_prefetch"),
            ("publish_q_ready", "C4MailboxOps::publish_q_ready"),
            ("record_step_timer", "C4MailboxOps::record_step_timer"),
        ],
    )


@cache_once
def _jit_c4_tail_merge_module(
    is_fp4: bool, weight_dtype: torch.dtype, is_fnuz: bool
) -> Module:
    args = make_cpp_args(is_fp4, weight_dtype, is_fnuz)
    return load_jit(
        make_name("c4_tail_merge"),
        *args,
        cuda_files=["attention/c4_tail_merge.cuh"],
        cuda_wrappers=[("run", f"C4TailMergeKernel<{args}>::run")],
    )


@cache_once
def _dummy_u8(device: torch.device) -> torch.Tensor:
    return torch.empty((1,), dtype=torch.uint8, device=device)


def c4_record_q_begin(
    step_ctrl: torch.Tensor,
    mailbox_sync: torch.Tensor,
    slot_idx: int,
) -> None:
    """Record ``%globaltimer`` before a predicted CSA query D2H copy when sampling."""
    _jit_c4_mailbox_ops_module().record_q_begin(step_ctrl, mailbox_sync, int(slot_idx))


def c4_publish_q_ready(
    step_ctrl: torch.Tensor,
    mailbox_sync: torch.Tensor,
    slot_idx: int,
) -> None:
    """Publish ``q_ready_seq = step_ctrl[0]`` with ``.sys`` release semantics."""
    _jit_c4_mailbox_ops_module().publish_q_ready(step_ctrl, mailbox_sync, int(slot_idx))


def c4_record_step_timer(step_ctrl: torch.Tensor, field_idx: int) -> None:
    """Record ``%globaltimer`` into ``step_ctrl[field_idx]`` when sampling."""
    _jit_c4_mailbox_ops_module().record_step_timer(step_ctrl, int(field_idx))


def c4_stage_prefetch(
    step_ctrl: torch.Tensor,
    mailbox_sync: torch.Tensor,
    hist_indices: torch.Tensor,
    dirty_meta: torch.Tensor,
    num_real: torch.Tensor,
    local_count: torch.Tensor,
    out: torch.Tensor,
    slot_idx: int,
    row_start: int,
    hot_size: int,
) -> None:
    """Acquire locally scored historical IDs without touching merge timing."""
    _jit_c4_mailbox_ops_module().stage_prefetch(
        step_ctrl,
        mailbox_sync,
        hist_indices,
        dirty_meta,
        num_real,
        local_count,
        out,
        slot_idx,
        row_start,
        hot_size,
    )


def c4_wait_and_tail_merge(
    *,
    step_ctrl: torch.Tensor,
    mailbox_sync: torch.Tensor,
    hist_indices: torch.Tensor,
    hist_scores: torch.Tensor,
    dirty_meta: torch.Tensor,
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    kv_payload: torch.Tensor,
    out_indices: torch.Tensor,
    slot_idx: int,
    page_size: int,
    fp8_dtype: torch.dtype,
    preshuffle: bool = False,
    weight_scale: float = 1.0,
    num_init_tokens: int = 0,
    num_local_tokens: int = 0,
) -> None:
    """Acquire ``topk_ready_seq >= step_ctrl[0]`` and merge live dirty slots on GPU."""
    is_fp4 = isinstance(q, tuple)
    if is_fp4:
        q_packed, q_scales = q
        q_u8 = q_packed.contiguous().view(torch.uint8)
        v_rows, heads = q_u8.shape[0], q_u8.shape[1]
        q_sf_u8 = q_scales.contiguous().view(torch.uint8).reshape(v_rows, heads, 4)
    else:
        q_u8 = q.contiguous().view(torch.uint8)
        v_rows, heads = q_u8.shape[0], q_u8.shape[1]
        q_sf_u8 = _dummy_u8(out_indices.device)

    w_2d = weights.reshape(v_rows, heads)
    if not w_2d.is_contiguous():
        w_2d = w_2d.contiguous()
    if w_2d.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        w_2d = w_2d.float()

    is_fnuz = fp8_dtype == getattr(torch, "float8_e4m3fnuz", None)
    _jit_c4_tail_merge_module(is_fp4, w_2d.dtype, is_fnuz).run(
        step_ctrl,
        mailbox_sync,
        hist_indices,
        hist_scores,
        dirty_meta,
        q_u8,
        q_sf_u8,
        w_2d,
        kv_payload.view(torch.uint8),
        out_indices,
        int(slot_idx),
        int(page_size),
        int(num_init_tokens),
        int(num_local_tokens),
        float(weight_scale),
        bool(preshuffle),
    )
