from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsv4 import (
    fused_q_indexer_rope_hadamard_fp4_quant,
    fused_q_indexer_rope_hadamard_quant,
    plan_topk_v2,
    topk_transform_paged,
    topk_transform_paged_v2,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
    FP4RowgroupDecodeWorkspace,
    aiter_fp4_paged_mqa_logits,
    aiter_q_indexer_fp4,
    logits_rows_per_chunk,
)
from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.layers.attention.dsv4.cpu_indexer import IndexPrediction
from sglang.srt.layers.attention.dsv4.metadata import (
    HiSparsePrefillShard,
    NonPagedIndexerPlan,
    PagedIndexerMetadata,
    iter_row_chunks,
)
from sglang.srt.layers.attention.dsv4.prefill_index_cache import (
    PrefillIndexBatch,
    PrefillIndexCache,
)
from sglang.srt.layers.attention.dsv4.row_shard import RowShard
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    break_graph,
    get_breakable_capture_recorder,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.c4_timing import ModelMark
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_platform,
)
from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
from sglang.srt.utils import is_cuda, is_hip, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.dsv4.compressor_v2 import (
        CompressorBackendMixin,
    )
    from sglang.srt.layers.quantization import QuantizationConfig
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


FP8_DTYPE = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn


IndexerQuery: TypeAlias = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


_arange_cache = {}


def fp8_paged_mqa_logits_torch(
    q_fp8: torch.Tensor,
    kvcache_fp8: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata: Any,
    max_seq_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Vectorized implementation compatible with CUDA graph capture."""
    _ = deep_gemm_metadata
    batch_size, _, num_heads, head_dim = q_fp8.shape
    block_size = kvcache_fp8.shape[1]

    assert head_dim == 128
    assert block_size == 64
    assert q_fp8.shape == (batch_size, 1, num_heads, head_dim)
    assert kvcache_fp8.shape[1:] == (block_size, 1, head_dim + 4)
    assert weight.shape == (batch_size, num_heads)
    assert seq_lens.shape == (batch_size,)
    assert page_table.shape[0] == batch_size
    assert clean_logits == False

    max_num_pages = page_table.shape[1]
    SCALE_OFFSET = block_size * head_dim
    total_dim = block_size * (head_dim + 4)

    kvcache_flat = kvcache_fp8.view(-1, total_dim)

    pages_clamped = page_table.clamp(min=0)
    kvcache_gathered = kvcache_flat[pages_clamped]

    kv_values_raw = kvcache_gathered[..., :SCALE_OFFSET].contiguous()
    kv_values_fp8 = kv_values_raw.view(dtype=FP8_DTYPE)
    kv_values = kv_values_fp8.to(torch.bfloat16)
    kv_values = kv_values.reshape(batch_size, max_num_pages * block_size, head_dim)

    kv_scales_raw = kvcache_gathered[..., SCALE_OFFSET:].contiguous()
    kv_scales = kv_scales_raw.view(dtype=torch.float32)
    kv_scales = kv_scales.reshape(batch_size, max_num_pages * block_size)

    q_float = q_fp8[:, 0].to(torch.bfloat16)
    scores = torch.bmm(kv_values, q_float.transpose(1, 2))
    scores = F.relu(scores)
    scores = scores * weight.unsqueeze(1)
    scores = scores.sum(dim=2)
    scores = scores * kv_scales

    padded_seq_len = max_num_pages * block_size
    cache = _arange_cache
    arange_key = f"arange_{padded_seq_len}_{scores.device}"
    if arange_key not in cache:
        cache[arange_key] = torch.arange(padded_seq_len, device=scores.device)
    positions = cache[arange_key].unsqueeze(0)
    valid_mask = positions < seq_lens.unsqueeze(1)
    scores = scores.masked_fill(~valid_mask, 0.0)

    if padded_seq_len < max_seq_len:
        scores = F.pad(scores, (0, max_seq_len - padded_seq_len), value=0.0)
    else:
        scores = scores[:, :max_seq_len]

    return scores


def _aiter_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kvcache_fp8: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata: Any,
    max_seq_len: int,
    clean_logits: bool = False,
) -> torch.Tensor:
    """Wrapper adapting aiter's deepgemm_fp8_paged_mqa_logits to SGLang's interface."""
    from aiter.ops.triton.attention.pa_mqa_logits import (
        deepgemm_fp8_paged_mqa_logits,
    )

    batch_size = q_fp8.shape[0]
    next_n = q_fp8.shape[1]
    total_tokens = batch_size * next_n
    _sl = seq_lens.squeeze(-1) if seq_lens.dim() == 2 else seq_lens
    kv_block_size = kvcache_fp8.shape[1]
    logits = torch.empty(
        total_tokens,
        max_seq_len,
        dtype=torch.float32,
        device=q_fp8.device,
    )
    deepgemm_fp8_paged_mqa_logits(
        q_fp8,
        kvcache_fp8,
        weight,
        logits,
        _sl.to(torch.int32),
        page_table.to(torch.int32),
        max_seq_len,
        KVBlockSize=kv_block_size,
        Preshuffle=aiter_can_use_preshuffle_paged_mqa(),
    )
    return logits


def fp8_paged_mqa_logits_torch_sm120(
    q_fp8: torch.Tensor,
    kvcache_fp8: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata: Any,
    max_seq_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    """CUDA-graph-compatible FP8 paged MQA logits for SM120 (vectorized, no .item())."""
    _ = deep_gemm_metadata
    batch_size, _, num_heads, head_dim = q_fp8.shape
    block_size = kvcache_fp8.shape[1]
    device = q_fp8.device

    _QUERY_CHUNK = 1024
    if batch_size > _QUERY_CHUNK:
        return torch.cat(
            [
                fp8_paged_mqa_logits_torch_sm120(
                    q_fp8[start : start + _QUERY_CHUNK],
                    kvcache_fp8,
                    weight[start : start + _QUERY_CHUNK],
                    seq_lens[start : start + _QUERY_CHUNK],
                    page_table[start : start + _QUERY_CHUNK],
                    deep_gemm_metadata,
                    max_seq_len,
                    clean_logits=clean_logits,
                )
                for start in range(0, batch_size, _QUERY_CHUNK)
            ],
            dim=0,
        )

    assert head_dim == 128, "Vectorized torch impl hardcodes DSV4 indexer head_dim=128"
    assert block_size == 64, (
        "Vectorized torch impl hardcodes block_size=64 cache layout"
    )
    assert q_fp8.shape == (batch_size, 1, num_heads, head_dim)
    assert kvcache_fp8.shape[1:] == (block_size, 1, head_dim + 4)
    assert weight.shape == (batch_size, num_heads)
    if seq_lens.dim() > 1:
        seq_lens = seq_lens.squeeze(-1)
    assert seq_lens.shape == (batch_size,)
    assert page_table.shape[0] == batch_size
    assert clean_logits == False

    max_pages = (max_seq_len + block_size - 1) // block_size
    max_padded_seq = max_pages * block_size

    kvcache_flat = kvcache_fp8.view(-1, block_size * (head_dim + 4))
    SCALE_OFFSET = block_size * head_dim

    page_ids = page_table[:, :max_pages]
    kvcache_gathered = kvcache_flat[page_ids]

    kv_value_raw = kvcache_gathered[..., :SCALE_OFFSET]
    kv_scale_raw = kvcache_gathered[..., SCALE_OFFSET:]

    kv_value = kv_value_raw.contiguous().view(dtype=FP8_DTYPE).to(torch.bfloat16)
    kv_value = kv_value.view(batch_size, max_padded_seq, head_dim)

    kv_scale = kv_scale_raw.contiguous().view(dtype=torch.float32)
    kv_scale = kv_scale.view(batch_size, max_padded_seq)

    q = q_fp8[:, 0].to(torch.bfloat16)

    score = torch.bmm(kv_value, q.transpose(1, 2))

    score = F.relu(score)
    score = score * weight.unsqueeze(1)
    score = score.sum(dim=2)

    score = score * kv_scale

    out_width = min(max_padded_seq, max_seq_len)
    logits = score.new_full((batch_size, max_seq_len), float("-inf"))
    logits[:, :out_width] = score[:, :out_width]

    positions = torch.arange(max_seq_len, device=device)
    invalid_mask = positions.unsqueeze(0) >= seq_lens.unsqueeze(1)
    logits.masked_fill_(invalid_mask, float("-inf"))

    return logits


def _topk_transform_vectorized(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
    topk_op: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = torch.topk,
    topk_op_kwargs: Optional[Dict[str, object]] = None,
    contiguous_topk_input: bool = False,
) -> None:
    TOPK = out_page_indices.shape[1]
    batch_size = scores.shape[0]
    max_seq_len = scores.shape[1]
    device = scores.device

    page_bits = (page_size - 1).bit_length() if page_size > 1 else 0
    page_mask = page_size - 1

    cache = _arange_cache
    key_seq = f"arange_{max_seq_len}_{device}"
    key_topk = f"arange_{TOPK}_{device}"
    key_bs = f"arange_{batch_size}_{device}"
    if key_seq not in cache:
        cache[key_seq] = torch.arange(max_seq_len, device=device)
    if key_topk not in cache:
        cache[key_topk] = torch.arange(TOPK, device=device, dtype=torch.int32)
    if key_bs not in cache:
        cache[key_bs] = torch.arange(batch_size, device=device)

    positions = cache[key_seq].unsqueeze(0).expand(batch_size, -1)
    valid_mask = positions < seq_lens.unsqueeze(1)

    masked_scores = scores.clone()
    masked_scores.masked_fill_(~valid_mask, float("-inf"))

    actual_k = min(TOPK, max_seq_len)
    topk_kwargs = (
        {"dim": 1, "largest": True, "sorted": False}
        if topk_op_kwargs is None
        else topk_op_kwargs
    )
    topk_input = masked_scores.contiguous() if contiguous_topk_input else masked_scores
    _, raw_indices = topk_op(topk_input, actual_k, **topk_kwargs)
    raw_indices = raw_indices.to(torch.int32)

    if actual_k < TOPK:
        raw_indices = F.pad(raw_indices, (0, TOPK - actual_k), value=0)

    batch_indices = cache[key_bs].unsqueeze(1).expand(-1, TOPK)
    gathered_scores = scores[
        batch_indices.flatten(), raw_indices.clamp(min=0).flatten()
    ].view(batch_size, TOPK)

    valid_topk = gathered_scores != float("-inf")
    if actual_k < TOPK:
        pad_mask = cache[key_topk].unsqueeze(0) >= actual_k
        valid_topk = valid_topk & ~pad_mask

    needs_sequential = seq_lens <= TOPK
    sequential_indices = cache[key_topk].unsqueeze(0).expand(batch_size, -1)
    sequential_valid = sequential_indices < seq_lens.unsqueeze(1)

    seq_indices_or_neg1 = sequential_indices.clone()
    seq_indices_or_neg1.masked_fill_(~sequential_valid, -1)

    needs_seq_mask = needs_sequential.unsqueeze(1).expand(-1, TOPK)
    raw_indices = torch.where(needs_seq_mask, seq_indices_or_neg1, raw_indices)
    valid_topk = torch.where(needs_seq_mask, sequential_valid, valid_topk)

    page_idx = raw_indices >> page_bits
    offset_in_page = raw_indices & page_mask

    page_idx_clamped = torch.clamp(page_idx, min=0)
    physical_pages = torch.gather(page_tables, dim=1, index=page_idx_clamped.long())

    page_indices = (physical_pages << page_bits) | offset_in_page
    page_indices = page_indices.to(torch.int32)
    page_indices.masked_fill_(~valid_topk, -1)

    out_page_indices.copy_(page_indices)

    if out_raw_indices is not None:
        raw_indices = raw_indices.clone()
        raw_indices.masked_fill_(~valid_topk, -1)
        out_raw_indices.copy_(raw_indices)


def topk_transform_pytorch_vectorized(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Vectorized PyTorch fallback for topk_transform_paged.
    All helper tensors (arange, zeros) are cached to avoid device-tensor
    creation during HIP/CUDA graph capture."""

    _topk_transform_vectorized(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        topk_op=torch.topk,
        topk_op_kwargs={"dim": 1, "largest": True, "sorted": False},
    )


def topk_transform_flashinfer_unfused(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    import flashinfer

    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        _flashinfer_tie_break_value,
    )

    _topk_transform_vectorized(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        topk_op=flashinfer.top_k,
        topk_op_kwargs={
            "sorted": False,
            "deterministic": envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
            "tie_break": _flashinfer_tie_break_value(),
            "dsa_graph_safe": True,
        },
        contiguous_topk_input=True,
    )


def topk_transform_flashinfer_fused(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    import flashinfer

    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        _flashinfer_tie_break_value,
    )

    flashinfer.top_k_page_table_transform(
        scores,
        page_tables.contiguous(),
        seq_lens.contiguous(),
        out_page_indices.shape[1],
        deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
        tie_break=_flashinfer_tie_break_value(),
        dsa_graph_safe=True,
        page_size=page_size,
        out=out_page_indices,
        out_raw_indices=out_raw_indices,
    )


def topk_transform_paged_bf16(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
) -> None:
    """DeepSelect paged top-k of bf16 logits: pool slots only, unordered."""
    from sglang.kernels.ops.attention.deep_select import topk_page_transform

    topk_page_transform(
        logits,
        out_page_indices.shape[1],
        page_table=page_table,
        page_size=page_size,
        end=seq_lens.reshape(-1).to(torch.int32),
        output_idx=out_page_indices,
    )


def topk_transform_paged_from_metadata(
    logits: torch.Tensor,
    metadata,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor] = None,
    *,
    rows: Optional[slice] = None,
    topk_metadata: Optional[torch.Tensor] = None,
) -> None:
    """Pool slots into ``page_indices`` (``-1`` past the valid count) and, when given,
    positions into ``raw_indices``; ``metadata`` is a ``PagedIndexerMetadata``."""
    if rows is None:
        seq_lens = metadata.compressed_seq_lens
        page_table = metadata.page_table
        out_page_indices = page_indices
        out_raw_indices = raw_indices
    else:
        seq_lens = metadata.compressed_seq_lens[rows]
        page_table = metadata.page_table[rows]
        out_page_indices = page_indices[rows]
        out_raw_indices = raw_indices[rows] if raw_indices is not None else None
    if logits.dtype == torch.bfloat16:
        assert out_raw_indices is None
        topk_transform_paged_bf16(
            logits,
            seq_lens,
            page_table,
            out_page_indices,
            metadata.compressed_page_size,
        )
        return
    if metadata.use_topk_v2:
        topk_transform_paged_v2(
            logits,
            seq_lens,
            page_table,
            out_page_indices,
            metadata.compressed_page_size,
            metadata.topk_metadata if topk_metadata is None else topk_metadata,
            out_raw_indices,
        )
    else:
        topk_transform_paged(
            logits,
            seq_lens,
            page_table,
            out_page_indices,
            metadata.compressed_page_size,
            out_raw_indices,
        )


def _match_indexer_rows(
    tensor: torch.Tensor, query_rows: int, value: int
) -> torch.Tensor:
    if tensor.shape[0] == query_rows:
        return tensor
    if tensor.shape[0] > query_rows:
        return tensor[:query_rows]
    pad = (0, 0) * (tensor.dim() - 1) + (0, query_rows - tensor.shape[0])
    return F.pad(tensor, pad, value=value)


def _is_eager_c4_extend(batch: ForwardBatch, metadata: PagedIndexerMetadata) -> bool:
    return (
        batch.forward_mode == ForwardMode.EXTEND
        and batch._original_forward_mode is None
        and batch.tbo_parent_token_range is None
        and not metadata.use_prefill_cuda_graph
        and not is_in_tc_piecewise_cuda_graph()
        and not is_in_breakable_cuda_graph()
        and not torch.cuda.is_current_stream_capturing()
    )


def _replicated_index_projections(idx) -> bool:
    # Avoid slicing the input to a collective or a different model's indexer.
    return (
        isinstance(idx, C4Indexer)
        and not idx.use_fp4_indexer
        and isinstance(idx.wq_b, ReplicatedLinear)
        and isinstance(idx.weights_proj, ReplicatedLinear)
    )


def _replicated_prediction(target) -> bool:
    if not _replicated_index_projections(target.indexer):
        return False
    q_a = target.wqkv_a if target.fuse_wqa_wkv else target.wq_a
    return isinstance(q_a, ReplicatedLinear)


def _current_csa_chain(pool, indexer) -> tuple[tuple[int, float, bool], ...]:
    # The pool already lists the CSAs owned by this pipeline stage, in execution
    # order. All C4 indexers share the model's head dimensions and key format.
    layers = getattr(pool, "sources_by_ratio", {}).get(4, ())
    if not layers or indexer.layer_id != layers[0]:
        return ()
    return tuple(
        (layer_id, indexer.weight_scale, indexer.use_fp4_indexer)
        for layer_id in layers[1:]
    )


def _collect_predicted_csa_chain(
    first_indexer: Any,
) -> tuple[tuple[int, float, bool], ...]:
    chain: list[tuple[int, float, bool]] = []
    ref = getattr(first_indexer, "next_index_attention", None)
    while ref is not None:
        attn = ref()
        if attn is None:
            break
        idx = attn.indexer
        chain.append(
            (
                int(attn.layer_id),
                float(idx.weight_scale),
                bool(getattr(idx, "use_fp4_indexer", False)),
            )
        )
        ref = getattr(idx, "next_index_attention", None)
    return tuple(chain)


def _c4_graph_schedule(
    cpu_indexer, indexer, pool, device, *, mailbox_active: bool, has_target: bool
) -> tuple[str, tuple[tuple[int, float, bool], ...]]:
    """Choose the handoff at capture time. Only the first CSA builds a chain."""
    if mailbox_active:
        return "in_graph", ()
    if cpu_indexer.ahead_scoring != "target_main":
        return "baseline", ()
    mode = envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.get()
    if mode not in ("baseline", "split", "fused", "in_graph"):
        raise ValueError(
            "SGLANG_DSV4_C4_INDEX_GRAPH_MODE expects baseline, split, fused or in_graph"
        )
    if mode == "in_graph":
        chain = ()
        if has_target:
            chain = _collect_predicted_csa_chain(indexer)
        elif not cpu_indexer.layer_ahead and not is_hip():
            chain = _current_csa_chain(pool, indexer)
        if chain and cpu_indexer.can_use_in_graph(pool, indexer.layer_id, device):
            return "in_graph", chain
        mode = "fused"
    # Only predictions can piggyback on the previous layer's TopK callback.
    if has_target and get_breakable_capture_recorder() is not None:
        return mode, ()
    return "baseline", ()


class C4IndexerBackendMixin:
    def __init__(self):
        super().__init__()
        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.SGL_KERNEL
        self.flashinfer_topk_transform: Callable[..., None] = (
            topk_transform_flashinfer_fused
            if envs.SGLANG_DSA_FUSE_TOPK.get()
            else topk_transform_flashinfer_unfused
        )

    def _forward_prepare_multi_stream(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        c4_indexer: C4Indexer,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        q_lora_ready: Optional[torch.cuda.Event] = None,
        skip_compressor: bool = False,
    ) -> Tuple[IndexerQuery, torch.Tensor]:
        if TYPE_CHECKING:
            assert isinstance(self, CompressorBackendMixin)

        assert alt_streams is not None
        assert len(alt_streams) >= 2
        current_stream = torch.cuda.current_stream()
        stream_q = alt_streams[0]
        stream_weights = alt_streams[1]

        stream_q.wait_stream(current_stream)
        stream_weights.wait_stream(current_stream)

        if not skip_compressor:
            self.forward_indexer_compressor(
                x=x,
                forward_batch=forward_batch,
                layer_id=c4_indexer.layer_id,
                compressor=c4_indexer.compressor,
            )

        # The weight projection is small and fast; compute it on its own
        # stream, then have the Q stream wait on it before launching the big
        # fused Q kernel (which folds rope, hadamard, quantization, and
        # weight scaling into one pass).
        with torch.cuda.stream(stream_weights):
            weights = c4_indexer.compute_weights(x, skip_scale=True)
            weights_ready = stream_weights.record_event()

        with torch.cuda.stream(stream_q):
            if q_lora_ready is not None:
                stream_q.wait_event(q_lora_ready)
            stream_q.wait_event(weights_ready)
            q, weights = c4_indexer.compute_q(q_lora, positions, weights)

        current_stream.wait_stream(stream_q)
        return q, weights

    def _forward_prepare_normal(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        c4_indexer: C4Indexer,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        skip_compressor: bool = False,
        q_lora_quant=None,
    ) -> Tuple[IndexerQuery, torch.Tensor]:
        if TYPE_CHECKING:
            assert isinstance(self, CompressorBackendMixin)

        weights = c4_indexer.compute_weights(x, skip_scale=True)
        q, weights = c4_indexer.compute_q(q_lora, positions, weights, q_lora_quant)
        if not skip_compressor:
            self.forward_indexer_compressor(
                x=x,
                forward_batch=forward_batch,
                layer_id=c4_indexer.layer_id,
                compressor=c4_indexer.compressor,
            )
        return q, weights

    def _can_use_nonpaged_indexer(
        self,
        *,
        c4_indexer: C4Indexer,
        forward_batch: ForwardBatch,
        indexer_metadata: PagedIndexerMetadata,
    ) -> bool:
        if not envs.SGLANG_OPT_DSV4_NONPAGED_INDEXER.get():
            return False
        # This path calls CUDA DeepGEMM and assumes the CUDA FP8+FP32 packed
        # indexer cache layout. Explicitly reject HIP, NPU, and other devices.
        if not is_cuda() or is_hip():
            return False
        # The gather plan is built from eager, child-local ForwardBatch metadata.
        # Rewritten, TBO-split, and graph-backed batches must use the paged path.
        if forward_batch.batch_size != 1:
            return False
        if (
            c4_indexer.use_fp4_indexer
            or envs.SGLANG_OPT_USE_TILELANG_INDEXER.get()
            or envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
        ):
            return False
        if get_parallel().attn_cp_size != 1 or self.hisparse_coordinator is not None:
            return False
        return _is_eager_c4_extend(forward_batch, indexer_metadata)

    def _get_nonpaged_indexer_plan(
        self,
        *,
        c4_indexer: C4Indexer,
        forward_batch: ForwardBatch,
        indexer_metadata: PagedIndexerMetadata,
        page_table: torch.Tensor,
        c4_seq_lens: torch.Tensor,
        query_rows: int,
    ) -> Optional[NonPagedIndexerPlan]:
        if query_rows < envs.SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS.get():
            return None
        if not self._can_use_nonpaged_indexer(
            c4_indexer=c4_indexer,
            forward_batch=forward_batch,
            indexer_metadata=indexer_metadata,
        ):
            return None
        if indexer_metadata.nonpaged_plan is not None:
            return indexer_metadata.nonpaged_plan

        if (
            forward_batch.seq_lens is None
            or forward_batch.seq_lens_cpu is None
            or forward_batch.extend_seq_lens_cpu is None
            or forward_batch.extend_seq_lens is None
            or forward_batch.extend_start_loc is None
            or forward_batch.extend_num_tokens is None
        ):
            return None

        def to_cpu_int_list(values) -> Optional[List[int]]:
            if isinstance(values, torch.Tensor):
                if values.device.type != "cpu":
                    return None
                values = values.tolist()
            return [int(value) for value in values]

        extend_lens_cpu = to_cpu_int_list(forward_batch.extend_seq_lens_cpu)
        seq_lens_cpu = to_cpu_int_list(forward_batch.seq_lens_cpu)
        if (
            extend_lens_cpu is None
            or seq_lens_cpu is None
            or len(extend_lens_cpu) != 1
            or len(seq_lens_cpu) != 1
            or extend_lens_cpu[0] <= 0
        ):
            return None

        actual_queries = extend_lens_cpu[0]
        if (
            actual_queries != query_rows
            or int(forward_batch.extend_num_tokens) != query_rows
            or forward_batch.seq_lens.numel() != 1
            or forward_batch.extend_seq_lens.numel() != 1
            or forward_batch.extend_start_loc.numel() != 1
            or page_table.dim() != 2
            or page_table.shape[0] < query_rows
            or c4_seq_lens.numel() < query_rows
        ):
            return None

        final_c4_len = seq_lens_cpu[0] // 4
        if final_c4_len <= 0:
            return None

        request_page_table = page_table[:1].contiguous()
        ke = c4_seq_lens[:query_rows].reshape(-1).to(torch.int32).contiguous()
        gather_seq_lens = ke[-1:]
        ks = torch.zeros_like(ke)
        # SGL Top-K synthesizes sequential indices for trivial rows without
        # reading logits, so DeepGEMM can receive an empty range for them.
        if self.dsa_topk_backend.is_sgl_kernel():
            ke = torch.where(ke - ks > c4_indexer.index_topk, ke, ks)
        c4_page_size = indexer_metadata.compressed_page_size
        max_seqlen_k = (final_c4_len + c4_page_size - 1) // c4_page_size * c4_page_size
        rows_per_chunk = None
        if indexer_metadata.mqa_logits_budget_bytes is not None:
            # fp8_mqa_logits allocates [query_rows, align256(max_seqlen_k)] fp32.
            rows_per_chunk = mqa_logits_rows_per_chunk(
                num_rows=query_rows,
                row_bytes=mqa_logits_row_bytes(max_seqlen_k),
                budget_bytes=indexer_metadata.mqa_logits_budget_bytes,
            )
        plan = NonPagedIndexerPlan(
            page_table=request_page_table,
            gather_seq_lens=gather_seq_lens,
            ks=ks,
            ke=ke,
            seq_len_sum=final_c4_len,
            max_seq_len=final_c4_len,
            max_seqlen_k=max_seqlen_k,
            query_rows=query_rows,
            rows_per_chunk=rows_per_chunk,
        )
        indexer_metadata.nonpaged_plan = plan
        return plan

    @staticmethod
    def _gather_nonpaged_index_k(
        *,
        c4_indexer: C4Indexer,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        plan: NonPagedIndexerPlan,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_u8, scale_u8 = token_to_kv_pool.get_index_k_scale_buffer(
            layer_id=c4_indexer.layer_id,
            seq_len_tensor=plan.gather_seq_lens,
            page_indices=plan.page_table,
            seq_len_sum=plan.seq_len_sum,
            max_seq_len=plan.max_seq_len,
        )
        return k_u8.view(FP8_DTYPE), scale_u8.view(torch.float32).squeeze(-1)

    @staticmethod
    def _nonpaged_mqa_logits(
        *,
        q_indexer: torch.Tensor,
        weights: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        plan: NonPagedIndexerPlan,
        rows: slice,
    ) -> torch.Tensor:
        import deep_gemm

        return deep_gemm.fp8_mqa_logits(
            q_indexer[rows],
            kv,
            weights[rows],
            plan.ks[rows],
            plan.ke[rows],
            clean_logits=False,
            max_seqlen_k=plan.max_seqlen_k,
        )

    def forward_c4_indexer(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        c4_indexer: C4Indexer,
        forward_batch: ForwardBatch,
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        enable_multi_stream: bool = False,
        q_lora_ready: Optional[torch.cuda.Event] = None,
        skip_compressor: bool = False,
        q_lora_quant=None,
    ) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        token_to_kv_pool = self.token_to_kv_pool

        if TYPE_CHECKING:
            assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
            assert isinstance(self, CompressorBackendMixin)

        metadata = self.forward_metadata
        indexer_metadata = metadata.indexer_metadata
        core_metadata = metadata.core_metadata

        assert isinstance(indexer_metadata, PagedIndexerMetadata)
        cpu_indexer = indexer_metadata.cpu_indexer
        gpu_first = (
            getattr(token_to_kv_pool, "gpu_csa_layer_id", None) == c4_indexer.layer_id
        )
        # The offloaded writer belongs in the segment after the query handoff.
        skip_prepare_compressor = skip_compressor or cpu_indexer is not None
        use_aiter_fp4 = c4_indexer.use_fp4_indexer and is_hip()

        positions = core_metadata.positions
        if use_aiter_fp4:
            widened = getattr(metadata, "fp4_q_positions", None)
            if widened is not None and widened.shape == positions.shape:
                positions = widened
        num_queries = min(x.shape[0], q_lora.shape[0], positions.shape[0])
        if x.shape[0] != num_queries:
            x = x[:num_queries]
        if q_lora.shape[0] != num_queries:
            q_lora = q_lora[:num_queries]
            q_lora_quant = None
        if positions.shape[0] != num_queries:
            positions = positions[:num_queries]

        prediction = None
        target_ref = None
        slot = None
        timers = None
        if cpu_indexer is not None:
            timers = cpu_indexer.model_timers
            if cpu_indexer.layer_ahead:
                prediction = IndexPrediction.take(forward_batch, c4_indexer.layer_id)
                target_ref = getattr(c4_indexer, "next_index_attention", None)
            else:
                slot = cpu_indexer.current_layer_slot(c4_indexer.layer_id)

        # Q-A is already normalized by this layer. Shard only the replicated
        # Q-B and weight projections. The compressor still needs all rows.
        local_rows = None
        if slot is not None:
            raw = core_metadata.c4_sparse_raw_indices
            if (
                q_lora_quant is None
                and (raw is None or raw.size(0) == num_queries)
                and _replicated_index_projections(c4_indexer)
            ):
                local_rows = cpu_indexer.local_prediction_slice(num_queries)
            if timers is not None:
                timers.mark(c4_indexer.layer_id, ModelMark.QUERY)
        query_x = x
        if local_rows is not None:
            query_x = x[local_rows]
            q_lora = q_lora[local_rows]
            positions = positions[local_rows]
        if prediction is not None:
            q_indexer, weights = prediction.operands
        elif enable_multi_stream:
            q_indexer, weights = self._forward_prepare_multi_stream(
                x=query_x,
                q_lora=q_lora,
                c4_indexer=c4_indexer,
                positions=positions,
                forward_batch=forward_batch,
                alt_streams=alt_streams,
                q_lora_ready=q_lora_ready,
                skip_compressor=skip_prepare_compressor,
            )
        else:
            assert q_lora_ready is None
            q_indexer, weights = self._forward_prepare_normal(
                x=query_x,
                q_lora=q_lora,
                c4_indexer=c4_indexer,
                positions=positions,
                forward_batch=forward_batch,
                skip_compressor=skip_prepare_compressor,
                q_lora_quant=q_lora_quant,
            )

        if slot is not None and timers is not None:
            timers.mark(c4_indexer.layer_id, ModelMark.AFTER_QUERY)
        if local_rows is not None:
            query_rows = num_queries
        elif prediction is not None and prediction.global_rows is not None:
            query_rows = prediction.global_rows
        else:
            query_rows = (
                q_indexer[0].shape[0]
                if c4_indexer.use_fp4_indexer
                else q_indexer.shape[0]
            )
        c4_sparse_page_indices = _match_indexer_rows(
            core_metadata.c4_sparse_page_indices, query_rows, value=-1
        )
        indexer_capturer = get_global_indexer_capturer()
        capture_enabled = indexer_capturer is not None

        hisparse_coordinator = self.hisparse_coordinator
        hisparse_decode = (
            hisparse_coordinator is not None and forward_batch.forward_mode.is_decode()
        )

        raw_indices = None
        if core_metadata.c4_sparse_raw_indices is not None:
            raw_indices = core_metadata.c4_sparse_raw_indices
        elif capture_enabled:
            raw_indices = torch.empty_like(c4_sparse_page_indices)
        elif hisparse_decode:
            raw_indices = hisparse_coordinator.raw_indices_buffer[
                : c4_sparse_page_indices.size(0)
            ]

        if cpu_indexer is not None:
            assert hisparse_decode and raw_indices is not None
            preshuffle = aiter_can_use_preshuffle_paged_mqa()
            graph_mode, in_graph_chain = _c4_graph_schedule(
                cpu_indexer,
                c4_indexer,
                token_to_kv_pool,
                raw_indices.device,
                mailbox_active=slot is not None
                or (prediction is not None and prediction.mailbox_slot is not None),
                has_target=target_ref is not None,
            )
            if graph_mode == "in_graph" or gpu_first:
                num_reqs = forward_batch.req_pool_indices.numel()
                target = target_ref() if target_ref is not None else None
                mailbox_start = None
                prefetch_query = None
                if slot is not None:
                    # Keep this handoff local to the CSA. The side stream publishes
                    # Q before the writer, and the merge waits inside the graph.
                    prediction = IndexPrediction(
                        c4_indexer.layer_id,
                        (q_indexer, weights),
                        FP8_DTYPE,
                        preshuffle,
                        c4_indexer.weight_scale,
                        mailbox_slot=slot,
                        global_rows=query_rows if local_rows is not None else None,
                    )
                    cpu_indexer.stage_query_in_graph(prediction, raw_indices.size(0))
                    prefetch_query = prediction
                elif prediction is None and graph_mode == "in_graph":
                    stage_fn = (
                        cpu_indexer.bind_gpu_first_in_graph
                        if gpu_first
                        else cpu_indexer.stage_query
                    )
                    stage_fn(
                        q_indexer,
                        weights,
                        token_to_kv_pool,
                        c4_indexer.layer_id,
                        num_reqs,
                        raw_indices.shape,
                        in_graph_chain=in_graph_chain,
                        fp8_dtype=FP8_DTYPE,
                        preshuffle=preshuffle,
                    )
                    if not gpu_first and not cpu_indexer.layer_ahead:
                        mailbox_start = (num_reqs, None)
                if target is not None and graph_mode == "in_graph":
                    # The previous CSA's input is replicated across attention TP.
                    # Only the next query is local. The writer, L0 and raw IDs
                    # must keep the global shape, including graph padding.
                    rows = cpu_indexer.local_prediction_slice(raw_indices.size(0))
                    if rows is not None and (
                        not hisparse_decode
                        or x.shape[0] != raw_indices.size(0)
                        or positions.shape[0] != raw_indices.size(0)
                        or not _replicated_prediction(target)
                    ):
                        rows = None
                    if timers is not None:
                        timers.mark(c4_indexer.layer_id, ModelMark.PREDICT)
                    if rows is None:
                        pred_q, pred_weights = target.predict_index_query(x, positions)
                    else:
                        pred_q, pred_weights = target.predict_index_query(
                            x[rows], positions[rows]
                        )
                    if timers is not None:
                        timers.mark(c4_indexer.layer_id, ModelMark.AFTER_PREDICT)
                    mailbox_start = cpu_indexer.predict_in_graph(
                        forward_batch,
                        target.layer_id,
                        pred_q,
                        pred_weights,
                        raw_indices.shape,
                        num_reqs=num_reqs,
                        fp8_dtype=FP8_DTYPE,
                        preshuffle=preshuffle,
                        weight_scale=target.indexer.weight_scale,
                        slot_idx=0
                        if prediction is None
                        else prediction.mailbox_slot + 1,
                        stage_in_graph=gpu_first or prediction is not None,
                        local_projection=rows is not None,
                    )
                    prefetch_query = forward_batch.index_prediction
                prefetch = (
                    prefetch_query is not None
                    and getattr(hisparse_coordinator, "c4_prefetch_stream", None)
                    is not None
                )
                if prefetch and mailbox_start is None:
                    cpu_indexer.prefetch_csa(
                        prefetch_query,
                        forward_batch,
                        hisparse_coordinator,
                        indexer_metadata.compressed_seq_lens,
                    )
                if not skip_compressor:
                    if timers is not None:
                        timers.mark(c4_indexer.layer_id, ModelMark.COMPRESS)
                    self.forward_indexer_compressor(
                        x=x,
                        forward_batch=forward_batch,
                        layer_id=c4_indexer.layer_id,
                        compressor=c4_indexer.compressor,
                    )
                    if timers is not None:
                        timers.mark(c4_indexer.layer_id, ModelMark.AFTER_COMPRESS)
                if gpu_first:
                    self._score_c4_indexer_on_device(
                        c4_indexer,
                        forward_batch,
                        q_indexer,
                        weights,
                        c4_sparse_page_indices,
                        raw_indices,
                    )
                    if graph_mode == "in_graph":
                        cpu_indexer.mark_gpu_first_done()
                elif prediction is None:
                    cpu_indexer.write_topk(
                        raw_indices,
                        fp8_dtype=FP8_DTYPE,
                        preshuffle=preshuffle,
                        weight_scale=c4_indexer.weight_scale,
                        prediction=None,
                        mailbox_start=mailbox_start,
                    )
                    # CPU first CSA starts the mailbox in the Top-K callback.
                    # Only fork once this replay's sequence is live.
                    if prefetch:
                        cpu_indexer.prefetch_csa(
                            prefetch_query,
                            forward_batch,
                            hisparse_coordinator,
                            indexer_metadata.compressed_seq_lens,
                        )
                else:
                    cpu_indexer.write_topk_in_graph(
                        raw_indices,
                        prediction=prediction,
                    )
            else:
                if prediction is None:
                    cpu_indexer.stage_query(
                        q_indexer,
                        weights,
                        token_to_kv_pool,
                        c4_indexer.layer_id,
                        forward_batch.req_pool_indices.numel(),
                        raw_indices.shape,
                    )
                stage_with_topk = graph_mode != "baseline"

                def predict_next():
                    target = target_ref()
                    pred_q, pred_weights = target.predict_index_query(x, positions)
                    return cpu_indexer.predict(
                        forward_batch,
                        target.layer_id,
                        pred_q,
                        pred_weights,
                        token_to_kv_pool,
                        raw_indices.shape,
                        fp8_dtype=FP8_DTYPE,
                        preshuffle=preshuffle,
                        weight_scale=target.indexer.weight_scale,
                        stage_with_topk=stage_with_topk,
                    )

                # The next projection only needs this CSA's input. Schedule it
                # before this layer's writer to share the host callback and keep
                # the AllGather in the consumer graph.
                next_query = predict_next() if stage_with_topk else None
                if graph_mode == "split":
                    # Control for segmentation cost with identical work on each
                    # side of the boundary and the same CPU callback schedule.
                    break_graph()
                if not skip_compressor:
                    self.forward_indexer_compressor(
                        x=x,
                        forward_batch=forward_batch,
                        layer_id=c4_indexer.layer_id,
                        compressor=c4_indexer.compressor,
                    )
                cpu_indexer.write_topk(
                    raw_indices,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=preshuffle,
                    weight_scale=c4_indexer.weight_scale,
                    prediction=prediction,
                    next_query=next_query,
                )
                if target_ref is not None and not stage_with_topk:
                    predict_next()
        else:
            try:
                self._score_c4_indexer_on_device(
                    c4_indexer,
                    forward_batch,
                    q_indexer,
                    weights,
                    c4_sparse_page_indices,
                    raw_indices,
                )
            finally:
                if indexer_metadata.prefill_index is not None:
                    indexer_metadata.prefill_index.finish_layer(
                        (id(token_to_kv_pool), c4_indexer.layer_id)
                    )

        if hisparse_coordinator is not None:
            if hisparse_decode:
                compress_layer_id = token_to_kv_pool.layer_mapping[
                    c4_indexer.layer_id
                ].compress_layer_id
                trace_swap = cpu_indexer is not None and graph_mode == "in_graph"
                if trace_swap:
                    cpu_indexer.mark_swap(prediction)
                core_metadata.c4_sparse_page_indices = (
                    hisparse_coordinator.swap_in_selected_pages(
                        req_pool_indices=forward_batch.req_pool_indices,
                        compressed_seq_lens=indexer_metadata.compressed_seq_lens,
                        top_k_result=raw_indices,
                        layer_id=compress_layer_id,
                    )
                )
                if trace_swap:
                    cpu_indexer.mark_swap(prediction, end=True)
            else:
                # flash_mla C4 attention requires int32 page indices.
                core_metadata.c4_sparse_page_indices = (
                    token_to_kv_pool.c4_kv_pool.translate_loc_to_hisparse_device(
                        core_metadata.c4_sparse_page_indices
                    ).to(torch.int32)
                )

        if capture_enabled:
            compress_layer_id = token_to_kv_pool.layer_mapping[
                c4_indexer.layer_id
            ].compress_layer_id
            indexer_capturer.capture(compress_layer_id, raw_indices)

    def _prepare_prefill_index_cache(
        self,
        forward_batch: Optional[ForwardBatch],
        metadata: Optional[PagedIndexerMetadata],
        *,
        physical_out_loc: torch.Tensor,
        seq_lens: Optional[List[int]],
        extend_lens: Optional[List[int]],
        req_pool_indices: torch.Tensor,
        causal_seq_lens: torch.Tensor,
        query_index: torch.Tensor | slice | None = None,
    ) -> None:
        if (
            forward_batch is None
            or metadata is None
            or not getattr(self.token_to_kv_pool, "offload_c4_indexer", False)
            or forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        ):
            return
        assert seq_lens is not None and extend_lens is not None
        caches = getattr(forward_batch, "hisparse_prefill_caches", None)
        if caches is None:
            # External forwards without a scheduler owner use a batch-local
            # mirror and restore any existing prefix from registered host pages.
            caches = [PrefillIndexCache() for _ in seq_lens]
            forward_batch.hisparse_prefill_caches = caches
        n = len(caches)
        finals = getattr(forward_batch, "extend_is_final_cpu", None) or [True] * n
        metadata.prefill_index = PrefillIndexBatch(
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens[:n],
            extend_lens=extend_lens[:n],
            page_size=metadata.compressed_page_size,
            physical_out_loc=physical_out_loc,
            max_pages=metadata.page_table.size(1),
            causal_seq_lens=causal_seq_lens,
            query_index=query_index,
            caches=caches,
            finals=finals[:n],
        )

    def _hisparse_prefill_shard(
        self,
        forward_batch: ForwardBatch,
        c4_indexer: C4Indexer,
        metadata: PagedIndexerMetadata,
        num_rows: int,
        topk: int,
    ) -> Optional[HiSparsePrefillShard]:
        # Gate only on settings and shapes shared by the attention-TP group.
        # A 4096-token chunk of one prompt has 4096 independent scoring rows.
        if (
            self.hisparse_coordinator is None
            or forward_batch.forward_mode != ForwardMode.EXTEND
            or forward_batch.eager_mixed_as_extend
            or not self.token_to_kv_pool.offload_c4_indexer
            or not envs.SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD.get()
            or not is_cuda()
            or c4_indexer.use_fp4_indexer
            or num_rows < 512
            or num_rows != metadata.page_table.size(0)
            or num_rows != metadata.compressed_seq_lens.numel()
            or metadata.page_table.dtype != torch.int32
            or metadata.page_table.stride(1) != 1
            or topk % 4
            or metadata.rows_per_request != 1
            or not _is_eager_c4_extend(forward_batch, metadata)
        ):
            return None
        if metadata.hisparse_prefill_shard is not None:
            return metadata.hisparse_prefill_shard
        parallel = get_parallel()
        world = parallel.attn_tp_size
        if world == 1 or parallel.attn_cp_size != 1:
            return None
        partition = RowShard(
            group=parallel.attn_tp_group,
            rank=parallel.attn_tp_rank,
            world=world,
            row_align=1,
        )
        # Each local paged scoring kernel needs at least one query. This check
        # uses the last rank's start, so all ranks take the same fallback.
        if (world - 1) * partition.rows_per_rank(num_rows) >= num_rows:
            return None
        metadata.hisparse_prefill_shard = HiSparsePrefillShard.build(
            metadata, partition
        )
        return metadata.hisparse_prefill_shard

    def _score_c4_indexer_on_device(
        self,
        c4_indexer: C4Indexer,
        forward_batch: ForwardBatch,
        q_indexer: IndexerQuery,
        weights: torch.Tensor,
        c4_sparse_page_indices: torch.Tensor,
        raw_indices: Optional[torch.Tensor],
    ) -> None:
        indexer_metadata = self.forward_metadata.indexer_metadata
        mirror = indexer_metadata.prefill_index
        if (
            getattr(self.token_to_kv_pool, "gpu_csa_layer_id", None)
            == c4_indexer.layer_id
        ):
            mirror = None
        buffers = (
            mirror.take_for_scoring((id(self.token_to_kv_pool), c4_indexer.layer_id))
            if mirror is not None
            else None
        )
        num_rows, topk = c4_sparse_page_indices.shape
        shard = self._hisparse_prefill_shard(
            forward_batch, c4_indexer, indexer_metadata, num_rows, topk
        )
        if shard is None:
            self._score_c4_rows(
                c4_indexer,
                forward_batch,
                q_indexer,
                weights,
                c4_sparse_page_indices,
                raw_indices,
                indexer_metadata,
                buffers=buffers,
                score_pages=mirror.page_table if mirror is not None else None,
            )
            return

        assert isinstance(q_indexer, torch.Tensor)
        rows = shard.rows
        local = c4_sparse_page_indices.new_empty(
            (shard.partition.rows_per_rank(num_rows), topk)
        )
        local_rows = rows.stop - rows.start
        if local_rows < local.size(0):
            local[local_rows:].fill_(-1)
        self._score_c4_rows(
            c4_indexer,
            forward_batch,
            q_indexer[rows],
            weights[rows],
            c4_sparse_page_indices[rows],
            local[:local_rows],
            shard.local_metadata,
            buffers=buffers,
            score_pages=mirror.page_table[rows] if mirror is not None else None,
        )
        # Exchange logical positions. Physical page allocations may differ
        # across TP ranks. Reuse the final output for the gather when possible.
        if raw_indices is None:
            shard.partition.gather_into(c4_sparse_page_indices, local)
        else:
            gathered = raw_indices[:num_rows]
            shard.partition.gather_into(gathered, local)
            c4_sparse_page_indices.copy_(gathered)
        topk_page_table_transform_(
            c4_sparse_page_indices,
            indexer_metadata.page_table,
            shard.row_batch,
            indexer_metadata.compressed_page_size,
        )

    def _score_c4_rows(
        self,
        c4_indexer: C4Indexer,
        forward_batch: ForwardBatch,
        q_indexer: IndexerQuery,
        weights: torch.Tensor,
        c4_sparse_page_indices: torch.Tensor,
        raw_indices: Optional[torch.Tensor],
        indexer_metadata: PagedIndexerMetadata,
        *,
        buffers: Optional[tuple[torch.Tensor, ...]] = None,
        score_pages: Optional[torch.Tensor] = None,
    ) -> None:
        token_to_kv_pool = self.token_to_kv_pool
        metadata = self.forward_metadata
        query_rows = c4_sparse_page_indices.size(0)
        use_aiter_fp4 = c4_indexer.use_fp4_indexer and is_hip()
        use_fp4_indexer = c4_indexer.use_fp4_indexer

        if use_aiter_fp4:
            q = q_indexer
        elif use_fp4_indexer:
            q_fp4, q_sf = q_indexer
            assert len(q_fp4.shape) == 3
            assert len(q_sf.shape) == 2
            q = (q_fp4.unsqueeze(1), q_sf.unsqueeze(1))
        else:
            assert len(q_indexer.shape) == 3
            q = q_indexer.unsqueeze(1)

        if use_aiter_fp4:
            weights = weights.contiguous()
        else:
            assert len(weights.shape) == 3
            weights = weights.squeeze(2)
        if use_fp4_indexer and not use_aiter_fp4:
            weights = weights.float()
            if envs.SGLANG_OPT_USE_TILELANG_INDEXER.get():
                raise RuntimeError("DeepSeek V4 FP4 indexer requires DeepGEMM indexer.")
            from deep_gemm import fp8_fp4_paged_mqa_logits as fn
        elif use_aiter_fp4:
            fn = None
        elif envs.SGLANG_OPT_USE_TILELANG_INDEXER.get():
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
                tilelang_fp8_paged_mqa_logits as fn,
            )
        elif is_hip():
            fn = _aiter_fp8_paged_mqa_logits
        elif envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get():
            if get_platform().is_sm120:
                fn = fp8_paged_mqa_logits_torch_sm120
            else:
                fn = fp8_paged_mqa_logits_torch
        elif is_xpu():
            from sgl_kernel import fp8_paged_mqa_logits_triton

            # TODO: switch from triton to SYCL when OOM is resolved

            fn = fp8_paged_mqa_logits_triton
        else:
            from deep_gemm import fp8_paged_mqa_logits as fn

        c4_seq_lens = _match_indexer_rows(
            indexer_metadata.compressed_seq_lens,
            query_rows,
            value=0 if use_aiter_fp4 else 1,
        )
        _c4sl = c4_seq_lens
        page_table = _match_indexer_rows(
            indexer_metadata.page_table, query_rows, value=0
        )
        # TopK maps to canonical attention slots even when MQA reads local HBM.
        score_pages = (
            page_table
            if score_pages is None
            else _match_indexer_rows(score_pages, query_rows, value=0)
        )
        _use_tilelang = (
            envs.SGLANG_OPT_USE_TILELANG_INDEXER.get() and not use_fp4_indexer
        )
        _use_aiter = is_hip() and not use_fp4_indexer
        _use_torch_fn = (
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get() and not use_fp4_indexer
        )
        if (
            _c4sl.dim() == 1
            and not _use_tilelang
            and not _use_aiter
            and not _use_torch_fn
            and not use_aiter_fp4
        ):
            _c4sl = _c4sl.unsqueeze(-1)
        nonpaged_plan = None
        if not use_aiter_fp4 and buffers is None:
            nonpaged_plan = self._get_nonpaged_indexer_plan(
                c4_indexer=c4_indexer,
                forward_batch=forward_batch,
                indexer_metadata=indexer_metadata,
                page_table=page_table,
                c4_seq_lens=c4_seq_lens,
                query_rows=query_rows,
            )

        all_rows = slice(0, _c4sl.shape[0])

        def run_topk_transform(
            rows: slice,
            logits: torch.Tensor,
            topk_plan: Optional[torch.Tensor] = None,
        ) -> None:
            row_raw_indices = raw_indices[rows] if raw_indices is not None else None
            if self.dsa_topk_backend.is_torch():
                topk_transform_pytorch_vectorized(
                    logits,
                    c4_seq_lens[rows],
                    page_table[rows],
                    c4_sparse_page_indices[rows],
                    indexer_metadata.compressed_page_size,
                    row_raw_indices,
                )
            elif self.dsa_topk_backend.is_flashinfer():
                self.flashinfer_topk_transform(
                    logits,
                    c4_seq_lens[rows],
                    page_table[rows],
                    c4_sparse_page_indices[rows],
                    indexer_metadata.compressed_page_size,
                    row_raw_indices,
                )
            elif self.dsa_topk_backend.should_use_topk_v2():
                if topk_plan is None:
                    # The cached plan routes rows by their index in the full
                    # range, so a chunk needs one built over its own rows.
                    topk_plan = (
                        indexer_metadata.topk_metadata
                        if rows == all_rows
                        else plan_topk_v2(c4_seq_lens[rows])
                    )
                topk_transform_paged_v2(
                    logits,
                    c4_seq_lens[rows],
                    page_table[rows],
                    c4_sparse_page_indices[rows],
                    indexer_metadata.compressed_page_size,
                    topk_plan,
                    row_raw_indices,
                )
            else:
                topk_transform_paged(
                    logits,
                    c4_seq_lens[rows],
                    page_table[rows],
                    c4_sparse_page_indices[rows],
                    indexer_metadata.compressed_page_size,
                    row_raw_indices,
                )

        if nonpaged_plan is not None:
            assert isinstance(q_indexer, torch.Tensor)
            # K is gathered once; each row chunk's logits are reduced to top-k
            # and dropped before the next chunk allocates, so only one chunk
            # of logits is live at a time.
            kv = self._gather_nonpaged_index_k(
                c4_indexer=c4_indexer,
                token_to_kv_pool=token_to_kv_pool,
                plan=nonpaged_plan,
            )
            for rows in iter_row_chunks(
                num_rows=nonpaged_plan.query_rows,
                rows_per_chunk=nonpaged_plan.rows_per_chunk,
            ):
                logits = self._nonpaged_mqa_logits(
                    q_indexer=q_indexer,
                    weights=weights,
                    kv=kv,
                    plan=nonpaged_plan,
                    rows=rows,
                )
                run_topk_transform(rows, logits)
                del logits
        elif use_aiter_fp4:
            q_fp4, q_scale = q
            is_decode = forward_batch.forward_mode.is_decode()
            if isinstance(
                getattr(metadata, "fp4_decode_workspace", None),
                FP4RowgroupDecodeWorkspace,
            ) and (is_decode or forward_batch.forward_mode.is_target_verify()):
                # The backend built a row-group workspace for this step: target-verify
                # rows score like decode rows, one launch over the whole batch, a
                # request's rows sharing each key load.
                is_decode = True
            # Hoisted: these await this layer's KV transfer, which every chunk
            # would otherwise re-await.
            if buffers is None:
                k_payload = token_to_kv_pool.get_index_k_fp4_payload_buffer(
                    c4_indexer.layer_id
                )
                k_scale = token_to_kv_pool.get_index_k_fp4_scale_buffer(
                    c4_indexer.layer_id
                )
            else:
                k_payload, k_scale = buffers

            def run_fp4_indexer(rows: slice) -> None:
                logits = aiter_fp4_paged_mqa_logits(
                    q_fp4=q_fp4[rows],
                    q_scale=q_scale[rows],
                    k_payload=k_payload,
                    k_scale=k_scale,
                    weights=weights[rows],
                    page_table=score_pages[rows],
                    c4_seq_lens=c4_seq_lens[rows],
                    weight_scale=c4_indexer.weight_scale,
                    is_decode=is_decode,
                    decode_workspace=metadata.fp4_decode_workspace,
                    prefill_workspace=metadata.fp4_prefill_workspace,
                )
                run_topk_transform(rows, logits)

            # The scores are the layer's largest transient and their width tracks
            # context length, so prefill splits the rows into whatever fits the
            # pooled logits block and reduces each chunk before the next one
            # reuses it. Rows are scored and reduced independently, so this
            # matches a single pass. Decode's rectangle is bounded by its capture
            # shapes, so it always stays whole.
            rows_per_chunk = (
                query_rows if is_decode else logits_rows_per_chunk(page_table)
            )
            if rows_per_chunk >= query_rows:
                run_fp4_indexer(all_rows)
            else:
                for start in range(0, query_rows, max(1, rows_per_chunk)):
                    run_fp4_indexer(
                        slice(start, min(start + rows_per_chunk, query_rows))
                    )
        else:
            c4_indexer_kv_cache = (
                buffers[0]
                if buffers is not None
                else token_to_kv_pool.get_index_k_with_scale_buffer(
                    layer_id=c4_indexer.layer_id
                )
            )
            assert c4_indexer_kv_cache.dim() == 2
            head_dim_with_sf = 68 if use_fp4_indexer else 132
            c4_indexer_kv_cache = c4_indexer_kv_cache.view(
                c4_indexer_kv_cache.shape[0], 64, 1, head_dim_with_sf
            )

            def run_paged_indexer(
                rows: slice,
                metadata: torch.Tensor,
                topk_plan: Optional[torch.Tensor] = None,
            ) -> None:
                row_q = (q[0][rows], q[1][rows]) if isinstance(q, tuple) else q[rows]
                logits = fn(
                    row_q,
                    c4_indexer_kv_cache,
                    weights[rows],
                    _c4sl[rows],
                    score_pages[rows],
                    metadata,
                    indexer_metadata.max_compressed_seq_len,
                    False,
                )
                run_topk_transform(rows, logits, topk_plan)

            deep_gemm_metadata = indexer_metadata.deep_gemm_metadata
            if isinstance(deep_gemm_metadata, list):
                # PagedIndexerMetadata split this forward into row chunks (SM120
                # kernel cap and/or logits memory budget), one schedule each.
                num_rows = _c4sl.shape[0]
                assert num_rows == indexer_metadata.compressed_seq_lens.shape[0], (
                    f"chunk schedules were built for "
                    f"{indexer_metadata.compressed_seq_lens.shape[0]} rows, "
                    f"got {num_rows}"
                )
                topk_plans = indexer_metadata.topk_metadata_chunks
                for chunk_idx, rows in enumerate(
                    iter_row_chunks(
                        num_rows=num_rows,
                        rows_per_chunk=indexer_metadata.rows_per_chunk,
                    )
                ):
                    run_paged_indexer(
                        rows,
                        deep_gemm_metadata[chunk_idx],
                        topk_plans[chunk_idx] if topk_plans is not None else None,
                    )
            else:
                run_paged_indexer(all_rows, deep_gemm_metadata)


class C4Indexer(nn.Module):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        freqs_cis: torch.Tensor,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        rotary_emb=None,
        fp4_cos: Optional[torch.Tensor] = None,
        fp4_sin: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self.n_local_heads = self.n_heads
        self.use_fp4_indexer = get_exec().kernel.enable_deepseek_v4_fp4_indexer
        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wq_b", prefix),
        )
        expert_pack_quant_config = (
            quant_config
            if quant_config is not None and quant_config.get_name() == "expert_pack"
            else None
        )
        self.weights_proj = ReplicatedLinear(
            self.dim,
            self.n_heads,
            bias=False,
            quant_config=expert_pack_quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.compressor = Compressor(
            config,
            self.layer_id,
            True,
            freqs_cis,
            compress_ratio=4,
            head_dim=self.head_dim,
            rotate=True,
            prefix=add_prefix("compressor", prefix),
            quant_config=expert_pack_quant_config,
            rotary_emb=rotary_emb,
        )
        if self.use_fp4_indexer and is_hip():
            self.compressor.fp4_cos = fp4_cos
            self.compressor.fp4_sin = fp4_sin
        self.rotary_emb = rotary_emb
        self.freqs_cis = freqs_cis
        self.weight_scale: float = self.softmax_scale * self.n_heads**-0.5

        self.alt_streams = alt_streams

    def compute_q(
        self,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        weight: torch.Tensor,
        q_lora_quant=None,
    ) -> Tuple[IndexerQuery, torch.Tensor]:
        # q_lora_quant: fp8 group quant of this q_lora already made for the attention wq_b.
        q, _ = self.wq_b(q_lora if q_lora_quant is None else q_lora_quant)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        if self.use_fp4_indexer and is_hip():
            q_fp4, q_scale = aiter_q_indexer_fp4(
                q.contiguous(),
                self.compressor.fp4_cos,
                self.compressor.fp4_sin,
                positions,
            )
            return (q_fp4, q_scale), weight
        if self.use_fp4_indexer:
            return fused_q_indexer_rope_hadamard_fp4_quant(
                q.contiguous(), weight, self.weight_scale, self.freqs_cis, positions
            )
        return fused_q_indexer_rope_hadamard_quant(
            q, weight, self.weight_scale, self.freqs_cis, positions
        )

    def compute_weights(self, x: torch.Tensor, skip_scale=False) -> torch.Tensor:
        out, _ = self.weights_proj(x)
        if not skip_scale:
            out = out * self.weight_scale
        return out

    def forward(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend: AttentionBackend,
        enable_multi_stream: bool = False,
        q_lora_ready: Optional[torch.cuda.Event] = None,
        skip_compressor: bool = False,
        q_lora_quant=None,
    ) -> None:
        backend_kwargs = {}
        if q_lora_quant is not None:
            backend_kwargs["q_lora_quant"] = q_lora_quant
        return attn_backend.forward_c4_indexer(
            x=x,
            q_lora=q_lora,
            forward_batch=forward_batch,
            c4_indexer=self,
            alt_streams=self.alt_streams,
            enable_multi_stream=enable_multi_stream,
            q_lora_ready=q_lora_ready,
            skip_compressor=skip_compressor,
            **backend_kwargs,
        )
