"""Real selected-query execution for the native SGLang MiniMax H3 blocks.

This module is an overlay; it does not modify the installed SGLang package.
Supported: unquantized native Q/K/V layout, tensor parallelism, SP=1, eager
execution, and packed non-causal attention. CUDA attention is flash-only and
raises if that kernel is unavailable, instead of falling back to an N x N
math allocation. Existing block-level layerwise-offload hooks must still run:
the controller wraps block.forward and calls the block through block(...).

Audio, text and padding rows can be kept fresh with make_refresh_mask().
Q is projected only for selected rows; K/V are freshly projected for all rows.
The original TP output projection, AdaLN and MLP modules keep their collectives.
No claim of bitwise equivalence is made for splitting the fused QKV GEMM.
"""
from __future__ import annotations

from contextlib import nullcontext
import importlib
from typing import Any

import torch
import torch.nn.functional as F


def _row_indices(rows, total_rows: int, device) -> torch.Tensor:
    indices = torch.as_tensor(rows, device=device)
    if indices.ndim != 1 or (indices.numel() and indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Row indices must be a one-dimensional integer tensor")
    indices = indices.to(torch.long)
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= total_rows):
        raise ValueError("Row indices exceed the packed sequence")
    return indices


def make_refresh_mask(total_rows: int, video_rows, selected_video_rows, *, device=None):
    """Select video rows while always refreshing every non-video row.

    video_rows must identify only the target video rows whose residuals may
    be reused. In particular, passing all packed rows here would defeat the
    audio/text freshness policy; the model controller owns this mapping.
    """
    if total_rows < 1:
        raise ValueError("Packed sequence must contain at least one row")
    if device is None and isinstance(video_rows, torch.Tensor):
        device = video_rows.device
    video = _row_indices(video_rows, total_rows, device)
    selected = _row_indices(selected_video_rows, total_rows, device)
    is_video = torch.zeros(total_rows, device=device, dtype=torch.bool)
    is_video[video] = True
    if selected.numel() and not bool(is_video[selected].all()):
        raise ValueError("Selected video rows must belong to video_rows")
    mask = ~is_video
    mask[selected] = True
    return mask


def _native_ops():
    return importlib.import_module(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3"
    )


def _linear_result(module, x):
    result = module(x)
    return result[0] if isinstance(result, tuple) else result


def _segments(total_rows, cu_seqlens, cu_seqlens_host):
    if cu_seqlens_host is None:
        cu_seqlens_host = cu_seqlens.detach().cpu().tolist()
    boundaries = tuple(int(v) for v in cu_seqlens_host)
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != total_rows:
        raise ValueError("Packed cumulative lengths must cover all input rows")
    if any(a > b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Packed cumulative lengths must be nondecreasing")
    return boundaries


def _rotate_one(values, cos_sin_cache, positions, ops):
    if values.is_cuda:
        # The native rotary entry point rotates Q and K together. A disposable
        # companion preserves its exact rounding/position semantics for a
        # single unequal-length Q or K tensor; it is not a dense Q projection.
        companion = torch.zeros_like(values)
        return ops._apply_rope_qk(values, companion, cos_sin_cache, positions)[0]
    return ops._apply_rope(values, cos_sin_cache.index_select(0, positions))


def _packed_attention(q, k, v, indices, boundaries, scale):
    """Each selected Q attends to all K/V in its own packed document only."""
    output = torch.empty_like(q)
    pairs = 0
    for start, stop in zip(boundaries, boundaries[1:]):
        query_positions = ((indices >= start) & (indices < stop)).nonzero().flatten()
        if not query_positions.numel():
            continue
        query = q.index_select(0, query_positions).transpose(0, 1).unsqueeze(0)
        key = k[start:stop].transpose(0, 1).unsqueeze(0)
        value = v[start:stop].transpose(0, 1).unsqueeze(0)
        if q.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            context = sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION])
        else:
            context = nullcontext()
        with context:
            attended = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False, scale=scale
            )
        output.index_copy_(0, query_positions, attended.squeeze(0).transpose(0, 1))
        pairs += query_positions.numel() * (stop - start)
    return output, int(pairs)


def _validate_attention(attention, x):
    projection = attention.qkv_proj
    method = getattr(projection, "quant_method", None)
    if method is not None and type(method).__name__ != "UnquantizedLinearMethod":
        raise NotImplementedError("Partial-query QKV slicing requires unquantized weights")
    if getattr(projection, "gather_output", False):
        raise NotImplementedError("Partial-query expects TP-local QKV output shards")
    if getattr(attention, "to_gate_compress", None) is not None:
        raise NotImplementedError("Compression-gated attention is not supported")
    backend = str(getattr(attention, "_attention_backend_enum", "")).upper()
    if any(name in backend for name in ("SPARSE", "SAGE")):
        raise NotImplementedError("Partial-query requires a dense, non-quantized attention baseline")
    weight = projection.weight
    expected = (3 * attention.local_inner_dim, x.shape[1])
    if weight.ndim != 2 or tuple(weight.shape) != expected:
        raise ValueError(f"Expected local [Q,K,V] weight shape {expected}, got {tuple(weight.shape)}")
    if weight.dtype not in (torch.bfloat16, torch.float32) or x.dtype != weight.dtype:
        raise ValueError("Input and QKV weights must have the same BF16/FP32 dtype")
    if weight.device != x.device:
        raise ValueError("Block weights are not loaded on the input device; retain offload hooks")
    if attention.local_inner_dim != attention.num_heads * attention.head_dim:
        raise ValueError("Invalid TP-local attention head geometry")


@torch.no_grad()
def partial_query_block(
    block,
    x: torch.Tensor,
    refresh_mask: torch.Tensor,
    cached_residual: torch.Tensor,
    *,
    adaln_input: torch.Tensor,
    combined_indices: torch.Tensor,
    rope_cache,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host=None,
    max_seqlen: int,
    subblock_sparse_query_block_mask=None,
    ulysses_active: bool = False,
    ring_active: bool = False,
    adaln_params=None,
    native_ops: Any = None,
):
    """Return (output, updated_residual, work_stats) for one native H3 block.

    x is never mutated. cached_residual is updated in place only at selected
    rows, and is returned for convenience. All TP ranks must use the same
    selection; the caller must broadcast its mask before entering TP modules.
    Cached residuals must already be on x.device with x.dtype. Non-video rows
    should be selected with make_refresh_mask() so audio/text stay fresh.
    """
    if ulysses_active or ring_active:
        raise NotImplementedError("Partial-query currently requires Ulysses=Ring=1 (TP is supported)")
    # The H3 request builder may provide this passive metadata even for dense
    # attention. Like the native dense backend, ignore it; the resolved sparse
    # attention implementations themselves are rejected below.
    if x.ndim != 2 or cached_residual.shape != x.shape:
        raise ValueError("x and cached_residual must have the same [rows, hidden] shape")
    if cached_residual.device != x.device or cached_residual.dtype != x.dtype:
        raise ValueError("Cached residual device/dtype must match x")
    if refresh_mask.dtype != torch.bool or refresh_mask.shape != (x.shape[0],):
        raise ValueError("refresh_mask must be a boolean vector covering all packed rows")
    if refresh_mask.device != x.device:
        raise ValueError("Refresh mask device must match x")
    if combined_indices.shape != (x.shape[0],) or combined_indices.device != x.device:
        raise ValueError("combined_indices must cover the packed rows on x.device")
    boundaries = _segments(x.shape[0], cu_seqlens, cu_seqlens_host)
    indices = refresh_mask.nonzero().flatten()
    selected_rows = indices.numel()
    stats = {"total_rows": x.shape[0], "selected_rows": selected_rows,
             "q_projection_rows": selected_rows, "kv_projection_rows": x.shape[0] if selected_rows else 0,
             "output_projection_rows": selected_rows, "mlp_rows": selected_rows,
             "attention_pairs_per_head": 0, "backend": "partial-query-sdpa"}
    if selected_rows == 0:
        return x + cached_residual, cached_residual, stats
    _validate_attention(block.attn, x)
    ops = _native_ops() if native_ops is None else native_ops
    if adaln_params is None:
        if block.adaln_proj is None:
            raise ValueError("AdaLN parameters are required for this block")
        adaln_params = block.adaln_proj(adaln_input)
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = adaln_params
    dtype = x.dtype
    normalized = ops._modulate_scale_shift(
        block.norm1(x), shift_a, scale_a, combined_indices, dtype=dtype
    )
    attention = block.attn
    inner = attention.local_inner_dim
    weight = attention.qkv_proj.weight
    bias = getattr(attention.qkv_proj, "bias", None)
    q = F.linear(normalized.index_select(0, indices), weight[:inner], None if bias is None else bias[:inner])
    kv = F.linear(normalized, weight[inner:], None if bias is None else bias[inner:])
    k, v = kv.split(inner, dim=-1)
    q = q.view(selected_rows, attention.num_heads, attention.head_dim)
    k = k.reshape(x.shape[0], attention.num_heads, attention.head_dim)
    v = v.reshape(x.shape[0], attention.num_heads, attention.head_dim)
    # Separate normalizations are necessary: Q and K now have unequal lengths.
    q = attention.q_norm(q).contiguous()
    k = attention.k_norm(k).contiguous()
    if rope_cache is not None:
        cos_sin_cache, positions = rope_cache
        if positions.shape != (x.shape[0],):
            raise ValueError("RoPE positions must cover the packed rows")
        q = _rotate_one(q, cos_sin_cache, positions.index_select(0, indices), ops)
        k = _rotate_one(k, cos_sin_cache, positions, ops)
    attended, pairs = _packed_attention(q, k, v, indices, boundaries, attention.softmax_scale)
    stats["attention_pairs_per_head"] = pairs
    attended = _linear_result(attention.out_proj, attended.reshape(selected_rows, inner))
    selected_input = x.index_select(0, indices)
    selected_combined = combined_indices.index_select(0, indices)
    hidden = ops._modulate_gate(
        selected_input, gate_a, attended, selected_combined, dtype=dtype, allow_inplace=False
    )
    mlp_input = ops._modulate_scale_shift(
        block.norm2(hidden), shift_m, scale_m, selected_combined, dtype=dtype
    )
    selected_output = ops._modulate_gate(
        hidden, gate_m, block.mlp(mlp_input), selected_combined, dtype=dtype
    )
    output = x + cached_residual
    output.index_copy_(0, indices, selected_output)
    cached_residual.index_copy_(0, indices, selected_output - selected_input)
    return output, cached_residual, stats
