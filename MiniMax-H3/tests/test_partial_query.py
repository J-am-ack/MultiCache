"""CPU contract tests; no checkpoint, CUDA, or SGLang import is required.

Run with the existing H3 Python: python -m unittest discover -s cache
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from partial_query import make_refresh_mask, partial_query_block


def affine(x, shift, scale, indices, *, dtype):
    return (x * (1 + scale[indices]) + shift[indices]).to(dtype)


def gated(x, gate, other, indices, *, dtype, allow_inplace=True):
    return (x + gate[indices] * other).to(dtype)


def rope(x, cache):
    cos_half, sin_half = cache.chunk(2, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1)[:, None]
    sin = torch.cat((sin_half, sin_half), dim=-1)[:, None]
    half = cos.shape[-1] // 2
    rotated = torch.cat((-x[..., half:2 * half], x[..., :half]), dim=-1)
    return torch.cat((x[..., :2 * half] * cos + rotated * sin, x[..., 2 * half:]), dim=-1)


OPS = SimpleNamespace(_modulate_scale_shift=affine, _modulate_gate=gated, _apply_rope=rope)


class ParallelLinear(nn.Linear):
    """The tuple-return contract of native TP linear modules, at TP1."""
    def __init__(self, input_size, output_size):
        super().__init__(input_size, output_size, bias=False)
        self.rows = []

    def forward(self, x):
        self.rows.append(x.shape[0])
        return super().forward(x), None


class DenseAttention(nn.Module):
    def __init__(self, hidden=8, heads=2, head_dim=4):
        super().__init__()
        self.num_heads = heads
        self.head_dim = head_dim
        self.local_inner_dim = heads * head_dim
        self.softmax_scale = head_dim ** -0.5
        self.qkv_proj = ParallelLinear(hidden, 3 * self.local_inner_dim)
        self.out_proj = ParallelLinear(self.local_inner_dim, hidden)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-5)

    def forward(self, x, rope_cache, boundaries):
        qkv, _ = self.qkv_proj(x)
        q, k, v = [part.reshape(x.shape[0], self.num_heads, self.head_dim)
                   for part in qkv.chunk(3, dim=-1)]
        q, k = self.q_norm(q), self.k_norm(k)
        if rope_cache is not None:
            cache, positions = rope_cache
            q, k = rope(q, cache[positions]), rope(k, cache[positions])
        out = torch.empty_like(q)
        for start, stop in zip(boundaries, boundaries[1:]):
            out[start:stop] = F.scaled_dot_product_attention(
                q[start:stop].transpose(0, 1)[None],
                k[start:stop].transpose(0, 1)[None],
                v[start:stop].transpose(0, 1)[None],
                dropout_p=0, is_causal=False, scale=self.softmax_scale
            )[0].transpose(0, 1)
        return self.out_proj(out.flatten(1))[0]


class DenseMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = ParallelLinear(hidden, 24)
        self.fc2 = ParallelLinear(12, hidden)

    def forward(self, x):
        gate, up = self.fc1(x)[0].chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)[0]


class H3Block(nn.Module):
    """Independent dense CPU implementation of the native H3 block equation."""
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(8, eps=1e-5), nn.RMSNorm(8, eps=1e-5)
        self.attn = DenseAttention()
        self.mlp = DenseMLP(8)
        self.params = tuple(torch.randn(3, 8) * 0.15 for _ in range(6))
        self.adaln_proj = lambda _: self.params

    def forward(self, x, *, combined_indices, rope_cache, cu_seqlens_host, **kwargs):
        sa, ca, ga, sm, cm, gm = self.params
        h = affine(self.norm1(x), sa, ca, combined_indices, dtype=x.dtype)
        attended = self.attn(h, rope_cache, cu_seqlens_host)
        x = gated(x, ga, attended, combined_indices, dtype=x.dtype)
        h = affine(self.norm2(x), sm, cm, combined_indices, dtype=x.dtype)
        return gated(x, gm, self.mlp(h), combined_indices, dtype=x.dtype)


class PartialQueryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.block = H3Block().eval()
        self.x = torch.randn(11, 8)
        self.old = torch.randn_like(self.x) * 0.2
        angles = torch.randn(16, 2)
        self.kwargs = dict(
            adaln_input=torch.randn(3, 8), combined_indices=torch.arange(11) % 3,
            rope_cache=(torch.cat((angles.cos(), angles.sin()), -1),
                        torch.tensor([3, 1, 5, 2, 0, 6, 4, 10, 7, 9, 8])),
            cu_seqlens=torch.tensor([0, 7, 11], dtype=torch.int32),
            cu_seqlens_host=(0, 7, 11), max_seqlen=7,
        )

    def call(self, mask, **overrides):
        return partial_query_block(self.block, self.x, mask, self.old,
                                   native_ops=OPS, **(self.kwargs | overrides))

    def test_full_refresh_matches_independent_dense_reference(self):
        original = self.x.clone()
        expected = self.block(self.x, **self.kwargs)
        output, residual, stats = self.call(torch.ones(11, dtype=torch.bool))
        torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(residual, expected - original, rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.equal(self.x, original))
        self.assertEqual(stats['attention_pairs_per_head'], 7 * 7 + 4 * 4)

    def test_tp_local_head_shard_may_be_narrower_than_hidden_width(self):
        # TP shards heads/QKV output width, not the incoming hidden columns.
        # The real RowParallelLinear performs the cross-rank sum separately.
        self.block.attn = DenseAttention(hidden=8, heads=1, head_dim=4)
        expected = self.block(self.x, **self.kwargs)
        output, _, _ = self.call(torch.ones(11, dtype=torch.bool))
        torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)

    def test_selected_outputs_and_residuals_match_dense_single_block(self):
        expected = self.block(self.x, **self.kwargs)
        original_x, original_cache = self.x.clone(), self.old.clone()
        mask = torch.tensor([True, False, False, True, False, False, True, False, True, False, False])
        output, residual, _ = self.call(mask)
        torch.testing.assert_close(output[mask], expected[mask], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(output[~mask], (original_x + original_cache)[~mask])
        torch.testing.assert_close(residual[mask], expected[mask] - original_x[mask], rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.equal(residual[~mask], original_cache[~mask]))
        self.assertTrue(torch.equal(self.x, original_x))

    def test_projection_and_ffn_really_run_only_on_selected_rows(self):
        mask = torch.zeros(11, dtype=torch.bool)
        mask[[1, 5, 9]] = True
        calls = []
        original_linear = F.linear
        def record(x, weight, bias=None):
            calls.append((x.shape[0], weight.shape[0]))
            return original_linear(x, weight, bias)
        with patch('partial_query.F.linear', side_effect=record):
            _, _, stats = self.call(mask)
        self.assertEqual(calls[:2], [(3, 8), (11, 16)])  # selected Q, dense KV
        self.assertNotIn((11, 24), calls)  # no dense fused QKV/MLP GEMM
        self.assertEqual(self.block.attn.qkv_proj.rows, [])
        self.assertEqual(self.block.attn.out_proj.rows, [3])
        self.assertEqual(self.block.mlp.fc1.rows, [3])
        self.assertEqual(self.block.mlp.fc2.rows, [3])
        self.assertEqual(stats['attention_pairs_per_head'], 2 * 7 + 1 * 4)

    def test_packed_documents_do_not_attend_to_other_documents(self):
        mask = torch.ones(11, dtype=torch.bool)
        first = self.call(mask)[0]
        self.x[7:] = torch.randn_like(self.x[7:]) * 100
        second = self.call(mask)[0]
        torch.testing.assert_close(first[:7], second[:7], rtol=0, atol=0)

    def test_no_selected_rows_reuses_cache_without_projections(self):
        expected = self.x + self.old
        output, _, stats = self.call(torch.zeros(11, dtype=torch.bool))
        torch.testing.assert_close(output, expected)
        self.assertEqual(self.block.attn.qkv_proj.rows, [])
        self.assertEqual(self.block.attn.out_proj.rows, [])
        self.assertEqual(self.block.mlp.fc1.rows, [])
        self.assertEqual(stats['kv_projection_rows'], 0)

    def test_non_video_rows_always_refresh(self):
        mask = make_refresh_mask(11, torch.tensor([1, 3, 5, 7, 9]), torch.tensor([3, 7]))
        self.assertEqual(mask.nonzero().flatten().tolist(), [0, 2, 3, 4, 6, 7, 8, 10])
        with self.assertRaises(ValueError):
            make_refresh_mask(11, torch.tensor([1, 3]), torch.tensor([2]))
        self.assertEqual(make_refresh_mask(3, [1], []).tolist(), [True, False, True])

    def test_dense_backend_ignores_passive_sparse_request_metadata(self):
        expected = self.block(self.x, **self.kwargs)
        output, _, _ = self.call(torch.ones(11, dtype=torch.bool),
                                 subblock_sparse_query_block_mask=torch.ones(1, dtype=torch.bool))
        torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)

    def test_rejects_unsupported_parallelism_before_collectives(self):
        for field in ('ulysses_active', 'ring_active'):
            with self.assertRaises(NotImplementedError):
                self.call(torch.ones(11, dtype=torch.bool), **{field: True})

    def test_rejects_quantized_weights_and_invalid_layout(self):
        self.block.attn.qkv_proj.quant_method = type('Fp8Method', (), {})()
        with self.assertRaises(NotImplementedError):
            self.call(torch.ones(11, dtype=torch.bool))
        self.block.attn.qkv_proj.quant_method = None
        with self.assertRaises(ValueError):
            self.call(torch.ones(11, dtype=torch.bool), cu_seqlens_host=(0, 9))

    def test_accepts_precomputed_adaln_without_invoking_projector(self):
        expected = self.block(self.x, **self.kwargs)
        self.block.adaln_proj = None
        output, _, _ = self.call(torch.ones(11, dtype=torch.bool), adaln_params=self.block.params)
        torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
