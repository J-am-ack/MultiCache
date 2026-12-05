"""CPU contracts for dense spatial merge, whole-stack reuse and partial-query caches."""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import h3_cache_hook as hook


class InplaceBlock(nn.Module):
    def __init__(self, scale, bias):
        super().__init__()
        self.scale, self.bias = scale, bias
        self.calls, self.fail, self.draw_random = 0, False, False

    def equation(self, x):
        return x * self.scale + self.bias

    def forward(self, x, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("injected block failure")
        if self.draw_random:
            torch.rand(1)
        return x.mul_(self.scale).add_(self.bias)


class MixingBlock(nn.Module):
    """Cross-row dependencies distinguish stack merge from per-layer merge."""
    def __init__(self, scale):
        super().__init__()
        self.scale, self.calls = scale, 0

    def equation(self, x):
        return x + x.mean(0, keepdim=True) * self.scale

    def forward(self, x, **kwargs):
        self.calls += 1
        return x.add_(x.mean(0, keepdim=True) * self.scale)


def model():
    return SimpleNamespace(blocks=nn.ModuleList([InplaceBlock(1.5, 0.25), InplaceBlock(0.5, -0.5)]),
                           adaln_cache=None, adaln_t_table=None)


def inputs(offset=0.0, dtype=torch.float32):
    positions = torch.zeros(1, 8, 3)
    positions[0, 1:5] = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]])
    return {"x": (torch.arange(24).reshape(1, 8, 3) / 8 + offset).to(dtype),
            "audio_x": (torch.arange(24).reshape(1, 8, 3) / 16 + offset).to(dtype),
            "img_pos_for_infer_output_info": {"position_ids": torch.tensor([1, 2, 3, 4])},
            "audio_pos_info": {"position_ids": torch.tensor([5, 6])},
            "unique_timesteps": torch.tensor([0.8 - offset / 100, 0.6 - offset / 100]),
            "inverse_indices": torch.tensor([0, 0, 0, 0, 0, 1, 1, 0]),
            "img_position_ids": positions}


BLOCK_KWARGS = {"cu_seqlens_host": (0, 7, 8)}


def mocked_partial(block, x, mask, cached, *, offset=0.0, **kwargs):
    """Independent rowwise equation, with the real backend's mutation contract."""
    selected = block.equation(x[mask]) + offset
    out = x + cached
    out[mask] = selected
    cached[mask] = selected - x[mask]
    count = int(mask.sum())
    boundaries = kwargs["cu_seqlens_host"]
    pairs = sum(int(mask[start:stop].sum()) * (stop - start)
                for start, stop in zip(boundaries, boundaries[1:]))
    return out, cached, {"total_rows": len(x), "selected_rows": count,
                         "q_projection_rows": count, "kv_projection_rows": len(x),
                         "output_projection_rows": count, "mlp_rows": count,
                         "attention_pairs_per_head": pairs, "backend": "mock_partial"}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = model()
        self.config = {"method": "spatial_stack_oracle", "cache_storage": "cpu",
                       "refresh_ratio": 0.5, "block_shape": [1, 1, 1]}
        self.partial = patch("partial_query.partial_query_block", side_effect=mocked_partial).start()
        self.addCleanup(patch.stopall)


    def state(self, **config):
        return hook.RequestCache(self.model, self.config | config, "test", 4, self.root)


    def execute(self, state, step, values):
        state.begin(values, step)
        hidden = values["x"][0].clone()
        for index, block in enumerate(self.model.blocks):
            hidden = state.block(index, block, block.forward, hidden, BLOCK_KWARGS)
        state.finish(step, 0.1)
        state.active = False
        return hidden


    def record(self, step):
        return json.loads((self.root / "test" / "rank_0" / f"step_{step:04d}.json").read_text())


    def policy_state(self, method, decisions, **options):
        evidence = self.root / "profile.json"
        evidence.write_text("{}")
        policy = Mock()
        policy.decide.side_effect = decisions
        with patch("official_policy.OfficialSensitivityProfile.from_summary", return_value=object()), \
             patch("official_policy.OfficialHybridPolicy", return_value=policy) as factory:
            state = self.state(method=method, sensitivity_profile=str(evidence),
                               sensitivity_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(), **options)
        return state, policy, factory.call_args.args[1]


    def test_spatial_stack_runs_dense_stack_before_merge_and_updates_selected_references(self):
        self.model.blocks = nn.ModuleList([MixingBlock(0.5), MixingBlock(0.25)])
        state = self.state(method="spatial_stack_oracle", refresh_ratio=0.25)
        base = inputs()
        x0 = base["x"][0]
        h0 = self.model.blocks[0].equation(x0)
        h1 = self.model.blocks[1].equation(h0)
        old_layers = (h0 - x0, h1 - h0)
        with patch.object(state, "save_residual", side_effect=AssertionError("stack mode saved layer residual")):
            self.assertTrue(torch.equal(self.execute(state, 0, base), h1))
            old_stack = state.stack_residual.clone()
            current = inputs()
            current["x"][0, 3] += 4
            fresh0 = self.model.blocks[0].equation(current["x"][0])
            fresh1 = self.model.blocks[1].equation(fresh0)
            output = self.execute(state, 1, current)
        self.assertEqual(state.mask.tolist(), [True, False, False, True, False, True, True, True])
        self.assertTrue(torch.equal(output[state.mask], fresh1[state.mask]))
        self.assertTrue(torch.equal(output[~state.mask], (current["x"][0] + old_stack)[~state.mask]))
        self.assertTrue(torch.equal(state.stack_residual[~state.mask], old_stack[~state.mask]))
        self.assertTrue(torch.equal(state.stack_residual[state.mask], (fresh1 - current["x"][0])[state.mask]))
        # A per-layer oracle merges before the second layer, changing the mean
        # that every selected row sees. The stack oracle must not do this.
        layer_merged = current["x"][0] + old_layers[0]
        layer_merged[state.mask] = fresh0[state.mask]
        wrong = self.model.blocks[1].equation(layer_merged)
        self.assertGreater((output[state.mask] - wrong[state.mask]).abs().max().item(), 1e-4)
        selected_video = state.mask[state.video]
        self.assertTrue(torch.equal(state.selection_reference[selected_video], current["x"][0, state.video][selected_video]))
        self.assertTrue(torch.equal(state.selection_reference[~selected_video], base["x"][0, state.video][~selected_video]))
        self.assertTrue(torch.equal(state.reference["video"], base["x"][0, state.video]))
        self.assertEqual(state.residuals, [None, None])
        record = self.record(1)
        self.assertEqual(record["cache_semantics"], "whole_stack_residual")
        self.assertEqual(record["actual_residual_buffer_count"], 1)
        self.assertEqual(record["actual_storage_bytes"], 8 * 3 * 4)
        self.assertEqual(record["cache_bytes"], 8 * 3 * 4)
        for block in record["blocks"]:
            self.assertEqual(block["backend"], "stack_oracle_dense")
            self.assertEqual((block["q_projection_rows"], block["kv_projection_rows"], block["mlp_rows"]), (8, 8, 8))
            self.assertEqual(block["selected_rows"], 5)
        self.partial.assert_not_called()


    def test_standalone_spatial_has_only_initial_full_and_no_sensitivity_guards(self):
        state = self.state(method="spatial_stack_oracle", refresh_ratio=0.25,
                           policy={"warmup_steps": 99, "tail_steps": 99, "max_nonfull_steps": 0})
        self.assertIsNone(state.policy)
        actions = []
        for step in range(4):
            self.execute(state, step, inputs(float(step)))
            actions.append(state.action)
        self.assertEqual(actions, ["full", "partial", "partial", "partial"])
        self.assertEqual([block.calls for block in self.model.blocks], [4, 4])
        self.assertEqual(state.cache_slots, 1)
        self.assertEqual(state.residuals, [None, None])
        self.partial.assert_not_called()


    def test_sencache_stack_reuses_one_whole_residual_without_layer_cache(self):
        decisions = [{"action": action, "refresh_ratio": float(action == "full")}
                     for action in ("full", "reuse", "full", "reuse")]
        state, policy, policy_config = self.policy_state("sencache_stack", decisions)
        self.assertFalse(policy_config.allow_partial)
        self.execute(state, 0, inputs())
        saved = state.stack_residual.clone()
        expected = inputs(1.0)["x"][0] + saved
        self.assertTrue(torch.equal(self.execute(state, 1, inputs(1.0)), expected))
        self.assertEqual([block.calls for block in self.model.blocks], [1, 1])
        self.assertEqual(state.residuals, [None, None])
        self.assertEqual(self.record(1)["actual_residual_buffer_count"], 1)
        self.assertTrue(all(block["q_projection_rows"] == block["kv_projection_rows"] == block["mlp_rows"] == 0
                            for block in self.record(1)["blocks"]))
        self.execute(state, 2, inputs(2.0))
        saved = state.stack_residual.clone()
        self.assertTrue(torch.equal(self.execute(state, 3, inputs(3.0)), inputs(3.0)["x"][0] + saved))
        self.assertEqual([block.calls for block in self.model.blocks], [2, 2])
        self.assertEqual([call.args[0] for call in policy.commit.call_args_list], ["full", "reuse", "full", "reuse"])
        self.partial.assert_not_called()
        state.release()
        self.assertIsNone(state.stack_residual)
        self.assertIsNone(state.selection_reference)


    def test_hybrid_stack_keeps_last_full_risk_reference_after_partial(self):
        decisions = [{"action": "full", "refresh_ratio": 1.0},
                     {"action": "partial", "refresh_ratio": 0.5},
                     {"action": "reuse", "refresh_ratio": 0.0}]
        state, policy, _ = self.policy_state("hybrid_stack_oracle", decisions)
        self.execute(state, 0, inputs())
        self.execute(state, 1, inputs(1.0))
        saved = state.stack_residual.clone()
        output = self.execute(state, 2, inputs(3.0))
        self.assertTrue(torch.equal(output, inputs(3.0)["x"][0] + saved))
        self.assertAlmostEqual(policy.decide.call_args_list[2].args[2]["video_latent"], 3.0)
        self.assertAlmostEqual(policy.decide.call_args_list[2].args[2]["audio_latent"], 3.0)
        self.assertEqual([block.calls for block in self.model.blocks], [2, 2])
        self.assertTrue(all(block["backend"] == "stack_oracle_dense" for block in self.record(1)["blocks"]))
        self.assertEqual(state.residuals, [None, None])


    def test_pq_optional_per_row_selection_and_stack_reuse_preserve_both_cache_kinds(self):
        decisions = [{"action": "full", "refresh_ratio": 1.0},
                     {"action": "partial", "refresh_ratio": 0.5},
                     {"action": "partial", "refresh_ratio": 0.5},
                     {"action": "reuse", "refresh_ratio": 0.0}]
        state, _, _ = self.policy_state("hybrid_pq", decisions,
                                       selection_reference_policy="per_row", reuse_semantics="stack")
        self.execute(state, 0, inputs())
        first = inputs()
        first["x"][0, 3:5] += 10
        self.execute(state, 1, first)
        self.assertEqual(state.mask[state.video].tolist(), [False, False, True, True])
        second = inputs()
        second["x"][0, 3:5] += 10
        second["x"][0, 1:3] += 2
        output = self.execute(state, 2, second)
        self.assertEqual(state.mask[state.video].tolist(), [True, True, False, False])
        self.assertTrue(torch.equal(state.stack_residual, output - second["x"][0]))
        self.assertTrue(torch.equal(state.reference["video"], inputs()["x"][0, state.video]))
        saved = state.stack_residual.clone()
        per_layer = [value.clone() for value in state.residuals]
        expected = inputs(7.0)["x"][0] + saved
        self.assertTrue(torch.equal(self.execute(state, 3, inputs(7.0)), expected))
        for old, current in zip(per_layer, state.residuals):
            self.assertTrue(torch.equal(old, current))
        self.assertEqual([block.calls for block in self.model.blocks], [1, 1])
        self.assertEqual(self.partial.call_count, 4)
        record = self.record(3)
        self.assertEqual(record["cache_semantics"], "per_layer_residual_with_stack_reuse")
        self.assertEqual(record["actual_residual_buffer_count"], 3)
        self.assertEqual(record["actual_storage_bytes"], 3 * 8 * 3 * 4)
        self.assertEqual(record["cache_bytes"], record["actual_storage_bytes"])


    def test_none_uses_native_inplace_output_without_residual_cache(self):
        state = self.state(method="none")
        values = inputs()
        state.begin(values, 0)
        hidden = values["x"][0].clone()
        pointer = hidden.data_ptr()
        expected = self.model.blocks[1].equation(self.model.blocks[0].equation(hidden))
        with patch.object(state, "choose_storage", side_effect=AssertionError("none allocated cache")), \
             patch.object(state, "save_residual", side_effect=AssertionError("none saved residual")):
            for index, block in enumerate(self.model.blocks):
                hidden = state.block(index, block, block.forward, hidden, BLOCK_KWARGS)
        self.assertEqual(hidden.data_ptr(), pointer)
        self.assertTrue(torch.equal(hidden, expected))
        state.finish(0, 0.1)
        record = self.record(0)
        self.assertEqual((record["packed_rows"], record["video_rows"], record["audio_rows"], record["hidden"]),
                         (8, 4, 2, 3))
        self.assertEqual(record["cache_bytes"], 0)
        self.assertEqual(record["full_cache_bytes"], 8 * 3 * 4 * 2)
        self.assertEqual(state.residuals, [None, None])
        self.assertIsNone(state.reference)
        for item in record["blocks"]:
            self.assertEqual((item["q_projection_rows"], item["kv_projection_rows"], item["mlp_rows"]), (8, 8, 8))
            self.assertEqual(item["attention_pairs_per_head"], 50)


    def test_cpu_storage_does_not_touch_cuda_allocator(self):
        state = self.state(cache_storage="auto")
        with patch("torch.cuda.empty_cache", side_effect=AssertionError("CPU used CUDA allocator")), \
             patch("torch.cuda.mem_get_info", side_effect=AssertionError("CPU queried CUDA memory")):
            state.choose_storage(inputs()["x"][0])
        self.assertEqual(state.storage, "cpu")
        self.assertFalse(state.storage_audit["empty_cache_called"])
        self.assertEqual(state.storage_audit["budget_bytes"], 0)
