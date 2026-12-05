"""Result-audit fixtures: standard library only, without inference or media.

Run: python -m unittest discover -s cache -p test_compare_results.py -v
"""
import json
from pathlib import Path
import tempfile
import unittest

from compare_results import audit_trace, sha256, same_nonempty_hashes


class WorkAuditTests(unittest.TestCase):
    def test_absent_provenance_is_not_matching_implementation_evidence(self):
        for value in (None, {}, "", "not-a-hash", {"file.py": None}):
            self.assertFalse(same_nonempty_hashes(value, value))
        self.assertTrue(same_nonempty_hashes({"file.py": "a" * 64}, {"file.py": "a" * 64}))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.number = 0

    def fixture(self, actions, *, method="hybrid_pq", diagnostic=False, mutate=None):
        self.number += 1
        root = self.root / str(self.number)
        root.mkdir()
        config = {"method": method, "required_world_size": 4,
                  "validate_partial_once": diagnostic}
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config))
        run = {"job": "fixture", "payload": {"num_inference_steps": len(actions) + 1},
               "root": root / "generation",
               "identity": {"method": method, "method_config_sha256": sha256(config_path)}}
        for rank in range(4):
            directory = root / "traces" / "fixture" / f"rank_{rank}"
            directory.mkdir(parents=True)
            (directory / "config.json").write_text(json.dumps(config))
            validation_done = False
            for step, action in enumerate(actions):
                selected = 8 if action == "full" else 6 if action == "partial" else 0
                dense = action == "full" or (action == "partial" and method in {"hybrid_oracle", "spatial_stack_oracle", "hybrid_stack_oracle"})
                q = 8 if dense else selected
                kv = 8 if dense or action == "partial" else 0
                backend = (("native_uncached" if method == "none" else "native_full") if action == "full"
                           else "cached_residual_reuse" if action == "reuse"
                           else "dense_compute_then_per_block_merge" if method == "hybrid_oracle"
                           else "stack_oracle_dense" if method in {"spatial_stack_oracle", "hybrid_stack_oracle"}
                           else "partial-query-sdpa")
                blocks = [{"total_rows": 8, "selected_rows": selected,
                           "q_projection_rows": q, "kv_projection_rows": kv,
                           "output_projection_rows": q, "mlp_rows": q,
                           "attention_pairs_per_head": q * 8, "backend": backend} for _ in range(2)]
                validation_step = diagnostic and action == "partial" and not validation_done
                if validation_step:
                    block = blocks[0]
                    fields = ("q_projection_rows", "kv_projection_rows", "output_projection_rows",
                              "mlp_rows", "attention_pairs_per_head")
                    block["partial_execution_work"] = {key: block[key] for key in fields}
                    block["validation_extra_work"] = {key: 64 if key == "attention_pairs_per_head" else 8 for key in fields}
                    block["partial_validation"] = {"finite": True, "relative_rms": 0.0008,
                        "extra_native_forward_included_in_work_and_wall_time": True}
                    for key in fields:
                        block[key] += block["validation_extra_work"][key]
                    validation_done = True
                decision = {"action": action, "refresh_ratio": 0.5 if action == "partial" else float(action == "full")}
                if action == "partial":
                    decision.update(selection={"selected_tokens": 2, "actual_ratio": 0.5},
                                    refresh_mask_sha256="a" * 64)
                item = {"request_id": "fixture", "rank": rank, "step": step, "method": method,
                        "decision": decision, "blocks": blocks, "packed_rows": 8, "video_rows": 4,
                        "audio_rows": 2, "forward_wall_seconds": 1.0 + rank / 100,
                        "speed_measurement_eligible": not diagnostic,
                        "timing_includes_validation": validation_step}
                if mutate:
                    mutate(item)
                (directory / f"step_{step:04d}.json").write_text(json.dumps(item))
        return run, root / "traces"

    def audit(self, *args, **kwargs):
        run, traces = self.fixture(*args, **kwargs)
        errors = []
        result = audit_trace(run, traces, True, errors)
        return result, errors

    def test_fake_full_with_zero_work_is_rejected_even_when_all_ranks_agree(self):
        def zero(item):
            for block in item["blocks"]:
                for key in ("q_projection_rows", "kv_projection_rows", "mlp_rows"):
                    block[key] = 0
        result, errors = self.audit(["full", "full"], method="none", mutate=zero)
        self.assertFalse(result["passed"])
        self.assertFalse(result["speed_measurement_eligible"])
        self.assertTrue(any("full q_projection_rows excluding validation is 0, expected 8" in error for error in errors))

    def test_stack_oracles_count_discarded_dense_computation(self):
        for method in ("spatial_stack_oracle", "hybrid_stack_oracle"):
            result, errors = self.audit(["full", "partial", "reuse"], method=method)
            self.assertEqual(errors, [])
            self.assertEqual(result["ranks"]["0"]["work"]["q_projection_rows"], 32)

    def test_stack_oracle_cannot_claim_partial_query_savings(self):
        def fake(item):
            if item["decision"]["action"] == "partial":
                for block in item["blocks"]:
                    block["q_projection_rows"] = block["selected_rows"]
        result, errors = self.audit(["full", "partial"], method="spatial_stack_oracle", mutate=fake)
        self.assertFalse(result["passed"])
        self.assertTrue(errors)

    def test_full_partial_and_reuse_counts_are_accepted_and_summed_per_rank(self):
        result, errors = self.audit(["full", "partial", "reuse"])
        self.assertEqual(errors, [])
        self.assertTrue(result["passed"])
        self.assertTrue(result["speed_measurement_eligible"])
        self.assertEqual(result["ranks"]["0"]["work"],
                         {"q_projection_rows": 28, "kv_projection_rows": 32, "mlp_rows": 28})
        self.assertEqual(result["ranks"]["0"]["dense_equivalent_rows_per_operation"], 48)
        self.assertTrue(result["refresh_masks_match_across_ranks"])
        self.assertFalse(result["mask_coordinates_verified"])

    def test_oracle_partial_must_report_its_full_dense_computation(self):
        result, errors = self.audit(["full", "partial"], method="hybrid_oracle")
        self.assertEqual(errors, [])
        self.assertEqual(result["ranks"]["0"]["logical_row_fraction_vs_dense"],
                         {"q_projection_rows": 1.0, "kv_projection_rows": 1.0, "mlp_rows": 1.0})
        def pretend_pq(item):
            if item["decision"]["action"] == "partial":
                for block in item["blocks"]:
                    block["q_projection_rows"] = block["mlp_rows"] = block["selected_rows"]
        result, errors = self.audit(["full", "partial"], method="hybrid_oracle", mutate=pretend_pq)
        self.assertFalse(result["passed"])
        self.assertTrue(any("partial q_projection_rows excluding validation is 6, expected 8" in error for error in errors))

    def test_native_validation_extra_work_is_accepted_included_and_not_timed_as_speedup(self):
        result, errors = self.audit(["full", "partial", "reuse"], method="schedule_pq", diagnostic=True)
        self.assertEqual(errors, [])
        self.assertTrue(result["passed"])
        self.assertFalse(result["speed_measurement_eligible"])
        # Q/MLP 28 + one native forward's 8 rows; KV 32 + 8. The diagnostic
        # cost must stay in totals even though it is subtracted for validation.
        self.assertEqual(result["ranks"]["0"]["work"],
                         {"q_projection_rows": 36, "kv_projection_rows": 40, "mlp_rows": 36})

    def test_negative_or_omitted_diagnostic_cost_is_rejected(self):
        for problem in ("negative", "not_added", "missing_breakdown"):
            with self.subTest(problem=problem):
                def corrupt(item):
                    if item["timing_includes_validation"]:
                        block = item["blocks"][0]
                        if problem == "negative":
                            block["validation_extra_work"]["q_projection_rows"] = -8
                        elif problem == "not_added":
                            block["q_projection_rows"] = block["partial_execution_work"]["q_projection_rows"]
                        else:
                            del block["partial_execution_work"]
                result, errors = self.audit(["full", "partial"], diagnostic=True, mutate=corrupt)
                self.assertFalse(result["passed"])
                self.assertTrue(errors)

    def test_validation_requires_opt_in_and_honest_timing_flag(self):
        def hide_timing(item):
            if item["timing_includes_validation"]:
                item["timing_includes_validation"] = False
        result, errors = self.audit(["full", "partial"], diagnostic=True, mutate=hide_timing)
        self.assertFalse(result["passed"])
        self.assertTrue(any("validation timing flag differs" in error for error in errors))

        run, traces = self.fixture(["full", "partial"], diagnostic=True)
        config = {"method": "hybrid_pq", "required_world_size": 4, "validate_partial_once": False}
        config_path = run["root"].parent / "config.json"
        config_path.write_text(json.dumps(config))
        run["identity"]["method_config_sha256"] = sha256(config_path)
        for rank in range(4):
            (traces / "fixture" / f"rank_{rank}" / "config.json").write_text(json.dumps(config))
        errors = []
        result = audit_trace(run, traces, True, errors)
        self.assertFalse(result["passed"])
        self.assertTrue(any("only allowed for opted-in partial-query diagnostics" in error for error in errors))

    def test_zero_work_reuse_cannot_hide_dense_computation(self):
        def fake_reuse(item):
            if item["decision"]["action"] == "reuse":
                for block in item["blocks"]:
                    block["q_projection_rows"] = 8
        result, errors = self.audit(["full", "reuse"], mutate=fake_reuse)
        self.assertFalse(result["passed"])
        self.assertTrue(any("reuse q_projection_rows excluding validation is 8, expected 0" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
