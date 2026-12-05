import copy
import math
import unittest

from official_policy import OfficialHybridPolicy, OfficialSensitivityProfile, PROFILE_KIND
from policy import PolicyConfig


def table():
    return {"profile_kind": PROFILE_KIND, "schema_version": 1, "complete_eight_video_table": True,
            "validation_passed": True, "cross_rank_consistent": True, "sample_count": 8,
            "aggregation": "arithmetic_mean_across_eight_calibration_videos_per_timestep",
            "sample_ids": [f"cal{i}" for i in range(8)], "input_numel": {"video": 9, "audio": 16},
            "output_numel": 25,
            "steps": [{"step": i, "tau": i/49, "video_time": i/49, "audio_time": i/49,
                       "J_x_norm": i+1.0, "J_t_norm": 2.0, "sample_count": 8} for i in range(49)]}


def controller(**kwargs):
    options = dict(allow_experimental=True, reuse_threshold=.2, full_threshold=.8,
                   sensitivity_multiplier=1.0, warmup_steps=1, tail_steps=1,
                   max_consecutive_reuse=2, max_nonfull_steps=2)
    options.update(kwargs)
    return OfficialHybridPolicy(OfficialSensitivityProfile.from_summary(table()), PolicyConfig(**options))


class OfficialPolicyTests(unittest.TestCase):
    def test_last_full_coefficients_and_joint_l2_to_rms(self):
        policy = controller()
        result = policy.decide(12, 49, {"video_latent": .001, "audio_latent": .002},
                               {"residual_video": 9999.0, "residual_audio": 0.0}, reference_step=10)
        expected = (11 * math.sqrt(9*.001**2 + 16*.002**2) + 2*(2/49))/5
        self.assertAlmostEqual(result["risk"], expected, places=12)
        self.assertEqual(result["coefficient_step"], 10)
        self.assertEqual(result["coefficient_lookup"], "last_full_reference_step")

    def test_early_paper_tolerance(self):
        policy = controller(allow_partial=False)
        result = policy.decide(2, 49, {"video_latent": .02, "audio_latent": .02}, reference_step=1)
        self.assertTrue(result["early_strict_tolerance"])
        self.assertEqual(result["effective_reuse_threshold"], .01)
        self.assertEqual(result["action"], "full")

    def test_consecutive_reuse_forces_refresh(self):
        policy = controller()
        policy.commit("full")
        policy.commit("reuse")
        policy.commit("reuse")
        result = policy.decide(13, 49, {}, reference_step=10)
        self.assertEqual(result["action"], "full")
        self.assertEqual(result["reason"], "consecutive_reuse_limit")

    def test_missing_samples_cannot_load_as_complete_table(self):
        source = table()
        for mutate in (lambda d: d.update(sample_count=1),
                       lambda d: d["sample_ids"].__setitem__(1, "cal0"),
                       lambda d: d["steps"][24].update(sample_count=7)):
            broken = copy.deepcopy(source)
            mutate(broken)
            with self.assertRaises(ValueError):
                OfficialSensitivityProfile.from_summary(broken)

    def test_current_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            controller().decide(12, 49, {}, reference_step=12)

    def test_changed_clock_and_geometry_are_rejected(self):
        import torch
        profile = OfficialSensitivityProfile.from_summary(table())
        state = {"video": torch.zeros(9), "audio": torch.zeros(16),
                 "video_time": torch.full((9,), 12/49), "audio_time": torch.full((16,), 12/49)}
        profile.validate_state(12, state)
        state["audio_time"] += .01
        with self.assertRaises(ValueError): profile.validate_state(12, state)
        state["audio_time"] -= .01
        state["video"] = torch.zeros(10)
        with self.assertRaises(ValueError): profile.validate_state(12, state)


if __name__ == "__main__":
    unittest.main()
