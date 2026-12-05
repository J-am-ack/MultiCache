"""Check the suite's method coverage, frozen split and failure recovery on CPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_experiments as suite
from configure import METHODS, configuration
from official_policy import OfficialSensitivityProfile


class ExperimentRunnerTests(unittest.TestCase):
    def test_held_out_prompts_and_seeds_cannot_leak_into_calibration(self):
        spec = json.loads((suite.BASE / "calibration/spec.json").read_text())
        profile = OfficialSensitivityProfile.from_summary(json.loads((suite.BASE / "calibration/sensitivity_h3.json").read_text()))
        self.assertEqual(len(suite.validation_samples(spec, profile)), 2)
        spec["samples"][-1]["seed"] = spec["samples"][0]["seed"]
        with self.assertRaises(ValueError):
            suite.validation_samples(spec, profile)

    def run_suite(self, fail_cached=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = configuration(suite.BASE / "calibration/sensitivity_h3.json", "none")
            (root / "current_config.json").write_text(json.dumps(baseline))
            observed = []

            def subprocess_run(command, **_):
                if command[1].endswith("benchmark.py"):
                    method = command[command.index("--method") + 1]
                    self.assertEqual(json.loads((root / "current_config.json").read_text())["method"], method)
                    observed.append(method)
                    if fail_cached and method != "none":
                        raise RuntimeError("injected request failure")
                else:
                    target = Path(command[command.index("--output") + 1])
                    target.write_text(json.dumps({"media": {}, "timing": {"same_instrumentation_evidenced": True}}))

            completed = {"client_observed_generation_seconds": 1.0, "sampled_gpu_peak_mib": {"0": 1}, "video_sha256": "a" * 64}
            audited = ({"completed": completed, "job": "test"}, {"forward_wall_max_rank_sum_seconds": .5,
                       "ranks": {"0": {"action_counts": {"full": 49}, "work": {}}}})
            with (patch.dict("os.environ", {"TMUX": "test"}), patch.object(suite, "check_sources"),
                  patch.object(sys, "argv", ["run_experiments.py", "--root", str(root)]),
                  patch.object(suite.subprocess, "run", side_effect=subprocess_run),
                  patch.object(suite, "audit_generation", return_value=audited)):
                if fail_cached:
                    with self.assertRaisesRegex(RuntimeError, "injected request failure"):
                        suite.main()
                else:
                    suite.main()
                    report = json.loads((root / "summary_all_methods.json").read_text())
                    self.assertTrue(report["complete"])
                    self.assertEqual(len(report["results"]), 10)
                    self.assertEqual(observed, list(METHODS.values()) * 2)
            self.assertEqual(json.loads((root / "current_config.json").read_text()), baseline)

    def test_all_five_methods_use_the_same_service_and_restore_baseline(self):
        self.run_suite()

    def test_failed_cached_request_restores_baseline(self):
        self.run_suite(fail_cached=True)
