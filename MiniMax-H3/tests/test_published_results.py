"""Recompute the published table and FLOPs from their small source artifacts."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from flops_from_traces import count_suite
from official_policy import OfficialSensitivityProfile

BASE = Path(__file__).resolve().parents[1]


class PublishedResultsTests(unittest.TestCase):
    def test_raw_sample_mean_matches_both_published_table_formats(self):
        folder = BASE / "calibration"
        profile = json.loads((folder / "sensitivity_h3.json").read_text())
        OfficialSensitivityProfile.from_summary(profile)
        for filename, field in (("sensitivity_h3.npz", "table_sha256"), ("raw_sensitivity_h3.npz", "raw_sha256")):
            self.assertEqual(hashlib.sha256((folder / filename).read_bytes()).hexdigest(), profile[field])
        with np.load(folder / "raw_sensitivity_h3.npz", allow_pickle=False) as raw, np.load(folder / "sensitivity_h3.npz", allow_pickle=False) as table:
            self.assertEqual(raw["raw_data"].shape, (8, 49, 2))
            mean = raw["raw_data"].mean(axis=0)
            np.testing.assert_array_equal(table["J_x_norm"], mean[:, 0])
            np.testing.assert_array_equal(table["J_t_norm"], mean[:, 1])
            np.testing.assert_array_equal(table["sample_std"], raw["raw_data"].std(axis=0))
            np.testing.assert_array_equal(table["sample_counts"], np.full(49, 8))
            for index, entry in enumerate(profile["steps"]):
                self.assertEqual([entry["J_x_norm"], entry["J_t_norm"]], mean[index].tolist())

    def test_flops_recompute_exactly_for_every_method_and_prompt(self):
        folder = BASE / "experiments"
        work = json.loads((folder / "work_counts.json").read_text())
        arch = json.loads((folder / "model_config.json").read_text())
        published = json.loads((folder / "flops.json").read_text())
        actual = count_suite(work, arch)
        expected = {(row["sample_id"], row["method"]): row for row in published["results"]}
        for row in actual["results"]:
            for field, value in row.items():
                self.assertEqual(value, expected[row["sample_id"], row["method"]][field])
        self.assertEqual(actual["by_method"], published["by_method"])

    def test_quality_results_and_work_counts_identify_same_requests(self):
        folder = BASE / "experiments"
        results = json.loads((folder / "results.json").read_text())
        work = json.loads((folder / "work_counts.json").read_text())
        records = {(row["sample_id"], row["method"]): row for row in results["results"]}
        self.assertEqual(len(records), 10)
        for request in work["requests"]:
            row = records[request["sample_id"], request["method"]]
            for key, expected in row["work"].items():
                self.assertEqual(sum(step["block_count"] * step["work_per_block"][key] for step in request["steps"]), expected)
        spec = json.loads((BASE / "calibration/spec.json").read_text())
        for key in ("id", "prompt", "seed"):
            self.assertEqual(len({sample[key] for sample in spec["samples"]}), 10)
