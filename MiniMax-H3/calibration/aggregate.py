"""Validate TP4 raw records and write the official-style mean J_x/J_t table."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    root = Path(config["output_root"])
    manifest_bytes = Path(config["manifest"]).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Manifest integrity failure")
    samples = [s for s in json.loads(manifest_bytes)["samples"] if s["split"] == "calibration"]
    raw, clocks, tau = [], None, None
    observed_calls, measured_seconds, output_numel, input_numel = 0, 0.0, None, None
    nulls = []
    for sample_index, sample in enumerate(samples):
        sample_raw, sample_clocks, sample_tau = [], [], []
        for step in config["steps"]:
            ranks = [json.loads((root / "records" / sample["id"] / f"rank_{rank}" / f"step_{step:04d}.json").read_text()) for rank in range(4)]
            for rank, record in enumerate(ranks):
                if (record["sample_id"], record["source_media_sha256"], record["config_sha256"], record["step"], record["rank"], record["world_size"]) != (sample["id"], sample["media_sha256"], config_sha, step, rank, 4):
                    raise ValueError("Record identity mismatch")
                if (record["protocol"] != config["protocol"]
                        or record["input_kind"] != "independently_noised_vae_reencoded_completed_media"
                        or record["output_kind"] != "native_final_video_and_audio_velocity_predictions"):
                    raise ValueError("Record was not measured with the source-video prediction protocol")
                for key in ("protocol", "input_kind", "output_kind", "time_parameter", "norm", "tau", "next_tau", "video_time", "audio_time", "next_video_time", "next_audio_time", "input_sha256", "J_x", "J_t", "J_x_by_output", "J_t_by_output", "null_repeat_l2", "input_numel", "output_numel", "baseline_output_l2", "noise_seed_video", "noise_seed_audio", "forward_calls"):
                    if record[key] != ranks[0][key]:
                        raise ValueError(f"Cross-rank mismatch: {sample['id']} step {step} {key}")
                for key in ("J_x", "J_t"):
                    metric = record[key]
                    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in metric.values()) or metric["input_delta_l2"] <= 0:
                        raise ValueError("Non-finite or degenerate secant")
                    if not math.isclose(metric["ratio_l2"], metric["output_delta_l2"] / metric["input_delta_l2"], rel_tol=1e-12):
                        raise ValueError("Secant ratio disagrees with its recorded numerator/denominator")
                if not math.isclose(record["J_t"]["input_delta_l2"], record["next_tau"] - record["tau"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError("Incorrect native scalar time denominator")
            record = ranks[0]
            sample_raw.append([record["J_x"]["ratio_l2"], record["J_t"]["ratio_l2"]])
            sample_clocks.append([record["video_time"], record["audio_time"]])
            sample_tau.append(record["tau"])
            if output_numel is not None and output_numel != record["output_numel"]:
                raise ValueError("Output geometry changed between samples")
            if input_numel is not None and input_numel != record["input_numel"]:
                raise ValueError("Input geometry changed between samples")
            output_numel = record["output_numel"]
            input_numel = record["input_numel"]
            observed_calls += record["forward_calls"]
            measured_seconds += max(r["seconds"] for r in ranks)
            if record["null_repeat_l2"] is not None:
                nulls.append(record["null_repeat_l2"])
                if min(record[k]["output_delta_l2"] for k in ("J_x", "J_t")) <= 10 * record["null_repeat_l2"]:
                    raise ValueError("Probe signal not resolved above repeat noise")
        if clocks is not None and (sample_clocks != clocks or sample_tau != tau):
            raise ValueError("Native time grids differ between samples")
        clocks, tau = sample_clocks, sample_tau
        raw.append(sample_raw)
    raw = np.asarray(raw, dtype=np.float64)
    full = len(samples) == 8 and config["steps"] == list(range(49))
    report = {"protocol": config["protocol"], "validation_passed": True, "complete_eight_video_table": full,
              "sample_ids": [s["id"] for s in samples], "sample_count": len(samples), "steps": config["steps"],
              "raw_shape": list(raw.shape), "world_size": 4, "cross_rank_consistent": True,
              "raw_record_count": len(samples) * len(config["steps"]) * 4,
              "logical_model_forwards": observed_calls, "measured_forward_section_seconds": measured_seconds,
              "null_repeat_max_l2": max(nulls) if nulls else None,
              "config_sha256": config_sha, "manifest_sha256": config["manifest_sha256"],
              "aggregation": config["aggregation"], "output_numel": output_numel, "input_numel": input_numel,
              "time_coordinate": config["time_coordinate"], "data_kind": config["data_kind"],
              "original_mixkit_reproduction": False,
              "held_out_validation_completed": False}
    if full:
        mean = raw.mean(axis=0)
        raw_path = root / "raw_sensitivity_h3.npz"
        np.savez(raw_path, raw_data=raw, timesteps=np.asarray(tau), native_clocks=np.asarray(clocks), sample_ids=np.asarray(report["sample_ids"]))
        table_path = root / "sensitivity_h3.npz"
        np.savez(table_path, timesteps=np.asarray(tau), J_x_norm=mean[:, 0], J_t_norm=mean[:, 1],
                 sample_counts=np.full(49, 8, dtype=np.int64), native_clocks=np.asarray(clocks),
                 sample_std=raw.std(axis=0), sample_min=raw.min(axis=0), sample_max=raw.max(axis=0))
        report["table_sha256"] = hashlib.sha256(table_path.read_bytes()).hexdigest()
        report["raw_sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        profile = {**report, "schema_version": 1, "profile_kind": config["protocol"],
                   "steps": [{"step": i, "tau": tau[i], "video_time": clocks[i][0], "audio_time": clocks[i][1],
                              "J_x_norm": float(mean[i, 0]), "J_t_norm": float(mean[i, 1]), "sample_count": 8}
                             for i in range(49)]}
        (root / "sensitivity_h3.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
    (root / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
