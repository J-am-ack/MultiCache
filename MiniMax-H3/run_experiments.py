"""Run and audit the frozen two-prompt, five-method H3 comparison."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "cache"))
from compare_results import audit_trace, load_run
from official_policy import OfficialSensitivityProfile, PROFILE_KIND
from configure import configuration, METHODS
from runtime_utils import check_sources, write_json as save

def audit_risks(records, profile, options, method):
    """Recalculate the scalar secant score from raw trace deltas and the table."""
    errors, reference, reuse_count, nonfull_count = [], None, 0, 0
    for step, record in enumerate(records):
        decision = record["decision"]
        if decision.get("reference_step") != reference or decision.get("coefficient_step") != reference:
            errors.append(f"step {step}: coefficients do not refer to the last full computation")
        if decision.get("coefficient_lookup") != "last_full_reference_step":
            errors.append(f"step {step}: invalid coefficient lookup protocol")
        forced = (reference is None or step < options["warmup_steps"] or step >= 49-options["tail_steps"]
                  or reuse_count >= options["max_consecutive_reuse"] or nonfull_count >= options["max_nonfull_steps"])
        if forced:
            expected_action = "full"
        else:
            coefficients = profile.entries[reference]
            delta = decision["deltas_from_last_full"]
            dx = math.sqrt(math.fsum(profile.input_numel[kind] * float(delta[kind+"_latent"])**2 for kind in ("video", "audio")))
            dt = profile.entries[step]["tau"] - coefficients["tau"]
            expected = options["sensitivity_multiplier"] * (coefficients["J_x_norm"]*dx + coefficients["J_t_norm"]*dt) / math.sqrt(profile.output_numel)
            actual = decision.get("risk")
            if not isinstance(actual, (float, int)) or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
                errors.append(f"step {step}: risk does not match the source-video table")
            low = min(.01, options["reuse_threshold"]) if step < 10 else options["reuse_threshold"]
            high = low*options["full_threshold"]/options["reuse_threshold"]
            expected_action = ("reuse" if expected < low else
                               "partial" if expected < high and method != "sencache_stack" else "full")
        if decision["action"] != expected_action:
            errors.append(f"step {step}: action differs from the frozen policy")
        if decision["action"] == "full":
            reference, reuse_count, nonfull_count = step, 0, 0
        else:
            nonfull_count += 1
            reuse_count = reuse_count + 1 if decision["action"] == "reuse" else 0
    return errors

def audit_generation(generation, root, expected_config, profile):
    errors = []
    run = load_run(generation, 0, errors)
    trace = audit_trace(run, root / "traces", True, errors)
    if trace.get("config") != expected_config:
        errors.append("Actual server configuration differs from the frozen request")
    method = expected_config["method"]
    if method not in {"none", "spatial_stack_oracle"}:
        for rank in range(4):
            records = [json.loads((root / "traces" / run["job"] / f"rank_{rank}" / f"step_{step:04d}.json").read_text()) for step in range(49)]
            errors.extend(f"rank {rank}: {e}" for e in audit_risks(records, profile, expected_config["policy"], method))
    if method == "spatial_stack_oracle":
        for rank in trace.get("ranks", {}).values():
            if rank["action_counts"] != {"full": 1, "partial": 48}:
                errors.append("Spatial oracle must run one full and 48 dense partial-merge steps")
    save(generation.parent / "trace_validation.json", {"passed": not errors, "errors": errors, "trace": trace,
         "profile_kind": PROFILE_KIND, "source_sample_count": 8,
         "coefficient_and_policy_recomputed": method not in {"none", "spatial_stack_oracle"}})
    if errors:
        raise RuntimeError(f"Validation trace failed: {errors[:5]}")
    return run, trace


def validation_samples(spec, profile):
    samples = [s for s in spec["samples"] if s["split"] == "validation"]
    calibration = [s for s in spec["samples"] if s["split"] == "calibration"]
    if len(samples) != 2 or len(calibration) != 8 or set(profile.sample_ids) != {s["id"] for s in calibration}:
        raise ValueError("Expected the table's eight calibration samples and two validation samples")
    for key in ("id", "prompt", "seed"):
        if len({s[key] for s in spec["samples"]}) != 10:
            raise ValueError(f"Calibration and validation must have distinct {key} values")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Same directory as the cache server's H3_RUN_ROOT")
    parser.add_argument("--profile", type=Path, default=BASE / "calibration/sensitivity_h3.json")
    parser.add_argument("--spec", type=Path, default=BASE / "calibration/spec.json")
    parser.add_argument("--prepare", action="store_true", help="Write the initial baseline config before starting the service")
    parser.add_argument("--url", default="http://127.0.0.1:30126")
    parser.add_argument("--gpus", default=os.environ.get("H3_GPUS", "0,1,2,3"))
    args = parser.parse_args()
    if not os.environ.get("TMUX"):
        parser.error("Enter and verify tmux first")
    root, profile_path = args.root.resolve(), args.profile.resolve()
    profile = OfficialSensitivityProfile.from_summary(json.loads(profile_path.read_text()))
    spec = json.loads(args.spec.read_text())
    samples = validation_samples(spec, profile)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "validation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    baseline_config = configuration(profile_path, "none")
    check_sources(baseline_config)
    identity = {"spec": spec, "baseline_config": baseline_config,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "gpus": args.gpus}
    frozen = root / "suite_identity.json"
    if frozen.exists() and json.loads(frozen.read_text()) != identity:
        raise RuntimeError("Frozen experiment identity changed; choose a new output directory")
    save(frozen, identity)
    current = root / "current_config.json"
    if args.prepare:
        if current.exists() and json.loads(current.read_text()) != baseline_config:
            raise RuntimeError("Existing evaluation service config differs")
        save(current, baseline_config)
        print(current)
        return
    if json.loads(current.read_text()) != baseline_config:
        raise RuntimeError("Expected a dedicated evaluation service idle with method none")
    results = []
    try:
        for sample in samples:
            for label, method in METHODS.items():
                folder = root / sample["id"] / label
                folder.mkdir(parents=True, exist_ok=True)
                config = dict(baseline_config, method=method)
                path = folder / "config.json"
                if path.exists() and json.loads(path.read_text()) != config:
                    raise RuntimeError("Frozen evaluation configuration changed")
                save(path, config)
                save(current, config)
                prompt = folder / "prompt.txt"
                text = sample["prompt"] + "\n"
                if prompt.exists() and prompt.read_text() != text:
                    raise RuntimeError("Frozen evaluation prompt changed")
                prompt.write_text(text)
                print(f"VALIDATION_START {sample['id']} {label}", flush=True)
                subprocess.run([sys.executable, str(BASE / "benchmark.py"), "--url", args.url,
                    "--prompt-file", str(prompt), "--output-dir", str(folder / "generation"),
                    "--seed", str(sample["seed"]), "--steps", "50", "--seconds", "5",
                    "--repeats", "1", "--gpus", args.gpus, "--method", method, "--method-config", str(path)], check=True)
                run, trace = audit_generation(folder / "generation", root, config, profile)
                completed = run["completed"]
                row = {"sample_id": sample["id"], "method": label, "job_id": run["job"],
                       "client_seconds": completed["client_observed_generation_seconds"],
                       "forward_seconds": trace["forward_wall_max_rank_sum_seconds"],
                       "actions": trace["ranks"]["0"]["action_counts"], "work": trace["ranks"]["0"]["work"],
                       "peak_device_mib": max(completed["sampled_gpu_peak_mib"].values()),
                       "video_sha256": completed["video_sha256"]}
                if label != "baseline":
                    comparison_path = folder / "comparison.json"
                    subprocess.run([sys.executable, str(BASE / "cache/compare_results.py"),
                        "--baseline", str(root / sample["id"] / "baseline/generation"),
                        "--cached", str(folder / "generation"), "--traces-root", str(root / "traces"),
                        "--output", str(comparison_path)], check=True)
                    comparison = json.loads(comparison_path.read_text())
                    row["quality"] = comparison["media"]
                    row["timing_comparison"] = comparison["timing"]
                    if not comparison["timing"]["same_instrumentation_evidenced"]:
                        raise RuntimeError("Evaluation instrumentation differs across methods")
                results.append(row)
                save(root / "summary.partial.json", {"complete": False, "results": results})
                print(f"VALIDATION_COMPLETE {sample['id']} {label}", flush=True)
    finally:
        save(current, baseline_config)
    save(root / "summary_all_methods.json", {"complete": True, "profile_kind": PROFILE_KIND,
         "methods_count": 5, "calibration_samples": 8, "validation_samples": 2,
         "calibration_and_validation_disjoint": True, "parameters_selected_on_validation": False,
         "requests_per_method_per_prompt": 1, "results": results})


if __name__ == "__main__":
    main()
