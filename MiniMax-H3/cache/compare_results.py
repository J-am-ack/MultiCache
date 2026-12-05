"""Audit matched H3 runs and measure decoded media differences, without inference.

Exit zero means the evidence is internally consistent, NOT that quality is acceptable.
Historical baselines without cache traces remain usable, with narrower timing claims.
"""
import argparse
from array import array
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys


WORK_FIELDS = ("q_projection_rows", "kv_projection_rows", "mlp_rows")
LIMITATIONS = [
    "PSNR/SSIM and PCM differences measure decoded numerical similarity, not human perceptual quality, prompt adherence, or audiovisual synchronization quality.",
    "A single prompt/seed and one selected repetition do not establish generalization or statistically reliable speedup.",
    "Sensitivity estimates are empirical secants, not certified error bounds. Read the run's bound profile for its calibration dataset, measurement protocol, and timestep coverage.",
    "Trace agreement checks decisions, selection metadata and row counts. When every partial step records a matching mask SHA-256, the report also verifies the recorded selections agree across ranks; this does not independently validate model coordinate semantics.",
    "Projection/MLP row counts are logical per-rank workloads, not FLOPs or wall-clock savings; tensor-parallel rank counts must not be added as independent full-model work.",
    "Client wall time includes submission, queueing, polling and generation, excluding server startup/output transfer. Synchronized forward timers exclude policy/selection before the forward and trace writing afterward; timing scopes are reported separately.",
    "GPU index equality does not verify physical GPU identity, competing workloads, power settings or server runtime. Historical baselines may have different instrumentation/runtime.",
    "Media comparisons align the first decoded video frame/audio sample and require matching dimensions, frame rates, frame counts and audio sample counts; no scaling, temporal alignment search or perceptual model is applied.",
    "Decoded output metrics include output encoding effects. There is no automatic quality acceptance threshold.",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_nonempty_hashes(first, second):
    """Absence of provenance is never evidence of a matching implementation."""
    if isinstance(first, dict):
        return bool(first) and isinstance(second, dict) and first.keys() == second.keys() and all(
            same_nonempty_hashes(value, second[key]) for key, value in first.items())
    return isinstance(first, str) and re.fullmatch(r"[0-9a-f]{64}", first) is not None and first == second


def check(condition, message, errors):
    if not condition:
        errors.append(message)
    return bool(condition)


def positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def audit_block_work(block, action, method, packed, validation_allowed, prefix, errors):
    """Check reported execution counts, retaining diagnostic work in totals.

    A diagnostic native forward is an additional dense computation. Subtract
    its explicitly recorded cost only to validate the underlying PQ operation;
    the caller still aggregates the original total counts, including that cost.
    This checks trace consistency, not hardware counters or measured FLOPs.
    """
    selected = block.get("selected_rows")
    if not check(type(selected) is int and 0 <= selected <= packed,
                 f"{prefix}: selected_rows must be an integer within packed rows", errors):
        return
    if action == "full":
        expected = {key: packed for key in WORK_FIELDS}
        expected_backend = "native_uncached" if method == "none" else "native_full"
    elif action == "reuse":
        expected = {key: 0 for key in WORK_FIELDS}
        expected_backend = "cached_residual_reuse"
    elif action == "partial":
        if method in {"hybrid_oracle", "spatial_stack_oracle", "hybrid_stack_oracle"}:
            expected = {key: packed for key in WORK_FIELDS}
            expected_backend = "dense_compute_then_per_block_merge" if method == "hybrid_oracle" else "stack_oracle_dense"
        else:
            expected = {"q_projection_rows": selected,
                        "kv_projection_rows": packed if selected else 0, "mlp_rows": selected}
            expected_backend = "partial-query-sdpa"
    else:
        return  # The step-level action validator reports this error.
    check(block.get("backend") == expected_backend,
          f"{prefix}: backend disagrees with {method}/{action}", errors)
    check(method != "none" or action == "full", f"{prefix}: uncached method must execute full", errors)
    extra = block.get("validation_extra_work")
    primary = block.get("partial_execution_work")
    validation = block.get("partial_validation")
    has_validation = any(name in block for name in ("validation_extra_work", "partial_execution_work", "partial_validation"))
    if has_validation:
        check(validation_allowed and action == "partial" and method in {"hybrid_pq", "schedule_pq"},
              f"{prefix}: native validation cost is only allowed for opted-in partial-query diagnostics", errors)
        if not check(isinstance(extra, dict) and isinstance(primary, dict) and isinstance(validation, dict),
                     f"{prefix}: incomplete native-validation work breakdown", errors):
            return
        check(validation.get("extra_native_forward_included_in_work_and_wall_time") is True,
              f"{prefix}: native validation must be included in work and time", errors)
    else:
        extra = {}
    fields = WORK_FIELDS + (("output_projection_rows",) if "output_projection_rows" in block else ())
    expected["output_projection_rows"] = expected["q_projection_rows"]
    for key in fields:
        total = block.get(key)
        overhead = extra.get(key, 0) if not has_validation else extra.get(key)
        valid = check(type(total) is int and total >= 0,
                      f"{prefix}: invalid total {key}", errors)
        valid &= check(type(overhead) is int and overhead >= 0,
                       f"{prefix}: invalid validation_extra_work/{key}", errors)
        if not valid:
            continue
        if has_validation:
            check(overhead == packed, f"{prefix}: native validation {key} must equal packed rows", errors)
            check(type(primary.get(key)) is int and primary[key] == total - overhead,
                  f"{prefix}: {key} total does not equal primary plus native validation", errors)
        check(total - overhead == expected[key],
              f"{prefix}: {action} {key} excluding validation is {total - overhead}, expected {expected[key]}", errors)


def load_run(root, repetition, errors):
    root = Path(root).resolve()
    folder = root / f"run_{repetition:02d}"
    identity = read_json(root / "identity.json")
    completed = read_json(folder / "completed.json")
    payload, job = read_json(folder / "request.json"), read_json(folder / "job.json")["id"]
    check(identity["payload"] == payload, f"{root}: identity/request payload differs", errors)
    check(completed["job_id"] == job, f"{root}: completed/job identity differs", errors)
    if (root / "results.json").exists():
        check(read_json(root / "results.json")["request"] == payload, f"{root}: results/request payload differs", errors)
    status = read_json(folder / "status.json")
    check(status.get("id") == job and status.get("status") == "completed", f"{root}: status is not completed for this job", errors)
    video = folder / "video.mp4"
    check(sha256(video) == completed["video_sha256"], f"{root}: media SHA256 differs from completion manifest", errors)
    return {"root": root, "folder": folder, "identity": identity, "completed": completed,
            "payload": payload, "job": job, "video": video, "status": status}


def audit_trace(run, traces_root, required, errors, world_size=4):
    """Validate request/config binding, all TP ranks, and every denoiser call."""
    root = Path(traces_root) / run["job"]
    expected_steps = int(run["payload"]["num_inference_steps"]) - 1
    result = {"root": str(root), "available": root.exists(), "expected_world_size": world_size,
              "expected_forward_steps": expected_steps, "mask_coordinates_verified": False}
    if not root.exists():
        check(not required, f"Missing required cached traces: {root}", errors)
        result["reason"] = "Historical baseline has no matching trace directory" if not required else "Missing cached traces"
        return result
    start_errors = len(errors)
    check({p.name for p in root.glob("rank_*") if p.is_dir()} == {f"rank_{r}" for r in range(world_size)},
          f"{root}: rank directory set differs from expected {world_size}", errors)
    rank0_config = read_json(root / "rank_0/config.json")
    expected_hash = run["identity"].get("method_config_sha256")
    config_candidates = [run["root"].parent / "config.json", run["root"] / "config.json", root / "rank_0/config.json"]
    config_path = next((p for p in config_candidates if p.exists() and sha256(p) == expected_hash), None)
    check(bool(expected_hash) and config_path is not None, f"{root}: no config file matches generation identity SHA256", errors)
    if config_path:
        check(read_json(config_path) == rank0_config, f"{root}: source/trace config differs", errors)
    check(rank0_config.get("required_world_size") == world_size, f"{root}: configured world size differs", errors)
    check(rank0_config.get("method") == run["identity"]["method"], f"{root}: configured/generation method differs", errors)
    result.update(config_sha256=expected_hash, bound_config_path=str(config_path) if config_path else None,
                  config=rank0_config, ranks={}, step_decisions=[])
    reference_records, rank_times = [], []
    eligible = not rank0_config.get("validate_partial_once", False)
    mask_hashes_present = True
    partial_seen = False
    block_count = None
    for rank in range(world_size):
        path = root / f"rank_{rank}"
        if not path.exists():
            continue
        check(read_json(path / "config.json") == rank0_config, f"rank {rank}: config differs", errors)
        expected_names = {f"step_{s:04d}.json" for s in range(expected_steps)}
        check({p.name for p in path.glob("step_*.json")} == expected_names,
              f"rank {rank}: missing/extra forward trace files", errors)
        totals, actions, times, dense_rows = Counter(), Counter(), [], 0
        for step in range(expected_steps):
            filename = path / f"step_{step:04d}.json"
            if not filename.exists():
                continue
            item = read_json(filename)
            prefix = f"rank {rank} step {step}"
            check((item.get("request_id"), item.get("rank"), item.get("step"), item.get("method")) ==
                  (run["job"], rank, step, rank0_config["method"]), f"{prefix}: trace identity differs", errors)
            decision, blocks = item["decision"], item["blocks"]
            action = decision["action"]
            check(action in {"full", "partial", "reuse"}, f"{prefix}: invalid action", errors)
            actions[action] += 1
            if block_count is None:
                block_count = len(blocks)
            check(len(blocks) == block_count and block_count > 0, f"{prefix}: block count differs/empty", errors)
            selected_counts = [block["selected_rows"] for block in blocks]
            packed = item["packed_rows"]
            check(type(packed) is int and packed > 0, f"{prefix}: invalid packed row count", errors)
            selection = decision.get("selection")
            if action == "partial":
                partial_seen = True
                mask_hashes_present &= bool(re.fullmatch(r"[0-9a-f]{64}", decision.get("refresh_mask_sha256", "")))
                check(isinstance(selection, dict), f"{prefix}: missing spatial selection metadata", errors)
                if selection:
                    chosen, video_rows = selection["selected_tokens"], item["video_rows"]
                    check(0 < chosen <= video_rows and math.isclose(selection["actual_ratio"], chosen / video_rows, abs_tol=1e-9),
                          f"{prefix}: inconsistent video selection ratio", errors)
                    check(all(n == packed - video_rows + chosen for n in selected_counts), f"{prefix}: packed refresh count disagrees with video selection", errors)
            else:
                check(all(n == (packed if action == "full" else 0) for n in selected_counts), f"{prefix}: full/reuse selected-row count differs", errors)
            for index, block in enumerate(blocks):
                check(block["total_rows"] == packed and 0 <= block["selected_rows"] <= packed,
                      f"{prefix} block {index}: invalid row counts", errors)
                dense_rows += block["total_rows"]
                audit_block_work(block, action, rank0_config["method"], packed,
                                 bool(rank0_config.get("validate_partial_once", False)),
                                 f"{prefix} block {index}", errors)
                for key in WORK_FIELDS:
                    value = block[key]
                    if check(type(value) is int and value >= 0, f"{prefix}: invalid {key}", errors):
                        totals[key] += value
            has_validation = any("partial_validation" in block or "validation_extra_work" in block
                                 or "partial_execution_work" in block for block in blocks)
            check(bool(item.get("timing_includes_validation", False)) == has_validation,
                  f"{prefix}: validation timing flag differs from block work breakdown", errors)
            comparison = {"decision": decision, "selected_rows": selected_counts,
                          "packed_rows": packed, "video_rows": item["video_rows"], "audio_rows": item["audio_rows"],
                          "work": [{k: b[k] for k in WORK_FIELDS} for b in blocks]}
            if rank == 0:
                reference_records.append(comparison)
                result["step_decisions"].append({"step": step, "action": action,
                    "requested_video_refresh_ratio": decision.get("refresh_ratio"),
                    "actual_video_refresh_ratio": selection["actual_ratio"] if selection else (1.0 if action == "full" else 0.0),
                    "packed_refresh_ratio": selected_counts[0] / packed if selected_counts and packed else None,
                    "reason": decision.get("reason"), "risk": decision.get("risk")})
            elif step < len(reference_records):
                check(comparison == reference_records[step], f"{prefix}: decision/selection/counts differ from rank 0", errors)
            duration = item.get("forward_wall_seconds")
            check(positive(duration), f"{prefix}: invalid forward timer", errors)
            if positive(duration):
                times.append(duration)
            eligible &= bool(item.get("speed_measurement_eligible", False)) and not item.get("timing_includes_validation", False)
        rank_times.append(times)
        result["ranks"][str(rank)] = {"action_counts": dict(actions), "work": dict(totals),
            "dense_equivalent_rows_per_operation": dense_rows,
            "logical_row_fraction_vs_dense": {key: totals[key] / dense_rows if dense_rows else None for key in WORK_FIELDS},
            "forward_wall_seconds": math.fsum(times), "recorded_forward_steps": len(times)}
    complete_times = len(rank_times) == world_size and all(len(t) == expected_steps for t in rank_times)
    result["forward_wall_max_rank_sum_seconds"] = max(map(math.fsum, rank_times)) if complete_times else None
    result["forward_wall_sum_step_max_seconds"] = math.fsum(max(t[s] for t in rank_times) for s in range(expected_steps)) if complete_times else None
    result["passed"] = len(errors) == start_errors
    result["speed_measurement_eligible"] = eligible and result["passed"]
    result["refresh_masks_match_across_ranks"] = bool(result["passed"] and partial_seen and mask_hashes_present)
    return result


def probe_media(path, ffprobe):
    command = [ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)]
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def pcm(path, ffmpeg):
    command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-acodec", "pcm_f32le", "-f", "f32le", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    samples = array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def audio_metrics(baseline, cached):
    if len(baseline) != len(cached) or not baseline or len(baseline) % 2:
        raise ValueError("PCM samples must have equal nonzero length and contain complete stereo frames")
    def measure(a, b):
        n = len(a)
        ar = math.sqrt(math.fsum(x*x for x in a) / n)
        br = math.sqrt(math.fsum(x*x for x in b) / n)
        dr = math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b)) / n)
        am, bm = math.fsum(a) / n, math.fsum(b) / n
        aa, bb = math.fsum((x-am)**2 for x in a), math.fsum((x-bm)**2 for x in b)
        correlation = math.fsum((x-am)*(y-bm) for x, y in zip(a, b)) / math.sqrt(aa*bb) if aa and bb else None
        return {"baseline_rms": ar, "cached_rms": br, "difference_rms": dr,
                "difference_rms_over_baseline_rms": dr / ar if ar else None,
                "pearson_correlation": max(-1.0, min(1.0, correlation)) if correlation is not None else None}
    return {"sample_rate": 32000, "channels": 2, "samples_per_channel": len(baseline) // 2,
            "duration_seconds": len(baseline) / 64000, "pcm_format": "decoded float32 little-endian; float64 accumulation",
            "aggregate": measure(baseline, cached),
            "per_channel": [measure(baseline[c::2], cached[c::2]) for c in range(2)]}


def compare_media(baseline, cached, artifacts, errors):
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not check(ffmpeg and ffprobe, "ffmpeg and ffprobe are required for full media comparisons", errors):
        return {"available": False}
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    info = [probe_media(p, ffprobe) for p in (baseline, cached)]
    for label, data in zip(("baseline", "cached"), info):
        save_json(artifacts / f"{label}_ffprobe.json", data)
    videos = [next(s for s in data["streams"] if s["codec_type"] == "video") for data in info]
    audios = [next(s for s in data["streams"] if s["codec_type"] == "audio") for data in info]
    geometry = [{"width": v["width"], "height": v["height"], "frames": int(v["nb_read_frames"]),
                 "fps": str(Fraction(v["avg_frame_rate"])), "pixel_format": v["pix_fmt"]} for v in videos]
    result = {"available": True, "artifacts": str(artifacts), "video_metadata": geometry,
              "ffmpeg_version": subprocess.run([ffmpeg, "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0],
              "start_time_offsets": [{s["codec_type"]: s.get("start_time") for s in d["streams"]} for d in info]}
    if check(geometry[0] == geometry[1] and geometry[0]["frames"] > 0, "Video dimensions/frame count/frame rate/pixel format differ or are empty; no resizing/trimming allowed", errors):
        metrics = {}
        for kind in ("psnr", "ssim"):
            graph = f"[0:v:0]setpts=PTS-STARTPTS[b];[1:v:0]setpts=PTS-STARTPTS[c];[b][c]{kind}=stats_file={kind}.log:shortest=1:repeatlast=0"
            command = [ffmpeg, "-nostdin", "-v", "info", "-i", str(baseline), "-i", str(cached),
                       "-filter_complex", graph, "-an", "-f", "null", "-"]
            process = subprocess.run(command, cwd=artifacts, check=True, capture_output=True, text=True)
            (artifacts / f"ffmpeg_{kind}_stderr.txt").write_text(process.stderr, encoding="utf-8")
            frame_lines = (artifacts / f"{kind}.log").read_text().splitlines()
            counted = sum(bool(re.match(r"n:\d+\s", line)) for line in frame_lines)
            check(counted == geometry[0]["frames"], f"{kind}: compared frame count {counted} differs from decoded count", errors)
            pattern = r"average:([\d.eE+\-]+|inf)" if kind == "psnr" else r"All:([\d.eE+\-]+)"
            matches = re.findall(pattern, process.stderr)
            if not matches:
                raise ValueError(f"Cannot parse ffmpeg {kind} summary; inspect saved stderr")
            value = float(matches[-1])
            metrics[kind] = {"value": value if math.isfinite(value) else "infinity", "compared_frames": counted,
                             "unit": "dB" if kind == "psnr" else "unitless", "stats_file": str(artifacts / f"{kind}.log")}
        result["video"] = metrics
    if check(all(int(a["sample_rate"]) == 32000 and a["channels"] == 2 for a in audios), "Audio must be 32 kHz stereo; no resampling/downmixing allowed", errors):
        samples = [pcm(p, ffmpeg) for p in (baseline, cached)]
        if check(len(samples[0]) == len(samples[1]), "Decoded audio sample counts differ; no trimming allowed", errors):
            result["audio"] = audio_metrics(*samples)
    return result


def ratio(baseline, cached):
    return baseline / cached if positive(baseline) and positive(cached) else None


def compare(args):
    errors = []
    report = {"schema_version": 1, "method_limitations": LIMITATIONS, "errors": errors,
              "evidence_validation_passed": False, "quality_acceptance_test": False}
    try:
        base = load_run(args.baseline, args.baseline_run, errors)
        cached = load_run(args.cached, args.cached_run, errors)
        for label, run in (("baseline", base), ("cached", cached)):
            report[label] = {"root": str(run["root"]), "run_directory": str(run["folder"]), "request_id": run["job"],
                "method": run["identity"]["method"], "phase": run["completed"].get("phase"),
                "identity": run["identity"], "video_sha256": run["completed"]["video_sha256"]}
        gpu_sets = [tuple(int(v.strip()) for v in r["identity"]["gpus"].split(",")) for r in (base, cached)]
        matches = {"request_payload": base["payload"] == cached["payload"],
                   "seed": base["payload"]["seed"] == cached["payload"]["seed"],
                   "num_inference_steps": base["payload"]["num_inference_steps"] == cached["payload"]["num_inference_steps"],
                   "gpu_indices": gpu_sets[0] == gpu_sets[1] and len(set(gpu_sets[0])) == 4}
        report["matching"] = matches
        for field, equal in matches.items():
            check(equal, f"Baseline/cached {field} mismatch", errors)
        traces = {label: audit_trace(run, args.traces_root, label == "cached", errors)
                  for label, run in (("baseline", base), ("cached", cached))}
        report["traces"] = traces
        phase_match = base["completed"].get("phase") == cached["completed"].get("phase")
        runner_match = same_nonempty_hashes(base["identity"].get("runner_sha256"), cached["identity"].get("runner_sha256"))
        trace_configs = [traces[label].get("config", {}) for label in ("baseline", "cached")]
        source_match = same_nonempty_hashes(trace_configs[0].get("source_sha256"), trace_configs[1].get("source_sha256"))
        adapter_match = same_nonempty_hashes(trace_configs[0].get("adapter_sha256"), trace_configs[1].get("adapter_sha256"))
        observer_flags = [bool(config.get("measure_policy_baseline", False)) for config in trace_configs]
        observer_match = observer_flags[0] == observer_flags[1]
        speed_eligible = (all(t.get("speed_measurement_eligible", True) for t in traces.values())
                          and all(t.get("passed", False) for t in traces.values() if t["available"])
                          and traces["cached"].get("passed", False) and all(matches.values()))
        client = [r["completed"].get("client_observed_generation_seconds") for r in (base, cached)]
        forward = [traces[label].get("forward_wall_max_rank_sum_seconds") for label in ("baseline", "cached")]
        report["timing"] = {"phase_matches": phase_match, "runner_sha256_matches": runner_match,
            "source_sha256_matches": source_match, "adapter_sha256_matches": adapter_match,
            "speed_measurement_eligible": speed_eligible,
            "same_implementation_evidenced": runner_match and source_match and adapter_match,
            "same_instrumentation_evidenced": runner_match and source_match and adapter_match and observer_match,
            "baseline_policy_observer_enabled": observer_flags[0],
            "cached_policy_observer_enabled": observer_flags[1],
            "observer_note": "The policy-observer baseline always performs native full computation and additionally measures stack RMS and input references. Its elapsed time includes that observation overhead; this is not a measurement of a completely uninstrumented native service.",
            "client_wall": {"baseline_seconds": client[0], "cached_seconds": client[1],
                "baseline_over_cached_ratio": ratio(*client) if speed_eligible else None,
                "scope": "POST to completed polling status; excludes startup and transfer/decode"},
            "synchronized_forward_wall": {"baseline_seconds": forward[0], "cached_seconds": forward[1],
                "baseline_over_cached_ratio": ratio(*forward) if speed_eligible else None,
                "aggregation": "max of rank forward-time sums; never sum durations across TP ranks"}}
        if not phase_match or not runner_match or not source_match or not adapter_match or not observer_match:
            report["timing"]["interpretation"] = "Observed duration ratios only; phases/runtime/instrumentation are not fully matched. Do not claim controlled acceleration from this comparison."
        report["media"] = compare_media(base["video"], cached["video"], args.output.parent / (args.output.stem + "_media"), errors)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    report["evidence_validation_passed"] = not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "cached", "traces-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline-run", type=int, default=0)
    parser.add_argument("--cached-run", type=int, default=0)
    args = parser.parse_args()
    report = compare(args)
    save_json(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "evidence_validation_passed": report["evidence_validation_passed"],
                      "errors": report["errors"]}, ensure_ascii=False))
    return 0 if report["evidence_validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
