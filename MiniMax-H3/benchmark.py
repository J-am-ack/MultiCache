"""Run an offline H3 T2VA baseline through the local SGLang server."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from fractions import Fraction
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def request(base, suffix, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + suffix, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            body = response.read()
        return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error


def gpu_memory(gpus):
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    return {index.strip(): int(used.strip()) for index, used in
            (line.split(",") for line in output.splitlines()) if index.strip() in gpus}


def verify_video(path, requested_seconds):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
        "-of", "json", str(path)], text=True))
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    audio = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    # H3's released VAE decodes 17*n+5 frames, rounding the request up.
    expected_frames = 17 * math.ceil((24 * requested_seconds - 5) / 17) + 5
    if (video["width"], video["height"]) != (1344, 768):
        raise RuntimeError("Unexpected canvas for the fixed 768p / 16:9 request")
    if Fraction(video["avg_frame_rate"]) != 24 or int(video["nb_read_frames"]) != expected_frames:
        raise RuntimeError("Video frame rate/count does not match the H3 request")
    if abs(float(video["duration"]) - expected_frames / 24) > 1 / 24:
        raise RuntimeError("Video duration does not match its expected frame count")
    if audio["channels"] != 2 or int(audio["sample_rate"]) != 32000:
        raise RuntimeError("Expected native 32 kHz stereo audio")
    if abs(float(audio["duration"]) - expected_frames / 24) > 0.15:
        raise RuntimeError("Audio duration does not align with the video")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], check=True)
    return probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30126")
    parser.add_argument("--prompt-file", type=Path, required=True, help="One UTF-8 plain-text prompt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seconds", type=int, default=5, choices=range(4, 16))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument("--generation-timeout", type=int, default=3600)
    parser.add_argument("--method", default="native_baseline")
    parser.add_argument("--method-config", type=Path, help="Frozen cache config fingerprint for this run")
    args = parser.parse_args()
    if not os.environ.get("TMUX"):
        parser.error("Enter and verify tmux before generation")
    if urlsplit(args.url).hostname not in {"127.0.0.1", "localhost"}:
        parser.error("Only a local H3 service is supported; no hosted API calls")
    if args.steps < 2 or args.repeats < 1:
        parser.error("At least 2 steps and 1 repetition required")
    base = args.url.rstrip("/")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    guard = (root / "benchmark.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    semantic = args.prompt_file.read_text(encoding="utf-8").strip()
    if not semantic:
        parser.error("Prompt is empty")
    prompt = "integrated_multimodal_description: [Shot 1] " + semantic + "\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"
    payload = {"task": "t2va", "prompt": prompt, "conditions": [], "quality": "lossless",
               "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": args.seconds},
               "seed": args.seed, "num_inference_steps": args.steps}
    identity = {"payload": payload, "source_prompt_sha256": sha(args.prompt_file),
                "runner_sha256": sha(Path(__file__)), "url": base, "repeats": args.repeats,
                "gpus": args.gpus, "method": args.method,
                "method_config_sha256": sha(args.method_config) if args.method_config else None}
    identity_path = root / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise RuntimeError("Run identity changed; choose a new output directory")
    else:
        save(identity_path, identity)
    snapshot = root / "runner_snapshot.py"
    if snapshot.exists():
        if sha(snapshot) != identity["runner_sha256"]:
            raise RuntimeError("Saved runner snapshot changed")
    else:
        shutil.copyfile(Path(__file__), snapshot)
    (root / "semantic_prompt.txt").write_text(semantic + "\n", encoding="utf-8")
    (root / "h3_prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    deadline = time.monotonic() + args.ready_timeout
    while True:
        try:
            request(base, "/health")
            break
        except (urllib.error.URLError, TimeoutError, RuntimeError):
            if time.monotonic() > deadline:
                raise RuntimeError("H3 service did not become ready")
            time.sleep(5)
    print("H3 service ready", flush=True)
    records = []
    for repetition in range(args.repeats):
        folder = root / f"run_{repetition:02d}"
        folder.mkdir(exist_ok=True)
        output = folder / "video.mp4"
        completed = folder / "completed.json"
        if completed.exists():
            record = json.loads(completed.read_text())
            if sha(output) != record["video_sha256"]:
                raise RuntimeError("Completed output changed")
            records.append(record)
            continue
        job_path = folder / "job.json"
        resumed = job_path.exists()
        save(folder / "request.json", payload)
        start = time.monotonic()
        if resumed:
            job = json.loads(job_path.read_text())
        else:
            if (folder / "submission_started.json").exists():
                raise RuntimeError("A submission was attempted without a saved job ID; inspect server jobs before retrying to avoid duplicate generation")
            save(folder / "submission_started.json", {"utc": datetime.now(timezone.utc).isoformat()})
            job = request(base, "/v1/videos", payload)
            if not job.get("id"):
                raise RuntimeError(f"No job ID: {job}")
            save(job_path, job)
        identifier = job["id"]
        print(f"run={repetition} id={identifier} resumed={resumed}", flush=True)
        peaks = {}
        samples = 0
        failures = 0
        while True:
            try:
                status = request(base, "/v1/videos/" + identifier)
                failures = 0
            except (urllib.error.URLError, TimeoutError):
                failures += 1
                if failures > 5:
                    raise
                time.sleep(2)
                continue
            save(folder / "status.json", status)
            for index, used in gpu_memory(set(args.gpus.split(","))).items():
                peaks[index] = max(peaks.get(index, 0), used)
            samples += 1
            if status["status"] == "completed":
                break
            if status["status"] in {"failed", "cancelled", "canceled", "error"}:
                raise RuntimeError(f"H3 generation failed: {status}")
            if time.monotonic() - start > args.generation_timeout:
                raise RuntimeError(f"Generation timeout; job {identifier} retained for resume")
            time.sleep(1)
        elapsed = time.monotonic() - start
        partial = folder / "video.part.mp4"
        with urllib.request.urlopen(base + "/v1/videos/" + identifier + "/content", timeout=300) as source, partial.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        partial.replace(output)
        probe = verify_video(output, args.seconds)
        save(folder / "ffprobe.json", probe)
        record = {"repetition": repetition, "job_id": identifier,
                  "phase": "first_request" if repetition == 0 else "warm_repeat",
                  "resumed": resumed, "client_observed_generation_seconds": None if resumed else elapsed,
                  "timing_scope": "POST to completed status, includes polling; excludes model startup and output transfer/decode",
                  "sampled_gpu_peak_mib": None if resumed else peaks, "gpu_sample_count": samples,
                  "sampled_gpu_peak_mib_after_resume": peaks if resumed else None,
                  "memory_scope": ("Only the observed interval after resume; not a whole-run peak" if resumed else
                                   "nvidia-smi device memory at ~1-second intervals; not exact allocator peak"),
                  "video_path": str(output), "video_sha256": sha(output), "video_bytes": output.stat().st_size,
                  "full_audio_video_decode_passed": True, "completed_utc": datetime.now(timezone.utc).isoformat()}
        save(completed, record)
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    save(root / "results.json", {"method": identity["method"], "request": payload, "runs": records,
                                "comparison_note": "Method/config are recorded in identity.json. Compare only matched H3 requests and hardware; calibration replay timings are not acceleration measurements."})


if __name__ == "__main__":
    main()
