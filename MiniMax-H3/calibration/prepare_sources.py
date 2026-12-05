"""Create a frozen synthetic video calibration set and disjoint validation set.

All clips use the same native
lossless H3 settings through the existing resumable benchmark runner. This does
not collect sensitivities: completed media will subsequently be decoded,
re-encoded and noised following the official SenCache data protocol.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpus", default=os.environ.get("H3_GPUS", "0,1,2,3"))
    parser.add_argument("--url", default="http://127.0.0.1:30126")
    args = parser.parse_args()
    if not os.environ.get("TMUX"):
        parser.error("Enter and verify tmux before generating source videos")
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / "sources.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec_path = Path(__file__).with_name("spec.json")
    spec = json.loads(spec_path.read_text())
    frozen = args.root / "spec.json"
    if frozen.exists() and frozen.read_bytes() != spec_path.read_bytes():
        raise RuntimeError("Dataset specification changed; use a new output directory")
    if not frozen.exists():
        frozen.write_bytes(spec_path.read_bytes())
    fingerprint = sha(args.config)
    if json.loads(args.config.read_text())["method"] != "none":
        raise RuntimeError("Source generation requires the uncached method")
    entries = []
    for sample in spec["samples"]:
        if sha(args.config) != fingerprint:
            raise RuntimeError("Server cache configuration changed during source generation")
        print("SOURCE_START " + sample["id"], flush=True)
        folder = args.root / sample["id"]
        folder.mkdir(exist_ok=True)
        prompt = folder / "prompt.txt"
        prompt.write_text(sample["prompt"] + "\n")
        generation = folder / "generation"
        subprocess.run([
            sys.executable, str(args.project / "benchmark.py"),
            "--url", args.url, "--prompt-file", str(prompt),
            "--output-dir", str(generation), "--seed", str(sample["seed"]),
            "--steps", "50", "--seconds", "5", "--repeats", "1",
            "--gpus", args.gpus, "--method", "none",
            "--method-config", str(args.config),
        ], check=True)
        identity = json.loads((generation / "identity.json").read_text())
        completed = json.loads((generation / "run_00/completed.json").read_text())
        media = generation / "run_00/video.mp4"
        if identity["method"] != "none" or identity["payload"]["seed"] != sample["seed"]:
            raise RuntimeError("Source is not the specified native baseline")
        if not completed["full_audio_video_decode_passed"] or sha(media) != completed["video_sha256"]:
            raise RuntimeError("Source media failed integrity validation")
        if completed["video_sha256"] in {entry["media_sha256"] for entry in entries}:
            raise RuntimeError("Duplicate media cannot count as another calibration sample")
        entries.append({
            "id": sample["id"], "split": sample["split"],
            "media_path": str(media.resolve()), "media_sha256": completed["video_sha256"],
            "generation_identity": str((generation / "identity.json").resolve()),
            "generation_request_id": completed["job_id"], "request": identity["payload"],
            "source_kind": "native_h3_generated_media", "source_cache_method": "none",
        })
        save(args.root / "manifest.partial.json", {"schema_version": 1, "provenance": spec["provenance"], "samples": entries})
        print("SOURCE_COMPLETE " + sample["id"], flush=True)
    if len([e for e in entries if e["split"] == "calibration"]) != 8:
        raise RuntimeError("Expected eight distinct calibration clips")
    save(args.root / "manifest.json", {"schema_version": 1, "provenance": spec["provenance"],
         "spec_sha256": sha(frozen), "samples": entries,
         "calibration_count": 8, "validation_count": 2,
         "split_rule": "Disjoint semantic prompts and seeds; validation clips are excluded from sensitivity fitting."})
    print("SOURCE_DATASET_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
