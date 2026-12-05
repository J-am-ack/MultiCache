"""Run frozen source-video calibration requests inside an existing tmux session."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpus", default=os.environ.get("H3_GPUS", "0,1,2,3"))
    parser.add_argument("--url", default="http://127.0.0.1:30127")
    parser.add_argument("--sample", help="Resume one named calibration sample")
    parser.add_argument("--attempt", default="attempt_00", help="New request directory after a failed server; measured steps resume by identity")
    args = parser.parse_args()
    if not os.environ.get("TMUX"):
        parser.error("Enter and verify tmux before calibration")
    if not args.attempt.replace("_", "").isalnum():
        parser.error("Invalid attempt label")
    config = json.loads(args.config.read_text())
    root = Path(config["output_root"])
    lock = (root / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = Path(config["manifest"])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise RuntimeError("Frozen manifest changed")
    samples = [s for s in json.loads(manifest.read_text())["samples"] if s["split"] == "calibration"]
    if args.sample:
        samples = [s for s in samples if s["id"] == args.sample]
        if len(samples) != 1:
            raise RuntimeError("Requested sample is not in the calibration split")
    for sample in samples:
        records = root / "records" / sample["id"]
        if all((records / f"rank_{rank}" / f"step_{step:04d}.json").exists()
               for rank in range(4) for step in config["steps"]):
            print("CALIBRATION_RECORDS_ALREADY_PRESENT " + sample["id"], flush=True)
            continue
        prompt = Path(sample["generation_identity"]).parent / "semantic_prompt.txt"
        print("CALIBRATION_SAMPLE_START " + sample["id"], flush=True)
        subprocess.run([
            sys.executable, str(args.project / "benchmark.py"), "--url", args.url,
            "--prompt-file", str(prompt), "--output-dir", str(root / "requests" / sample["id"] / args.attempt),
            "--seed", str(sample["request"]["seed"]), "--steps", "50", "--seconds", "5",
            "--repeats", "1", "--gpus", args.gpus, "--generation-timeout", "14400",
            "--method", config["protocol"], "--method-config", str(args.config),
        ], check=True)
        print("CALIBRATION_SAMPLE_COMPLETE " + sample["id"], flush=True)
    print("CALIBRATION_REQUESTS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
