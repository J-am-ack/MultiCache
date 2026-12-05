"""Audit completed source media and real native/no-cache TP4 traces."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "cache"))
    from compare_results import audit_trace, load_run
    data = args.manifest.read_bytes()
    manifest = json.loads(data)
    errors, receipts = [], []
    samples = manifest["samples"]
    if (len(samples) != 10 or len({s["media_sha256"] for s in samples}) != 10
            or sum(s["split"] == "calibration" for s in samples) != 8
            or sum(s["split"] == "validation" for s in samples) != 2):
        errors.append("Expected eight calibration and two disjoint validation clips")
    cal = [s for s in samples if s["split"] == "calibration"]
    val = [s for s in samples if s["split"] == "validation"]
    for key in ("prompt", "seed"):
        if {s["request"][key] for s in cal} & {s["request"][key] for s in val}:
            errors.append("Calibration/validation overlap: " + key)
    for sample in samples:
        generation = Path(sample["generation_identity"]).parent
        run = load_run(generation, 0, errors)
        trace = audit_trace(run, args.traces, True, errors)
        if (run["identity"]["method"] != "none" or trace.get("config", {}).get("method") != "none"
                or run["payload"] != sample["request"]
                or run["completed"]["video_sha256"] != sample["media_sha256"]):
            errors.append(sample["id"] + ": source is not the frozen uncached generation")
        for rank in range(4):
            if trace.get("ranks", {}).get(str(rank), {}).get("action_counts") != {"full": 49}:
                errors.append(f"{sample['id']}: rank {rank} did not execute 49 full steps")
        receipts.append({"id": sample["id"], "split": sample["split"], "job_id": run["job"],
                         "media_sha256": sample["media_sha256"], "trace_passed": trace["passed"],
                         "actual_method": trace.get("config", {}).get("method"),
                         "native_sources": trace.get("config", {}).get("source_sha256"),
                         "full_steps_by_rank": {str(rank): trace.get("ranks", {}).get(str(rank), {}).get("action_counts", {}).get("full", 0)
                                                for rank in range(4)}})
    report = {"passed": not errors, "errors": errors, "manifest_sha256": hashlib.sha256(data).hexdigest(),
              "calibration_count": len(cal), "validation_count": len(val), "sources": receipts}
    (args.manifest.parent / "source_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "errors", "calibration_count", "validation_count")}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
