"""Read-only, offline structural checks for the existing H3 FL2VA checkpoint."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import subprocess
import sys
from datetime import datetime, timezone


def inspect_tensor_file(path):
    size = path.stat().st_size
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        length = struct.unpack("<Q", length_bytes)[0]
        if not 2 <= length <= min(64 * 1024 * 1024, size - 8):
            raise ValueError(f"Invalid safetensors header: {path}")
        header_bytes = handle.read(length)
    header = json.loads(header_bytes)
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    spans = sorted((v["data_offsets"][0], v["data_offsets"][1]) for v in entries.values())
    end = 0
    for start, stop in spans:
        if start != end or stop < start:
            raise ValueError(f"Invalid tensor offsets in {path}")
        end = stop
    if end + length + 8 != size:
        raise ValueError(f"Incomplete tensor data in {path}")
    return {
        "bytes": size, "tensors": len(entries),
        "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
    }, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.model_path.resolve()
    partition = root / "FL2VA"
    required = ["model_index.json", "transformer/config.json", "text_encoder/config.json",
                "text_encoder/tokenizer_config.json", "text_encoder/tokenizer.json",
                "processor/preprocessor_config.json", "tokenizer/tokenizer_config.json",
                "audio_vae/config.json", "audio_vae/model.safetensors",
                "video_vae/config.json", "video_vae/source/model.safetensors"]
    for name in required:
        if not (partition / name).is_file():
            raise FileNotFoundError(partition / name)
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "model_path": str(root),
              "partition": "FL2VA", "purpose": "t2va baseline", "passed": False,
              "validation": "Shard existence, JSON indexes, safetensors headers and exact byte lengths; not full file checksums.",
              "downloads": 0, "files": {}, "packages": {}}
    inspected = {}
    for component in ("transformer", "text_encoder"):
        index_path = partition / component / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        mapping = index["weight_map"]
        for filename in sorted(set(mapping.values())):
            path = partition / component / filename
            if not path.resolve().is_relative_to(partition.resolve()):
                raise ValueError(f"Shard path escapes checkpoint: {filename}")
            info, entries = inspect_tensor_file(path)
            report["files"][str(path.relative_to(root))] = info
            inspected[filename] = entries
        for key, filename in mapping.items():
            if key not in inspected[filename]:
                raise ValueError(f"Missing tensor {key} in {filename}")
    for name in ("audio_vae/model.safetensors", "video_vae/source/model.safetensors"):
        info, _ = inspect_tensor_file(partition / name)
        report["files"]["FL2VA/" + name] = info
    report["weight_bytes"] = sum(row["bytes"] for row in report["files"].values())
    for package in ("torch", "sglang", "transformers", "diffusers", "safetensors", "huggingface_hub"):
        report["packages"][package] = importlib.metadata.version(package)
    report["python"] = sys.executable
    report["gpu_status"] = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
        "--format=csv"], text=True).strip()
    report["passed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
