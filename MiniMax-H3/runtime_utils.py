"""Shared source integrity, atomic JSON and packed-position helpers."""
import hashlib
import importlib.util
import json
from pathlib import Path

TARGET = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_sources(config):
    helper = config.get("runtime_utils_sha256")
    if helper and hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != helper:
        raise RuntimeError("Shared H3 runtime helpers changed")
    for name, expected in config["source_sha256"].items():
        root_name, *parts = name.split(".")
        spec = importlib.util.find_spec(root_name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"Required runtime package is not installed: {root_name}")
        source = Path(spec.origin).parent.joinpath(*parts).with_suffix(".py")
        if not source.is_file():
            raise RuntimeError(f"Required H3 runtime module is missing: {name}")
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"H3 calibration source changed: {name}; review the adapter before use")


def position_ids(value):
    """Read native H3 ``{'position_ids': Tensor}`` or a bare tensor as 1-D IDs.

    The returned view and any original dictionary are read-only to callers.
    """
    import torch
    if isinstance(value, dict):
        if "position_ids" not in value:
            raise ValueError("Position dictionary is missing position_ids")
        value = value["position_ids"]
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.int32, torch.int64):
        raise ValueError("Row positions must be an integer tensor")
    return value.reshape(-1)
