"""Freeze a source-video calibration run against the installed H3 sources."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--encoded-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    source_validation = args.manifest.parent / "source_validation.json"
    receipt = json.loads(source_validation.read_text())
    if receipt.get("passed") is not True or receipt.get("manifest_sha256") != sha(args.manifest):
        raise RuntimeError("Source videos have not passed the native/no-cache provenance audit")
    base = Path(importlib.util.find_spec("sglang").origin).parent / "multimodal_gen"
    relative = [
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/visual_encoding.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/audio_encoding.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/keyframe_encoding.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/latent_preparation.py",
        "runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/timestep_preparation.py",
        "runtime/models/dits/minimax_h3.py",
        "runtime/models/vaes/minimax_h3.py",
    ]
    here = Path(__file__).parent
    config = {
        "schema_version": 1, "protocol": "sencache_source_video_joint_h3_v1",
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest),
        "source_validation": str(source_validation.resolve()), "source_validation_sha256": sha(source_validation),
        "output_root": str(args.output_root.resolve()), "encoded_root": str(args.encoded_root.resolve()),
        "steps": list(range(49)),
        "null_repeat_steps": [0, 24, 48], "noise_seed": 2026120400,
        "native_sources": {str(base / name): sha(base / name) for name in relative},
        "adapter_sources": {str(here / name): sha(here / name) for name in
                            ("official_math.py", "official_video_hook.py", "boot/sitecustomize.py")},
        "aggregation": "arithmetic_mean_across_eight_calibration_videos_per_timestep",
        "data_kind": "synthetic_native_h3_completed_videos_reencoded_by_vae",
        "upstream_original_mixkit_samples": False,
        "source_pipeline": "completed_media -> VAE encode -> independently noised source states",
        "latent_probe": "native H3 solver update; reevaluate changed latent at unchanged current time",
        "time_probe": "unchanged noised latent; reevaluate both native clocks at next unwarped progress",
        "output": "concatenated native final video/audio velocity predictions",
        "time_coordinate": "tau = 1 - native unwarped base sigma; t_video/audio are their native warp functions",
        "model_weights_changed": False,
        "model_configuration_sources": {str(path): sha(path) for path in sorted(args.model_path.rglob("*.json"))},
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / "config.json"
    data = json.dumps(config, indent=2) + "\n"
    if target.exists() and target.read_text() != data:
        raise RuntimeError("Frozen run configuration differs; choose a new output root")
    if not target.exists():
        target.write_text(data)
    snapshot = args.output_root / "adapter_snapshot"
    snapshot.mkdir(exist_ok=True)
    for source in config["adapter_sources"]:
        path = Path(source)
        dest = snapshot / ("boot_sitecustomize.py" if path.parent.name == "boot" else path.name)
        if dest.exists() and dest.read_bytes() != path.read_bytes():
            raise RuntimeError("Existing adapter snapshot differs")
        if not dest.exists():
            dest.write_bytes(path.read_bytes())
    print(target)


if __name__ == "__main__":
    main()
