"""Build the frozen five-method H3 configurations against a compatible runtime."""
import argparse
import hashlib
import json
from pathlib import Path

from runtime_utils import check_sources, write_json

BASE = Path(__file__).resolve().parent
METHODS = {"baseline": "none", "sencache": "sencache_stack",
           "spatial_oracle": "spatial_stack_oracle",
           "hybrid_oracle": "hybrid_stack_oracle", "hybrid_pq": "hybrid_pq"}


def configuration(profile, method):
    profile = Path(profile).resolve()
    pinned = json.loads((BASE / "runtime.json").read_text())
    config = {key: pinned[key] for key in ("source_sha256", "required_world_size")}
    config.update(method=method, cache_storage="cuda", max_gpu_cache_gib=21,
                  block_shape=[1, 4, 4], refresh_ratio=.25,
                  selection_reference_policy="per_row", reuse_semantics="stack",
                  measure_policy_baseline=False,
                  sensitivity_profile_kind="sencache_source_video_joint_h3_v1",
                  sensitivity_profile=str(profile),
                  sensitivity_sha256=hashlib.sha256(profile.read_bytes()).hexdigest())
    config["adapter_sha256"] = {name: hashlib.sha256((BASE / "cache" / name).read_bytes()).hexdigest()
                               for name in ("h3_cache_hook.py", "partial_query.py", "policy.py", "official_policy.py")}
    config["runtime_utils_sha256"] = hashlib.sha256((BASE / "runtime_utils.py").read_bytes()).hexdigest()
    config["policy"] = dict(allow_experimental=True, reuse_threshold=.2, full_threshold=.8,
                          min_refresh_ratio=.25, sensitivity_multiplier=1.0,
                          warmup_steps=1, tail_steps=1,
                          max_consecutive_reuse=2, max_nonfull_steps=2)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="baseline")
    parser.add_argument("--profile", type=Path, default=BASE / "calibration/sensitivity_h3.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = configuration(args.profile, METHODS[args.method])
    check_sources(config)
    write_json(args.output.resolve(), config)


if __name__ == "__main__":
    main()
