"""SenCache policy for mean source-video J_x/J_t measurements on H3.

Use coefficients at the last FULL reference, as in the official algorithm.
The score is a predicted final-model-output RMS change, not residual-relative
error. Native modality clocks are parameterized by the calibrated scalar tau.
"""
from dataclasses import dataclass
import math

from policy import HybridPolicy, _nonnegative

PROFILE_KIND = "sencache_source_video_joint_h3_v1"


@dataclass(frozen=True)
class OfficialSensitivityProfile:
    entries: tuple
    input_numel: dict
    output_numel: int
    sample_ids: tuple
    observed_steps: tuple = tuple(range(49))
    signal_qualified: bool = True
    evidence_label: str = "eight_synthetic_source_videos_sencache_secants_not_a_certified_bound"

    @classmethod
    def from_summary(cls, data):
        if (data.get("profile_kind") != PROFILE_KIND or data.get("schema_version") != 1
                or data.get("complete_eight_video_table") is not True
                or data.get("validation_passed") is not True
                or data.get("cross_rank_consistent") is not True
                or data.get("sample_count") != 8
                or data.get("aggregation") != "arithmetic_mean_across_eight_calibration_videos_per_timestep"):
            raise ValueError("A validated eight-source-video mean sensitivity table is required")
        entries = data["steps"]
        if len(entries) != 49 or [e["step"] for e in entries] != list(range(49)):
            raise ValueError("The complete native 49-forward table is required")
        samples = data["sample_ids"]
        if len(samples) != 8 or len(set(samples)) != 8:
            raise ValueError("Calibration samples must be distinct")
        geometry = data["input_numel"]
        if set(geometry) != {"video", "audio"} or any(type(n) is not int or n <= 0 for n in geometry.values()):
            raise ValueError("Missing joint input geometry")
        count = data["output_numel"]
        if type(count) is not int or count <= 0:
            raise ValueError("Missing output geometry")
        for i, entry in enumerate(entries):
            if entry["sample_count"] != 8:
                raise ValueError("Every step must include all eight source clips")
            for key in ("J_x_norm", "J_t_norm", "tau", "video_time", "audio_time"):
                _nonnegative(entry[key], key)
            if not 0 <= entry["tau"] < 1 or (i and entry["tau"] <= entries[i-1]["tau"]):
                raise ValueError("Invalid scalar progress grid")
        return cls(tuple(dict(e) for e in entries), dict(geometry), count, tuple(samples))

    def validate_state(self, step, state):
        if not 0 <= step < 49:
            raise ValueError("Unsupported sampling grid")
        entry = self.entries[step]
        for kind in ("video", "audio"):
            if state[kind].numel() != self.input_numel[kind]:
                raise ValueError("Request latent geometry differs from the sensitivity calibration")
            clocks = state[kind + "_time"]
            if (clocks - entry[kind + "_time"]).abs().max().item() > 1e-6:
                raise ValueError("Request clock schedule differs from the sensitivity calibration")

    def to_dict(self):
        return {"profile_kind": PROFILE_KIND, "sample_ids": list(self.sample_ids),
                "input_numel": self.input_numel, "output_numel": self.output_numel,
                "evidence_label": self.evidence_label, "steps": list(self.entries)}


class OfficialHybridPolicy(HybridPolicy):
    def __init__(self, profile, config=None):
        super().__init__(profile, config)
        if self.config.reuse_threshold <= 0:
            raise ValueError("Official RMS tolerance must be positive")

    def decide(self, step, total_steps, deltas, residual_rms=None, *, cache_ready=True, reference_step=None):
        if total_steps != 49 or type(step) is not int or not 0 <= step < total_steps:
            raise ValueError("Official H3 table only supports the calibrated 49-forward grid")
        cfg = self.config
        result = {"action": "full", "refresh_ratio": 1.0, "risk": None, "reason": "",
                  "evidence_label": self.profile.evidence_label, "risk_units": "predicted_final_output_RMS_change",
                  "consecutive_reuse": self.consecutive_reuse, "nonfull_steps": self.nonfull_steps,
                  "reference_step": reference_step, "coefficient_step": reference_step,
                  "coefficient_lookup": "last_full_reference_step"}
        reason = ("experimental_policy_disabled" if not cfg.allow_experimental else
                  "cache_not_ready" if not cache_ready else
                  "warmup" if step < cfg.warmup_steps else
                  "tail" if step >= total_steps - cfg.tail_steps else
                  "consecutive_reuse_limit" if self.consecutive_reuse >= cfg.max_consecutive_reuse else
                  "nonfull_age_limit" if self.nonfull_steps >= cfg.max_nonfull_steps else "")
        if reason:
            result["reason"] = reason
            return result
        if type(reference_step) is not int or not 0 <= reference_step < step:
            raise ValueError("A prior full-computation reference is required")
        coefficient = self.profile.entries[reference_step]
        dx = math.sqrt(sum(self.profile.input_numel[kind] * _nonnegative(deltas[kind + "_latent"], kind) ** 2
                           for kind in ("video", "audio")))
        dt = self.profile.entries[step]["tau"] - coefficient["tau"]
        divisor = math.sqrt(self.profile.output_numel)
        contributions = {"latent": cfg.sensitivity_multiplier * coefficient["J_x_norm"] * dx / divisor,
                         "time": cfg.sensitivity_multiplier * coefficient["J_t_norm"] * dt / divisor}
        risk = sum(contributions.values())
        if not math.isfinite(risk):
            raise ValueError("Non-finite sensitivity risk")
        # SenCache paper: strict 0.01 tolerance during the first 20% of steps.
        early = step < math.ceil(0.2 * total_steps)
        reuse_threshold = min(cfg.reuse_threshold, 0.01) if early else cfg.reuse_threshold
        full_threshold = reuse_threshold * cfg.full_threshold / cfg.reuse_threshold
        result.update(risk=risk, contributions=contributions, input_delta_l2=dx, time_delta_tau=dt,
                      output_l2_to_rms_divisor=divisor, J_x_norm=coefficient["J_x_norm"], J_t_norm=coefficient["J_t_norm"],
                      effective_reuse_threshold=reuse_threshold, effective_full_threshold=full_threshold,
                      early_strict_tolerance=early)
        if risk < reuse_threshold:
            result.update(action="reuse", refresh_ratio=0.0, reason="below_reuse_threshold")
        elif cfg.allow_partial and risk < full_threshold:
            fraction = (risk - reuse_threshold) / (full_threshold - reuse_threshold)
            result.update(action="partial", refresh_ratio=cfg.min_refresh_ratio + fraction * (1-cfg.min_refresh_ratio),
                          reason="between_thresholds")
        else:
            result["reason"] = "full_threshold_or_partial_disabled"
        return result
