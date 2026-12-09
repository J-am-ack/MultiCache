"""Motion-adaptive threshold adjustment for SenCache."""

import torch


def compute_x0_prediction(
    z_t: torch.Tensor,
    velocity: torch.Tensor,
    t_val: float,
    num_train_timesteps: float = 1000.0,
) -> torch.Tensor:
    """Reconstruct the clean-latent prediction from the model velocity.

    Wan2.1 is a flow-matching model: the DiT output is the velocity v, and
    the predicted clean latent is x0 = z_t - sigma_t * v with
    sigma_t = t / num_train_timesteps. Computing motion on x0 rather than
    the noisy z_t keeps early-step motion estimates from being dominated
    by noise.

    Args:
        z_t: Noisy latent [C, T, H, W] (the conditional input of this step)
        velocity: Model output after unpatchify [C, T, H, W]
        t_val: Current timestep (timesteps run on [0, num_train_timesteps])
        num_train_timesteps: Timestep scale, 1000 for Wan2.1

    Returns:
        Predicted clean latent x0_pred [C, T, H, W]
    """
    sigma_t = float(t_val) / num_train_timesteps
    return z_t - sigma_t * velocity


def compute_global_motion(current_latent: torch.Tensor, previous_latent: torch.Tensor) -> float:
    """Compute global motion magnitude between two latent tensors.

    Used for step-to-step comparison when needed.

    Args:
        current_latent: Current latent tensor [C, T, H, W]
        previous_latent: Previous latent tensor [C, T, H, W], or None

    Returns:
        Scalar motion magnitude (mean absolute difference)
    """
    if previous_latent is None:
        return 0.0
    motion_map = (current_latent - previous_latent).abs().mean(dim=0)  # [T, H, W]
    return motion_map.mean().item()


def compute_motion_maps_from_x0(
    x0_pred: torch.Tensor,
    eps: float = 1e-8,
    max_clip: float = 10.0,
):
    """Return (diff_map, base_map, motion_map) for one x0 prediction.

    Kept separate from compute_motion_map_from_x0 so calibration scripts can
    compare alternative normalizations (per-position vs global) offline.
    """
    if x0_pred.shape[1] < 2:
        zero = torch.zeros(1, *x0_pred.shape[2:],
                           device=x0_pred.device, dtype=torch.float32)
        return zero, zero, zero
    x = x0_pred.detach().float()
    cur = x[:, 1:]                      # [C, T-1, H, W]
    prev = x[:, :-1]                    # [C, T-1, H, W]
    diff = (cur - prev).abs().mean(dim=0)      # [T-1, H, W]
    base = prev.abs().mean(dim=0) + eps        # [T-1, H, W]
    motion = (diff / base).clamp(max=max_clip)
    return diff, base, motion


def compute_motion_map_from_x0(
    x0_pred: torch.Tensor,
    eps: float = 1e-8,
    max_clip: float = 10.0,
) -> torch.Tensor:
    """Per-position relative motion map, following MotionCache.

    MotionCache defines the motion of a frame as the inter-frame difference
    normalized by the previous frame's content magnitude, so the measure is
    contrast/scale invariant and a static-but-textured region contributes
    ~0 instead of dominating:

        diff[(t-1, h, w)] = mean_C |x[t, h, w] - x[t-1, h, w]|
        base[(t-1, h, w)] = mean_C |x[t-1, h, w]| + eps
        map = diff / base

    (Equivalent to `_compute_weights_from_frame_diff` in MotionCache's
    transformer_motion.py, before its per-frame token-weight normalization.)

    Args:
        x0_pred: Predicted clean latent [C, T, H, W], T >= 2
        eps: Stabilizer for near-zero content magnitude
        max_clip: Upper clip so a near-black region cannot explode the map

    Returns:
        Relative motion map [T-1, H, W], non-negative.
    """
    return compute_motion_maps_from_x0(x0_pred, eps=eps, max_clip=max_clip)[2]


def aggregate_motion_map(
    motion_map: torch.Tensor,
    agg: str = "mean",
    q: float = 0.95,
    diff_map: torch.Tensor = None,
    base_map: torch.Tensor = None,
    eps: float = 1e-8,
) -> float:
    """Reduce a motion map (or raw diff/base maps) to a scalar motion level.

    Aggregations:
        "mean"   spatial mean of the per-position relative map
        "max"    spatial max of the relative map
        "pXX"    quantile (XX in percent) of the relative map
        "topXX"  mean of the largest XX% entries of the ABSOLUTE diff map,
                 divided by the frame's mean base — this is the only mode
                 that keeps localized motion (a small fast car, a moving
                 face) from being diluted by a large static background,
                 while still being scale-invariant across videos.

    Args:
        motion_map: [T-1, H, W] relative map (diff / base)
        agg: aggregation mode as above
        q: Quantile used for the legacy "quantile" mode
        diff_map, base_map: required for "topXX"
        eps: Stabilizer for the denominator of "topXX"

    Returns:
        Scalar motion level.
    """
    flat = motion_map.flatten()
    if agg == "mean":
        return flat.mean().item()
    if agg == "max":
        return flat.max().item()
    if agg.startswith("p"):
        return torch.quantile(flat, float(agg[1:]) / 100.0).item()
    if agg == "quantile":
        return torch.quantile(flat, q).item()
    if agg.startswith("top"):
        if diff_map is None or base_map is None:
            raise ValueError("'topXX' aggregation requires diff_map and base_map")
        frac = float(agg[3:]) / 100.0 if len(agg) > 3 else 0.01
        d = diff_map.flatten()
        k = max(1, int(frac * d.numel()))
        top = torch.topk(d, k).values.mean()
        return (top / (base_map.mean() + eps)).item()
    raise ValueError(f"unknown motion aggregation: {agg}")


def compute_motion_level(
    x0_pred: torch.Tensor,
    agg: str = "mean",
    q: float = 0.95,
    eps: float = 1e-8,
) -> float:
    """Video-level motion level from the MotionCache motion map.

    Args:
        x0_pred: Predicted clean latent [C, T, H, W]
        agg: "mean" (spatial mean of the relative motion map), or "pXX"
             (q-quantile over positions and frame pairs, for localized motion)
        q: Quantile used when agg is the legacy "quantile" mode
        eps: Passed to compute_motion_map_from_x0

    Returns:
        Scalar motion level (relative units, ~0 for static video).
    """
    return aggregate_motion_map(compute_motion_map_from_x0(x0_pred, eps=eps),
                                agg=agg, q=q)


def compute_temporal_motion(x0_pred: torch.Tensor) -> float:
    """Compute video motion from the temporal axis of a single x0 prediction.

    Measures frame-to-frame variation along the T dimension of x0_pred.
    This reflects actual video motion content rather than the denoising
    trajectory, so it works from the first step and is not affected by
    denoising noise between consecutive steps.

    Args:
        x0_pred: Predicted clean latent [C, T, H, W], T >= 2

    Returns:
        Scalar temporal motion magnitude
    """
    if x0_pred.shape[1] < 2:
        return 0.0
    # diff along T: [C, T-1, H, W]
    frame_diff = x0_pred.diff(dim=1).abs()
    return frame_diff.mean().item()


def compute_motion_map(x0_pred: torch.Tensor) -> torch.Tensor:
    """Compute a spatial-temporal motion map from x0_pred.

    Motion is measured as mean absolute frame-to-frame difference along T,
    then normalized so the mean weight equals 1 and the range is clamped
    to [0.5, 2.0] to avoid extreme suppression or boosting.

    Args:
        x0_pred: Predicted clean latent [C, T, H, W]

    Returns:
        Motion weight map [T-1, H, W] with mean ≈ 1.0, or ones [1, H, W]
        if T < 2.
    """
    if x0_pred.shape[1] < 2:
        return torch.ones(1, *x0_pred.shape[2:], device=x0_pred.device,
                          dtype=x0_pred.dtype)
    # [C, T-1, H, W] → mean over C → [T-1, H, W]
    motion = x0_pred.diff(dim=1).abs().mean(dim=0).float()
    # relative normalisation: each position relative to scene mean
    relative = (motion + 1e-6) / (motion.mean() + 1e-6)
    bounded = relative.clamp(0.5, 2.0)
    # re-normalise so mean == 1 (preserves total budget when used as weights)
    return bounded / bounded.mean()


def pool_motion_to_tokens(
    motion_map: torch.Tensor,
    token_grid: tuple,
) -> torch.Tensor:
    """Pool a spatial-temporal motion map to the DiT token grid.

    Args:
        motion_map: [T_m, H, W] motion weights (from compute_motion_map)
        token_grid: (grid_t, grid_h, grid_w) target token grid shape

    Returns:
        Token-level motion weights [grid_t, grid_h, grid_w]
    """
    grid_t, grid_h, grid_w = token_grid
    pooled = torch.nn.functional.adaptive_avg_pool3d(
        motion_map[None, None], (grid_t, grid_h, grid_w)
    )[0, 0]
    return pooled


def update_motion_statistics(
    motion_history: list,
    current_motion: float,
    window_size: int = 5
) -> float:
    """Update motion history and compute exponential moving average.

    Args:
        motion_history: List of recent motion values
        current_motion: Current motion magnitude
        window_size: Number of recent samples to consider

    Returns:
        Smoothed global motion mean
    """
    motion_history.append(current_motion)

    if len(motion_history) <= window_size:
        # Simple average for initial samples
        return sum(motion_history) / len(motion_history)

    # Exponential moving average with more weight on recent samples
    recent = motion_history[-window_size:]
    weights = torch.linspace(0.1, 0.4, window_size)
    weights = weights / weights.sum()
    weighted_mean = sum(w * m for w, m in zip(weights.tolist(), recent))
    return weighted_mean


def adjust_threshold_with_motion(
    base_threshold: float,
    global_motion_mean: float,
    motion_alpha: float,
    motion_decay: float,
    step_progress: float
) -> float:
    """Adjust sensitivity threshold based on motion statistics.

    High motion scenes get lower thresholds (more refreshes).
    Motion influence decays over denoising steps (early steps matter more).

    Args:
        base_threshold: Base SenCache threshold
        global_motion_mean: Current global motion magnitude
        motion_alpha: Motion sensitivity factor (higher = more impact)
        motion_decay: Exponential decay rate over timesteps
        step_progress: Normalized denoising progress [0, 1]

    Returns:
        Adjusted threshold
    """
    # Temporal decay: motion matters more in early/mid denoising
    decay_factor = (1.0 - step_progress) ** motion_decay

    # Motion factor: higher motion -> lower multiplier -> lower threshold
    motion_factor = 1.0 / (1.0 + motion_alpha * global_motion_mean * decay_factor)

    return base_threshold * motion_factor


def motion_threshold_factor(
    global_motion_mean: float,
    motion_ref: float,
    motion_alpha: float,
    motion_decay: float,
    step_progress: float,
    ramp_start: float = 0.3,
    ramp_end: float = 0.5,
    min_factor: float = 0.5,
    max_factor: float = 2.0,
) -> float:
    """Bidirectional threshold multiplier.

        ramp   = clamp((progress - ramp_start) / (ramp_end - ramp_start), 0, 1)
        factor = (motion_ref / motion) ** (alpha * ramp * (1 - progress) ** decay)

    motion > motion_ref -> factor < 1 (tighter threshold, more refreshes)
    motion < motion_ref -> factor > 1 (looser threshold, more skips)

    The ramp exists because the x0-based motion estimate is unreliable early:
    at low t the predicted clean latent is blurry, inter-frame differences
    are dominated by blur rather than by content motion, and a genuinely fast
    video can measure *below* a static one. Acting on it there would invert
    the intended ordering, so modulation starts only once the estimate has
    settled. `decay` further shapes the late-stage strength; the sensible
    default is 0 so the effect does not fade exactly where motion becomes
    informative.
    """
    if global_motion_mean <= 0.0 or motion_ref <= 0.0:
        return 1.0
    span = max(ramp_end - ramp_start, 1e-6)
    ramp = min(1.0, max(0.0, (step_progress - ramp_start) / span))
    strength = motion_alpha * ramp * (1.0 - step_progress) ** motion_decay
    factor = (motion_ref / global_motion_mean) ** strength
    return max(min_factor, min(max_factor, factor))


def log_motion_statistics(motion_history: list) -> dict:
    """Compute summary statistics for logging.

    Args:
        motion_history: List of motion values from the generation

    Returns:
        Dictionary with avg, max, min, and sample count
    """
    if not motion_history:
        return {
            'avg_motion': 0.0,
            'max_motion': 0.0,
            'min_motion': 0.0,
            'samples': 0
        }

    return {
        'avg_motion': sum(motion_history) / len(motion_history),
        'max_motion': max(motion_history),
        'min_motion': min(motion_history),
        'samples': len(motion_history)
    }
