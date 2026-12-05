"""Cache policy configuration, state and spatial block selection."""
from dataclasses import dataclass
import math

def _nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value

@dataclass(frozen=True)
class PolicyConfig:
    allow_experimental: bool = False
    allow_partial: bool = True
    reuse_threshold: float = 0.01
    full_threshold: float = 0.03
    min_refresh_ratio: float = 0.25
    sensitivity_multiplier: float = 2.0
    warmup_steps: int = 5
    tail_steps: int = 3
    max_consecutive_reuse: int = 1
    max_nonfull_steps: int = 2
    residual_rms_floor: float = 1e-6

    def __post_init__(self):
        for name in ("reuse_threshold", "full_threshold", "min_refresh_ratio", "sensitivity_multiplier", "residual_rms_floor"):
            _nonnegative(getattr(self, name), name)
        if not 0 <= self.reuse_threshold < self.full_threshold:
            raise ValueError("Thresholds must satisfy 0 <= reuse < full")
        if not 0 < self.min_refresh_ratio <= 1 or self.sensitivity_multiplier < 1 or self.residual_rms_floor <= 0:
            raise ValueError("Invalid refresh ratio, sensitivity multiplier or RMS floor")
        for name in ("warmup_steps", "tail_steps", "max_consecutive_reuse", "max_nonfull_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

class HybridPolicy:
    """Per-request counters shared by sensitivity-driven policies."""
    def __init__(self, profile, config=None):
        self.profile = profile
        self.config = config or PolicyConfig()
        self.reset()

    def reset(self):
        self.consecutive_reuse = 0
        self.nonfull_steps = 0

    def commit(self, action):
        if action == "full":
            self.reset()
        elif action in ("reuse", "partial"):
            self.nonfull_steps += 1
            self.consecutive_reuse = self.consecutive_reuse + 1 if action == "reuse" else 0
        else:
            raise ValueError(f"Unknown executed action: {action}")

def select_video_blocks(current_rows, cached_rows, grid_shape, block_shape, refresh_ratio):
    """Select whole blocks in a verified contiguous [T,H,W] video token grid.

    Inputs are [N,C] target video rows, *not* the packed multimodal sequence.
    Returned mask is bool[N]. Ranking uses actual latent-change MSE; stable ties
    prefer lower block IDs. The caller validates the model's token/grid mapping.
    """
    import torch
    import torch.nn.functional as functional
    for shape in (grid_shape, block_shape):
        if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError("Grid/block shapes must contain three positive integers")
    ratio = _nonnegative(refresh_ratio, "refresh_ratio")
    if ratio > 1:
        raise ValueError("refresh_ratio must be <= 1")
    if current_rows.ndim != 2 or current_rows.shape != cached_rows.shape or current_rows.device != cached_rows.device:
        raise ValueError("Current and cached rows must share [N,C] shape and device")
    if current_rows.shape[0] != math.prod(grid_shape) or current_rows.shape[1] == 0:
        raise ValueError("Video row count does not match the supplied token grid")
    delta = (current_rows.float() - cached_rows.float()).square().mean(-1).reshape(grid_shape)
    if not torch.isfinite(delta).all().item():
        raise ValueError("Latent-change scores must be finite")
    padding = tuple(v for g, b in zip(reversed(grid_shape), reversed(block_shape)) for v in (0, (-g) % b))
    padded = functional.pad(delta, padding)
    valid = functional.pad(torch.ones_like(delta), padding)
    pool = dict(kernel_size=block_shape, stride=block_shape, divisor_override=1)
    counts = functional.avg_pool3d(valid[None, None], **pool)[0, 0].flatten()
    scores = functional.avg_pool3d(padded[None, None], **pool)[0, 0].flatten() / counts
    order = torch.argsort(scores, descending=True, stable=True)
    budget = math.ceil(delta.numel() * ratio)
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    if budget:
        number = min(int((counts[order].cumsum(0) < budget).sum().item()) + 1, scores.numel())
        chosen[order[:number]] = True
    block_grid = tuple(math.ceil(g / b) for g, b in zip(grid_shape, block_shape))
    mask = chosen.reshape(block_grid)
    for dim, width in enumerate(block_shape):
        mask = mask.repeat_interleave(width, dim)
    mask = mask[:grid_shape[0], :grid_shape[1], :grid_shape[2]].reshape(-1)
    actual = int(mask.sum().item())
    return mask, {"requested_ratio": ratio, "actual_ratio": actual / delta.numel(),
                  "requested_token_budget": budget, "selected_tokens": actual,
                  "selected_blocks": int(chosen.sum().item()), "total_blocks": chosen.numel(),
                  "score": "mean squared latent change per whole video token block",
                  "execution_note": "Selection alone does not reduce computation; backend determines execution."}

def select_video_blocks_by_coordinates(current_rows, cached_rows, coordinates, block_shape, refresh_ratio):
    """Select blocks using H3 target-row (t,h,w) coordinates, preserving row order.

    The native coordinates can be scaled/fractional. Blocks span adjacent sorted
    coordinate values rather than integer coordinate units. A complete Cartesian
    target grid is required; duplicated/missing/mixed-reference rows are rejected.
    """
    import torch
    if coordinates.ndim != 2 or coordinates.shape != (current_rows.shape[0], 3):
        raise ValueError("Coordinates must have shape [N,3] in (t,h,w) order")
    if not coordinates.numel() or not torch.isfinite(coordinates).all().item():
        raise ValueError("Coordinates must be nonempty and finite")
    coordinate_values, indices = zip(*(torch.unique(coordinates[:, axis], sorted=True, return_inverse=True) for axis in range(3)))
    grid = tuple(values.numel() for values in coordinate_values)
    if math.prod(grid) != current_rows.shape[0]:
        raise ValueError("Target coordinates do not form a complete Cartesian grid")
    linear = (indices[0] * grid[1] + indices[1]) * grid[2] + indices[2]
    if linear.unique().numel() != linear.numel():
        raise ValueError("Duplicated video coordinates")
    order = torch.argsort(linear, stable=True).to(current_rows.device)
    ordered_mask, metadata = select_video_blocks(
        current_rows.index_select(0, order), cached_rows.index_select(0, order),
        grid, block_shape, refresh_ratio)
    mask = torch.empty_like(ordered_mask)
    mask.index_copy_(0, order, ordered_mask)
    metadata.update(grid_shape=list(grid), coordinate_axes=["t", "h", "w"],
                    mapping="adjacent sorted coordinate values; mask returned in original target-row order")
    return mask, metadata
