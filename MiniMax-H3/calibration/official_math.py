"""SenCache secants, with H3's joint audiovisual state and native clock path.

F(x, tau) = H3(x_video, x_audio, t_video(tau), t_audio(tau), text).
tau is the UNWARPED scalar progress used to construct H3's two native schedules.
The published output is J_x/J_t for the final denoiser prediction, in L2 units.
"""
import math


def joint_l2(tensors):
    import torch
    total = sum(torch.linalg.vector_norm(t.detach().double()).item() ** 2 for t in tensors)
    return math.sqrt(total)


def secant(before, after, denominator):
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("The measured input difference must be positive and finite")
    numerator = joint_l2([b.float() - a.float() for a, b in zip(before, after, strict=True)])
    value = numerator / denominator
    if not math.isfinite(value):
        raise ValueError("Non-finite sensitivity")
    return {"output_delta_l2": numerator, "input_delta_l2": denominator, "ratio_l2": value}


def noised(clean, sigma, generator):
    import torch
    # Exactly the official flow-matching interpolation. Draw fresh independent
    # noise at each measured timestep rather than following a generated path.
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32, device="cpu").to(clean.device)
    return (1.0 - float(sigma)) * clean.float() + float(sigma) * noise


def native_solver_step(state, prediction, sigma, next_sigma, native_update):
    import torch
    result = state.float().clone()
    velocity = prediction.float().clone()
    clock = torch.tensor(1.0 - float(sigma), dtype=torch.float32, device=state.device)
    sigma_tensor = torch.tensor(sigma, dtype=torch.float32, device=state.device)
    next_tensor = torch.tensor(next_sigma, dtype=torch.float32, device=state.device)
    ratio = next_tensor / sigma_tensor
    native_update(result, velocity, sigma_t=1.0 - clock, sigma_curr=float(sigma),
                  sigma_ratio=ratio, one_minus_sigma_ratio=1.0 - ratio,
                  denoised_scratch=torch.empty_like(result))
    return result


def progress_values(points):
    import torch
    if points < 2:
        raise ValueError("At least two native schedule points are required")
    # Native H3 builds base sigma with this exact float32 linspace, then warps
    # it separately for video/audio. Preserve that scalar parameterization.
    return 1.0 - torch.linspace(1.0, 0.0, points, dtype=torch.float32)
