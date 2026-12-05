"""Opt-in native H3 adapter for source-video SenCache calibration.

No installed package or weight is modified. Media are decoded and VAE encoded
before calibration. The denoising loop then evaluates independently noised
source states, not a generated trajectory. Final denoiser predictions are used.
"""
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time

PREFIX = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3"
TARGETS = {PREFIX + ".stages.visual_encoding", PREFIX + ".stages.audio_encoding", PREFIX + ".denoise_loop"}
KEY = "multicache_source_video_calibration"
_SETTINGS = None


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def settings():
    global _SETTINGS
    if _SETTINGS is None:
        path = Path(os.environ["H3_OFFICIAL_CALIBRATION_CONFIG"])
        config = json.loads(path.read_text())
        if config["protocol"] != "sencache_source_video_joint_h3_v1":
            raise RuntimeError("Wrong calibration protocol")
        manifest_path = Path(config["manifest"])
        if sha(manifest_path) != config["manifest_sha256"]:
            raise RuntimeError("Source manifest changed")
        if sha(config["source_validation"]) != config["source_validation_sha256"]:
            raise RuntimeError("Native source-video validation receipt changed")
        manifest = json.loads(manifest_path.read_text())
        samples = [s for s in manifest["samples"] if s["split"] == "calibration"]
        if len(samples) != 8 or len({s["request"]["seed"] for s in samples}) != 8:
            raise RuntimeError("Expected eight distinct calibration sample identities")
        # Metadata checks use direct paths, avoiding recursive module imports
        # while the import hook is installing its native stage adapters.
        for filename, expected in config["native_sources"].items():
            if sha(filename) != expected:
                raise RuntimeError("Native H3 source changed: " + filename)
        for filename, expected in config["adapter_sources"].items():
            if sha(filename) != expected:
                raise RuntimeError("Calibration adapter changed: " + filename)
        for filename, expected in config["model_configuration_sources"].items():
            if sha(filename) != expected:
                raise RuntimeError("H3 model/encoder configuration changed: " + filename)
        _SETTINGS = config, samples, sha(path)
    return _SETTINGS


def rank():
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 4:
        raise RuntimeError("This calibration is pinned to the verified TP4 runtime")
    return dist.get_rank()


def sample_for(batch):
    if batch.is_warmup:
        return None
    config, samples, _ = settings()
    sampling = batch.sampling_params
    if sampling.task != "t2va" or sampling.quality != "lossless" or sampling.conditions:
        raise RuntimeError("Only native, unconditional-reference lossless T2VA is supported")
    found = [s for s in samples if s["request"]["seed"] == sampling.seed]
    if len(found) != 1:
        raise RuntimeError("Request is not a calibration sample; validation samples are excluded")
    sample = found[0]
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import minimax_h3_plan_from_batch
    plan = minimax_h3_plan_from_batch(batch)
    if plan is None:
        raise RuntimeError("Missing native H3 request plan")
    prompt = plan.prompt
    if prompt != sample["request"]["prompt"]:
        raise RuntimeError("Text conditioning differs from the frozen source-video prompt")
    return sample


def tensor_sha(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def agree(value):
    import torch.distributed as dist
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    if any(item != values[0] for item in values):
        raise RuntimeError("Tensor-parallel ranks disagree on calibration input/identity")


def _encode_rows(self, sample, modality, shape, parallel_video):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.reference_encoding import (
        minimax_h3_decode_reference_video_frames, minimax_h3_encode_reference_video_rows,
        minimax_h3_encode_reference_audio_rows)
    component = "video_vae" if modality == "video" else "audio_vae"
    with self.use_declared_component(component_name=component, module=getattr(self, component)) as vae:
        if vae is None:
            raise RuntimeError("The encoding owner did not receive its VAE")
        setattr(self, component, vae)
        if modality == "video":
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import minimax_h3_frame_count_from_video_latent_t
            count = minimax_h3_frame_count_from_video_latent_t(int(shape["video_latent_t"]))
            frames = minimax_h3_decode_reference_video_frames(
                sample["media_path"], target_width=int(shape["width"]), target_height=int(shape["height"]),
                target_frame_count=count, fps=24, share_across_replicas=parallel_video)
            if int(frames.shape[0]) != count:
                raise RuntimeError("Source does not cover the full requested video duration")
            rows, t, h, w = minimax_h3_encode_reference_video_rows(vae, frames, self.vae_arch_config)
            if (t, h, w) != (int(shape["video_latent_t"]), int(shape["height"]) // 16, int(shape["width"]) // 16):
                raise RuntimeError("Source video VAE dimensions differ from the H3 target grid")
            return rows
        encoded = minimax_h3_encode_reference_audio_rows(
            vae, sample["media_path"], self.vae_arch_config, material_chain="audio",
            source_sample_rate=32000, max_duration_seconds=int(shape["audio_latent_t"]) / 40.0)
        if encoded["ref_audio_t"] != int(shape["audio_latent_t"]):
            raise RuntimeError("Source audio VAE dimensions differ from the H3 target grid")
        return encoded["rows"]


def encode_source(self, batch, modality):
    import torch
    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import minimax_h3_plan_from_batch
    sample = sample_for(batch)
    if sample is None:
        return
    config, _, config_sha = settings()
    who = rank()
    plan = minimax_h3_plan_from_batch(batch)
    shape = plan.shape
    if sha(sample["media_path"]) != sample["media_sha256"]:
        raise RuntimeError("Source media changed")
    directory = Path(config["encoded_root"]) / sample["id"]
    path = directory / (modality + ".pt")
    identity = {"sample_id": sample["id"], "media_sha256": sample["media_sha256"],
                "modality": modality, "native_sources": config["native_sources"],
                "model_configuration_sources": config["model_configuration_sources"],
                "encoder_recipe": "native_video_seed42_posterior_sample" if modality == "video" else "native_audio_posterior_mean_32k",
                "height": int(shape["height"]), "width": int(shape["width"]),
                "video_latent_t": int(shape["video_latent_t"]), "audio_latent_t": int(shape["audio_latent_t"])}
    # All ranks make the same branch decision, including on recovery.
    exists = [path.exists() if who == 0 else None]
    dist.broadcast_object_list(exists, src=0, device=torch.device("cuda", torch.cuda.current_device()))
    if exists[0]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["identity"] != identity or tensor_sha(payload["rows"]) != payload["rows_sha256"]:
            raise RuntimeError("Encoded source cache does not match its media/encoder identity")
    else:
        # Match native ownership: video may use complete-tile parallelism;
        # serial video and audio encoding run on rank zero only.
        parallel_video = modality == "video" and bool(getattr(self.video_vae, "parallel_tiling", False))
        payload, error = None, None
        if parallel_video or who == 0:
            try:
                rows = _encode_rows(self, sample, modality, shape, parallel_video).detach().float().cpu().contiguous()
                if not torch.isfinite(rows).all().item():
                    raise RuntimeError("Encoded source contains non-finite values")
                payload = {"identity": identity, "rows": rows, "rows_sha256": tensor_sha(rows)}
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        errors = [None] * 4
        dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("Source encode failed: " + str(errors))
        if parallel_video:
            agree(payload["rows_sha256"])
        save_error = [None]
        if who == 0:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".part.pt")
                torch.save(payload, temporary)
                temporary.replace(path)
            except Exception as exc:
                save_error[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(save_error, src=0, device=torch.device("cuda", torch.cuda.current_device()))
        if save_error[0]:
            raise RuntimeError("Cannot persist source encoding: " + save_error[0])
        payload = torch.load(path, map_location="cpu", weights_only=True)
    agree(payload["rows_sha256"])
    batch.extra.setdefault(KEY, {})[modality] = payload["rows"]
    write_json(Path(config["output_root"]) / "encoding" / sample["id"] / f"{modality}_rank_{who}.json",
               {"identity": identity, "config_sha256": config_sha, "rows_shape": list(payload["rows"].shape),
                "rows_sha256": payload["rows_sha256"], "encoded_path": str(path), "rank": who})


def patch_encoder(module, modality):
    name = "MiniMaxH3VisualEncodingStage" if modality == "video" else "MiniMaxH3AudioEncodingStage"
    cls = getattr(module, name)
    original = cls._forward
    @functools.wraps(original)
    def wrapped(self, batch, server_args):
        result = original(self, batch, server_args)
        encode_source(self, batch, modality)
        return result
    cls._forward = wrapped


def calibration_loop(native_module, native_loop, **kwargs):
    import torch
    from official_math import joint_l2, native_solver_step, noised, progress_values, secant
    forward = kwargs["model_forward"]
    batch = forward.keywords["batch"]
    sample = sample_for(batch)
    if sample is None:
        return native_loop(**kwargs)
    config, samples, config_sha = settings()
    who = rank()
    positive, model, device = kwargs["positive"], kwargs["model"], kwargs["device"]
    if positive.video_target_start or positive.audio_target_start:
        raise RuntimeError("Calibration input must contain target rows only")
    clean = [batch.extra[KEY][kind].to(device) for kind in ("video", "audio")]
    for value, original in zip(clean, (kwargs["initial_video_rows"], kwargs["initial_audio_rows"]), strict=True):
        if value.shape != original.shape:
            raise RuntimeError("Encoded source rows do not match the native denoising layout")
    sv, sa = kwargs["sigmas_video"], kwargs["sigmas_audio"]
    points = len(sv)
    if points != 50 or len(sa) != points:
        raise RuntimeError("Calibration is pinned to the native 50-point schedule")
    clocks = [[1.0 - s for s in values] for values in (sv, sa)]
    plans = positive.prepare_timestep_plan(video_timesteps=clocks[0], audio_timesteps=clocks[1],
                imgvid_cond_noise_aug=0.0, audio_ref_cond_noise_aug=0.0)
    model.prepare_adaln_plans([plan[0] for plan in plans])
    progress = progress_values(points)
    sample_index = [s["id"] for s in samples].index(sample["id"])
    output = Path(config["output_root"])
    metadata = {"protocol": config["protocol"], "sample_id": sample["id"], "source_media_sha256": sample["media_sha256"],
                "config_sha256": config_sha, "world_size": 4, "rank": who,
                "input_kind": "independently_noised_vae_reencoded_completed_media",
                "output_kind": "native_final_video_and_audio_velocity_predictions",
                "time_parameter": "unwarped_scalar_progress_tau; both native modality clocks follow their own fixed warps",
                "norm": "joint_L2_over_target_video_and_audio_elements"}
    text_sha = tensor_sha(positive.static_kwargs["prompt_embeds"])
    agree(text_sha)
    if who == 0:
        emb_path = Path(config["encoded_root"]) / sample["id"] / "text_embeddings.pt"
        if not emb_path.exists():
            torch.save(positive.static_kwargs["prompt_embeds"].detach().cpu(), emb_path)
        write_json(output / "samples" / (sample["id"] + ".json"),
                   {**metadata, "source": sample, "text_embeddings_sha256": text_sha,
                    "source_video_rows_sha256": tensor_sha(clean[0]), "source_audio_rows_sha256": tensor_sha(clean[1]),
                    "sigmas_video": sv, "sigmas_audio": sa, "tau": progress.tolist()})
    def evaluate(states, clock_index, step):
        fk = positive.forward_kwargs(video_rows=states[0], audio_rows=states[1], step_timesteps=plans[clock_index])
        if kwargs.get("attn_metadata") is not None:
            kwargs["attn_metadata"].current_timestep = step
        values = forward(model, fk, step)
        return tuple(value.detach().float().clone() for value in values)
    with torch.inference_mode():
        for step in config["steps"]:
            path = output / "records" / sample["id"] / f"rank_{who}" / f"step_{step:04d}.json"
            exists = path.exists()
            agree(exists)
            if exists:
                record = json.loads(path.read_text())
                if any(record.get(k) != v for k, v in metadata.items()) or record.get("step") != step:
                    raise RuntimeError("Existing calibration record has a different identity")
                continue
            started = time.monotonic()
            noise_seed = config["noise_seed"] + sample_index * 1000 + step * 2
            states = [noised(value, values[step], torch.Generator().manual_seed(noise_seed + i))
                      for i, (value, values) in enumerate(zip(clean, (sv, sa), strict=True))]
            input_hashes = [tensor_sha(value) for value in states]
            agree(input_hashes)
            baseline = evaluate(states, step, step)
            updated = [native_solver_step(x, y, schedule[step], schedule[step + 1], native_module._minimax_h3_update_target_rows_)
                       for x, y, schedule in zip(states, baseline, (sv, sa), strict=True)]
            latent_response = evaluate(updated, step, step)
            dx = joint_l2([new - old for old, new in zip(states, updated, strict=True)])
            jx = secant(baseline, latent_response, dx)
            jx_by_output = {kind: secant([before], [after], dx)
                            for kind, before, after in zip(("video", "audio"), baseline, latent_response, strict=True)}
            del latent_response, updated
            time_response = evaluate(states, step + 1, step)
            dt = float(progress[step + 1] - progress[step])
            jt = secant(baseline, time_response, abs(dt))
            jt_by_output = {kind: secant([before], [after], abs(dt))
                            for kind, before, after in zip(("video", "audio"), baseline, time_response, strict=True)}
            del time_response
            null = None
            if step in config["null_repeat_steps"]:
                repeat = evaluate(states, step, step)
                null = joint_l2([a - b for a, b in zip(baseline, repeat, strict=True)])
                del repeat
                if min(jx["output_delta_l2"], jt["output_delta_l2"]) <= 10 * null:
                    raise RuntimeError("Sensitivity responses are not resolved above the repeat noise")
            metrics = {"J_x": jx, "J_t": jt, "null_repeat_l2": null,
                       "J_x_by_output": jx_by_output, "J_t_by_output": jt_by_output,
                       "input_numel": {"video": states[0].numel(), "audio": states[1].numel()},
                       "output_numel": sum(value.numel() for value in baseline),
                       "baseline_output_l2": joint_l2(baseline)}
            agree(metrics)
            record = {**metadata, **metrics, "step": step, "request_id": str(batch.request_id),
                      "tau": float(progress[step]), "next_tau": float(progress[step + 1]),
                      "video_time": clocks[0][step], "audio_time": clocks[1][step],
                      "next_video_time": clocks[0][step + 1], "next_audio_time": clocks[1][step + 1],
                      "noise_seed_video": noise_seed, "noise_seed_audio": noise_seed + 1,
                      "input_sha256": input_hashes, "forward_calls": 4 if null is not None else 3,
                      "seconds": time.monotonic() - started}
            write_json(path, record)
            del baseline, states
            if who == 0:
                print(f"OFFICIAL_CALIBRATION {sample['id']} step={step} Jx={jx['ratio_l2']:.7g} Jt={jt['ratio_l2']:.7g}", flush=True)
            if kwargs.get("on_step"):
                kwargs["on_step"](step, clean[0], clean[1])
    # Returning source latents lets the existing decoder check the VAE
    # reconstruction. This output is explicitly NOT a cached-generation result.
    batch.extra.pop(KEY, None)
    return clean[0], clean[1]


def patch(module):
    if getattr(module, "_multicache_official_video_calibration", False):
        return
    if module.__name__.endswith("visual_encoding"):
        patch_encoder(module, "video")
    elif module.__name__.endswith("audio_encoding"):
        patch_encoder(module, "audio")
    else:
        original = module.minimax_h3_denoise_loop
        module.minimax_h3_denoise_loop = functools.partial(calibration_loop, module, original)
    module._multicache_official_video_calibration = True


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original
    def create_module(self, spec):
        return self.original.create_module(spec)
    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            raise ImportError(fullname)
        spec.loader = Loader(spec.loader)
        return spec


def install():
    if os.environ.get("H3_CACHE_CONFIG") or os.environ.get("H3_CALIBRATION_CONFIG"):
        raise RuntimeError("Source-video calibration cannot share the legacy cache/trajectory hooks")
    sys.meta_path.insert(0, Finder())
    for name in TARGETS:
        if name in sys.modules:
            patch(sys.modules[name])
