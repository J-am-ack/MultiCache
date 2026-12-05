"""Opt-in H3 stack/per-block residual caches for the pinned native TP pipeline.

The stage and block forwards are wrapped in memory. Installed SGLang files,
weights and the native uncached branch are not modified. Layerwise offload
hooks remain active, including on reuse; their transfer cost is not eliminated.
"""
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys
import time

from runtime_utils import TARGET, check_sources, write_json


def rms(tensor):
    return tensor.detach().float().square().mean().sqrt().item()


def synchronized(value, device):
    """Single rank owns every decision that can change TP collectives."""
    import torch
    if torch.distributed.is_initialized():
        values = [value]
        torch.distributed.broadcast_object_list(values, src=0, device=device)
        return values[0]
    return value


WORK_FIELDS = ("q_projection_rows", "kv_projection_rows", "output_projection_rows",
               "mlp_rows", "attention_pairs_per_head")
STACK_METHODS = {"sencache_stack", "spatial_stack_oracle", "hybrid_stack_oracle"}


def dense_work(x, kwargs, backend, *, selected_rows=None, compute=True):
    """Actual dense work, including an oracle's discarded computations."""
    rows = x.shape[0]
    boundaries = kwargs.get("cu_seqlens_host")
    if boundaries is None:
        lengths = kwargs.get("cu_seqlens")
        boundaries = lengths.detach().cpu().tolist() if lengths is not None else (0, rows)
    pairs = sum((int(stop) - int(start)) ** 2 for start, stop in zip(boundaries, boundaries[1:]))
    return {"total_rows": rows, "selected_rows": rows if selected_rows is None else selected_rows,
            "q_projection_rows": rows if compute else 0,
            "kv_projection_rows": rows if compute else 0,
            "output_projection_rows": rows if compute else 0,
            "mlp_rows": rows if compute else 0,
            "attention_pairs_per_head": pairs if compute else 0, "backend": backend}


def check_adapter_sources(config):
    """Optionally lock the overlay itself as well as the installed H3 sources."""
    root = Path(__file__).resolve().parent
    for name, expected in config.get("adapter_sha256", {}).items():
        if name not in {"h3_cache_hook.py", "partial_query.py", "policy.py", "official_policy.py"}:
            raise RuntimeError(f"Unsupported adapter source: {name}")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Adapter source changed: {name}")


class RequestCache:
    def __init__(self, model, config, request_id, total_steps, output_root):
        import torch
        from policy import PolicyConfig
        self.model, self.config, self.request_id = model, config, request_id
        self.total_steps, self.output_root = total_steps, output_root
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.method = config["method"]
        if self.method not in {"none", "hybrid_pq"} | STACK_METHODS:
            raise ValueError("Unknown H3 cache method")
        self.stack_cache = self.method in STACK_METHODS
        self.selection_reference_policy = config.get("selection_reference_policy", "per_row" if self.stack_cache else "last_full")
        if self.selection_reference_policy not in {"last_full", "per_row"}:
            raise ValueError("selection_reference_policy must be last_full or per_row")
        self.reuse_semantics = config.get("reuse_semantics", "stack" if self.stack_cache else "per_layer")
        if self.reuse_semantics not in {"stack", "per_layer"}:
            raise ValueError("reuse_semantics must be stack or per_layer")
        if self.stack_cache and (self.selection_reference_policy != "per_row" or self.reuse_semantics != "stack"):
            raise ValueError("Stack methods require per_row selection references and stack reuse")
        self.use_stack_reuse = self.method != "none" and self.reuse_semantics == "stack"
        self.cache_slots = 1 if self.stack_cache else len(model.blocks) + int(self.use_stack_reuse)
        self.cache_semantics = ("native_no_cache" if self.method == "none" else
                                "whole_stack_residual" if self.stack_cache else
                                "per_layer_residual_with_stack_reuse" if self.use_stack_reuse else
                                "per_layer_residual")
        self.measure_policy_baseline = self.method == "none" and config.get("measure_policy_baseline", False)
        self.policy = None
        if self.method in {"hybrid_pq", "sencache_stack", "hybrid_stack_oracle"} or self.measure_policy_baseline:
            from official_policy import OfficialHybridPolicy, OfficialSensitivityProfile
            data = Path(config["sensitivity_profile"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != config["sensitivity_sha256"]:
                raise RuntimeError("Sensitivity profile changed")
            profile = OfficialSensitivityProfile.from_summary(json.loads(data))
            options = dict(config.get("policy", {}))
            if self.method == "sencache_stack":
                options["allow_partial"] = False
            self.policy = OfficialHybridPolicy(profile, PolicyConfig(**options))
        self.residuals = [None] * len(model.blocks)
        self.stack_residual, self.stack_input_full, self.selection_reference = None, None, None
        self.reference, self.reference_rms = None, None
        self.reference_step = None
        self.storage, self.cache_bytes = None, 0
        self.storage_audit = None
        self.action, self.mask, self.stats = "full", None, []
        self.active = False
        self.next_step = 0
        self.partial_validation_done = False
        self.hidden, self.full_cache_bytes = None, 0

    def observations(self, kwargs):
        from runtime_utils import position_ids
        video = position_ids(kwargs["img_pos_for_infer_output_info"]).long()
        audio = position_ids(kwargs["audio_pos_info"]).long()
        clock = kwargs["unique_timesteps"].reshape(-1)[kwargs["inverse_indices"].reshape(-1).long()]
        return {"video": kwargs["x"][0].index_select(0, video),
                "audio": kwargs["audio_x"][0].index_select(0, audio),
                "video_time": clock.index_select(0, video),
                "audio_time": clock.index_select(0, audio)}, video, audio

    def begin(self, kwargs, step):
        import torch
        from partial_query import make_refresh_mask
        from policy import select_video_blocks_by_coordinates
        if step != self.next_step or not 0 <= step < self.total_steps:
            raise RuntimeError("Cache steps must execute once in denoising order")
        current, self.video, self.audio = self.observations(kwargs)
        self.current = current
        self.packed_rows = kwargs["x"].shape[1]
        device = kwargs["x"].device
        decision = None
        if self.rank == 0:
            if self.method == "none" and not self.measure_policy_baseline:
                decision = {"action": "full", "refresh_ratio": 1.0, "reason": "native_uncached"}
            elif self.method == "spatial_stack_oracle":
                # Wan standalone spatial: initialize once, then fixed-ratio
                # local commits on every step, without sensitivity/K/tail gates.
                first = self.reference is None
                decision = {"action": "full" if first else "partial",
                            "refresh_ratio": 1.0 if first else self.config.get("refresh_ratio", 0.25),
                            "reason": "spatial_stack_initialize" if first else "fixed_ratio_spatial_stack_oracle"}
            else:
                deltas = {} if self.reference is None else {
                    "video_latent": rms(current["video"] - self.reference["video"]),
                    "audio_latent": rms(current["audio"] - self.reference["audio"]),
                    "video_time": (current["video_time"] - self.reference["video_time"]).abs().max().item(),
                    "audio_time": (current["audio_time"] - self.reference["audio_time"]).abs().max().item()}
                policy_kwargs = {"cache_ready": self.reference is not None}
                if hasattr(self.policy.profile, "validate_state"):
                    self.policy.profile.validate_state(step, current)
                    policy_kwargs["reference_step"] = self.reference_step
                decision = self.policy.decide(step, self.total_steps, deltas, self.reference_rms or {},
                                              **policy_kwargs)
                decision["deltas_from_last_full"] = deltas
                if self.measure_policy_baseline:
                    decision = {"action": "full", "refresh_ratio": 1.0,
                                "reason": "native_uncached_policy_measurement",
                                "counterfactual_policy": decision,
                                "reference_residual_rms_used": dict(self.reference_rms or {}),
                                "reference_step": self.reference_step}
        self.decision = synchronized(decision, device)
        self.action = self.decision["action"]
        self.mask = None
        if self.action == "partial":
            self.mask = torch.empty(kwargs["x"].shape[1], dtype=torch.bool, device=device)
            selection = None
            if self.rank == 0:
                selection_reference = (self.selection_reference if self.selection_reference_policy == "per_row"
                                       else self.reference["video"])
                if selection_reference is None:
                    raise RuntimeError("Spatial selection reference is not initialized")
                selected, selection = select_video_blocks_by_coordinates(
                    current["video"], selection_reference,
                    kwargs["img_position_ids"][0].index_select(0, self.video),
                    tuple(self.config.get("block_shape", [1, 4, 4])), self.decision["refresh_ratio"])
                self.mask.copy_(make_refresh_mask(self.mask.numel(), self.video, self.video[selected], device=device))
            if torch.distributed.is_initialized():
                torch.distributed.broadcast(self.mask, src=0)
            self.decision["selection"] = synchronized(selection, device)
            self.decision["refresh_mask_sha256"] = hashlib.sha256(
                self.mask.detach().cpu().numpy().tobytes()).hexdigest()
        self.stats, self.stack_input = [], None
        self.stack_input_full = None
        self.active = True

    def choose_storage(self, x):
        import torch
        self.cache_bytes = x.numel() * x.element_size() * self.cache_slots
        requested = self.config.get("cache_storage", "auto")
        reserve = 8 * 2**30
        maximum = int(self.config.get("max_gpu_cache_gib", 18) * 2**30)
        before = after = {"free_bytes": 0, "total_bytes": 0, "reserved_bytes": 0, "allocated_bytes": 0}
        if x.is_cuda:
            def memory_snapshot():
                free, total = torch.cuda.mem_get_info(x.device)
                return {"free_bytes": int(free), "total_bytes": int(total),
                        "reserved_bytes": int(torch.cuda.memory_reserved(x.device)),
                        "allocated_bytes": int(torch.cuda.memory_allocated(x.device))}
            before = memory_snapshot()
            # Warmup can leave a large unallocated pool reserved by PyTorch.
            # Return only unused blocks before asking the driver for free bytes;
            # live tensors and the 8 GiB inference reserve remain protected.
            with torch.cuda.device(x.device):
                torch.cuda.empty_cache()
            after = memory_snapshot()
        free = after["free_bytes"]
        budget = min(maximum, max(0, free - reserve))
        choice = ("cuda" if self.cache_bytes <= budget else "cpu") if requested == "auto" else requested
        if choice not in {"cuda", "cpu"}:
            raise ValueError("cache_storage must be auto, cuda or cpu")
        if choice == "cuda" and not x.is_cuda:
            choice = "cpu"
        local_choice = choice
        # All ranks use the most conservative budget.
        if torch.distributed.is_initialized():
            flag = torch.tensor(int(choice == "cuda"), device=x.device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
            choice = "cuda" if flag.item() else "cpu"
        self.storage = choice
        self.storage_audit = {"requested": requested, "cache_bytes": self.cache_bytes,
                              "inference_reserve_bytes": reserve, "max_gpu_cache_bytes": maximum,
                              "before_empty_cache": before, "after_empty_cache": after,
                              "empty_cache_called": bool(x.is_cuda), "free_bytes": free,
                              "budget_bytes": budget, "local_choice": local_choice,
                              "all_rank_choice": choice, "consensus": "MIN of CUDA eligibility across ranks"}

    def capture_stack_input(self, x):
        self.stack_input = (x.index_select(0, self.video).float().clone(),
                            x.index_select(0, self.audio).float().clone())

    def capture_stack_residual_rms(self, output):
        self.reference_rms = {
            "residual_video": rms(output.index_select(0, self.video).float() - self.stack_input[0]),
            "residual_audio": rms(output.index_select(0, self.audio).float() - self.stack_input[1])}
        self.stack_input = None

    def save_residual(self, index, residual):
        if self.storage == "cpu":
            # Synchronous transfer: no stale buffer can be consumed next step.
            self.residuals[index] = residual.detach().to("cpu", copy=True)
        else:
            self.residuals[index] = residual.detach()

    def save_stack_residual(self, residual):
        self.stack_residual = (residual.detach().to("cpu", copy=True) if self.storage == "cpu"
                               else residual.detach())

    def reuse_stack_block(self, index, x, kwargs):
        if self.stack_residual is None:
            raise RuntimeError("Whole-stack residual is not initialized")
        # The original outer block calls/offload hooks still execute. Only one
        # residual addition is applied; all subsequent wrapped blocks are identity.
        output = x + self.stack_residual.to(device=x.device, dtype=x.dtype) if index == 0 else x
        self.stats.append(dense_work(x, kwargs, "cached_residual_reuse", selected_rows=0, compute=False))
        return output

    def stack_block(self, index, original, x, kwargs):
        """Run an entire native stack before committing selected output rows."""
        if self.action == "reuse":
            return self.reuse_stack_block(index, x, kwargs)
        if index == 0:
            self.stack_input_full = x.clone()
        output = original(x, **kwargs)
        selected = int(self.mask.sum().item()) if self.action == "partial" else x.shape[0]
        stats = dense_work(x, kwargs, "stack_oracle_dense" if self.action == "partial" else "native_full",
                           selected_rows=selected)
        if self.action == "partial":
            stats["selection_scope"] = "whole-stack output commit only; every native block computed all rows"
        self.stats.append(stats)
        if index == len(self.residuals) - 1:
            before = self.stack_input_full
            new_residual = output - before
            if self.action == "partial":
                if self.stack_residual is None:
                    raise RuntimeError("Whole-stack oracle requires an initialized residual")
                cached = self.stack_residual.to(device=output.device, dtype=output.dtype)
                cached[self.mask] = new_residual[self.mask]
                fresh = output
                output = before + cached
                # Preserve native selected rows without a second BF16 rounding.
                output[self.mask] = fresh[self.mask]
                self.save_stack_residual(cached)
            else:
                self.save_stack_residual(new_residual)
                self.reference_rms = {
                    "residual_video": rms(output.index_select(0, self.video).float() - before.index_select(0, self.video).float()),
                    "residual_audio": rms(output.index_select(0, self.audio).float() - before.index_select(0, self.audio).float())}
            self.stack_input_full = None
        return output

    def block(self, index, block, original, x, kwargs):
        import torch
        from partial_query import partial_query_block
        if not self.active:
            return original(x, **kwargs)
        if index == 0:
            self.hidden = x.shape[1]
            self.full_cache_bytes = x.numel() * x.element_size() * self.cache_slots
        if self.method == "none":
            if self.measure_policy_baseline and index == 0:
                self.capture_stack_input(x)
            output = original(x, **kwargs)
            self.stats.append(dense_work(x, kwargs, "native_uncached"))
            if self.measure_policy_baseline and index == len(self.residuals) - 1:
                self.capture_stack_residual_rms(output)
            return output
        if self.storage is None:
            self.choose_storage(x)
        if self.stack_cache:
            return self.stack_block(index, original, x, kwargs)
        if self.use_stack_reuse and self.action == "reuse":
            return self.reuse_stack_block(index, x, kwargs)
        if self.use_stack_reuse and index == 0:
            self.stack_input_full = x.clone()
        if index == 0 and self.action == "full":
            self.capture_stack_input(x)
        if self.action == "full":
            before = x.clone()
            output = original(x, **kwargs)
            self.save_residual(index, output - before)
            stats = dense_work(x, kwargs, "native_full")
        else:
            if self.residuals[index] is None:
                raise RuntimeError(f"Block {index} residual is not initialized")
            cached = self.residuals[index].to(device=x.device, dtype=x.dtype)
            if self.action == "reuse":
                output = x + cached
                stats = dense_work(x, kwargs, "cached_residual_reuse", selected_rows=0, compute=False)
            else:
                output, updated, stats = partial_query_block(block, x, self.mask, cached, **kwargs)
                self.save_residual(index, updated)
                if self.config.get("validate_partial_once", False) and not self.partial_validation_done and index == 0:
                    # Every TP rank follows the same branch. The native block is
                    # already resident inside its normal offload pre/post hooks.
                    # Clone protects the PQ input from native in-place residuals.
                    devices = [x.device.index] if x.is_cuda else []
                    with torch.random.fork_rng(devices=devices):
                        fresh = original(x.clone(), **kwargs)
                    selected_output = output[self.mask].float()
                    selected_native = fresh[self.mask].float()
                    difference = selected_output - selected_native
                    finite = bool(torch.isfinite(difference).all().item())
                    native_rms = rms(selected_native)
                    error_rms = rms(difference)
                    extra = dense_work(x, kwargs, "native_partial_validation")
                    stats["partial_execution_work"] = {key: stats[key] for key in WORK_FIELDS}
                    stats["validation_extra_work"] = {key: extra[key] for key in WORK_FIELDS}
                    stats["partial_validation"] = {
                        "scope": "selected rows of first partially refreshed block; same block input",
                        "finite": finite, "selected_rows": int(self.mask.sum().item()),
                        "absolute_rms": error_rms if finite else None,
                        "native_rms": native_rms if finite else None,
                        "relative_rms": error_rms / max(native_rms, 1e-12) if finite else None,
                        "max_abs": difference.abs().max().item() if finite else None,
                        "strict_trajectory_equivalence": False,
                        "extra_native_forward_included_in_work_and_wall_time": True}
                    for key in WORK_FIELDS:
                        stats[key] += extra[key]
                    self.partial_validation_done = True
        self.stats.append(stats)
        if index == len(self.residuals) - 1 and self.action == "full":
            self.capture_stack_residual_rms(output)
        if index == len(self.residuals) - 1 and self.use_stack_reuse:
            # As in Wan PQ, cache the residual of the actually executed stack
            # after full and partial steps; the layer caches remain independent.
            self.save_stack_residual(output - self.stack_input_full)
            self.stack_input_full = None
        return output

    def finish(self, step, duration):
        if len(self.stats) != len(self.residuals):
            raise RuntimeError("Cache block wrappers did not all execute")
        if (self.method != "none" or self.measure_policy_baseline) and self.action == "full":
            self.reference = {name: value.detach().clone() for name, value in self.current.items()}
            self.reference_step = step
        if self.method != "none" and self.selection_reference_policy == "per_row":
            if self.action == "full":
                self.selection_reference = self.current["video"].detach().clone()
            elif self.action == "partial":
                selected = self.mask.index_select(0, self.video)
                self.selection_reference[selected] = self.current["video"][selected].detach()
        if self.policy:
            self.policy.commit(self.action)
        stored = [value for value in self.residuals + [self.stack_residual] if value is not None]
        record = {"request_id": self.request_id, "rank": self.rank, "step": step,
                  "method": self.method, "decision": self.decision, "blocks": self.stats,
                  "cache_storage": self.storage, "cache_bytes": self.cache_bytes,
                  "cache_semantics": self.cache_semantics,
                  "reuse_semantics": self.reuse_semantics if self.method != "none" else None,
                  "selection_reference_policy": self.selection_reference_policy,
                  "actual_storage_bytes": sum(value.numel() * value.element_size() for value in stored),
                  "actual_residual_buffer_count": len(stored),
                  "storage_bytes_scope": "persistent residual buffers only; excludes input references and temporary activations",
                  "cache_storage_audit": self.storage_audit,
                  "packed_rows": self.packed_rows, "video_rows": self.video.numel(),
                  "audio_rows": self.audio.numel(), "hidden": self.hidden,
                  "full_cache_bytes": self.full_cache_bytes,
                  "forward_wall_seconds": duration, "reference_residual_rms": self.reference_rms,
                  "timing_includes_validation": any("partial_validation" in item for item in self.stats),
                  "speed_measurement_eligible": not self.config.get("validate_partial_once", False),
                  "policy_baseline_measurement": bool(self.measure_policy_baseline),
                  "policy_baseline_note": ("Native full computation with stack RMS and input-reference observation overhead; "
                                           "counterfactual decisions are not executed or committed, and do not simulate a cached trajectory."
                                           if self.measure_policy_baseline else None),
                  "reference_policy": "risk measured against last full step; partial does not advance it",
                  "sensitivity_policy_note": "Mean source-video secants on final joint prediction; native scalar progress; last-full lookup; RMS tolerance.",
                  "offload_note": "native weight transfer hooks still run on reused blocks"}
        write_json(self.output_root / self.request_id / f"rank_{self.rank}" / f"step_{step:04d}.json", record)
        self.current = None
        self.next_step = step + 1

    def release(self):
        """Drop GPU/CPU residuals on completion and on any failed forward."""
        import torch
        used_cuda = any(value is not None and value.is_cuda for value in self.residuals + [self.stack_residual])
        self.active = False
        self.residuals = [None] * len(self.residuals)
        self.reference = self.reference_rms = self.current = None
        self.stack_input = self.mask = None
        self.stack_residual = self.stack_input_full = self.selection_reference = None
        if used_cuda:
            # A following native baseline should not inherit this run's large
            # reserved residual pool in nvidia-smi or lose its free-memory budget.
            torch.cuda.empty_cache()


def patch_stage(module):
    import torch
    config_path = Path(os.environ["H3_CACHE_CONFIG"]).resolve()
    root = Path(os.environ["H3_CACHE_OUTPUT"]).resolve()
    cls = module.MiniMaxH3DenoisingStage
    if getattr(cls, "_multicache_h3_installed", False):
        return
    original = cls._forward_dit

    @functools.wraps(original)
    def wrapped(self, model, call_kwargs, step_index, *, batch, **options):
        if batch.is_warmup:
            return original(self, model, call_kwargs, step_index, batch=batch, **options)
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_ulysses_parallel_world_size, get_ring_parallel_world_size)
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import MINIMAX_H3_SIGMAS_EXTRA_KEY
        if get_ulysses_parallel_world_size() != 1 or get_ring_parallel_world_size() != 1:
            raise RuntimeError("H3 cache requires TP only, with no sequence parallelism")
        if step_index == 0:
            if getattr(self, "_multicache_request", None) is not None:
                raise RuntimeError("Previous cache request has not completed")
            config = synchronized(json.loads(config_path.read_text()), call_kwargs["x"].device)
            check_sources(config)
            check_adapter_sources(config)
            world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            if world != config["required_world_size"]:
                raise RuntimeError("Cache world size differs from configuration")
            sampling = batch.sampling_params
            if sampling.task != "t2va" or sampling.quality != "lossless" or sampling.conditions:
                raise RuntimeError("Cache requires lossless T2VA without references")
            if model.adaln_cache is not None or model.adaln_t_table is not None:
                raise RuntimeError("Disable native AdaLN caches for this adapter")
            request_id = str(batch.request_id)
            if not re.fullmatch(r"[A-Za-z0-9_-]+", request_id):
                raise RuntimeError("Invalid request ID")
            total = len(batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]["video"]) - 1
            state = RequestCache(model, config, request_id, total, root)
            manifest = root / request_id / f"rank_{state.rank}" / "config.json"
            if manifest.exists():
                raise RuntimeError("Request cache evidence already exists")
            write_json(manifest, config)
            if not hasattr(model, "_multicache_wrapped"):
                for index, block in enumerate(model.blocks):
                    native = block.forward
                    def call_block(x, _index=index, _block=block, _native=native, **kwargs):
                        current = getattr(self, "_multicache_request", None)
                        return _native(x, **kwargs) if current is None else current.block(_index, _block, _native, x, kwargs)
                    block.forward = call_block
                model._multicache_wrapped = True
            self._multicache_request = state
        state = getattr(self, "_multicache_request", None)
        if state is None:
            raise RuntimeError("Cache request must start at denoising step zero")
        if state.request_id != str(batch.request_id):
            raise RuntimeError("Overlapping requests are unsupported")
        completed = False
        try:
            state.begin(call_kwargs, step_index)
            torch.cuda.synchronize(call_kwargs["x"].device)
            started = time.perf_counter()
            result = original(self, model, call_kwargs, step_index, batch=batch, **options)
            torch.cuda.synchronize(call_kwargs["x"].device)
            state.finish(step_index, time.perf_counter() - started)
            completed = True
        finally:
            state.active = False
            if not completed or step_index == state.total_steps - 1:
                state.release()
                self._multicache_request = None
        return result

    cls._forward_dit = wrapped
    cls._multicache_h3_installed = True


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original
    def create_module(self, spec):
        return self.original.create_module(spec)
    def exec_module(self, module):
        self.original.exec_module(module)
        patch_stage(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = Loader(spec.loader)
        return spec


def install():
    if os.environ.get("H3_CALIBRATION_CONFIG"):
        raise RuntimeError("Run cache measurements separately from calibration replays")
    if TARGET in sys.modules:
        patch_stage(sys.modules[TARGET])
    else:
        sys.meta_path.insert(0, Finder())
