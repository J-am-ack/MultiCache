# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import datetime

warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.modules.model import sinusoidal_embedding_1d
from wan.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                                  get_sampling_sigmas, retrieve_timesteps)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
try:
    from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
except ModuleNotFoundError as exc:
    if exc.name != 'dashscope':
        raise
    DashScopePromptExpander = QwenPromptExpander = None
from wan.utils.utils import cache_image, cache_video, str2bool

from spatial_cache import block_refresh_masks, hybrid_refresh_ratio
from partial_query import dense_stack_with_residuals, partial_query_stack

# Motion-guided skip (enabled with --motion_cache; see MOTION.md)
try:
    from motion_cache import (
        compute_x0_prediction,
        compute_temporal_motion,
        compute_motion_map,
        pool_motion_to_tokens,
        update_motion_statistics,
        log_motion_statistics,
        motion_threshold_factor,
        compute_motion_level,
        compute_motion_map_from_x0,
        compute_motion_maps_from_x0,
        aggregate_motion_map,
    )
    motion_cache_enabled = True
except ModuleNotFoundError:
    motion_cache_enabled = False
    # Fallback stubs
    def _dummy(*args, **kwargs):
        return 0.0
    compute_x0_prediction = _dummy
    compute_temporal_motion = _dummy
    compute_motion_map = _dummy
    pool_motion_to_tokens = _dummy
    update_motion_statistics = _dummy
    log_motion_statistics = _dummy
    motion_threshold_factor = _dummy
    compute_motion_level = _dummy
    compute_motion_map_from_x0 = _dummy
    compute_motion_maps_from_x0 = _dummy
    aggregate_motion_map = _dummy


# =============================================================================
# SenCache: Jacobian-based sensitivity caching for diffusion model inference
# =============================================================================

def sencache_forward(
    self,
    x,
    t,
    context,
    seq_len,
    clip_fea=None,
    y=None,
):
    """
    Forward pass with SenCache (Jacobian-based sensitivity caching).

    Uses a dual threshold strategy and a maximum consecutive skip limit (K).
    The caching decision is made on the CONDITIONAL pass (even cnt) only.
    If it's safe to skip, both conditional and unconditional passes are skipped.
    """
    if self.model_type == 'i2v':
        assert clip_fea is not None and y is not None

    # --- Device setup ---
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    # --- SenCache / block-wise spatial cache decision state ---
    z_t = x[0]  # VAE latent
    t_val = t
    is_cond = (self.cnt % 2 == 0)  # even = conditional, odd = unconditional
    should_calculate = True

    # Dual threshold: early steps use a tighter threshold
    if self.cnt < self.threshold_switch_step:
        current_threshold = self.sencache_threshold_start
    else:
        current_threshold = self.sencache_threshold_main

    is_in_skip_zone = (self.cnt >= self.ret_steps) and (self.cnt < self.cutoff_steps)

    spatial_enabled = getattr(self, 'spatial_cache_enabled', False)
    hybrid_enabled = getattr(self, 'hybrid_cache_enabled', False)
    if spatial_enabled:
        # The conditional pass owns the mask; CFG-unconditional reuses it.
        if is_cond:
            self.skip_this_step = False
    elif hybrid_enabled and is_cond:
        # Three-level SenCache decision: full reuse, local refresh, or full refresh.
        self.hybrid_refresh_ratio = None
        if is_in_skip_zone and self.cached_z is not None:
            norm_delta_z = torch.norm(z_t - self.cached_z).item()
            if self.cached_t_map is None:
                norm_delta_t = torch.abs(t_val - self.cached_t).item()
            else:
                norm_delta_t = torch.abs(t_val - self.cached_t_map).max().item()
            sensitivity_error = (self.cached_J_z_norm * norm_delta_z) + (
                self.cached_J_t_norm * norm_delta_t)
            full_threshold = current_threshold * self.hybrid_full_multiplier
            self.hybrid_sensitivity_errors.append(sensitivity_error)

            if sensitivity_error < current_threshold:
                if self.accumulated_skips < self.sencache_K:
                    self.hybrid_decision = 'reuse'
                    should_calculate = False
                    self.skip_this_step = True
                    self.accumulated_skips += 1
                    self.current_skip_count += 2
                    self.hybrid_reuse_calls += 2
                else:
                    # Preserve SenCache's safety invariant: K reuse steps must
                    # be followed by a dense refresh, not a small local update.
                    self.hybrid_decision = 'full'
                    self.skip_this_step = False
                    self.accumulated_skips = 0
                    self.hybrid_full_calls += 2
            elif sensitivity_error < full_threshold:
                self.hybrid_decision = 'partial'
                self.hybrid_refresh_ratio = max(
                    self.hybrid_min_ratio,
                    hybrid_refresh_ratio(
                        sensitivity_error, current_threshold, full_threshold,
                        self.hybrid_min_ratio))
                self.skip_this_step = False
                self.accumulated_skips = 0
                self.hybrid_partial_calls += 2
            else:
                self.hybrid_decision = 'full'
                self.skip_this_step = False
                self.accumulated_skips = 0
                self.hybrid_full_calls += 2
        else:
            self.hybrid_decision = 'full'
            self.skip_this_step = False
            self.accumulated_skips = 0
            self.hybrid_full_calls += 2
    elif is_cond:
        # CONDITIONAL pass: make the caching decision for this denoising step
        if is_in_skip_zone and self.cached_z is not None:
            norm_delta_z = torch.norm(z_t - self.cached_z).item()
            norm_delta_t = torch.abs(t_val - self.cached_t).item()

            sensitivity_error = (self.cached_J_z_norm * norm_delta_z) + (self.cached_J_t_norm * norm_delta_t)

            # Motion-guided skip (only with --motion_cache):
            # motion > motion_ref -> tighter threshold (fewer skips),
            # motion < motion_ref -> looser threshold (more skips).
            # Motion additionally caps the consecutive-skip budget: high-motion
            # scenes get a smaller effective K so a refresh is forced sooner,
            # which is what actually separates high- from low-motion videos
            # (the threshold alone rarely crosses the measured error scale).
            if getattr(self, 'motion_cache_on', False):
                motion_factor = motion_threshold_factor(
                    self.global_motion_mean, self.motion_ref,
                    self.motion_alpha, self.motion_decay,
                    step_progress=self.cnt / self.num_steps,
                    ramp_start=self.motion_ramp_start,
                    ramp_end=self.motion_ramp_end)
                effective_threshold = current_threshold * motion_factor
                self.motion_factors.append(motion_factor)
                # The consecutive-skip budget tightens with the same factor, so
                # a high-motion scene cannot buy back skipped steps through K.
                effective_K = max(
                    1, int(round(self.sencache_K * min(1.0, motion_factor))))
            else:
                effective_threshold = current_threshold
                effective_K = self.sencache_K

            if sensitivity_error < effective_threshold and self.accumulated_skips < effective_K:
                should_calculate = False
                self.skip_this_step = True
                self.accumulated_skips += 1
                self.current_skip_count += 2  # skipping both cond and uncond
            else:
                self.skip_this_step = False
                self.accumulated_skips = 0

            if getattr(self, 'motion_cache_on', False):
                self.motion_debug.append({
                    'step': self.cnt,
                    'progress': round(self.cnt / self.num_steps, 2),
                    'motion': round(self.global_motion_mean, 4),
                    'err': round(sensitivity_error, 1),
                    'thr': round(effective_threshold, 1),
                    'factor': round(motion_factor, 2),
                    'K': effective_K,
                    'skip': not should_calculate,
                })
        else:
            self.skip_this_step = False
            self.accumulated_skips = 0
    else:
        # UNCONDITIONAL pass: follow the decision made by the conditional pass
        should_calculate = not self.skip_this_step

    # --- Standard model embeddings ---
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                   dim=1) for u in x
    ])

    refresh_token_mask = None
    refresh_latent_mask = None
    local_refresh_enabled = spatial_enabled or (
        hybrid_enabled and self.hybrid_decision == 'partial')
    if local_refresh_enabled:
        if is_cond:
            if is_in_skip_zone and self.cached_z is not None:
                refresh_ratio = (self.spatial_cache_refresh_ratio if spatial_enabled
                                 else self.hybrid_refresh_ratio)
                refresh_token_mask, refresh_latent_mask, block_scores = block_refresh_masks(
                    z_t, self.cached_z, grid_sizes[0].tolist(),
                    self.spatial_cache_block_shape, refresh_ratio)
                refresh_token_mask = refresh_token_mask.to(device=x.device)
                if refresh_token_mask.shape[1] < x.shape[1]:
                    refresh_token_mask = F.pad(
                        refresh_token_mask,
                        (0, 0, 0, x.shape[1] - refresh_token_mask.shape[1]),
                        value=False)
                elif refresh_token_mask.shape[1] > x.shape[1]:
                    raise ValueError("Spatial refresh mask exceeds padded token sequence")
                refresh_latent_mask = refresh_latent_mask.to(device=z_t.device)
                self.spatial_refresh_token_mask = refresh_token_mask
                self.spatial_refresh_latent_mask = refresh_latent_mask
                self.spatial_last_score_mean = block_scores.mean().item()
                should_calculate = bool(refresh_token_mask.any().item())
                self.skip_this_step = not should_calculate
            else:
                self.spatial_refresh_token_mask = None
                self.spatial_refresh_latent_mask = None
                should_calculate = True
                self.skip_this_step = False
        else:
            refresh_token_mask = self.spatial_refresh_token_mask
            refresh_latent_mask = self.spatial_refresh_latent_mask
            should_calculate = not self.skip_this_step

        valid_tokens = int(seq_lens[0].item())
        refreshed = valid_tokens if refresh_token_mask is None else int(refresh_token_mask.sum().item())
        self.spatial_refreshed_tokens += refreshed
        self.spatial_total_tokens += valid_tokens

    if hybrid_enabled:
        valid_tokens = int(seq_lens[0].item())
        if self.hybrid_decision == 'reuse':
            refreshed = 0
        elif self.hybrid_decision == 'partial':
            refreshed = int(refresh_token_mask.sum().item())
        else:
            refreshed = valid_tokens
        self.hybrid_refreshed_tokens += refreshed
        self.hybrid_total_tokens += valid_tokens

    # Time embeddings
    with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # Context embeddings
    context_lens = None
    context = self.text_embedding(
        torch.stack([
            torch.cat(
                [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ]))

    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)
        context = torch.concat([context_clip, context], dim=1)

    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=self.freqs,
        context=context,
        context_lens=context_lens)

    # --- Main computation: skip or calculate ---
    if not should_calculate:
        # SKIP: apply cached residual
        cached_residual = self.cached_residual_cond if is_cond else self.cached_residual_uncond
        x = x + cached_residual
    else:
        # CALCULATE: run transformer blocks and update cache
        ori_x_patched = x.clone()
        used_partial_query = False
        if (getattr(self, 'partial_query_enabled', False) and
                hybrid_enabled and self.hybrid_decision == 'partial'):
            block_residuals = (self.block_residuals_cond if is_cond
                               else self.block_residuals_uncond)
            x, block_residuals = partial_query_stack(
                self.blocks, x, refresh_token_mask, block_residuals, **kwargs)
            if is_cond:
                self.block_residuals_cond = block_residuals
            else:
                self.block_residuals_uncond = block_residuals
            used_partial_query = True
        elif getattr(self, 'partial_query_enabled', False):
            x, block_residuals = dense_stack_with_residuals(
                self.blocks, x, **kwargs)
            if is_cond:
                self.block_residuals_cond = block_residuals
            else:
                self.block_residuals_uncond = block_residuals
        else:
            for block in self.blocks:
                x = block(x, **kwargs)

        new_residual = x - ori_x_patched

        # Oracle: stock Wan attention computes all tokens, then this commits
        # fresh residuals only for the selected spatio-temporal blocks.
        if (local_refresh_enabled and refresh_token_mask is not None and
                not used_partial_query):
            cached_residual = self.cached_residual_cond if is_cond else self.cached_residual_uncond
            new_residual = torch.where(refresh_token_mask, new_residual, cached_residual)
            x = ori_x_patched + new_residual

        # Store residual (separate for cond/uncond since outputs differ)
        if is_cond:
            self.cached_residual_cond = new_residual.detach()
            # Update z/t reference point and refresh J norms for this timestep
            if local_refresh_enabled and self.cached_z is not None and refresh_latent_mask is not None:
                self.cached_z = torch.where(refresh_latent_mask, z_t.detach(), self.cached_z)
            else:
                self.cached_z = z_t.detach()
            self.cached_t = t_val.detach()

            if hybrid_enabled:
                current_t_map = torch.full_like(z_t[:1], t_val.item())
                if (local_refresh_enabled and self.cached_t_map is not None and
                        refresh_latent_mask is not None):
                    self.cached_t_map = torch.where(
                        refresh_latent_mask[:1], current_t_map, self.cached_t_map)
                else:
                    self.cached_t_map = current_t_map
            if not spatial_enabled:
                current_t = t_val.item()
                nearest_index = np.argmin(np.abs(self.sencache_timesteps_array - current_t))
                self.cached_J_z_norm = self.J_z_norm[nearest_index]
                self.cached_J_t_norm = self.J_t_norm[nearest_index]
        else:
            self.cached_residual_uncond = new_residual.detach()

    # --- Post-processing & step counter ---
    x = self.head(x, e)
    x = self.unpatchify(x, grid_sizes)

    # Motion estimation using predicted x0 (after unpatchify, velocity is in latent space).
    # MotionCache metric: per-position |frame diff| / |previous frame|, i.e. a
    # contrast-invariant relative motion map (see motion_cache.py). Only with
    # --motion_cache, and only on steps where we actually calculate (not skip),
    # so the estimate is based on real model output. Steps before motion_warmup
    # progress are ignored (x0_pred is noise-dominated); until then
    # global_motion_mean stays 0 -> threshold factor 1 (plain SenCache).
    if (getattr(self, 'motion_cache_on', False) and is_cond
            and should_calculate
            and self.cnt / self.num_steps >= self.motion_warmup):
        velocity = x[0].detach().float()
        x0_pred = compute_x0_prediction(z_t.float(), velocity, t_val.item())
        diff_map, base_map, motion_map = compute_motion_maps_from_x0(x0_pred)
        if getattr(self, 'motion_dump_dir', None):
            tag = str(getattr(self, 'motion_tag', 'video')).replace(':', '_')
            tag = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in tag)
            torch.save(
                {
                    'step': self.cnt,
                    'progress': self.cnt / self.num_steps,
                    'diff': diff_map.detach().cpu(),
                    'base': base_map.detach().cpu(),
                },
                os.path.join(self.motion_dump_dir, f'{tag}_step{self.cnt:02d}.pt'))
        current_motion = aggregate_motion_map(
            motion_map, agg=self.motion_agg, q=self.motion_quantile,
            diff_map=diff_map, base_map=base_map)
        self.motion_raw.append({
            'step': self.cnt,
            'mean': aggregate_motion_map(motion_map, 'mean'),
            'top1': aggregate_motion_map(
                motion_map, 'top1', diff_map=diff_map, base_map=base_map),
        })
        self.global_motion_mean = update_motion_statistics(
            self.motion_history, current_motion)

    self.cnt += 1
    if self.cnt >= self.num_steps:
        # Log skip count for this generation
        self.all_skip_counts.append(self.current_skip_count)
        total_calls = self.num_steps
        skip_pct = 100 * self.current_skip_count / total_calls if total_calls > 0 else 0
        logging.info(
            f"[SenCache] Generation complete: "
            f"skipped {self.current_skip_count}/{total_calls} calls "
            f"({skip_pct:.1f}%)"
        )
        if getattr(self, 'motion_cache_on', False):
            stats = log_motion_statistics(self.motion_history)
            factors = self.motion_factors or [1.0]
            raw = self.motion_raw or []
            keys = sorted({k for r in raw for k in r if k != 'step'})
            aggs = {
                key: (sum(r.get(key, 0.0) for r in raw) / len(raw)
                      if raw else 0.0)
                for key in keys
            }
            agg_str = ' '.join(f'{k}={aggs[k]:.4f}' for k in keys)
            logging.info(
                f"[MotionCache] video={getattr(self, 'motion_tag', '?')} "
                f"level({self.motion_agg}) avg={stats['avg_motion']:.4f} "
                f"max={stats['max_motion']:.4f} min={stats['min_motion']:.4f} "
                f"samples={stats['samples']} | {agg_str} | "
                f"per_step={[round(r['mean'], 4) for r in raw]} | "
                f"factor avg={sum(factors) / len(factors):.3f} "
                f"range={min(factors):.3f}..{max(factors):.3f}"
            )
            dbg = self.motion_debug or []
            if dbg:
                logging.info(
                    f"[MotionDebug] video={getattr(self, 'motion_tag', '?')} "
                    f"decisions={len(dbg)} skipped={sum(d['skip'] for d in dbg)}"
                )
                for d in dbg:
                    logging.info(
                        f"  step={d['step']:2d} p={d['progress']:.2f} "
                        f"motion={d['motion']:.4f} err={d['err']:9.1f} "
                        f"thr={d['thr']:9.1f} factor={d['factor']:.2f} "
                        f"K={d['K']} {'SKIP' if d['skip'] else 'FULL'}"
                    )
        # Reset all state for next generation
        self.current_skip_count = 0
        self.cnt = 0
        self.cached_z = None
        self.cached_t = None
        self.cached_t_map = None
        self.cached_residual_cond = None
        self.cached_residual_uncond = None
        self.block_residuals_cond = None
        self.block_residuals_uncond = None
        self.cached_J_z_norm = None
        self.cached_J_t_norm = None
        self.accumulated_skips = 0
        self.skip_this_step = False
        if getattr(self, 'motion_cache_on', False):
            self.global_motion_mean = 0.0
            self.motion_history = []
            self.motion_factors = []
            self.motion_raw = []
            self.motion_debug = []
        if spatial_enabled:
            ratio = (self.spatial_refreshed_tokens / self.spatial_total_tokens
                     if self.spatial_total_tokens else 0.0)
            logging.info(
                f"[SpatialCache] theoretical refreshed tokens: "
                f"{self.spatial_refreshed_tokens}/{self.spatial_total_tokens} "
                f"({100 * ratio:.1f}%); DiT execution is oracle/full-density")
            self.all_spatial_refresh_ratios.append(ratio)
            self.spatial_refreshed_tokens = 0
            self.spatial_total_tokens = 0
            self.spatial_refresh_token_mask = None
            self.spatial_refresh_latent_mask = None
        if hybrid_enabled:
            ratio = (self.hybrid_refreshed_tokens / self.hybrid_total_tokens
                     if self.hybrid_total_tokens else 0.0)
            partial_backend = ("partial-query" if self.partial_query_enabled
                               else "oracle/full-density")
            dense_calls = (self.hybrid_full_calls if self.partial_query_enabled
                           else self.hybrid_full_calls + self.hybrid_partial_calls)
            error_range = "n/a"
            if self.hybrid_sensitivity_errors:
                error_range = (f"{min(self.hybrid_sensitivity_errors):.2f}.."
                               f"{max(self.hybrid_sensitivity_errors):.2f}")
            logging.info(
                f"[HybridCache] calls: reuse={self.hybrid_reuse_calls}, "
                f"partial={self.hybrid_partial_calls}, full={self.hybrid_full_calls}; "
                f"actual dense DiT calls={dense_calls}/{self.num_steps}; "
                f"partial backend={partial_backend}; "
                f"theoretical refreshed tokens={100 * ratio:.1f}%; "
                f"sensitivity range={error_range}")
            self.all_hybrid_refresh_ratios.append(ratio)
            self.hybrid_reuse_calls = 0
            self.hybrid_partial_calls = 0
            self.hybrid_full_calls = 0
            self.hybrid_refreshed_tokens = 0
            self.hybrid_total_tokens = 0
            self.hybrid_sensitivity_errors = []
            self.hybrid_decision = 'full'
            self.hybrid_refresh_ratio = None
            self.spatial_refresh_token_mask = None
            self.spatial_refresh_latent_mask = None

    return [u.float() for u in x]


# =============================================================================
# Argument parsing & validation
# =============================================================================

def _validate_args(args):
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    assert args.task in WAN_CONFIGS, f"Unsupported task: {args.task}"

    if args.sample_steps is None:
        args.sample_steps = 40 if "i2v" in args.task else 50

    if args.sample_shift is None:
        args.sample_shift = 5.0
        if "i2v" in args.task and args.size in ["832*480", "480*832"]:
            args.sample_shift = 3.0
        elif "flf2v" in args.task or "vace" in args.task:
            args.sample_shift = 16

    if args.frame_num is None:
        args.frame_num = 1 if "t2i" in args.task else 81

    if "t2i" in args.task:
        assert args.frame_num == 1, f"Unsupported frame_num {args.frame_num} for task {args.task}"

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)

    assert args.size in SUPPORTED_SIZES[args.task], \
        f"Unsupported size {args.size} for task {args.task}, supported: {', '.join(SUPPORTED_SIZES[args.task])}"


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an image or video from a text prompt or image using Wan")

    # I/O arguments
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="JSON array, JSONL, or text file containing prompts. Overrides --prompt, --image, etc.")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory to save generated videos/images.")
    parser.add_argument("--save_file", type=str, default=None,
                        help="Output file path (only used if --prompt_file is not set).")

    # Task & model arguments
    parser.add_argument("--task", type=str, default="t2v-14B",
                        choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--size", type=str, default="1280*720",
                        choices=list(SIZE_CONFIGS.keys()))
    parser.add_argument("--frame_num", type=int, default=None,
                        help="Number of frames to generate (should be 4n+1).")
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--offload_model", type=str2bool, default=None)

    # Parallelism
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--ring_size", type=int, default=1)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--dit_fsdp", action="store_true", default=False)

    # Input sources
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--first_frame", type=str, default=None)
    parser.add_argument("--last_frame", type=str, default=None)
    parser.add_argument("--src_video", type=str, default=None)
    parser.add_argument("--src_mask", type=str, default=None)
    parser.add_argument("--src_ref_images", type=str, default=None)

    # Prompt extension
    parser.add_argument("--use_prompt_extend", action="store_true", default=False)
    parser.add_argument("--prompt_extend_method", type=str, default="local_qwen",
                        choices=["dashscope", "local_qwen"])
    parser.add_argument("--prompt_extend_model", type=str, default=None)
    parser.add_argument("--prompt_extend_target_lang", type=str, default="zh",
                        choices=["zh", "en"])

    # Sampling
    parser.add_argument("--sample_solver", type=str, default='unipc',
                        choices=['unipc', 'dpm++'])
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--base_seed", type=int, default=42)

    # Profiling
    parser.add_argument("--measure_latency", type=str2bool, default=True)
    parser.add_argument("--measure_flops", type=str2bool, default=True)

    # SenCache arguments
    parser.add_argument("--sencache_thresh_start", type=float, default=0.005,
                        help="SenCache: error threshold for early steps.")
    parser.add_argument("--sencache_thresh_main", type=float, default=0.07,
                        help="SenCache: error threshold for later steps.")
    parser.add_argument("--sencache_K", type=int, default=10,
                        help="SenCache: maximum consecutive steps to skip.")
    parser.add_argument("--no_sencache", action="store_true", default=False,
                        help="Disable SenCache (run standard inference).")
    parser.add_argument("--spatial_cache", action="store_true", default=False,
                        help="Use oracle block-wise latent-change refresh instead of SenCache.")
    parser.add_argument("--spatial_cache_ratio", type=float, default=0.25,
                        help="Fraction of spatio-temporal blocks refreshed per step.")
    parser.add_argument("--spatial_cache_block", type=str, default="1,4,4",
                        help="Token-grid block shape as T,H,W (default: 1,4,4).")
    parser.add_argument("--hybrid_cache", action="store_true", default=False,
                        help="SenCache with sensitivity-guided local block refresh.")
    parser.add_argument("--hybrid_full_multiplier", type=float, default=2.0,
                        help="Full-refresh threshold as a multiple of the SenCache threshold.")
    parser.add_argument("--hybrid_min_ratio", type=float, default=0.10,
                        help="Minimum block fraction for a local refresh.")
    parser.add_argument("--partial_query_attention", action="store_true", default=False,
                        help="Use experimental partial-query execution for Hybrid local refreshes.")

    # Motion arguments (independent of spatial cache, used for global skip control)
    parser.add_argument("--motion_cache", action="store_true", default=False,
                        help="Enable motion-guided skip (SenCache enhancement).")
    parser.add_argument("--motion_alpha", type=float, default=4.0,
                        help="Motion: steepness of the threshold mapping "
                             "(factor = (ref/motion)**(alpha*ramp)).")
    parser.add_argument("--motion_ref", type=float, default=0.8,
                        help="Motion: reference motion level; above it skip less, below it skip more.")
    parser.add_argument("--motion_decay", type=float, default=0.0,
                        help="Motion: late-stage decay rate (0 keeps the effect constant).")
    parser.add_argument("--motion_ramp_start", type=float, default=0.3,
                        help="Motion: progress at which modulation starts (x0 motion "
                             "is blur-dominated before this).")
    parser.add_argument("--motion_ramp_end", type=float, default=0.5,
                        help="Motion: progress at which modulation reaches full strength.")
    parser.add_argument("--motion_agg", type=str, default="mean",
                        help="Motion: aggregate of the relative motion map "
                             "('mean' or 'pXX', e.g. p90).")
    parser.add_argument("--motion_dump_dir", type=str, default=None,
                        help="Motion: save per-step diff/base maps here for calibration.")
    parser.add_argument("--motion_quantile", type=float, default=0.95,
                        help="Motion: quantile used when --motion_agg is pXX (unused for mean).")
    parser.add_argument("--prompt_indices", type=str, default=None,
                        help="Comma-separated prompt indices to run (e.g. '5,6,7'). "
                             "Lets new prompts be added to --prompt_file without "
                             "regenerating the existing ones.")
    parser.add_argument("--stats_suffix", type=str, default="",
                        help="Suffix for rank_<r>_sencache_stats<suffix>.txt so "
                             "partial runs do not overwrite earlier stats.")
    parser.add_argument("--motion_warmup", type=float, default=0.2,
                        help="Motion: ignore steps before this denoising progress (noisy x0).")

    args = parser.parse_args()
    _validate_args(args)
    return args


# =============================================================================
# Profiling helpers
# =============================================================================

def _profile_generate(fn, measure_latency=True, measure_flops=True):
    if not (measure_latency or measure_flops):
        return fn(), None, None

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    if measure_flops:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, with_flops=True) as prof:
            result = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        total_flops = sum(getattr(evt, "flops", 0) or 0 for evt in prof.key_averages())
        gflops = total_flops / 1e9 if total_flops > 0 else None
        return result, end - start, gflops

    result = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()
    return result, end - start if measure_latency else None, None


def _log_generation_perf(item_index, latency_s, gflops, measure_flops):
    if latency_s is None and gflops is None:
        return
    parts = []
    if latency_s is not None:
        parts.append(f"latency={latency_s * 1000:.2f} ms")
    if measure_flops:
        parts.append(f"gflops={gflops:.2f}" if gflops is not None else "gflops=N/A")
    logging.info(f"[Item {item_index}] generate perf: {', '.join(parts)}")


def _init_logging(rank):
    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s] [RANK {rank}] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)])


# =============================================================================
# SenCache model patching
# =============================================================================

def _apply_sencache(pipeline, args, rank):
    """Monkey-patch the model with SenCache forward pass and Jacobian data."""
    if "t2v" not in args.task and "t2i" not in args.task:
        logging.warning(f"Task {args.task} does not support SenCache. Running standard inference.")
        return False

    logging.info(f"Rank {rank}: Applying SenCache patches...")

    try:
        # Standalone spatial mode does not require precomputed Jacobian sensitivities.
        jacobian_path = "./sensitivity_wan21.npz"
        data = np.load(jacobian_path)
    except FileNotFoundError as e:
        if not args.spatial_cache or args.hybrid_cache:
            logging.error(f"FATAL: Jacobian .npz file not found: {e.filename}")
            raise
        data = None

    SCALING_FACTOR = 1447.97790038 #set based on the shape of the latent to denormalize the threshold
    threshold_start = args.sencache_thresh_start * SCALING_FACTOR
    threshold_main = args.sencache_thresh_main * SCALING_FACTOR

    model = pipeline.model
    model.__class__.forward = sencache_forward

    # Jacobian norms (conditional only — used for both cond and uncond decisions)
    model.J_z_norm = data['J_x_norm'].tolist() if data is not None else []
    model.J_t_norm = data['J_t_norm'].tolist() if data is not None else []
    model.sencache_timesteps_array = data['timesteps'] if data is not None else np.array([])

    # Thresholds
    model.sencache_threshold_start = threshold_start
    model.sencache_threshold_main = threshold_main
    model.sencache_K = args.sencache_K

    # Cache state
    model.cached_z = None              # last computed conditional z_t
    model.cached_t = None              # last computed conditional t
    model.cached_t_map = None          # per-region reference time for HybridCache
    model.cached_residual_cond = None  # residual from last conditional pass
    model.cached_residual_uncond = None  # residual from last unconditional pass
    model.cached_J_z_norm = None
    model.cached_J_t_norm = None
    model.accumulated_skips = 0
    model.skip_this_step = False       # decision flag shared between cond/uncond

    # Motion state (only when --motion_cache is explicitly enabled)
    model.motion_cache_on = args.motion_cache
    if args.motion_cache:
        model.motion_alpha = args.motion_alpha
        model.motion_decay = args.motion_decay
        model.motion_ref = args.motion_ref
        model.motion_ramp_start = args.motion_ramp_start
        model.motion_ramp_end = args.motion_ramp_end
        model.motion_quantile = args.motion_quantile
        model.motion_agg = args.motion_agg
        model.motion_warmup = args.motion_warmup
        model.motion_tag = '?'
        model.motion_factors = []
        model.global_motion_mean = 0.0
        model.motion_history = []
        model.motion_raw = []
        model.motion_debug = []
        model.motion_dump_dir = args.motion_dump_dir
        if args.motion_dump_dir:
            os.makedirs(args.motion_dump_dir, exist_ok=True)

    if args.spatial_cache and args.hybrid_cache:
        raise ValueError("--spatial_cache and --hybrid_cache are mutually exclusive")
    if args.partial_query_attention and not args.hybrid_cache:
        raise ValueError("--partial_query_attention requires --hybrid_cache")

    # Spatial-cache oracle state, also used by HybridCache local refreshes.
    model.spatial_cache_enabled = args.spatial_cache
    model.hybrid_cache_enabled = args.hybrid_cache
    model.partial_query_enabled = args.partial_query_attention
    try:
        model.spatial_cache_block_shape = tuple(
            int(value.strip()) for value in args.spatial_cache_block.split(','))
    except ValueError as exc:
        raise ValueError("--spatial_cache_block must be T,H,W integers") from exc
    if len(model.spatial_cache_block_shape) != 3 or any(
            value <= 0 for value in model.spatial_cache_block_shape):
        raise ValueError("--spatial_cache_block must contain three positive integers")
    if not 0.0 <= args.spatial_cache_ratio <= 1.0:
        raise ValueError("--spatial_cache_ratio must be in [0, 1]")
    model.spatial_cache_refresh_ratio = args.spatial_cache_ratio
    model.spatial_refresh_token_mask = None
    model.spatial_refresh_latent_mask = None
    model.spatial_refreshed_tokens = 0
    model.spatial_total_tokens = 0
    model.all_spatial_refresh_ratios = []

    if args.hybrid_full_multiplier <= 1.0:
        raise ValueError("--hybrid_full_multiplier must be greater than 1")
    if not 0.0 < args.hybrid_min_ratio <= 1.0:
        raise ValueError("--hybrid_min_ratio must be in (0, 1]")
    model.hybrid_full_multiplier = args.hybrid_full_multiplier
    model.hybrid_min_ratio = args.hybrid_min_ratio
    model.hybrid_decision = 'full'
    model.hybrid_refresh_ratio = None
    model.hybrid_reuse_calls = 0
    model.hybrid_partial_calls = 0
    model.hybrid_full_calls = 0
    model.hybrid_refreshed_tokens = 0
    model.hybrid_total_tokens = 0
    model.hybrid_sensitivity_errors = []
    model.all_hybrid_refresh_ratios = []
    model.block_residuals_cond = None
    model.block_residuals_uncond = None

    # Counters
    model.cnt = 0
    model.current_skip_count = 0
    model.all_skip_counts = []

    # Step boundaries
    total_calls = args.sample_steps * 2
    model.num_steps = total_calls
    model.threshold_switch_step = int(round(total_calls * 0.2))

    retention_steps = 0  # 2 calls = 1 denoising step
    model.ret_steps = retention_steps
    model.cutoff_steps = total_calls - retention_steps

    logging.info(f"  SenCache config:")
    logging.info(f"    thresh_start = {args.sencache_thresh_start} (raw) -> {threshold_start:.2f} (scaled)")
    logging.info(f"    thresh_main  = {args.sencache_thresh_main} (raw) -> {threshold_main:.2f} (scaled)")
    logging.info(f"    max consecutive skips (K) = {model.sencache_K}")
    logging.info(f"    skip zone = steps {model.ret_steps} to {model.cutoff_steps - 1}")
    if model.spatial_cache_enabled:
        logging.info(
            f"    spatial oracle = ON, block={model.spatial_cache_block_shape}, "
            f"refresh_ratio={model.spatial_cache_refresh_ratio}")
    if model.hybrid_cache_enabled:
        logging.info(
            f"    hybrid cache = ON, block={model.spatial_cache_block_shape}, "
            f"min_ratio={model.hybrid_min_ratio}, "
            f"full_multiplier={model.hybrid_full_multiplier}, "
            f"partial_backend={'partial-query' if model.partial_query_enabled else 'oracle'}")
    # Motion config (independent of spatial cache)
    if args.motion_cache:
        if not motion_cache_enabled:
            raise ValueError("--motion_cache requires motion_cache.py")
        logging.info(
            f"    motion cache = ON, alpha={args.motion_alpha}, "
            f"ref={args.motion_ref}, decay={args.motion_decay}, "
            f"agg={args.motion_agg}, warmup={args.motion_warmup}")

    return True


# =============================================================================
# Prompt loading
# =============================================================================

def _load_prompts(args, rank, world_size):
    """Load prompts from file or CLI args, and shard across ranks."""
    all_prompts = []

    if args.prompt_file:
        logging.info(f"Rank {rank} loading prompts from {args.prompt_file}")
        with open(args.prompt_file, 'r') as f:
            raw = f.read()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            entries = parsed
        elif isinstance(parsed, (dict, str)):
            entries = [parsed]
        else:
            entries = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    entries.append(line)
        for i, entry in enumerate(entries):
            if isinstance(entry, str):
                data = {"prompt": entry}
            elif isinstance(entry, dict):
                data = entry.copy()
                if "prompt" not in data:
                    raise ValueError(f"Prompt entry {i} is missing 'prompt'")
            else:
                raise ValueError(f"Prompt entry {i} must be a string or object")
            data.setdefault("vbench_original_index", i)
            all_prompts.append(data)
        logging.info(f"Rank {rank} loaded {len(all_prompts)} prompts.")
    else:
        logging.info("No --prompt_file given, running in single-prompt mode.")
        single = {
            "vbench_original_index": "single",
            "prompt": args.prompt,
            "image": args.image,
            "first_frame": args.first_frame,
            "last_frame": args.last_frame,
            "src_video": args.src_video,
            "src_mask": args.src_mask,
            "src_ref_images": args.src_ref_images,
        }
        all_prompts = [single]

    # Optional subset selection, so new prompts can be added to an existing
    # prompt file without regenerating the ones already on disk.
    if args.prompt_indices:
        wanted = {int(s) for s in args.prompt_indices.split(',') if s.strip()}
        all_prompts = [p for p in all_prompts
                       if p.get('vbench_original_index') in wanted]
        missing = wanted - {p.get('vbench_original_index') for p in all_prompts}
        if missing:
            logging.warning(f"Rank {rank}: indices not found: {sorted(missing)}")
        logging.info(f"Rank {rank} filtered to indices {sorted(wanted)} "
                     f"({len(all_prompts)} prompts).")

    # Shard across ranks
    my_prompts = all_prompts[rank::world_size]
    logging.info(f"Rank {rank} processing {len(my_prompts)} prompts (seed={args.base_seed}).")
    return my_prompts


# =============================================================================
# Pipeline creation
# =============================================================================

def _create_pipeline(args, cfg, device):
    """Create the appropriate Wan pipeline for the task."""
    common_kwargs = dict(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=device,
        rank=0,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
    )

    if "t2v" in args.task or "t2i" in args.task:
        return wan.WanT2V(**common_kwargs)
    elif "i2v" in args.task:
        return wan.WanI2V(**common_kwargs)
    elif "flf2v" in args.task:
        return wan.WanFLF2V(**common_kwargs)
    elif "vace" in args.task:
        return wan.WanVace(**common_kwargs)
    else:
        raise ValueError(f"Unknown task type: {args.task}")


# =============================================================================
# Saving
# =============================================================================

def _save_output(video, args, item_prompt, item_index, cfg, rank, use_sencache):
    """Save a generated image or video to disk."""
    if video is None:
        return

    safe_prompt = "no_prompt"
    if item_prompt:
        safe_prompt = "".join(c for c in item_prompt if c.isalnum() or c in " _-").rstrip()[:50]

    suffix = '.png' if "t2i" in args.task else '.mp4'

    cache_tag = ""
    if use_sencache and args.hybrid_cache:
        block_tag = args.spatial_cache_block.replace(',', 'x')
        backend_tag = "_PQ" if args.partial_query_attention else ""
        cache_tag = (f"_HybridCache{backend_tag}_F{args.hybrid_full_multiplier}"
                     f"_R{args.hybrid_min_ratio}_B{block_tag}").replace(".", "")
    elif use_sencache and args.spatial_cache:
        block_tag = args.spatial_cache_block.replace(',', 'x')
        cache_tag = f"_SpatialCache_R{args.spatial_cache_ratio}_B{block_tag}".replace(".", "")
    elif use_sencache:
        cache_tag = (f"_SenCache_S{args.sencache_thresh_start}"
                     f"_M{args.sencache_thresh_main}"
                     f"_K{args.sencache_K}").replace(".", "")
        if args.motion_cache:
            cache_tag += (f"_Motion_A{args.motion_alpha}_R{args.motion_ref}"
                          f"_D{args.motion_decay}").replace(".", "")

    if args.output_dir:
        idx_str = f"{item_index:04d}" if isinstance(item_index, int) else str(item_index)
        save_file = os.path.join(args.output_dir, f"{idx_str}_{safe_prompt}{cache_tag}{suffix}")
    elif args.save_file and item_index == "single":
        save_file = args.save_file
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_file = f"{args.task}_{args.size.replace('*', 'x')}_{item_index}_{safe_prompt}_{ts}{suffix}"

    logging.info(f"Rank {rank}: Saving to {save_file}")

    if "t2i" in args.task:
        cache_image(tensor=video.squeeze(1)[None], save_file=save_file,
                    nrow=1, normalize=True, value_range=(-1, 1))
    else:
        cache_video(tensor=video[None], save_file=save_file,
                    fps=cfg.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))

    logging.info(f"Rank {rank}: Saved {save_file}")


# =============================================================================
# Main generation
# =============================================================================

def generate(args):
    rank = int(os.getenv("SLURM_PROCID", os.getenv("RANK", 0)))
    world_size = int(os.getenv("SLURM_NTASKS", os.getenv("WORLD_SIZE", 1)))
    local_rank = int(os.getenv("SLURM_LOCALID", os.getenv("LOCAL_RANK", 0)))
    device = local_rank
    _init_logging(rank)

    if args.offload_model is None:
        args.offload_model = (world_size == 1)
        logging.info(f"offload_model not specified, set to {args.offload_model}.")

    if args.ulysses_size > 1 or args.ring_size > 1:
        logging.warning("Ulysses/Ring parallel is not supported in this independent-job mode.")
        assert args.ulysses_size * args.ring_size == world_size
        from xfuser.core.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    # Prompt extension
    prompt_expander = None
    if args.use_prompt_extend:
        if DashScopePromptExpander is None:
            raise ModuleNotFoundError(
                "Prompt extension requires 'dashscope' in this Wan installation. "
                "Install it in the active Python environment or omit --use_prompt_extend.")
        if args.prompt_extend_method == "dashscope":
            prompt_expander = DashScopePromptExpander(
                model_name=args.prompt_extend_model,
                is_vl="i2v" in args.task or "flf2v" in args.task)
        elif args.prompt_extend_method == "local_qwen":
            prompt_expander = QwenPromptExpander(
                model_name=args.prompt_extend_model,
                is_vl="i2v" in args.task,
                device=rank)
        else:
            raise NotImplementedError(f"Unsupported prompt_extend_method: {args.prompt_extend_method}")

    cfg = WAN_CONFIGS[args.task]
    if args.ulysses_size > 1:
        assert cfg.num_heads % args.ulysses_size == 0

    logging.info(f"Generation job args: {args}")
    logging.info(f"Generation model config: {cfg}")

    # Load prompts
    my_prompts = _load_prompts(args, rank, world_size)

    # Create output directory
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    # Create pipeline
    logging.info(f"Rank {rank}: Creating pipeline for task {args.task}")
    pipeline = _create_pipeline(args, cfg, device)

    # Apply SenCache (default unless --no_sencache)
    use_sencache = False
    if not args.no_sencache:
        use_sencache = _apply_sencache(pipeline, args, rank)
    else:
        logging.info(f"Rank {rank}: SenCache disabled. Running standard inference.")

    # --- Generation loop ---
    logging.info(f"Rank {rank} starting generation loop for {len(my_prompts)} items.")

    for prompt_idx, prompt_data in enumerate(my_prompts):
        item_prompt = prompt_data.get('prompt')
        item_index = prompt_data.get('vbench_original_index', 'unknown')
        pipeline.model.motion_tag = f"{prompt_idx:04d}:{str(item_prompt)[:30]}"
        item_seed = args.base_seed

        logging.info(f"Rank {rank} [{prompt_idx + 1}/{len(my_prompts)}]: "
                     f"index={item_index}, prompt='{str(item_prompt)[:50]}...'")

        try:
            video = None

            if "t2v" in args.task or "t2i" in args.task:
                if item_prompt is None:
                    logging.warning(f"Skipping item {item_index}: missing 'prompt'.")
                    continue

                current_prompt = item_prompt
                if prompt_expander:
                    logging.info(f"[Item {item_index}] Extending prompt...")
                    out = prompt_expander(current_prompt,
                                         tar_lang=args.prompt_extend_target_lang,
                                         seed=item_seed)
                    if out.status:
                        current_prompt = out.prompt
                    logging.info(f"[Item {item_index}] Extended: {current_prompt}")

                video, latency_s, gflops = _profile_generate(
                    lambda: pipeline.generate(
                        current_prompt,
                        size=SIZE_CONFIGS[args.size],
                        frame_num=args.frame_num,
                        shift=args.sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=args.sample_steps,
                        guide_scale=args.sample_guide_scale,
                        seed=item_seed,
                        offload_model=args.offload_model),
                    measure_latency=args.measure_latency,
                    measure_flops=args.measure_flops)
                _log_generation_perf(item_index, latency_s, gflops, args.measure_flops)

            elif "i2v" in args.task:
                item_image_path = prompt_data.get('image')
                if item_prompt is None or item_image_path is None:
                    logging.warning(f"Skipping item {item_index}: missing 'prompt' or 'image'.")
                    continue

                img = Image.open(item_image_path).convert("RGB")
                current_prompt = item_prompt
                if prompt_expander:
                    out = prompt_expander(current_prompt,
                                         tar_lang=args.prompt_extend_target_lang,
                                         image=img, seed=item_seed)
                    if out.status:
                        current_prompt = out.prompt

                video, latency_s, gflops = _profile_generate(
                    lambda: pipeline.generate(
                        current_prompt, img,
                        max_area=MAX_AREA_CONFIGS[args.size],
                        frame_num=args.frame_num,
                        shift=args.sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=args.sample_steps,
                        guide_scale=args.sample_guide_scale,
                        seed=item_seed,
                        offload_model=args.offload_model),
                    measure_latency=args.measure_latency,
                    measure_flops=args.measure_flops)
                _log_generation_perf(item_index, latency_s, gflops, args.measure_flops)

            elif "flf2v" in args.task:
                item_ff = prompt_data.get('first_frame')
                item_lf = prompt_data.get('last_frame')
                if item_prompt is None or item_ff is None or item_lf is None:
                    logging.warning(f"Skipping item {item_index}: missing 'prompt', 'first_frame', or 'last_frame'.")
                    continue

                first_frame = Image.open(item_ff).convert("RGB")
                last_frame = Image.open(item_lf).convert("RGB")
                current_prompt = item_prompt
                if prompt_expander:
                    out = prompt_expander(current_prompt,
                                         tar_lang=args.prompt_extend_target_lang,
                                         image=[first_frame, last_frame], seed=item_seed)
                    if out.status:
                        current_prompt = out.prompt

                video, latency_s, gflops = _profile_generate(
                    lambda: pipeline.generate(
                        current_prompt, first_frame, last_frame,
                        max_area=MAX_AREA_CONFIGS[args.size],
                        frame_num=args.frame_num,
                        shift=args.sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=args.sample_steps,
                        guide_scale=args.sample_guide_scale,
                        seed=item_seed,
                        offload_model=args.offload_model),
                    measure_latency=args.measure_latency,
                    measure_flops=args.measure_flops)
                _log_generation_perf(item_index, latency_s, gflops, args.measure_flops)

            elif "vace" in args.task:
                if item_prompt is None:
                    logging.warning(f"Skipping item {item_index}: missing 'prompt'.")
                    continue

                current_prompt = item_prompt
                if prompt_expander and args.use_prompt_extend != 'plain':
                    current_prompt = prompt_expander.forward(current_prompt)

                item_src_ref = prompt_data.get('src_ref_images')
                src_video, src_mask, src_ref_images = pipeline.prepare_source(
                    [prompt_data.get('src_video')],
                    [prompt_data.get('src_mask')],
                    [None if item_src_ref is None else item_src_ref.split(',')],
                    args.frame_num, SIZE_CONFIGS[args.size], device)

                video, latency_s, gflops = _profile_generate(
                    lambda: pipeline.generate(
                        current_prompt, src_video, src_mask, src_ref_images,
                        size=SIZE_CONFIGS[args.size],
                        frame_num=args.frame_num,
                        shift=args.sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=args.sample_steps,
                        guide_scale=args.sample_guide_scale,
                        seed=item_seed,
                        offload_model=args.offload_model),
                    measure_latency=args.measure_latency,
                    measure_flops=args.measure_flops)
                _log_generation_perf(item_index, latency_s, gflops, args.measure_flops)

            _save_output(video, args, item_prompt, item_index, cfg, rank, use_sencache)

        except Exception as e:
            logging.error(f"Rank {rank} FAILED on item {item_index}: {e}", exc_info=True)
            continue

    logging.info(f"Rank {rank} finished generation loop.")

    # --- Summary: skip statistics ---
    all_skip_counts = getattr(pipeline.model, 'all_skip_counts', None)
    all_hybrid_refresh_ratios = getattr(
        pipeline.model, 'all_hybrid_refresh_ratios', None)
    if all_skip_counts and len(all_skip_counts) > 0:
        total_calls = args.sample_steps * 2
        avg_skips = np.mean(all_skip_counts)
        logging.info(f"[SenCache Summary] Rank {rank}: "
                     f"{len(all_skip_counts)} videos, "
                     f"avg skipped = {avg_skips:.1f}/{total_calls} calls "
                     f"({100 * avg_skips / total_calls:.1f}%)")
        logging.info(f"  Per-video skip counts: {all_skip_counts}")

        if args.output_dir:
            save_path = os.path.join(
                args.output_dir,
                f"rank_{rank}_sencache_stats{args.stats_suffix}.txt")
            with open(save_path, "w") as f:
                f.write(f"Rank: {rank}\n")
                f.write(f"Videos processed: {len(all_skip_counts)}\n")
                f.write(f"Average skipped calls per video: {avg_skips:.2f} / {total_calls}\n")
                f.write(f"Skip percentage: {100 * avg_skips / total_calls:.1f}%\n")
                f.write(f"Per-video skip counts: {all_skip_counts}\n")
                if args.hybrid_cache and all_hybrid_refresh_ratios:
                    f.write("Hybrid theoretical refreshed-token ratios: "
                            f"{all_hybrid_refresh_ratios}\n")
            logging.info(f"Rank {rank}: Saved SenCache stats to {save_path}")
    elif use_sencache:
        logging.warning(f"Rank {rank}: No videos processed, no SenCache stats to report.")


if __name__ == "__main__":
    args = _parse_args()
    generate(args)
