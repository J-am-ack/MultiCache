# Motion-Guided Skip

`--motion_cache` adds a video-level motion estimate that modulates SenCache's
step-skip decisions.

SenCache decides whether to skip a denoising step from a sensitivity error
derived from cached Jacobian norms. That error reflects the **denoising
trajectory**, not the **content** of the video: at a given step it is nearly
the same for a locked-off portrait and for a fast pan, so the skip pattern
comes out identical regardless of what is being generated.

Motion guidance supplies the missing content signal. It is independent of the
spatial cache (which decides *which tokens* to refresh); here it only decides
*whether to refresh at all* on a given step. The intended behaviour is:

- high-motion video → tighter threshold, smaller skip budget, more refreshes
- static video → looser threshold, larger skip budget, more skipped steps

Results are in [`RESULTS.md`](RESULTS.md).

## Where it sits in the pipeline

Each denoising step is two DiT calls (conditional + unconditional), so
`num_steps = sample_steps * 2`. On the **conditional** pass SenCache computes
the sensitivity error and decides skip/full; the unconditional pass follows
that decision.

```
for each step:
    if full call:
        run DiT
        (cond only) if step >= warmup:
            recompute motion from x0_pred, update the running average
    else:  # skip zone
        error = J_z*||z_t - z_cached|| + J_t*|t - t_cached|
        factor = motion_threshold_factor(motion, progress)
        threshold = base_threshold * factor
        K_eff     = max(1, round(K * min(1, factor)))
        skip iff error < threshold and accumulated_skips < K_eff
```

Motion is not recomputed on skipped steps: there is no new model output to
derive it from, and reusing the previous estimate is intentional.

## 1. Motion measurement

Motion is computed from the **predicted clean latent** `x0_pred`, not from the
noisy `z_t` and not from any block hidden state. Wan2.1 is a flow-matching
model, so the DiT output is a velocity:

```
v       = model_output
sigma_t = t / 1000
x0_pred = z_t - sigma_t * v          # [C, T, H, W]
```

Using `x0` keeps early-step motion from being dominated by the noise level.

### Relative motion map

Following `_compute_weights_from_frame_diff` in MotionCache
(`third_party/MotionCache/.../transformer_motion.py`), the per-frame-pair map
is the inter-frame difference normalized by the previous frame's content:

```
diff[t] = mean_C |x0[t] - x0[t-1]|          # [T-1, H, W]
base[t] = mean_C |x0[t-1]| + 1e-8           # [T-1, H, W]
map     = clamp(diff / base, max=10)
```

Relative normalization makes the measure scale- and contrast-invariant: a
static but textured region contributes ~0 instead of dominating. MotionCache
then normalizes token weights *per frame* for token selection; here the map is
kept unnormalized and reduced to a scalar instead.

### Aggregation: `top1`

A plain spatial mean dilutes small fast objects — a distant car occupies a tiny
fraction of the frame and averages out against a large static background. The
default aggregation therefore takes the **top 1% of absolute diff values** and
normalizes by the frame's mean base:

```
k      = max(1, 0.01 * numel(diff))
motion = mean(topk(diff, k)) / (mean(base) + 1e-8)
```

This keeps localized motion while staying comparable across videos. Other
modes (`mean`, `max`, `pXX`, `topXX`) are available through `--motion_agg`.

### Temporal smoothing

Per-step estimates are smoothed over a 5-sample window: a simple mean for the
first five samples, then a weighted EMA (`linspace(0.1, 0.4, 5)`, normalized)
that favours recent steps.

## 2. Turning motion into a skip policy

### Ramp: do not act early

At low `t` the predicted `x0` is blurry, so inter-frame differences reflect
blur rather than content motion — a genuinely fast video can measure *below* a
static one. Modulation is therefore gated on progress:

```
ramp = clamp((progress - ramp_start) / (ramp_end - ramp_start), 0, 1)
```

with `ramp_start = 0.3`, `ramp_end = 0.5`, and `progress = cnt / num_steps`.
Before 0.3 the factor is exactly 1; between 0.3 and 0.5 it grows linearly; at
or above 0.5 it is at full strength.

### Threshold factor

```
strength = alpha * ramp * (1 - progress) ** decay
factor   = (motion_ref / motion) ** strength
factor   = clamp(factor, 0.5, 2.0)
threshold = base_threshold * factor
```

- `motion > motion_ref` → `factor < 1` → tighter threshold → fewer skips
- `motion < motion_ref` → `factor > 1` → looser threshold → more skips

`motion_ref` is the level at which a video is treated as neutral. It should sit
between the static and moving populations; because the motion scale is fixed by
the relative map, this is a stable quantity across prompt sets.

`alpha` controls steepness. Large values drive both populations into the clamp,
which collapses the ordering *within* a class — the mapping saturates and every
video gets the same factor. Keep it low enough that the static side stays
inside the interval rather than pinned at the upper clamp.

`decay` shrinks the effect at late steps. The default is `0`: a decay term
fades the modulation exactly where motion becomes informative.

### Consecutive-skip budget

The threshold alone is not enough, because skip decisions are also capped by
`K` consecutive skips. The budget follows the same factor, so a high-motion
scene cannot buy skipped steps back through `K`:

```
K_eff = max(1, round(K * min(1, factor)))
```

With `K = 3`, `factor >= 1` keeps 3, `0.5 <= factor < 1` gives 2, and
`factor < 0.5` gives 1. `round` rather than `floor`: `floor` drops everything
below `factor = 0.67` straight to 1 and removes the gradation the factor is
meant to express.

## 3. Command line

| flag | default | meaning |
|---|---|---|
| `--motion_cache` | off | enable motion-guided skip |
| `--motion_agg` | `top1` | `mean`, `max`, `pXX`, `topXX` |
| `--motion_ref` | `0.8` | motion level where the factor equals 1 |
| `--motion_alpha` | `4.0` | steepness of the mapping |
| `--motion_decay` | `0.0` | late-stage decay exponent |
| `--motion_ramp_start` | `0.3` | progress where modulation begins |
| `--motion_ramp_end` | `0.5` | progress where it reaches full strength |
| `--motion_warmup` | `0.2` | no motion computed before this progress |
| `--motion_dump_dir` | none | dump per-step `diff`/`base` maps for calibration |
| `--prompt_indices` | none | comma-separated prompt indices to run |
| `--stats_suffix` | `""` | suffix for `rank_<r>_sencache_stats<suffix>.txt` |

`--motion_dump_dir` writes `{tag}_step{NN}.pt` with `diff`, `base`, `step` and
`progress`; `analyze_motion_dump.py` compares candidate aggregates on that data.

`--prompt_indices` lets new prompts be appended to `--prompt_file` without
regenerating the existing ones; file names keep the original index, so partial
runs coexist with earlier outputs.

## 4. Diagnostics

Every conditional decision is logged:

```
[MotionDebug] video=0001:A bright red toy car ... decisions=19 skipped=5
  step=20 p=0.50 motion=0.9790 err=     70.8 thr=    104.0 factor=1.03 K=3 SKIP
  step=30 p=0.75 motion=1.3925 err=    146.8 thr=     78.9 factor=0.78 K=2 FULL
```

`err` against `thr` shows whether a step is skipped because the threshold is
loose; `K` shows whether the budget is what allows it. A step with
`err < thr` but `FULL` is a `K`-limited refresh. `analyze_motion_debug.py`
summarizes these records from a run log.

At the end of each video one `[MotionCache]` line reports the averaged motion
level, the per-step samples, and the factor range.

## 5. Evaluation

```bash
python evaluate_motion.py \
  --ref   ../outputs/dense_smoke \
  --run   sencache=../outputs/sencache_smoke \
  --run   motion=../outputs/motion_ramp \
  --indices 5,6,7,8,9,10 \
  --static 5,6,7 --motion 8,9,10 \
  --stats sencache=../outputs/sencache_smoke/rank_0_sencache_stats_new.txt \
  --stats motion=../outputs/motion_ramp/rank_0_sencache_stats_new.txt
```

Videos are paired across directories by leading prompt index. Output is
per-video PSNR/SSIM against the dense reference, class-group means, and the
skip counts read from the stats files.

## 6. Design notes and limitations

- **PSNR is a weak signal.** It measures trajectory divergence from the dense
  run, not perceptual quality, and does not move monotonically with skip
  count. Use `SSIM` or a perceptual metric to judge, and read group means
  rather than single videos.
- **The motion estimate is per video, not per region.** Local motion inside an
  otherwise static shot is captured only insofar as `top1` surfaces it.
- **Early steps are uninformative.** The ramp is not cosmetic; without it the
  motion ordering inverts, because blur dominates the inter-frame difference.
- **The factor is clamped** to `[0.5, 2.0]`. Widening it trades quality on
  static video for more compute saved, and vice versa.
