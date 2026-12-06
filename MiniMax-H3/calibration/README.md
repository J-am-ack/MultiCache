# Source-video sensitivity calibration

Calibration is the measurement process; the sensitivity table is its output.
This implements the source-data finite-difference protocol of
[SenCache's Wan script](https://github.com/vita-epfl/SenCache/blob/3fb96a41511ede1e38f3555c863b1cb7cddfe567/Wan2.1/sensitivity_calculation.py)
for H3's joint video/audio predictor. It uses **eight completed, uncached H3
clips**, rather than the authors' original MixKit clips. The prompts and seeds
are in [spec.json](spec.json); two additional prompts are held out for evaluation.

## What is measured

1. Decode each completed MP4 into pixels and audio. Re-encode with H3's native
   VAEs and latent normalization: video uses the native seed-42 posterior sample;
   audio uses the posterior mean. This reads finished media, not intermediate
   states saved during generation.
2. At each measurement point, create fresh deterministic Gaussian noise and
   construct `x_sigma = (1 - sigma) * clean_latent + sigma * noise`. Video and
   audio use their own native warped sigma values. Each point starts independently
   from the same clean source; it does not continue the previous point's trajectory.
3. Evaluate the native final video/audio velocity prediction `F(x, tau)`.
4. Measure input sensitivity: advance `x` by **one native solver update**, using
   that prediction and the actual next-step interval. Re-evaluate at the
   **unchanged current time**. Set `J_x = ||F(x_next, tau)-F(x, tau)||_2 / ||x_next-x||_2`.
5. Measure time sensitivity: keep **exactly the same input x**, advance both native
   clocks to the next point, and set
   `J_t = ||F(x, tau_next)-F(x, tau)||_2 / (tau_next-tau)`.
6. Repeat over eight source clips. The arithmetic mean at each step gives one
   `J_x_norm` and one `J_t_norm`. Save individual values, standard deviations,
   minima and maxima as well as the means.

The norms combine video and audio target elements, rather than averaging their
separate norms. `tau = 1 - native_float32_linspace(1, 0, 50)` is common unwarped
progress. The native video/audio warp factors are 12 and 3; their model clocks
are `1 - warped_sigma`. The time probe moves both clocks along this common
coordinate. It does not perturb either clock arbitrarily.

The 50-point grid has **49 denoiser evaluations**, so the table has 49 rows. The
last time difference uses the native terminal point. Each row needs three model
evaluations sharing one baseline prediction. Repeating the baseline at rows
0, 24 and 48 checks numerical repeat noise: `(49 * 3 + 3) * 8 = 1,200` logical
evaluations. TP4 shards each evaluation over four devices; this is not 4,800
independent measurements.

The public Wan collector saves per-sample raw values. The arithmetic-mean
aggregation used here is explicit, following the mean aggregation in the
upstream CogVideoX/LTX scripts; it does not infer undocumented provenance for
the authors' published Wan table. These directional finite differences are
empirical sensitivity estimates, not full Jacobians or certified error bounds.

## Published artifacts

| File | Contents |
|---|---|
| `raw_sensitivity_h3.npz` | `raw_data[8,49,2]`, sample IDs, scalar progress and native clocks |
| `sensitivity_h3.npz` | 49 mean pairs, sample counts, standard deviations and ranges |
| `sensitivity_h3.json` | Runtime-readable mean table, geometry and verification metadata |
| `spec.json` | Eight calibration and two evaluation prompts/seeds |
| [`../assets/calibration/`](../assets/README.md#sensitivity-calibration-sources) | The eight original completed MP4s used to measure the published table |

The published run passed all 1,568 rank/step record checks; all four ranks agreed.
The 24 repeat probes had zero observed L2 difference. Tests recompute all 98
mean coefficients from the raw array. The raw/table SHA-256 values are recorded
in `sensitivity_h3.json` and checked by `tests/test_published_results.py`.
The eight original source videos are included in [assets](../assets/README.md),
with prompts, seeds, relative paths and SHA-256 hashes in the
[media manifest](../assets/manifest.json). Encoded latents and per-rank logs remain
excluded from Git. The published values are retained from the measured run;
portable packaging does not represent a fresh calibration measurement.

## Recreate a table

Use the compatible runtime and verified tmux session described in the parent
[README](../README.md). Run commands from `MiniMax-H3`. Activate the same Python
environment and set `H3_MODEL_PATH` in every pane. Keep source generation, calibration and evaluation
as separate run directories and serve only one client at a time.

First generate the ten fixed source/held-out clips with the instrumented,
uncached service. In the server pane:

```bash
export H3_RUN_ROOT="$PWD/runs/sources_service"
python configure.py --method baseline --output "$H3_RUN_ROOT/current_config.json"
bash cache/start_cache_server.sh
```

In another tmux pane, from the same project directory:

```bash
python calibration/prepare_sources.py --project "$PWD" --root "$PWD/runs/sources" \
  --config "$PWD/runs/sources_service/current_config.json"
python calibration/audit_sources.py --project "$PWD" \
  --manifest "$PWD/runs/sources/manifest.json" --traces "$PWD/runs/sources_service/traces"
python calibration/build_config.py --manifest "$PWD/runs/sources/manifest.json" \
  --output-root "$PWD/runs/calibration" --encoded-root "$PWD/runs/encoded" \
  --model-path "$H3_MODEL_PATH"
```

After all source requests finish, stop that service with Ctrl-C in its pane to
release the four GPUs. Start the calibration service there:

```bash
export H3_RUN_ROOT="$PWD/runs/calibration_service"
export H3_OFFICIAL_CALIBRATION_CONFIG="$PWD/runs/calibration/config.json"
bash calibration/start_server.sh
```

In the client pane:

```bash
python calibration/run_samples.py --project "$PWD" --config "$PWD/runs/calibration/config.json"
python calibration/aggregate.py --config "$PWD/runs/calibration/config.json"
```

This yields a complete JSON/NPZ table under `runs/calibration`. Pass its JSON file
to **both** `run_experiments.py --prepare --profile ...` and the subsequent
`run_experiments.py --profile ...` invocation. Stop the calibration service before
starting the evaluation service. Do not replace a bundled table with partial output.

## Resume and provenance

Generation retains request IDs and validates the frozen request, runner and
configuration. Encoded latents bind to the completed-media hash and encoder
identity. Completed measurement points are reused only after identity checks.
After a failed calibration request, retain the same config and encoded directory,
restart the service and use `run_samples.py --attempt attempt_01`; `--sample ID`
can resume one of the eight named samples. Aggregation still requires all eight.
An encoding change requires a new encoded directory. A changed frozen config
requires a new measurement directory. Do not delete resumable data to recover.

## How the table is used

The runtime looks up coefficients at the **last full-computation step** and
measures joint latent change and elapsed `tau` since that reference. It predicts
output RMS change as `(J_x * delta_x_L2 + J_t * delta_tau) / sqrt(output_elements)`.
The frozen policy chooses full computation, spatial refresh, or whole-stack reuse.
Spatial selection updates its per-row reference after refresh; the temporal risk
reference remains the last full computation. No partial-query backend is used
while measuring the table: all calibration predictions are uncached.

The table is specific to this lossless T2VA geometry, time grid and runtime.
Changing duration, resolution, solver schedule or model requires recalibration
and validation. Synthetic calibration and two held-out prompts do not establish
natural-video or benchmark-wide quality guarantees.
