# H3 five-method experiment

Eight synthetic, native uncached clips were used for source-video sensitivity
calibration. Evaluation uses the disjoint dancer/cyclist prompts and seeds
1001/1002 from [calibration/spec.json](calibration/spec.json), one request per
method per prompt. Parameters were frozen before held-out evaluation. These
are the completed source-video experiment's results, with portable scripts and
compact evidence; packaging did not rerun GPU inference.

## Configuration

- Native H3 FL2VA, lossless T2VA, 768p / 16:9, requested 5 s, 50-point sampling
  grid (49 actual forwards), 50 DiT blocks. Output: 1344 × 768, 124 frames at
  24 fps, 32 kHz stereo audio.
- Four RTX 5090 GPUs with 32 GiB each; tensor parallel size 4, Ulysses degree 1.
  Layerwise CPU offload of DiT, text encoder and VAEs; one-layer prefetch,
  zero resident DiT layers; compilation disabled. CUDA residual caches have
  a 21 GiB per-rank budget. Transfers on reuse are not eliminated.
- Python 3.12, PyTorch 2.13.0, SGLang `0.0.0.dev1+g397aeca37`, transformers 5.12.1,
  diffusers 0.37.0, safetensors 0.8.0, huggingface_hub 1.30.0.
  [runtime.json](runtime.json) pins the public SGLang commit and native source hashes.
- Temporal reuse/full thresholds 0.2/0.8 output RMS; the first 20% of steps use
  0.01/0.04. One warmup and one tail full step; at most two consecutive reuses
  and two steps without a full refresh. Sensitivity multiplier 1.0. Spatial
  blocks span `(time,height,width)=(1,4,4)` adjacent video-token coordinates.
  Standalone spatial refresh is 25%; hybrid refresh interpolates from 25% to
  100% between the two thresholds. These are adaptation parameters, not
  officially released H3 SenCache parameters.

## Results

Times are means of two single-request client-observed durations, from POST to
completed polling status, excluding model startup, output download and decoding.
The baseline and cached requests use the same trace instrumentation. SSIM ranges
cover full-clip comparisons against each prompt's paired baseline. Peak memory
is the maximum sampled device usage, not an allocator-only counter.

| Method | Mean seconds | Time reduction | Video SSIM range | Peak MiB/device | Main-block PFLOPs/request | FLOP reduction |
|---|---:|---:|---:|---:|---:|---:|
| Native baseline | 381.470 | — | Reference | 7,726 | 171.738 | — |
| SenCache | 285.072 | 25.27% | 0.952936–0.988362 | 8,974 | 122.670 | 28.57% |
| Spatial oracle | 383.005 | −0.40% | 0.597584–0.819090 | 8,200 | 171.738 | 0.00% |
| Hybrid oracle | 305.599 | 19.89% | 0.929304–0.986652 | 8,966 | 133.185 | 22.45% |
| Hybrid partial-query | 263.001 | 31.06% | 0.890790–0.973286 | 29,400 | 111.928 | 34.83% |

An oracle partial step still executes dense computation, then merges selected
outputs into the cache. The spatial oracle therefore saves no main-block FLOPs.
Hybrid partial-query actually computes Q/output projections and FFN only for
selected rows, while K/V still cover all current rows. Whole-stack reuse skips
the main block calculations. The partial-query variant needs substantially
more cache memory; its greater speed comes with a quality tradeoff on these clips.

| Prompt | Baseline full/partial/reuse | SenCache | Spatial oracle | Hybrid oracle | Hybrid partial-query |
|---|---|---|---|---|---|
| Dancer | 49/0/0 | 35/0/14 | 1/48/0 | 25/13/11 | 25/13/11 |
| Cyclist | 49/0/0 | 35/0/14 | 1/48/0 | 24/14/11 | 24/14/11 |

The [original evaluation videos](assets/README.md#five-method-evaluation) include
both prompts under all five methods. Their file hashes match the corresponding
results below. See [experiments/results.json](experiments/results.json) for each request's
duration, actions, work, PSNR, SSIM, audio relative RMS error and Pearson
correlation. These audio statistics compare decoded PCM across the complete clip;
they are not an audiovisual synchronization or perceptual listening score.

## FLOP accounting and reproduction

[experiments/work_counts.json](experiments/work_counts.json) contains executed
row and attention-pair counts for every one of the 490 request steps. Counts
were compacted only after checking that all 50 blocks and four TP ranks agreed.
The original trace audit covered 1,960 rank/step records and 98,000 block records.
[experiments/model_config.json](experiments/model_config.json) records the measured
architecture: hidden width 5,376, 56 heads × 128 dimensions, FFN width 14,336.

For one block with attention width `I`, hidden width `D`, FFN width `F`, executed
row counts `Rq/Rkv/Rout/Rmlp` and attention pairs per head `P`, the terms are:
`2*Rq*D*I + 4*Rkv*D*I + 2*Rout*I*D + 6*Rmlp*D*F + 4*P*I`.
One multiply-add counts as two FLOPs. Local head/FFN shards are summed across TP4
and checked against the full-model formula; the complete model is not counted
four times. PFLOP here is 10^15 operations, not operations per second.

Recompute every published FLOP result on a CPU without loading the model:

```bash
python cache/flops_from_traces.py --output runs/recounted_flops.json
```

For a fresh completed five-method run:

```bash
python cache/flops_from_traces.py --traces-root runs/evaluation \
  --model-config "$H3_MODEL_PATH/FL2VA/transformer/config.json" \
  --output runs/evaluation/flops.json
```

These are **algorithmic main-block FLOPs**, not runtime-profiler or whole-pipeline
measurements. They exclude text encoding/refinement, VAEs, input/output and
timestep/AdaLN projections, norms, softmax, activations, rotary embeddings,
residual operations, cache bookkeeping, solver updates, communication and kernel
padding/recomputation. Do not directly equate this scope with a differently
configured Wan profiler total.

## Scope and limitations

The contribution supplies H3 counterparts for Wan's sensitivity collector and
table, temporal/spatial/hybrid caches, partial-query backend, comparison workflow
and correctness tests. It adds a unified five-method runner and compact quality,
timing and FLOP evidence. It does not claim VBench evaluation, repeated timing
confidence intervals, a broad prompt benchmark, or reproduction on the authors'
original MixKit videos. The eight original calibration clips and ten original
evaluation outputs are included in [assets](assets/README.md). Source and output
media can also be regenerated by the scripts; encoded tensor caches and per-rank
logs remain excluded from Git.
