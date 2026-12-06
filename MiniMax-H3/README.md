# MiniMax-H3 caching and sensitivity calibration

This directory adapts MultiCache's Wan workflows to the native SGLang MiniMax-H3
FL2VA text-to-video-and-audio pipeline. It includes an eight-video sensitivity
table, a source-video collector, five-method evaluation, full-clip video/audio
comparisons and FLOP accounting from executed-work traces.

- [Calibration protocol and regeneration](calibration/README.md)
- [Measured experiment results and limitations](EXPERIMENTS.md)
- [Original calibration and five-method videos](assets/README.md)
- [Frozen prompts/seeds](calibration/spec.json)
- [Runtime version and source pins](runtime.json)

## Methods

| CLI method | Temporal behavior | Partial-step execution |
|---|---|---|
| `baseline` | Every step full | Native uncached computation |
| `sencache` | Sensitivity-guided full or whole-stack reuse | None |
| `spatial_oracle` | First step full; then spatial refresh | Dense stack, then merge selected output rows |
| `hybrid_oracle` | Sensitivity-guided full, refresh or reuse | Dense stack, then merge selected output rows |
| `hybrid_pq` | Sensitivity-guided full, refresh or reuse | Selected Q/output/FFN rows, full current K/V |

Spatial selection and partial-query have different roles: selection chooses which
video blocks to refresh, while the backend determines whether unselected compute
is actually skipped. Text, audio and padding rows remain selected on a partial
step. Hybrid partial-query keeps per-layer residuals for spatial refresh and a
whole-stack residual for reuse. The temporal score uses the last full-computation
reference; spatial selection uses a separately updated per-row reference.

## Requirements

Use Linux, Python 3.12, `tmux`, FFmpeg/FFprobe, and a CUDA-capable H3 SGLang runtime.
The measured configuration uses four 32 GiB RTX 5090 GPUs, TP4, lossless attention,
layerwise CPU offload and no compilation. Other topologies, quantized weights,
reference-conditioned requests and sparse-quality modes are unsupported by this
adapter. A different duration/resolution/time grid requires a new sensitivity
profile; the runtime validates calibrated geometry and clocks.

Install SGLang Diffusion following its
[official instructions](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3),
using public commit
[`397aeca3762478161c2e11021e89d535f1fb6ae6`](https://github.com/sgl-project/sglang/commit/397aeca3762478161c2e11021e89d535f1fb6ae6)
for this adapter. The three checked native source files match that commit.
An arbitrary newer build is not assumed compatible: source hashes are checked
before serving requests. Review the adapter when upgrading rather than bypassing
those checks. Tested package versions are listed in [EXPERIMENTS.md](EXPERIMENTS.md).
Use the activated runtime's `python` and `sglang`; optionally override their
executable paths with `H3_PYTHON` and `H3_SGLANG`. Configure the CUDA toolkit for
that environment, with `nvcc` available and `CUDA_HOME`/`CUDA_PATH` as needed.

Provide an existing complete
[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) checkpoint root
containing `FL2VA/`. The scripts do not download weights. Preflight checks shard
structure, safetensors headers and byte lengths; it does not checksum every
weight byte. The serving adapter wraps native methods in memory and does not
edit the installed package or model files.

## Run the five-method comparison

Create and enter a persistent session **before** starting deployment, source
preparation or inference:

```bash
tmux new -s h3
# Inside that session:
tmux display-message -p '#S'
```

Detach with **Ctrl-b, d**; reattach using `tmux attach -t h3`. Activate your H3
Python environment and run the following from this directory:

```bash
export H3_MODEL_PATH="<existing MiniMax-H3 checkpoint directory>"
export H3_RUN_ROOT="$PWD/runs/evaluation"
export H3_GPUS=0,1,2,3
python run_experiments.py --root "$H3_RUN_ROOT" --prepare
bash cache/start_cache_server.sh
```

The server runs in the foreground in that pane, on localhost port 30126. Open
another tmux pane, activate the same environment and return to this directory:

```bash
python run_experiments.py --root "$PWD/runs/evaluation"
python cache/flops_from_traces.py --traces-root "$PWD/runs/evaluation" \
  --output "$PWD/runs/evaluation/flops.json"
```

The runner submits two held-out prompts for all five methods, restores the
baseline configuration on exit, checks four-rank traces, recomputes temporal
scores, and compares complete video/audio outputs. Use a dedicated service;
source generation and evaluation must not concurrently change its configuration.
`H3_PORT` changes the server port; pass the matching `--url` to clients. When
changing `H3_GPUS`, set it in every pane or pass the same `--gpus` to each runner.

Run directories hold frozen identities, resumable request IDs, media, traces,
comparisons and `summary_all_methods.json`. Restarting the runner reuses completed
matching requests. A changed config, prompt or runner requires a new directory.
Do not overwrite an interrupted run to reset it. Stop a service with Ctrl-C in
its pane after requests finish, before starting another four-GPU service.

For source-video calibration use the [calibration workflow](calibration/README.md).
For a single request, `benchmark.py --help` documents the same resumable client.
`start_server.sh` starts an unmodified native service; the cache/calibration
wrappers explicitly opt into their respective hooks.

## CPU checks and published evidence

With PyTorch and NumPy installed:

```bash
python run_tests.py
python cache/flops_from_traces.py --output runs/recounted_flops.json
```

The tests hide GPUs and cover calibration arithmetic, the real collector against
an analytic predictor, spatial mapping, partial-query attention, cache lifecycle,
trace audits, suite recovery, raw-table aggregation and published FLOP counts.
Two native-helper checks additionally require the pinned SGLang source; they
skip when it is absent. CPU tests do not establish GPU numerical equivalence or
end-to-end timing after packaging.

The 18 original clips used for formal source-video calibration and held-out
comparisons are published in [assets](assets/README.md), with relative paths and
SHA-256 identities in [the media manifest](assets/manifest.json). The `.gitignore`
continues to exclude development experiments, generated run directories, full
logs and encoded caches. Portable scripts construct run paths from CLI arguments
or environment variables; no workstation or server directory is required.
