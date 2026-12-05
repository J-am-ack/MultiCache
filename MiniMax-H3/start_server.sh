#!/usr/bin/env bash
set -euo pipefail
test -n "${TMUX:-}" || { echo 'Enter and verify tmux first.'; exit 1; }
: "${H3_MODEL_PATH:?Set H3_MODEL_PATH to an existing MiniMax-H3 model directory}"
: "${H3_RUN_ROOT:?Set H3_RUN_ROOT to the run output directory}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_path="$(cd -- "$H3_MODEL_PATH" && pwd)"
mkdir -p "$H3_RUN_ROOT"
run_root="$(cd -- "$H3_RUN_ROOT" && pwd)"
export CUDA_VISIBLE_DEVICES="${H3_GPUS:-0,1,2,3}"
IFS=',' read -r -a selected_gpus <<< "$CUDA_VISIBLE_DEVICES"
test "${#selected_gpus[@]}" -eq 4 || { echo 'This adapter requires four GPUs (TP4).'; exit 1; }
export TMPDIR="$run_root/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$run_root/logs" "$run_root/outputs" "$TMPDIR"
cd "$run_root"
exec > >(tee -a "$run_root/logs/server.log") 2>&1
"${H3_PYTHON:-python}" "$script_dir/preflight.py" --model-path "$model_path" --output "$run_root/preflight.json"
command=("${H3_SGLANG:-sglang}" serve
  --model-path "$model_path" --model-variant fl2va
  --num-gpus 4 --tp-size 4 --ulysses-degree 1 --encoder-parallel auto
  --performance-mode memory
  --layerwise-offload-components dit text_encoder vae
  --dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 0
  --enable-torch-compile false
  --host 127.0.0.1 --port "${H3_PORT:-30126}" --strict-ports)
printf '%q ' "${command[@]}" > "$run_root/launch_command.txt"
printf '\n' >> "$run_root/launch_command.txt"
exec "${command[@]}"
