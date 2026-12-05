#!/usr/bin/env bash
set -euo pipefail
test -n "${TMUX:-}" || { echo 'Enter and verify tmux first.'; exit 1; }
adapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
test -n "${H3_OFFICIAL_CALIBRATION_CONFIG:-}"
test -f "$H3_OFFICIAL_CALIBRATION_CONFIG"
test -n "${H3_RUN_ROOT:-}"
unset H3_CACHE_CONFIG H3_CALIBRATION_CONFIG
export H3_OFFICIAL_CALIBRATION_CONFIG="$(realpath -- "$H3_OFFICIAL_CALIBRATION_CONFIG")"
export PYTHONPATH="$adapter_dir/boot:$adapter_dir${PYTHONPATH:+:$PYTHONPATH}"
export H3_GPUS="${H3_GPUS:-0,1,2,3}"
export H3_PORT="${H3_PORT:-30127}"
exec bash "$adapter_dir/../start_server.sh"
