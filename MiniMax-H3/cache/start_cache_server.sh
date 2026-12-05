#!/usr/bin/env bash
set -euo pipefail
test -n "${TMUX:-}" || { echo 'Enter and verify tmux first.'; exit 1; }
: "${H3_RUN_ROOT:?Set H3_RUN_ROOT first}"
cache_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$H3_RUN_ROOT"
export H3_RUN_ROOT="$(cd -- "$H3_RUN_ROOT" && pwd)"
export H3_CACHE_CONFIG="$H3_RUN_ROOT/current_config.json"
export H3_CACHE_OUTPUT="$H3_RUN_ROOT/traces"
test -f "$H3_CACHE_CONFIG"
export PYTHONPATH="$cache_dir/boot:$cache_dir:$cache_dir/..${PYTHONPATH:+:$PYTHONPATH}"
unset H3_CALIBRATION_CONFIG H3_OFFICIAL_CALIBRATION_CONFIG
exec bash "$cache_dir/../start_server.sh"
