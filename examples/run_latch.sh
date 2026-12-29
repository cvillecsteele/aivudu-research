#!/bin/bash
# Rebuild in a fresh directory so the original frozen experiment remains available.
set -euo pipefail
cd "$(dirname "$0")/.."
export AIVUDU_MODEL="${1:-$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf}"
export AIVUDU_LATCH_DIR="${2:-adapters/latch-reproduction}"
run="$AIVUDU_LATCH_DIR"
mkdir -p "$(dirname "$run")"
mkdir "$run"
shasum -a 256 "$AIVUDU_MODEL" "${AIVUDU_MODEL/00001-of-00002/00002-of-00002}" > "$run/checkpoint.sha256"

stage() {
    local name="$1"
    shift
    local begin=$SECONDS
    .venv/bin/python -Bu "examples/$name.py" "$@"
    printf '%s %s %d\n' "$name" "$*" "$((SECONDS-begin))" >> "$run/seconds.txt"
}
stage latch_collect
stage latch_build
stage latch_fit
stage latch_dev
stage latch_refine
stage latch_dev --refined
stage latch_verify controls histories pairs ablations retention
stage latch_diagnose
stage latch_report
stage check_latch > "$run/stock.json"
