#!/bin/bash
# Reproduce the two-latch experiment without changing the baseline artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
export AIVUDU_MODEL="${1:-$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf}"
export AIVUDU_COMPOSE_DIR="${2:-adapters/composition-reproduction}"
export AIVUDU_LATCH_DIR="${AIVUDU_LATCH_DIR:-adapters/latch}"
run="$AIVUDU_COMPOSE_DIR"
if [ ! -f "$AIVUDU_LATCH_DIR/candidate.gguf" ] || [ ! -f "$AIVUDU_LATCH_DIR/arithmetic.gguf" ]; then
    echo "Build the original color and arithmetic adapters first. See docs/composition.md." >&2
    exit 2
fi
mkdir -p "$(dirname "$run")"
mkdir "$run"
mkdir "$run/original"
date +%s > "$run/start"
openssl dgst -sha256 "$AIVUDU_MODEL" "${AIVUDU_MODEL/00001-of-00002/00002-of-00002}" > "$run/checkpoints.txt"

stage() {
    local name="$1"
    shift
    local begin=$SECONDS
    .venv/bin/python -Bu "examples/$name.py" "$@"
    printf '%s %s %d\n' "$name" "$*" "$((SECONDS-begin))" >> "$run/seconds.txt"
}
cp "$AIVUDU_LATCH_DIR"/{candidate.gguf,arithmetic.gguf,arithmetic.json} "$run/original/"
(
    export AIVUDU_LATCH_DIR="$run/original"
    stage check_latch > "$run/original/stock.json"
    stage latch_call --audit
)
stage compose_collect
stage compose_geometry
stage compose_build
stage compose_dev A B C D
stage compose_interlock
stage compose_ports
stage compose_dev E F
# One natural-only F is used for both evaluations. Freeze both suites first.
stage compose_verify freeze
stage compose_confirm prepare
(
    export AIVUDU_COMPOSE_DIR="$run/clean"
    stage compose_confirm build
    stage compose_interleaved freeze
)
stage compose_verify causal cells trajectories independent independence ablations
stage compose_native
stage compose_native --stock
stage compose_report
run="$run/clean"
export AIVUDU_COMPOSE_DIR="$run"
stage compose_verify causal cells trajectories distant
stage compose_native
stage compose_interleaved
stage compose_native --stock
stage compose_report
