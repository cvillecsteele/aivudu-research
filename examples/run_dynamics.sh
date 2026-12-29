#!/bin/bash
# A fresh run is append-only. Earlier experiments are inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export AIVUDU_MODEL="${1:-$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf}"
export AIVUDU_DYNAMICS_DIR="${2:-adapters/dynamics-reproduction}"
export AIVUDU_COMPOSE_DIR="${AIVUDU_COMPOSE_DIR:-adapters/composition/clean}"
export AIVUDU_LATCH_DIR="${AIVUDU_LATCH_DIR:-adapters/latch}"
run="$AIVUDU_DYNAMICS_DIR"
test -f "$AIVUDU_COMPOSE_DIR/F.gguf"
test -f "$AIVUDU_LATCH_DIR/c0.npz"
mkdir -p "$(dirname "$run")"
mkdir "$run"
openssl dgst -sha256 "$AIVUDU_MODEL" "${AIVUDU_MODEL/00001-of-00002/00002-of-00002}" >"$run/hashes.log"
dynamics_stage() {
    local name="$1"
    shift
    .venv/bin/python -Bu "examples/dynamics_$name.py" "$@"
}
dynamics_stage data
dynamics_stage pilot
dynamics_stage pilot --refined
for s in expand integrate calibrate context run a score relay gain small bc; do dynamics_stage "$s"; done
dynamics_stage bc --reset
for s in transfer switch repeat d band paths switch_score port visible preserve decay natural results; do
    dynamics_stage "$s"
done
