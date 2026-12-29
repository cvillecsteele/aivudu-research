#!/bin/bash
# Reconstruct the native inventory once. Both arms use the existing clean interlock.
set -euo pipefail
cd "$(dirname "$0")/.."
export AIVUDU_MODEL="${1:-$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf}"
export AIVUDU_RESOURCES_DIR="${2:-adapters/resources-reproduction}"
export AIVUDU_COMPOSE_DIR="${AIVUDU_COMPOSE_DIR:-adapters/composition/clean}"
export AIVUDU_LATCH_DIR="${AIVUDU_LATCH_DIR:-adapters/latch}"
run="$AIVUDU_RESOURCES_DIR"
test -f "$AIVUDU_COMPOSE_DIR/F.gguf"
test -f "$AIVUDU_LATCH_DIR/c0.npz"
mkdir -p "$(dirname "$run")"
mkdir "$run"
date +%s >"$run/start"
openssl dgst -sha256 "$AIVUDU_MODEL" "${AIVUDU_MODEL/00001-of-00002/00002-of-00002}" >"$run/hashes.log"
resource_stage() {
    local name="$1"
    shift
    .venv/bin/python -Bu "examples/resource_$name.py" "$@"
}
resource_stage observe
resource_stage inventory
resource_stage allocate freeze
resource_stage allocate warm
resource_stage allocate cold
for arm in cold warm; do resource_stage synthesis "$arm"; done
for arm in cold warm; do resource_stage verify "$arm" freeze; done
for arm in cold warm; do resource_stage verify "$arm" verify; done
resource_stage transfer
resource_stage results
