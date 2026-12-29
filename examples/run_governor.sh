#!/bin/bash
# Sequential CPU run. Requires both GGUF shards and the exact MATH-500 source JSONL.
set -euo pipefail
cd "$(dirname "$0")/.."
source_json="${1:?supply the MATH-500 JSONL path}"
export AIVUDU_MODEL="${AIVUDU_MODEL:-$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf}"
export AIVUDU_GOVERNOR_DIR="${2:-adapters/governor-reproduction}"
run="$AIVUDU_GOVERNOR_DIR"
test -f "$source_json"
mkdir -p "$(dirname "$run")"
mkdir "$run"
date +%s >"$run/start"
cp "$source_json" "$run/source.jsonl"
openssl dgst -sha256 "$AIVUDU_MODEL" "${AIVUDU_MODEL/00001-of-00002/00002-of-00002}" >"$run/hashes.log"
governor_stage() {
    local name="$1"
    shift
    .venv/bin/python -Bu "examples/governor_$name.py" "$@"
}
governor_stage dev
governor_stage effort 30
governor_stage capture high dev
governor_stage discover
governor_stage screen prompt0 prompt1
governor_stage curves
governor_stage build
governor_stage screen horizon9 downstream15 downstream42dyn residual_out15 residual_out42dyn
governor_stage horizon
governor_stage screen horizonDynamic residual24 brief24 briefBlend residual_out6
governor_stage select
governor_stage verify verify
governor_stage dynamics
governor_stage benchmark freeze 200 384
if [ "${GOVERNOR_EXTRA_EFFORT:-0}" = 1 ]; then governor_stage effort_check seal; fi
governor_stage benchmark run
governor_stage verify interference
governor_stage demo
governor_stage results "$run/published"
if [ "${GOVERNOR_EXTRA_EFFORT:-0}" != 1 ]; then exit 0; fi
governor_stage effort_check run
governor_stage effort_check replay
if test -f "$run/effort/F.jsonl" && [ "$(wc -l < "$run/effort/F.jsonl")" -ge 20 ]; then
    governor_stage effort_check publish "$run/published"
fi
