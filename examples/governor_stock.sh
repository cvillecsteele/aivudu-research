#!/bin/bash
set -euo pipefail
# One native template turn, greedy. Set GOV_LIMIT only for timing studies.
model=$1
question=$2
effort=${GOV_EFFORT:-low}
case "$effort" in high|low) ;; *) exit 2;; esac
case "$question" in *'<|'*|*'<think>'*|*'</think>'*) exit 2;; esac
prompt=$(printf '<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>' "$effort" "$question")
shift 2
if [ "$#" = 1 ]; then set -- --lora "$1"; else set --; fi
exec llama-completion -m "$model" --device none -ngl 0 --no-repack -t 8 -c 1536 --special --no-warmup --no-conversation --no-escape --no-display-prompt --temp 0 -n "${GOV_LIMIT:-384}" -p "$prompt" "$@"
