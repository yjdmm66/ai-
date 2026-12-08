#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
project="$HOME/qwen-image21"
prior="$project/.constraint-pilot-20261204-v1"
harness=$(find "$project" -maxdepth 1 -type d -name '.paper-full-capability.*' -print -quit)
py="$project/.venv/bin/python"
adapter="$HOME/.local/share/qwen21-serving/fast/adapter.safetensors"
export PYTHONPATH="$prior:$harness"
trap 'rc=$?; printf "%s\n" "$rc" > exit-code; npu-smi info > npu-after.txt || true' EXIT
npu-smi info > npu-before.txt
"$py" -u collect.py --project "$project" --device-group 0 1 2 3 --dit-rank-order 2 0 1 3 \
    --text-rank 0 --vae-rank 3 --sizes 1024x1024 --deadline-ms 4000 --warmup-count 3 \
    --png-compress-level 1 --seconds 60 --workload 1:1:1024x1024 --preinstrumented \
    --checkpoint dmd2 --snapshot "$prior/fast" --adapter "$adapter" --work "$PWD/raw" \
    --port 18776 --repeat 30
