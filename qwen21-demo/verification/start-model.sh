#!/bin/bash
set -eu
umask 077
demo=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$demo")
dir=$root/fast
exec 9>"$demo/model.lock"
flock -n 9 || exit 0
export QWEN21_SP4_EXPERIMENT="$dir/control.json"
export QWEN21_MLP_NZ='["proj"]'
export QWEN21_DMD2_ADAPTER="$dir/adapter.safetensors"
export QWEN21_DIT_PARALLEL_SEND=1 QWEN21_DIT_OVERLAP_PREFIX=1
cd "$demo"
exec "$dir/.venv/bin/python" -u "$dir/serve_qwen21_npu.py" --variant turbo --steps 2 --port 18281 \
 --model-dir "$dir/models/Qwen-Image-2.1" --devices 4 7 6 --dit-peers 5 6 7 --dit-share-devices \
 --dit-mlp-graph --dit-resident-schedule --pipeline-text --pipeline-vae --vae-fp16-transfer \
 --png-compress-level 3 --rate-limit 200 --max-pending 8 --queue-timeout 30 --api-key-file "$root/api-key.json"
