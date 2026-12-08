#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname -- "$0")"
live=$PWD
project=$(dirname "$live")
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HF_HUB_OFFLINE=1 QWEN21_DMD2_ADAPTER="$project/.sp4-dmd2.LcM61x/adapter.safetensors"
export QWEN21_SP4_EXPERIMENT="$live/control.json" QWEN21_MLP_NZ='["proj"]'
export QWEN21_DIT_PARALLEL_SEND=1 QWEN21_ABLATION_DEADLINES='{"1024x1024":60000}'
export QWEN21_ABLATION_MODE="$live/pipeline_mode"
exec .venv/bin/python -u serve_qwen21_npu.py --variant turbo --steps 2 --port 18281 \
    --model-dir "$project/models/Qwen-Image-2.1" --devices 4 4 7 --dit-peers 5 6 7 \
    --dit-share-devices --pipeline-text --pipeline-vae --dit-resident-schedule --dit-mlp-graph --png-compress-level 3 \
    --api-key-file "$live/api-key.json" --rate-limit 30 --max-pending 2 --queue-timeout 20
