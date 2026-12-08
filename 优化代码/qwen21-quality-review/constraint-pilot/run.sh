#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
project="$HOME/qwen-image21"
prior=$(find "$project" -maxdepth 1 -type d -name '.paper-full-capability.*' -print -quit)
py="$project/.venv/bin/python"
adapter="$HOME/.local/share/qwen21-serving/fast/adapter.safetensors"
export PYTHONPATH="$prior"
export QWEN_PILOT_FONT=$(find "$project" -name NotoSansCJKsc-Regular.otf -print -quit)
test -f "$QWEN_PILOT_FONT"
read -r sum _ < <(sha256sum "$adapter")
test "$sum" = 0cfee5d5fbb9c5f6262c82db4f59dd4e872dfaac9fb7c82c9f7191e0d31406c4
trap 'rc=$?; printf "%s\n" "$rc" > exit-code; npu-smi info > npu-after.txt || true' EXIT
npu-smi info > npu-before.txt
common=(--project "$project" --device-group 0 1 2 3 --dit-rank-order 2 0 1 3
        --text-rank 0 --vae-rank 3 --sizes 1024x1024 --deadline-ms 4000
        --warmup-count 3 --png-compress-level 1 --seconds 60 --workload 1:1:1024x1024
        --preinstrumented)
"$py" experiment.py --plan fast > fast-plan.json
"$py" experiment.py --plan turbo > turbo-plan.json
QWEN_PILOT_ARM=fast "$py" -u experiment.py "${common[@]}" --checkpoint dmd2 \
    --snapshot "$prior/dmd2" --adapter "$adapter" --work "$PWD/fast" --port 18774 --repeat 189
QWEN_PILOT_ARM=turbo "$py" -u experiment.py "${common[@]}" --checkpoint turbo \
    --snapshot "$prior/turbo" --work "$PWD/turbo" --port 18775 --repeat 99
