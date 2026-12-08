#!/usr/bin/env bash
set -euo pipefail
umask 077
demo=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$demo")
exec 9>"$demo/gateway.lock"
flock -n 9 || exit 0
export PYTHONPATH="$HOME/qwen-image21/.paper-quality-constraints-20261130/ocr:$demo"
exec "$root/fast/.venv/bin/python" -u "$demo/constraint_api.py" --port 18094 \
    --token-file "$root/demo-v1/demo-token" --upstream-key-file "$root/api-key.json"
