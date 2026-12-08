#!/usr/bin/env bash
set -e
cd "$(dirname -- "$0")"
export QWEN21_LABEL_FONT="$PWD/../.sp4-color-retry/deps/NotoSansCJKsc-Regular.otf"
export PYTHONPATH="$PWD/../.sp4-color-retry/deps"
exec .venv/bin/python -u constraint_api.py --bind 192.168.0.95 --port 18842 --token-file demo-token --upstream-key-file api-key.json
