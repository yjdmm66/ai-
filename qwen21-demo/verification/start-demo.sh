#!/bin/bash
set -eu
umask 077
demo=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$demo")
exec 9>"$demo/gateway.lock"
flock -n 9 || exit 0
if [[ ! -s "$demo/demo-token" ]]; then
    "$root/fast/.venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(36))' > "$demo/demo-token"
fi
exec "$root/fast/.venv/bin/python" -u "$demo/demo_api.py"
