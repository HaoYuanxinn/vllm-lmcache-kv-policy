#!/usr/bin/env bash
# Usage: bash scripts/run.sh configs/probe.json probe01
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
config=$(realpath -e "$1")
name="$2"
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,50}$ ]] || exit 2
test -r "$MODEL_DIR/config.json"
test -x "$KVLAB_ROOT/.venv/bin/python"
cmp configs/model.lock.json "$MODEL_DIR/snapshot.lock.json"
python -c 'from ops.doctor import validate_workdir; import sys; print(validate_workdir(sys.argv[1], 4))' "$KVLAB_ROOT"
out="$KVLAB_ROOT/runs/$name"
mkdir -p "$out"
tmux new-session -d -s "kv-$name" -c "$(pwd -P)" /bin/bash -c '
    set -eu
    export KVLAB_ROOT="$1" MODEL_DIR="$2"
    source scripts/env.sh
    code=0
    python -u -m ops.batch "$3" --out "$4" >>"$4/runner.log" 2>&1 || code=$?
    printf "%d\n" "$code" >"$4/runner.exit.tmp"
    mv -f "$4/runner.exit.tmp" "$4/runner.exit"
    exit "$code"
' runner "$KVLAB_ROOT" "$MODEL_DIR" "$config" "$out"
printf 'Job kv-%s started. Check %s/status.json and runner.log\n' "$name" "$out"
