#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source scripts/env.sh
name="$1"
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,50}$ ]] || exit 2
out="$KVLAB_ROOT/runs/$name"
date -Is
df -h "$KVLAB_ROOT"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu --format=csv
if tmux has-session -t "=kv-$name" 2>/dev/null; then
    echo running
elif test -r "$out/runner.exit"; then
    echo "runner exit $(cat "$out/runner.exit")"
else
    echo 'runner missing, verify completion markers before resuming'
fi
test ! -f "$out/status.json" || cat "$out/status.json"
test ! -f "$out/runner.log" || tail -12 "$out/runner.log"
find "$out" -name progress.json -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2- | while read -r file; do echo "$file"; cat "$file"; done
