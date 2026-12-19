#!/usr/bin/env bash
# Execute one optional diagnostic panel on the idle GPU inside a private tmux job.
# bash scripts/trace_budget.sh diag01 host     (or "device" with nsys on PATH)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
umask 077
name=${1:?choose a fresh diagnostic name}
mode=${2:?select host or device}
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,24}$ ]]
[[ "$mode" == host || "$mode" == device ]]
test -x "$KVLAB_ROOT/.venv/bin/python"
cmp configs/model.lock.json "$MODEL_DIR/snapshot.lock.json"
python -c 'from ops.doctor import validate_workdir;import sys;validate_workdir(sys.argv[1],32)' "$KVLAB_ROOT"
mkdir -p "$KVLAB_ROOT/diag" "$KVLAB_ROOT/series" "$KVLAB_ROOT/export"
exec 9>> "$KVLAB_ROOT/series/gpu0.lock"
flock -n 9
out="$KVLAB_ROOT/diag/$name"
archive="$KVLAB_ROOT/export/kv-$name.tar.gz"
test ! -e "$archive"
mkdir "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/runner.exit"' EXIT
python -c 'from ops.batch import build_id; from pathlib import Path; print(build_id(Path.cwd()))' > "$out/code.sha256"
cases=()
run_case() {
    local label=$1 arm=$2 budget=$3
    shift 3
    local dst="$out/$label"
    printf '%s %s\n' "$(date -Is)" "$label" | tee -a "$out/history"
    python -B -m profiling.capture --arm "$arm" --blocks 4 --budget "$budget" --out "$dst" --run "$@"
    cases+=("$dst")
}
if [[ "$mode" == host ]]; then
    run_case C2048 C 2048 --host-only
    run_case D2048 D 2048 --host-only
    run_case D512 D 512 --host-only
    run_case C512 C 512 --host-only
else
    command -v nsys
    run_case Cbase C 2048
    run_case Dbase D 2048
    run_case Dsteps D 2048 --steps
    run_case Csteps C 2048 --steps
    run_case Dsmall D 512 --steps
fi
python -B -m profiling.diag_export --out "$archive" "${cases[@]}"
sha256sum "$archive" | tee "$out/archive.sha256"
