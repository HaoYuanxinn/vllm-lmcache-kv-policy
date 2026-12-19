#!/usr/bin/env bash
# Usage: bash scripts/study.sh final01 main80 main50 main95 extras
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
name=$1
shift
python -c 'from ops.study_queue import guard; import sys; guard(sys.argv[1], sys.argv[2:])' "$name" "$@"
test -r configs/protocol.json
cmp configs/model.lock.json "$MODEL_DIR/snapshot.lock.json"
python -c 'from ops.doctor import validate_workdir; import sys; validate_workdir(sys.argv[1],65)' "$KVLAB_ROOT"
nsys_dir=""
for step in "$@"; do
    if [[ "$step" == link-smoke || "$step" == link-grid ]]; then
        # A pre-existing tmux server need not share the login shell's PATH.
        nsys_path="$(type -P nsys)" || { echo "Add the Nsight Systems CLI to PATH first" >&2; exit 1; }
        nsys_dir="$(cd "$(dirname "$nsys_path")" && pwd -P)"
        "$nsys_dir/nsys" --version
        break
    fi
done
mkdir -p "$KVLAB_ROOT/series/$name"
tmux new-session -d -s "kvset-$name" -c "$(pwd -P)" /bin/bash -c '
    set -eu
    export KVLAB_ROOT="$1" MODEL_DIR="$2"
    nsys_dir="$3"
    export KVLAB_REPEAT_OF="$4" KVLAB_AFTER="$5" KVLAB_FINAL_DIAG="$6"
    shift 6
    source scripts/env.sh
    if [[ -n "$nsys_dir" ]]; then export PATH="$nsys_dir:$PATH"; fi
    folder="$KVLAB_ROOT/series/$1"
    exec python -u -m ops.study_queue "$@" >>"$folder/runner.log" 2>&1
' study "$KVLAB_ROOT" "$MODEL_DIR" "$nsys_dir" "${KVLAB_REPEAT_OF:-}" "${KVLAB_AFTER:-}" "${KVLAB_FINAL_DIAG:-}" "$name" "$@"
printf 'Study kvset-%s submitted. Inspect %s/series/%s/status.json and runner.log\n' "$name" "$KVLAB_ROOT" "$name"
