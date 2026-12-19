#!/usr/bin/env bash
# Check an existing project environment or create a new one on its data mount.
set -euo pipefail
cd "$(dirname "$0")/.."
action="${1:---check}"
[[ "$action" == --check || "$action" == --install ]] || {
    echo 'Usage: bash scripts/setup.sh [--check | --install]' >&2
    exit 2
}
root="${KVLAB_ROOT:-/data/kvlab}"
test -d "$root" || { echo "Create the project directory on a mounted data volume first" >&2; exit 2; }
test "$(stat -c '%d' "$root")" != "$(stat -c '%d' /)" || { echo 'Data volume missing' >&2; exit 2; }
source scripts/env.sh
for tool in uv curl tmux nvidia-smi; do command -v "$tool"; done
uv --version
py="$root/.venv/bin/python"
if test "$action" == --install; then
    if ! test -x "$py"; then
        uv venv "$root/.venv" --python 3.12.16
    fi
    uv pip install --python "$py" -r configs/requirements.lock.txt
    # The CUDA runtime is now available. Set its linker name in our own project path.
    source scripts/env.sh
    "$py" -m ops.download_model --root "$MODEL_DIR" --manifest configs/model.lock.json
fi
test -x "$py"
cmp configs/model.lock.json "$MODEL_DIR/snapshot.lock.json"
"$py" --version
uv pip check --python "$py"
uv pip install --dry-run --offline --python "$py" -r configs/requirements.lock.txt
"$py" -m ops.doctor --workdir "$root"
"$py" -B -m unittest discover -s tests -q
nvcc --version
echo "Verify the proposed package changes, driver, free space and mount above. Run ops.gpu_check on idle GPUs."
