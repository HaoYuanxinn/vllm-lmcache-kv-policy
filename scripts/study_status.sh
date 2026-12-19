#!/usr/bin/env bash
# Read a finite comparison queue, not a standalone run. Does not restart workers.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
name="${1:?supply a study name}"
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,26}$ ]] || exit 2
folder="$KVLAB_ROOT/series/$name"
date -Is
if tmux has-session -t "=kvset-$name" 2>/dev/null; then
    echo "tmux session is present"
else
    echo "tmux session is absent. Check the final status and receipts."
fi
df -h "$KVLAB_ROOT"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu --format=csv
if ! test -s "$folder/plan.json" && ! test -s "$folder/pending.json"; then
    echo 'Plan not present. Check launch or environment.'
    if test -f "$folder/runner.log"; then tail -10 "$folder/runner.log"; fi
    exit 1
fi
python - "$name" <<'PY'
import json
import os
import sys
from pathlib import Path
from ops.study_queue import guard

def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}

root = Path(os.environ["KVLAB_ROOT"])
name = sys.argv[1]
folder = root / "series" / name
plan = load(folder / "plan.json") or load(folder / "pending.json")
series = load(folder / "status.json")
guard(name, plan["steps"])
print("Study", series)
print("Code", plan["code"])
print("Protocol", plan["protocol"])
if "after" in plan:
    parent = plan["after"]["name"]
    print("Predecessor", parent, load(root / "series" / parent / "status.json"))
if "diagnostic" in plan:
    name_diag = plan["diagnostic"]
    print("Separate diagnostic", name_diag, load(root / "diag" / name_diag / "status.json") or "pending")
for step in plan["steps"]:
    d = root / "runs" / f"{name}-{step}"
    manifest = load(d / "manifest.json")
    run = load(d / "status.json")
    if not manifest:
        print(f"{step:8} pending")
        continue
    done = sum((d / r["id"] / "complete.json").is_file() for r in manifest["groups"])
    print(f"{step:8} {done}/{len(manifest['groups'])} with receipts", run.get("state", "starting"))
    if d.name == series.get("job"):
        print("  current", run)
        latest = max(d.glob("*/attempt-*/progress.json"), key=lambda p:p.stat().st_mtime_ns, default=None)
        if latest:
            print("  last progress", latest.relative_to(d),load(latest))
        if series["state"] == "failed":
            print("  inspect", d / "runner.log")
PY
tail -6 "$folder/runner.log"
