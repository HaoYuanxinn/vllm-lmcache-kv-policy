"""Serve the studied C/T configuration locally, without experiment probes or a replay client."""

import argparse
import json
import os
import signal
import tempfile
import time
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event

from benchmark.admission import LIMITS, AdmissionConfig
from benchmark.bailian import BUDGET, GPU_BYTES, L1
from benchmark.cancellation import CancellationStack, protect
from benchmark.log_placement import CONSOLE
from benchmark.mixed import BATCH_TOKENS, config
from ops.batch import digest
from ops.doctor import validate_workdir
from ops.stack import HOST

CFG = Path(__file__).resolve().parents[1] / "configs"


def settings(arm, active=None, budget=None):
    if arm not in ("C", "T") or (active is None) == (budget is None):
        raise ValueError("Choose either an admission or a budget configuration")
    if budget is not None:
        return protect(
            replace(config(arm, GPU_BYTES, L1, False, CFG, batch_tokens=budget), trace=False)
        )
    if active not in LIMITS:
        raise ValueError("Unknown active request limit")
    base = config(arm, GPU_BYTES, L1, False, CFG, batch_tokens=BUDGET)
    return protect(AdmissionConfig(**asdict(replace(base, trace=False)), active=active))


def check(url):
    body = dict(model="qwen-kvlab", prompt="The capital of France is", temperature=0, max_tokens=4)
    request = urllib.request.Request(
        url + "/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with local.open(request, timeout=60) as reply:
        result = json.load(reply)
    if not result["choices"][0]["text"] or result["usage"]["completion_tokens"] < 1:
        raise ValueError("Empty completion")
    print("Completion OK", result["usage"]["completion_tokens"], "tokens", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("C", "T"), default="C")
    tuning = cli.add_mutually_exclusive_group(required=True)
    tuning.add_argument(
        "--active", type=int, choices=LIMITS, help="16 runner slots, 512 tokens per step"
    )
    tuning.add_argument(
        "--budget", type=int, choices=BATCH_TOKENS, help="8 runner slots, specified tokens per step"
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--seconds", type=int, default=600, help="Stop after this many ready seconds")
    mode.add_argument("--check", action="store_true", help="Generate one response and exit")
    args = cli.parse_args()
    if args.seconds <= 0:
        cli.error("--seconds must be positive")
    if os.name != "posix":
        cli.error("Run this service on the configured Linux GPU machine")
    import fcntl

    cfg = settings(args.arm, args.active, args.budget)
    root, model = Path(os.environ["KVLAB_ROOT"]), Path(os.environ["MODEL_DIR"])
    validate_workdir(root, 18)
    if digest(model / "snapshot.lock.json") != digest(CFG / "model.lock.json"):
        raise ValueError("Expected the pinned Qwen model")
    (root / "series").mkdir(exist_ok=True)
    done = Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    with (root / "series/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logs = Path(tempfile.mkdtemp(dir=root, prefix="serve-"))
        print("Logs:", logs, flush=True)
        with CancellationStack(cfg, logs, model, placement=CONSOLE) as service:
            service.start()
            url = f"http://{HOST}:{cfg.http}/v1"
            print(f"{args.arm} ready at {url} (qwen-kvlab)", flush=True)
            if args.check:
                check(url)
                return
            deadline = time.monotonic() + args.seconds
            while not done.wait(min(1, max(0, deadline - time.monotonic()))):
                service.check()
                if time.monotonic() >= deadline:
                    break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
