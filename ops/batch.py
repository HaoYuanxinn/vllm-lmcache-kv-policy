"""Run finite groups on Linux. A verified group is the unit of recovery."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ops.doctor import validate_workdir


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_order(folder):
    """Compare raw components as on Linux, even on a case-insensitive Windows host."""
    return sorted(folder.rglob("*"), key=lambda p: p.parts)


def build_id(root):
    h = hashlib.sha256()
    for package in ("ops", "benchmark", "policy", "profiling", "scripts", "configs"):
        for p in source_order(root / package):
            if p.is_file() and p.suffix in {".py", ".json", ".sh", ".txt", ".toml"}:
                h.update(p.relative_to(root).as_posix().encode() + b"\0" + digest(p).encode())
    return h.hexdigest()


def spec_id(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_artifacts(attempt, expected):
    result = read(attempt / "result.json")
    if result.get("ok") is not True or result.get("samples") != expected:
        raise ValueError("Invalid completion summary or unexpected sample count")
    files = ["result.json", "samples.jsonl", *result.get("artifacts", [])]
    if len(set(files)) != len(files):
        raise ValueError("Duplicate artifact")
    hashes = {}
    for name in files:
        p = (attempt / name).resolve(strict=True)
        if not p.is_relative_to(attempt.resolve()) or not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"Invalid artifact {name}")
        hashes[name] = digest(p)
    ids = set()
    with (attempt / "samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in ids or row.get("ok") is not True:
                raise ValueError("Unsuccessful or duplicate sample")
            ids.add(key)
    if len(ids) != expected:
        raise ValueError(f"Expected {expected} complete samples, got {len(ids)}")
    return hashes


def complete(group_dir, signature, expected):
    try:
        tag = read(group_dir / "complete.json")
        if tag["signature"] != signature or not re.fullmatch(r"attempt-\d+", tag["attempt"]):
            return False
        return tag["hashes"] == check_artifacts(group_dir / tag["attempt"], expected)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def validate(item):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", item["id"]):
        raise ValueError("Bad group ID")
    if not (
        isinstance(item["argv"], list)
        and item["argv"]
        and all(isinstance(a, str) and a for a in item["argv"])
    ):
        raise ValueError("Expected Python argv")
    for key in ("samples", "timeout_s", "stall_s"):
        if type(item[key]) is not int or item[key] < 1:
            raise ValueError(f"Invalid {key}")
    if not 0 <= item.get("retries", 0) <= 2:
        raise ValueError("Choose at most 2 retries")


def stop_children(proc):
    # The worker and its services share a new process group. Never signal our shell.
    for sig, limit in ((signal.SIGTERM, 12), (signal.SIGKILL, 3)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic() + limit
        while time.monotonic() < until:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
    proc.wait(timeout=5)


def execute(item, folder, root, status, poll_s=2):
    env = dict(os.environ, KVLAB_ATTEMPT=str(folder), PYTHONUNBUFFERED="1")
    start = progress = time.monotonic()
    marker = None
    watched = (folder / "progress.json", folder / "samples.jsonl")
    with (folder / "worker.log").open("xb") as log:
        proc = subprocess.Popen(
            [sys.executable, *item["argv"]],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                current = time.monotonic()
                token = tuple(p.stat().st_mtime_ns if p.exists() else None for p in watched)
                if marker != token:
                    progress, marker = current, token
                if current - start > item["timeout_s"]:
                    raise TimeoutError("group deadline exceeded")
                if current - progress > item["stall_s"]:
                    raise TimeoutError("no sample or progress update")
                dump(
                    status,
                    dict(
                        state="running",
                        id=item["id"],
                        attempt=folder.name,
                        pid=proc.pid,
                        elapsed_s=round(current - start, 2),
                        updated=now(),
                    ),
                )
                try:
                    proc.wait(timeout=poll_s)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, item["argv"])
        finally:
            stop_children(proc)


def run(spec, out, root, *, poll_s=2):
    """Caller owns the exclusive lock. No use of shell=True or skip-by-filename."""
    groups = spec["groups"]
    if not groups or len(set(g["id"] for g in groups)) != len(groups):
        raise ValueError("Expected a nonempty list of distinct groups")
    for item in groups:
        validate(item)
    code = build_id(root)
    status = out / "status.json"
    for item in groups:
        signature = spec_id({"code": code, "context": spec.get("context"), "item": item})
        parent = out / item["id"]
        parent.mkdir(exist_ok=True)
        if complete(parent, signature, item["samples"]):
            print(now(), item["id"], "verified, skipping", flush=True)
            continue
        for retry in range(item.get("retries", 0) + 1):
            validate_workdir(out, min_free_gib=spec.get("min_free_gib", 24))
            attempt = parent / f"attempt-{time.time_ns()}"
            attempt.mkdir()
            dump(
                attempt / "spec.json",
                dict(
                    item=item,
                    code=code,
                    signature=signature,
                    context=spec.get("context"),
                    started=now(),
                ),
            )
            print(now(), item["id"], attempt.name, flush=True)
            try:
                execute(item, attempt, root, status, poll_s)
                hashes = check_artifacts(attempt, item["samples"])
                if os.getenv("KVLAB_PAIR_GUARD") == "1" and item["argv"][:2] in (
                    ["-m", "benchmark.mixed"],
                    ["-m", "benchmark.contention"],
                    ["-m", "benchmark.bailian"],
                ):
                    from profiling.study import check_previous

                    check_previous(attempt, groups, item, spec.get("context"), code)
                dump(
                    parent / "complete.json",
                    dict(signature=signature, attempt=attempt.name, hashes=hashes, completed=now()),
                )
                break
            except BaseException as exc:
                failure = dict(
                    state="failed",
                    id=item["id"],
                    error=repr(exc),
                    exit_code=getattr(exc, "returncode", None),
                    attempt=attempt.name,
                    updated=now(),
                )
                dump(attempt / "failed.json", failure)
                dump(status, failure)
                # Exit 75 marks a transient worker failure. Invalid evidence is never retried silently.
                retryable = isinstance(exc, TimeoutError) or failure["exit_code"] == 75
                if not retryable or retry >= item.get("retries", 0):
                    raise
    dump(status, dict(state="complete", groups=len(groups), updated=now()))


def main():
    import fcntl

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    spec = read(args.manifest)
    validate_workdir(
        next(p for p in (out, *out.parents) if p.exists()), spec.get("min_free_gib", 24)
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)

        def terminate(*_):
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, terminate)
        dump(out / "manifest.json", spec)
        try:
            run(spec, out, Path(__file__).resolve().parents[1])
        except BaseException as exc:
            with contextlib.suppress(OSError):
                dump(out / "last_error.json", dict(time=now(), error=repr(exc)))
            raise


if __name__ == "__main__":
    main()
