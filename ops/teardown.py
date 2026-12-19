"""Observe application exit and idle resources after a completed run. Never stop processes."""

import argparse
import json
import os
import re
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ops import shm
from ops.batch import digest, dump, now, read
from ops.bundle import BATCH_NAME

PORTS = (5555, 8000, 8001, 8080)
SHUTDOWN = "Application shutdown complete."
WARNING = re.compile(
    r"resource_tracker: There appear to be (\d+) leaked semaphore objects to clean up at shutdown"
)
CORE = re.compile(r"\(EngineCore[0-9A-Za-z_]* pid=([1-9][0-9]*)\)")


def log_evidence(path):
    # Only emit exact, allow-listed messages. No raw log lines, commands or account data.
    events, cores = [], set()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            cores.update(map(int, CORE.findall(line)))
            if SHUTDOWN in line:
                events.append(SHUTDOWN)
            match = WARNING.search(line)
            if match:
                events.append(match.group(0))
    return dict(sha256=digest(path), events=events, engine_core_pids=sorted(cores))


def idle_snapshot():
    def output(*args):
        return subprocess.check_output(args, text=True, timeout=15).strip()

    listeners = {str(p): bool(output("ss", "-H", "-ltn", f"sport = :{p}")) for p in PORTS}
    fmt = "--format=csv,noheader,nounits"
    readings = output(
        "nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", fmt
    )
    fields = ("index", "used_mib", "total_mib", "utilization_pct")
    gpu = [
        dict(zip(fields, map(int, line.split(",")), strict=True)) for line in readings.splitlines()
    ]
    n_compute = len(output("nvidia-smi", "--query-compute-apps=pid", fmt).splitlines())
    shm = Path("/dev/shm")
    stats = os.statvfs(shm)
    return dict(
        checked=now(),
        gpu=gpu,
        compute_processes=n_compute,
        listeners=listeners,
        shm_used_bytes=(stats.f_blocks - stats.f_bfree) * stats.f_frsize,
        named_semaphores=sum(1 for _ in shm.glob("sem.*")),
    )


def login_state():
    """Collect only timing and flags from the current Linux login, no session identifiers."""
    raw = subprocess.check_output(
        [
            "loginctl",
            "show-user",
            str(os.getuid()),
            "-p",
            "TimestampMonotonic",
            "-p",
            "Linger",
            "-p",
            "Sessions",
        ],
        text=True,
        timeout=10,
    )
    fields = dict(line.split("=", 1) for line in raw.splitlines())
    ipc = subprocess.check_output(
        [
            "busctl",
            "get-property",
            "org.freedesktop.login1",
            "/org/freedesktop/login1",
            "org.freedesktop.login1.Manager",
            "RemoveIPC",
        ],
        text=True,
        timeout=10,
    ).strip()
    if ipc not in ("b true", "b false") or fields["Linger"] not in ("yes", "no"):
        raise ValueError("Unexpected login manager flags")
    boot = next(
        line.split()[1]
        for line in Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    return dict(
        boot_epoch_s=int(boot),
        user_created_mono_us=int(fields["TimestampMonotonic"]),
        sessions=len(fields["Sessions"].split()),
        linger=fields["Linger"] == "yes",
        remove_ipc=ipc == "b true",
    )


def group_record(job, group):
    receipt = read(group / "complete.json")
    if not re.fullmatch(r"attempt-[0-9]+", receipt["attempt"]):
        raise ValueError("Unexpected attempt name")
    work = group / receipt["attempt"]
    artifact = "pair.json" if "pair.json" in receipt["hashes"] else "ready.json"
    if artifact in receipt["hashes"] and digest(work / artifact) != receipt["hashes"][artifact]:
        raise ValueError("Changed process metadata")
    pids = read(work / artifact)["pids"]
    if (
        "vllm" not in pids
        or not set(pids) <= {"vllm", "mp", "vllm1"}
        or any(type(pid) is not int or pid <= 0 for pid in pids.values())
    ):
        raise ValueError("Invalid project PID file")
    return dict(
        job=job,
        group=group.name,
        attempt=work.name,
        completed=receipt.get("completed"),
        signature=receipt["signature"],
        pids=pids,
        pid_artifact=artifact if artifact in receipt["hashes"] else None,
        pids_still_present=[name for name, pid in pids.items() if Path("/proc", str(pid)).exists()],
        logs={
            name: log_evidence(work / (name + ".log")) for name in pids if name.startswith("vllm")
        },
    )


def collect(root, jobs, *, with_shm=False, with_login=False):
    if len(set(jobs)) != len(jobs) or not jobs or not all(BATCH_NAME.fullmatch(j) for j in jobs):
        raise ValueError("Supply distinct completed jobs")
    rows = []
    for job in jobs:
        d = root / "runs" / job
        if (
            read(d / "status.json")["state"] != "complete"
            or (d / "runner.exit").read_text().strip() != "0"
        ):
            raise ValueError(f"Job still pending or failed: {job}")
        for g in read(d / "manifest.json")["groups"]:
            if not BATCH_NAME.fullmatch(g["id"]):
                raise ValueError("Unexpected group ID")
            rows.append(group_record(job, d / g["id"]))
    report = dict(schema=2, groups=rows, system=idle_snapshot())
    if with_shm:
        report["shared"] = shm.capture(rows)
    if with_login:
        report["system"]["login"] = login_state()
    return report


def archive(result, path):
    with TemporaryDirectory(dir=path.parent) as tmp:
        info = Path(tmp) / "shutdown.json"
        dump(info, result)
        sums = info.with_name("SHA256.json")
        dump(sums, {info.name: digest(info)})
        with tarfile.open(path, "x:gz") as out:
            for f in (info, sums):
                out.add(f, arcname=f.name, recursive=False)


def export_json(result, path):
    """A portable snapshot for incremental studies. Never replace an existing capture."""
    payload = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf8", newline="\n") as handle:
        handle.write(payload + "\n")
    return digest(path)


def review(data, diagnostic, *, pattern="*/*/manifest.json"):
    by_key = {
        (m.parent.name, g["id"]): m.parent / g["id"]
        for m in data.glob(pattern)
        for g in read(m)["groups"]
    }
    seen = set()
    for r in diagnostic["groups"]:
        key = r["job"], r["group"]
        if key in seen or key not in by_key:
            raise ValueError("Unrecognized or repeated shutdown evidence")
        d = by_key[key]
        seen.add(key)
        committed = read(d / "complete.json")
        # During a log-placement study, the API emitted to one of two devices.
        # Verify its post-stop copy against the server log again at both idle captures.
        log_record = "log-placement.json"
        if log_record in committed["hashes"] and (
            digest(d / log_record) != committed["hashes"][log_record]
            or read(d / log_record)["logs"]["vllm.log"]["sha256"] != r["logs"]["vllm"]["sha256"]
        ):
            raise ValueError("Server log differs from the measured placement")
        artifact = next((n for n in ("pair.json", "ready.json") if n in committed["hashes"]), None)
        if (
            r["signature"] != committed["signature"]
            or r["attempt"] != committed["attempt"]
            or diagnostic["schema"] >= 2
            and r["completed"] != committed.get("completed")
            or artifact != r["pid_artifact"]
            or artifact
            and r["pids"] != read(d / artifact)["pids"]
            or set(r["logs"]) != {k for k in r["pids"] if k.startswith("vllm")}
            or not set(r["pids_still_present"]).issubset(r["pids"])
        ):
            raise ValueError("Shutdown evidence differs from the completed attempt")
    if set(by_key) != seen or not seen:
        raise ValueError("Incomplete list of reviewed groups")
    return summarize(diagnostic)


def summarize(report):
    logs = [log for group in report["groups"] for log in group["logs"].values()]
    for item in logs:
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) or any(
            x != SHUTDOWN and not WARNING.fullmatch(x) for x in item["events"]
        ):
            raise ValueError("Unrecognized exit message")
    result = dict(
        groups=len(report["groups"]),
        engine_logs=len(logs),
        api_shutdown_complete=sum(SHUTDOWN in r["events"] for r in logs),
        warning_logs=sum(any(WARNING.fullmatch(e) for e in r["events"]) for r in logs),
        warnings_after_shutdown=sum(
            bool(r["events"])
            and r["events"][0] == SHUTDOWN
            and any(WARNING.fullmatch(e) for e in r["events"][1:])
            for r in logs
        ),
        pid_entries=sum(len(x["pids"]) for x in report["groups"]),
        pid_entries_in_receipts=sum(len(x["pids"]) for x in report["groups"] if x["pid_artifact"]),
        pid_numbers_present=sum(len(x["pids_still_present"]) for x in report["groups"]),
        system=report["system"],
    )
    if "shared" in report:
        result["shared"] = shm.summarize(report["groups"], report["shared"])
    return result


def difference(first, second):
    """Two idle observations of the same accepted batches, surrounding a normal logout."""

    def scope(report):
        return [{k: v for k, v in r.items() if k != "pids_still_present"} for r in report["groups"]]

    if scope(first) != scope(second):
        raise ValueError("Different group or log evidence across login snapshots")
    a, b = first["system"], second["system"]
    if datetime.fromisoformat(a["checked"]) >= datetime.fromisoformat(b["checked"]):
        raise ValueError("Reversed login snapshots")
    x, y = a["login"], b["login"]
    return dict(
        same_boot_time=x["boot_epoch_s"] == y["boot_epoch_s"],
        newer_login_record=y["user_created_mono_us"] > x["user_created_mono_us"],
        used_bytes=[a["shm_used_bytes"], b["shm_used_bytes"]],
        named_semaphores=[a["named_semaphores"], b["named_semaphores"]],
    )


def review_snapshots(root):
    def snapshot(name):
        folder = root / name
        path = folder / "shutdown.json"
        if digest(path) != read(folder / "SHA256.json").get(path.name):
            raise ValueError("Changed diagnostic file")
        return read(path)

    initial = snapshot("teardown")
    out = review(root, initial)
    if (root / "reconnect").exists():
        other = snapshot("reconnect")
        out["reconnect"] = review(root, other)
        out["difference"] = difference(initial, other)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Server project root for capture, or downloaded results/ for review",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Fresh server-side diagnostic archive")
    mode.add_argument("--out-json", type=Path, help="Fresh JSON snapshot for a new study")
    parser.add_argument("--shm", action="store_true", help="Include shared memory metadata")
    parser.add_argument(
        "--login", action="store_true", help="Include systemd login timing and flags"
    )
    parser.add_argument("jobs", nargs="*")
    args = parser.parse_args()
    if (args.out or args.out_json) and args.jobs:
        result = collect(args.root, args.jobs, with_shm=args.shm, with_login=args.login)
        if args.out_json:
            print(export_json(result, args.out_json), args.out_json)
        else:
            archive(result, args.out)
        print(summarize(result))
    elif not args.jobs and not args.out and not args.out_json and not args.shm and not args.login:
        print(review_snapshots(args.root))
    else:
        parser.error("Supply an output path and job names to capture, or --root alone to review")
