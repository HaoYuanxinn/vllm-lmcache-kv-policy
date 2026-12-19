"""Read-only Linux /dev/shm metadata. Never open, enumerate in reports or remove user buffers."""

import os
import re
import stat
from collections import Counter
from datetime import datetime
from pathlib import Path

TORCH = re.compile(r"torch_([1-9][0-9]*)_[0-9]+_[0-9]+")
CUDA = re.compile(r"cuda\.shm\.[0-9a-fA-F]+\.[0-9a-fA-F]+\.[0-9]+")
BILLION = 10**9


def windows(groups):
    for g in groups:
        start = int(g["attempt"].removeprefix("attempt-"))
        # completed is floor-rounded to whole seconds, so two candidate windows may overlap.
        end = int(datetime.fromisoformat(g["completed"]).timestamp()) + 1
        yield start, end * BILLION, g


def capture(groups, shm=Path("/dev/shm")):
    spans = list(windows(groups))
    items = []
    other = 0
    fs = os.statvfs(shm)
    for entry in shm.iterdir():
        try:
            s = entry.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid():
            other += 1
            continue
        m = TORCH.fullmatch(entry.name)
        if not m and not CUDA.fullmatch(entry.name):
            other += 1
            continue
        at = s.st_mtime_ns
        matches = [g for start, end, g in spans if start <= at < end]
        pid = int(m[1]) if m else None
        # Only retain a number if it occurs in the accepted engine log for the same interval.
        cores = set()
        if len(matches) == 1:
            for log in matches[0]["logs"].values():
                cores.update(log["engine_core_pids"])
        items.append(
            dict(
                kind="torch" if m else "cuda.shm",
                time_ns=at,
                size=s.st_size,
                allocated=s.st_blocks * 512,
                matched_core=pid if pid in cores else None,
                pid_present=Path("/proc", str(pid)).exists() if pid in cores else None,
            )
        )
    return dict(
        total_bytes=fs.f_blocks * fs.f_frsize,
        other_entries=other,
        items=sorted(items, key=lambda r: (r["time_ns"], r["kind"])),
    )


def summarize(groups, snapshot):
    spans = list(windows(groups))
    kinds, jobs, pairs, sizes = Counter(), Counter(), set(), Counter()
    outside = ambiguous = matched = present = total = 0
    for item in snapshot["items"]:
        kind = item["kind"]
        if kind not in ("torch", "cuda.shm") or min(item["size"], item["allocated"]) < 0:
            raise ValueError("Invalid shared memory metadata")
        kinds[kind] += 1
        sizes[(kind, item["size"], item["allocated"])] += 1
        total += item["allocated"]
        matches = [g for start, end, g in spans if start <= item["time_ns"] < end]
        outside += not matches
        ambiguous += len(matches) > 1
        if len(matches) == 1:
            g = matches[0]
            jobs[g["job"]] += 1
            pairs.add((g["job"], g["group"]))
        pid = item["matched_core"]
        if pid is None:
            if item["pid_present"] is not None:
                raise ValueError("Unexpected PID status")
            continue
        if (
            kind != "torch"
            or len(matches) != 1
            or not any(pid in log["engine_core_pids"] for log in matches[0]["logs"].values())
            or type(item["pid_present"]) is not bool
        ):
            raise ValueError("Mismatched engine PID or time window")
        matched += 1
        present += item["pid_present"]
    return dict(
        total_bytes=snapshot["total_bytes"],
        other_entries=snapshot["other_entries"],
        allocated_bytes=total,
        by_kind=dict(kinds),
        sizes=[(*key, v) for key, v in sorted(sizes.items())],
        matching_windows=len(pairs),
        by_job=dict(jobs),
        outside=outside,
        ambiguous=ambiguous,
        torch_pid_matches=matched,
        torch_pid_present=present,
    )
