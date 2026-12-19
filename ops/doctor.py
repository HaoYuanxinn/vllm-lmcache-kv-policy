"""Read-only Linux inventory. The optional direct I/O probe uses a private file."""

import argparse
import hashlib
import json
import mmap
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MIB = 1024**2
GIB = 1024**3
CHUNK = 14 * MIB  # Qwen2.5-7B, BF16, 256 tokens


def cmd(*argv):
    try:
        p = subprocess.run(argv, text=True, capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}
    if p.returncode:
        return {"error": p.stderr.strip() or f"exit {p.returncode}"}
    return p.stdout.strip()


def mount_of(path):
    path = Path(path).resolve(strict=True)
    # A directory can still exist after its backing disk has been unmounted.
    return next((p for p in (path, *path.parents) if os.path.ismount(p)), None)


def validate_workdir(path, min_free_gib=2):
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    mount = mount_of(path)
    if (
        mount is None
        or mount == Path(path.anchor)
        or path.stat().st_dev == Path(path.anchor).stat().st_dev
    ):
        raise RuntimeError(f"Refusing to write to the system disk: {path}")
    if not os.access(path, os.W_OK | os.X_OK):
        raise PermissionError(path)
    if shutil.disk_usage(path).free < min_free_gib * GIB:
        raise RuntimeError(f"Need at least {min_free_gib} GiB free on {mount}")
    return mount


def probe_direct(path, blocks=8):
    """Measure direct I/O availability, not sustained disk performance."""
    mount = validate_workdir(path)
    if not hasattr(os, "O_DIRECT") or not hasattr(os, "readv"):
        raise RuntimeError("Direct I/O probe requires Linux")
    if not 1 <= blocks <= 32:
        raise ValueError("Block count outside 1..32")
    flags = os.O_DIRECT
    with (
        tempfile.TemporaryDirectory(dir=path, prefix=".kv-io-") as tmp,
        mmap.mmap(-1, CHUNK) as buf,
    ):
        sample = Path(tmp) / "probe.bin"
        fd = os.open(sample, os.O_CREAT | os.O_EXCL | os.O_WRONLY | flags, 0o600)
        checksums = []
        write_s = 0.0
        try:
            for _ in range(blocks):
                buf[:] = os.urandom(CHUNK)
                checksums.append(hashlib.sha256(buf).digest())
                start = time.perf_counter()
                if os.write(fd, buf) != CHUNK:
                    raise IOError("Short direct write")
                write_s += time.perf_counter() - start
            start = time.perf_counter()
            os.fsync(fd)
            write_s += time.perf_counter() - start
        finally:
            os.close(fd)
        fd = os.open(sample, os.O_RDONLY | flags)
        latencies = []
        try:
            for expected in checksums:
                start = time.perf_counter()
                size = os.readv(fd, [buf])
                latencies.append(time.perf_counter() - start)
                if size != CHUNK or hashlib.sha256(buf).digest() != expected:
                    raise IOError("Direct read did not match the written block")
        finally:
            os.close(fd)
    return {
        "mount": str(mount),
        "block_bytes": CHUNK,
        "blocks": blocks,
        "read_ms": [round(t * 1000, 3) for t in latencies],
        "read_mib_s": round(blocks * CHUNK / MIB / sum(latencies), 2),
        "write_with_fsync_mib_s": round(blocks * CHUNK / MIB / write_s, 2),
        "integrity": "matched",
        "mode": "O_DIRECT, serial, smoke test only",
    }


def inventory(path):
    get_gpu = "index,name,memory.total,memory.free,driver_version,pci.bus_id"
    root = Path(path).resolve(strict=True)
    cg = Path("/sys/fs/cgroup")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": cmd("nvidia-smi", "--query-gpu=" + get_gpu, "--format=csv"),
        "cpus_allowed": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "memory": cmd("free", "-h"),
        "limits": {
            p.name: p.read_text().strip()
            for p in (cg / name for name in ("memory.max", "cpu.max", "pids.max"))
            if p.is_file()
        },
        "storage": cmd("lsblk", "-o", "NAME,TYPE,SIZE,FSTYPE,ROTA,MODEL,MOUNTPOINTS"),
        "work_mount": cmd("findmnt", "-T", str(root), "-o", "TARGET,SOURCE,FSTYPE"),
        "free_gib": round(shutil.disk_usage(root).free / GIB, 2),
        "shm": cmd("df", "-hT", "/dev/shm"),
        "pid1": cmd("ps", "-p", "1", "-o", "comm="),
        "tools": {k: shutil.which(k) for k in ("tmux", "systemctl", "uv", "python3", "fio")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--probe-io", action="store_true", help="write and verify 8 direct 14 MiB blocks"
    )
    args = parser.parse_args()
    report = inventory(args.workdir)
    if args.probe_io:
        try:
            report["direct_io"] = probe_direct(args.workdir)
        except (OSError, RuntimeError) as exc:
            report["direct_io_error"] = str(exc)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int("direct_io_error" in report)


if __name__ == "__main__":
    sys.exit(main())
