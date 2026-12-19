"""Place only benchmark logs on tmpfs, preserving actual KV reads, writes and logs.

A completed run includes log-placement.json and both normal log files. The
temporary files are copied only after both services and the client have stopped.
There is no crash-durability guarantee for pending temporary writes.
"""

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import monotonic_ns

from ops.batch import digest, dump
from ops.stack import Stack

MOVES = {
    "disk": (),
    "api": ("vllm.log",),
    "client": ("requests.jsonl",),
    "both": ("vllm.log", "requests.jsonl"),
}

# Keep the four-way placement study immutable. Subsequent service trials
# isolate both server streams, the MP event trace and the client journal.
ISOLATED = "isolated"
TRANSPORT = "transport"
CONSOLE = "console"
SERVICE = (*MOVES["both"], "mp.log", "mp.jsonl")
PLACEMENTS = {
    **MOVES,
    ISOLATED: SERVICE,
    TRANSPORT: (*SERVICE, "diagnostic.jsonl"),
    CONSOLE: ("vllm.log", "mp.log"),
}


def mount(path):
    dev = path.stat().st_dev
    key = f"{os.major(dev)}:{os.minor(dev)}"
    types = set()
    with Path("/proc/self/mountinfo").open(encoding="utf8", errors="replace") as f:
        for line in f:
            before, after = line.split(" - ", 1)
            if before.split()[2] == key:
                types.add(after.split()[0])
    if len(types) != 1:
        raise ValueError("Ambiguous file system for run log")
    return dict(device=key, kind=types.pop())


class TimedFile:
    """Time only the existing write and flush, not serialization or network IO."""

    def __init__(self, file, spans):
        self.file = file
        self.spans = spans
        self.begin = None

    def write(self, text):
        if self.begin is not None:
            raise ValueError("Expected one flush per client record")
        self.begin = monotonic_ns()
        return self.file.write(text)

    def flush(self):
        if self.begin is None:
            raise ValueError("Flush without a record")
        self.file.flush()
        self.spans.append([self.begin, monotonic_ns()])
        self.begin = None


def save_file(source, destination):
    """Never replace a prior record. A failed copy leaves the temporary source intact."""
    size = source.stat().st_size
    checksum = digest(source)
    if source != destination:
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if destination.stat().st_size != size or digest(destination) != checksum:
            raise ValueError("Staged log changed during copy")
    return dict(bytes=size, sha256=checksum)


class LogStack(Stack):
    def __init__(self, *args, placement, **kwargs):
        super().__init__(*args, **kwargs)
        self.placement = placement
        self.move = PLACEMENTS[placement]
        self.spans = []
        self.verified = {}
        self.data = {}

    def path(self, name):
        return (self.tmp if name in self.move else self.out) / name

    def _process_log(self, tag):
        return self.path(tag + ".log")

    def _launch(self, tag, args, env):
        if tag == "mp" and "mp.jsonl" in self.move:
            if not env.get("KVLAB_TRACE"):
                raise ValueError("The isolated service trial requires MP event accounting")
            env = dict(env, KVLAB_TRACE=str(self.path("mp.jsonl")))
        return super()._launch(tag, args, env)

    def check_file(self, name, info):
        path = self.path(name)
        if not os.path.samestat(info, path.stat()):
            raise ValueError("Log descriptor does not match configured path")
        self.verified[name] = mount(path)

    @contextmanager
    def request_records(self, name="requests.jsonl"):
        if name != "requests.jsonl" and (self.placement, name) != (TRANSPORT, "diagnostic.jsonl"):
            raise ValueError("Unexpected client log")
        path = self.path(name)
        with path.open("x", encoding="utf8", newline="\n") as file:
            self.check_file(name, os.fstat(file.fileno()))
            sink = TimedFile(file, self.spans)
            yield sink
            if sink.begin is not None:
                raise ValueError("Unflushed client record")

    def start(self):
        self.tmp = Path(tempfile.mkdtemp(dir="/dev/shm", prefix="kvlab-runlog-"))
        self.callback(self.collect_logs)
        tmp = mount(self.tmp)
        if self.tmp.stat().st_mode & 0o077 or tmp["kind"] != "tmpfs" or mount(self.out) == tmp:
            raise ValueError("Expected private tmpfs separate from benchmark disk")
        value = super().start()
        self.data = dict(storage=mount(self.storage), output=mount(self.out), tmp=tmp)
        self.check_file("vllm.log", Path("/proc", str(self.procs["vllm"].pid), "fd", "1").stat())
        self.check_file("mp.log", Path("/proc", str(self.procs["mp"].pid), "fd", "1").stat())
        if "mp.jsonl" in self.move:
            # The MP entry point opens the trace before binding its service socket.
            self.verified["mp.jsonl"] = mount(self.path("mp.jsonl"))
        return value

    def collect_logs(self):
        # Registered before Stack.start: all service-stop and close callbacks ran first.
        opened = monotonic_ns()
        completed = {}
        names = MOVES["both"] if self.placement in MOVES else self.move
        for name in names:
            path = self.path(name)
            if path.is_file():
                completed[name] = save_file(path, self.out / name)
        if self.data and self.spans and len(completed) == len(names):
            dump(
                self.out / "log-placement.json",
                dict(
                    schema=1,
                    placement=self.placement,
                    **self.data,
                    descriptors=self.verified,
                    logs=completed,
                    spans=self.spans,
                    copy_start_ns=opened,
                    copy_end_ns=monotonic_ns(),
                ),
            )
        for name in self.move:
            if name in completed:
                (self.tmp / name).unlink()
        self.tmp.rmdir()
