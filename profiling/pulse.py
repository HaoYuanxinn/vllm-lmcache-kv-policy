"""Private event-loop observations on Linux. One recurring timer per observed loop.

Never force a collection or change the allocator. A slow timer is evidence of
delayed progress on that loop, not proof of why an API callback or a token was late.
"""

import asyncio
import gc
import json
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.stack import Stack

PERIOD_NS = 10_000_000
POLL_NS = 5_000_000
FILES = ("pulse-api.jsonl", "pulse-client.jsonl", "states.jsonl")
HEADER = dict(
    schema="kvlab-loop-1",
    period_ns=PERIOD_NS,
    columns=[
        "sequence",
        "start_ns",
        "cpu_ns",
        "process_ns",
        "runqueue_ns",
        "timeslices",
        "end_ns",
        "collections",
    ],
    collections=["generation", "start_ns", "stop_ns", "thread"],
)


class Pulse:
    def __init__(self, out, role):
        if role not in ("api", "client"):
            raise ValueError("Unknown observation point")
        self.path = out / ("pulse-" + role + ".jsonl")
        self.role = role
        self.handle = None
        self.timer = None
        self.fd = None
        self.collected = []
        self.generation = None
        self.sequence = 0
        self.owner = None

    def gc_event(self, phase, info):
        # Only retain generation and timestamps. The thread running gc may differ.
        stamp = time.monotonic_ns()
        if phase == "start":
            self.generation = (info["generation"], stamp)
        elif self.generation is not None:
            self.collected.append([*self.generation, stamp, threading.get_native_id()])
            self.generation = None

    def start(self):
        self.loop = asyncio.get_running_loop()
        self.owner = threading.get_native_id()
        self.fd = os.open("/proc/thread-self/schedstat", os.O_RDONLY)
        try:
            self.handle = self.path.open("x", encoding="utf8", buffering=1)
            header = dict(
                HEADER,
                role=self.role,
                pid=os.getpid(),
                tid=self.owner,
                loop=type(self.loop).__module__ + "." + type(self.loop).__qualname__,
                gc_enabled=gc.isenabled(),
            )
            self.handle.write(json.dumps(header, separators=(",", ":")) + "\n")
            gc.callbacks.append(self.gc_event)
            self.tick()
        except BaseException:
            self.stop()
            raise

    def tick(self):
        start = time.monotonic_ns()
        thread = time.thread_time_ns()
        process = time.process_time_ns()
        if threading.get_native_id() != self.owner:
            raise RuntimeError("Unexpected timer thread")
        _, wait, slices = map(int, os.pread(self.fd, 256, 0).split())
        entries, self.collected = self.collected, []
        row = [self.sequence, start, thread, process, wait, slices, time.monotonic_ns(), entries]
        self.handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.sequence += 1
        self.timer = self.loop.call_later(PERIOD_NS / 1e9, self.tick)

    def stop(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.gc_event in gc.callbacks:
            gc.callbacks.remove(self.gc_event)
        if self.handle:
            self.handle.close()
            self.handle = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *info):
        self.stop()


class PulseStack(Stack):
    """Keep timer writes off the device serving the KV and regular experiment logs."""

    def start(self):
        self.tmp = Path(
            self.enter_context(TemporaryDirectory(dir="/dev/shm", prefix="kvlab-pulse-"))
        )
        self.callback(self.collect)
        return super().start()

    def _launch(self, tag, args, env):
        if tag == "vllm":
            env = dict(env, KVLAB_PULSE_DIR=str(self.tmp))
        return super()._launch(tag, args, env)

    def collect(self):
        for name in FILES:
            if (self.tmp / name).is_file():
                with (self.tmp / name).open("rb") as src, (self.out / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def state(path):
    # Only this benchmark and its own loopback API child. Do not retain command lines.
    s = (path / "stat").read_text().rsplit(") ", 1)[1][0]
    if s == "R":
        return s, "running"
    try:
        name = (path / "wchan").read_text().strip()
    except PermissionError:
        name = ""
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9.]{0,78}", name):
        name = "unknown"
    return s, name


def watch(folder, proc, halt):
    header = dict(client=os.getpid(), api=proc.pid, poll_ns=POLL_NS)
    paths = [Path("/proc", str(pid), "task", str(pid)) for pid in (os.getpid(), proc.pid)]
    with (folder / "states.jsonl").open("x", encoding="utf8") as file:
        file.write(json.dumps(header) + "\n")
        while not halt.is_set():
            if proc.poll() is not None:
                raise RuntimeError("API exited during timing")
            start = time.monotonic_ns()
            row = [start, *(state(p) for p in paths), time.monotonic_ns()]
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
            halt.wait(POLL_NS / 1e9)


@contextmanager
def observe(stack):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool, Pulse(stack.tmp, "client"):
        done = threading.Event()
        poll = pool.submit(watch, stack.tmp, stack.procs["vllm"], done)
        try:
            yield
        finally:
            done.set()
            poll.result()
