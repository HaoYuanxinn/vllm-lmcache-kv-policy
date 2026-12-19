"""Measure progress writes without moving inference or sample collection off the event loop."""

import time
from concurrent.futures import ThreadPoolExecutor

from ops.batch import dump


class ProgressRecorder:
    """Use one ordered worker for timed progress, with the same durable write every 25 completions."""

    def __init__(self, mode):
        if mode not in {"inline", "worker"}:
            raise ValueError("Unsupported progress measurement")
        self.mode = mode
        self.pending = []
        self.spans = []
        self.worker = None
        self.open = False

    def __enter__(self):
        if self.open or self.pending or self.spans:
            raise ValueError("Cannot reuse a writer")
        if self.mode == "worker":
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-progress")
        self.open = True
        return self

    def _record(self, write, finished, submitted):
        start = time.monotonic_ns()
        write("timed", finished)
        self.spans.append(
            dict(
                completed=finished,
                submitted_ns=submitted,
                start_ns=start,
                end_ns=time.monotonic_ns(),
            )
        )

    def submit(self, write, finished):
        if not self.open:
            raise RuntimeError("Progress recorder is closed")
        submitted = time.monotonic_ns()
        if self.worker is None:
            self._record(write, finished, submitted)
        else:
            self.pending.append(self.worker.submit(self._record, write, finished, submitted))

    def __exit__(self, exc, *_):
        self.open = False
        if self.worker is not None:
            self.worker.shutdown(wait=True)
        if exc is None:
            for future in self.pending:
                future.result()

    def save(self, path, count):
        if self.open or [s["completed"] for s in self.spans] != list(range(25, count + 1, 25)):
            raise ValueError("Missing or out-of-order progress updates")
        dump(path, dict(mode=self.mode, spans=self.spans))
