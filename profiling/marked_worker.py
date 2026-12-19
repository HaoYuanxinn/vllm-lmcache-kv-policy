"""Private diagnostic only. Label execute_model calls without changing GPU work or synchronizing."""

import json
import os
import threading
from importlib.metadata import version
from pathlib import Path
from time import monotonic_ns

import nvtx
from vllm.v1.worker import gpu_worker

from ops.batch import digest
from profiling.batch_gpu import WORKER, label
from profiling.step_trace import assignment


class Marked(gpu_worker.Worker):
    def __init__(self, **kwargs):
        folder = Path(os.environ["KVLAB_PRIVATE_CAPTURE"])
        if (
            version("vllm") != "0.33.0"
            or digest(Path(gpu_worker.__file__)) != WORKER
            or not folder.is_absolute()
            or folder.stat().st_mode & 0o077
        ):
            raise RuntimeError("Unexpected worker source or private output path")
        super().__init__(**kwargs)
        self._call_id = 0
        self._warming = False
        self._calls = (folder / "batches.jsonl").open("x", encoding="utf8", buffering=1)
        self._calls.write(json.dumps(dict(pid=os.getpid(), worker=WORKER)) + "\n")

    def compile_or_warm_up_model(self, *args, **kwargs):
        # The pinned V2 runner re-enters execute_model with synthetic IDs
        # before a scheduler exists. Do not relax ID checks for actual calls.
        self._warming = True
        try:
            return super().compile_or_warm_up_model(*args, **kwargs)
        finally:
            self._warming = False

    def execute_model(self, scheduler_output):
        if self._warming or not scheduler_output.total_num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        assigned = assignment(scheduler_output)
        tag = label(self._call_id)
        self._call_id += 1
        mark = nvtx.annotate(message=tag, domain="kvlab_batch")
        start = monotonic_ns()
        with mark:
            result = super().execute_model(scheduler_output)
        end = monotonic_ns()
        self._calls.write(
            json.dumps(
                dict(
                    label=tag,
                    thread=threading.get_native_id(),
                    assigned=assigned,
                    start_ns=start,
                    end_ns=end,
                ),
                separators=(",", ":"),
            )
            + "\n"
        )
        return result
