"""Opt-in, single-API-process observer for private vLLM replay jobs.

A core timestamp belongs to an engine output batch. A put timestamp is taken
before API-side delta aggregation. Neither is an individual GPU execution time.
"""

import json
import math
import os
import sys
from contextvars import ContextVar
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from time import monotonic_ns

from ops.batch import digest
from profiling.evidence import RID

SOURCES = {
    "v1/engine/output_processor.py": "f855e23e61ad572dd463b2f97e0cb5c6786f7530b15eb05cdf5bf27c3b0c35a1",
    "v1/engine/__init__.py": "733a21948cc1b6ff4e00907120febd0e4eac993eab19474b3ac8a801497c4115",
    "v1/engine/async_llm.py": "73ef3bfe5352efa4104fd36a6053e5044f5347b36b197a745361dfe195d5800e",
    "entrypoints/openai/completion/serving.py": "b2556daa8eb0573bb9d05e8456da1dc7e30c76979705bb3f293230b09be41417",
}
HEADER = dict(
    schema="output-delta-v1",
    version="0.33.0",
    sources=SOURCES,
    columns=["core_ns", "put_ns", "pending_tokens", "ids"],
)


class Recorder:
    """Snapshot token IDs before in-place merging, then write one row per completed answer."""

    def __init__(self, handle, pulse=None):
        self.handle = handle
        self.pulse = pulse
        self.pending = {}
        self.emit(HEADER)

    def emit(self, data):
        self.handle.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")

    def before(self, collector, output, stamp, now):
        # Ignore exceptions and non-generation outputs. Coverage is required by the offline join.
        if not getattr(output, "outputs", None):
            return
        if self.pulse is not None and self.pulse.handle is None:
            self.pulse.start()
        if not collector.aggregate or len(output.outputs) != 1:
            raise ValueError("Private observer requires delta streaming and n=1")
        ids = tuple(output.outputs[0].token_ids)
        if not ids:
            return
        if stamp is None or not math.isfinite(stamp) or stamp <= 0:
            raise ValueError("Missing engine batch timestamp")
        keys = RID.findall(output.request_id)
        if len(keys) != 1:
            raise ValueError("Unexpected request outside the private trace")
        previous = collector.output
        pending = len(previous.outputs[0].token_ids) if previous is not None else 0
        self.pending.setdefault(keys[0], []).append((round(stamp * 1e9), now, pending, ids))

    def after(self, output):
        if getattr(output, "finished", False):
            keys = RID.findall(output.request_id)
            if len(keys) == 1 and keys[0] in self.pending:
                self.emit(dict(id=keys[0], puts=self.pending.pop(keys[0])))


def install(processor, collector, recorder):
    """Both hooks are synchronous in the pinned API process and preserve the original results."""
    stamp = ContextVar("kvlab_output_timestamp", default=None)
    process = processor.process_outputs
    enqueue = collector.put

    @wraps(process)
    def timed(self, engine_core_outputs, engine_core_timestamp=None, *args, **kwargs):
        token = stamp.set(engine_core_timestamp)
        try:
            return process(self, engine_core_outputs, engine_core_timestamp, *args, **kwargs)
        finally:
            stamp.reset(token)

    @wraps(enqueue)
    def observe(self, output):
        recorder.before(self, output, stamp.get(), monotonic_ns())
        result = enqueue(self, output)
        recorder.after(output)
        return result

    processor.process_outputs = timed
    collector.put = observe


def main():
    import vllm
    from vllm.entrypoints.cli.main import main as serve
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

    package = Path(vllm.__file__).parent
    root = Path(os.environ["KVLAB_ROOT"]).resolve(strict=True)
    out = Path(os.environ["KVLAB_ATTEMPT"]).resolve(strict=True)
    pulse = None
    if sys.argv[1:2] == ["--kvlab-pulse"]:
        from profiling.pulse import Pulse

        target = Path(os.environ["KVLAB_PULSE_DIR"]).resolve(strict=True)
        if (
            target.parent != Path("/dev/shm")
            or target.stat().st_mode & 0o077
            or not target.name.startswith("kvlab-pulse-")
        ):
            raise ValueError("Expected private temporary directory")
        pulse = Pulse(target, "api")
        del sys.argv[1]
    if (
        version("vllm") != HEADER["version"]
        or {name: digest(package / name) for name in SOURCES} != SOURCES
        or not out.is_relative_to(root / "runs")
        or not out.name.startswith("attempt-")
        or sys.argv[1] != "serve"
        or sys.argv[sys.argv.index("--host") + 1] != "127.0.0.1"
    ):
        raise RuntimeError("Expected pinned vLLM files and an isolated loopback benchmark")
    fd = os.open(out / "delivery.jsonl", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf8", buffering=1) as file:
        install(OutputProcessor, RequestOutputCollector, Recorder(file, pulse))
        try:
            return serve()
        finally:
            if pulse is not None:
                pulse.stop()


if __name__ == "__main__":
    sys.exit(main())
