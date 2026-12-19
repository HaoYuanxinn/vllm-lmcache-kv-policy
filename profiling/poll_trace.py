"""Process-local observation of MP publication and per-step connector checks.

Use only with one isolated service on the pinned build. All wrappers invoke
the original operation exactly once. No extra status queries are issued.
"""

import json
import os
from functools import wraps
from importlib.metadata import distribution
from pathlib import Path
from time import monotonic_ns

from benchmark.admission import LIMITS, RUNNER
from ops.batch import digest
from profiling.admission_trace import AdmissionScheduler
from profiling.evidence import RID

MP = "poll-mp.jsonl"
SCHED = "poll-scheduler.jsonl"
FILES = {
    "lmcache": {
        "lmcache/v1/distributed/storage_controllers/prefetch_controller.py": "d4131e02b185ae0a35724fe4818bf99fc555499d70bb20495e2cab27d6b3efd7",
        "lmcache/v1/distributed/storage_manager.py": "991d3fa409c97070c3e07e0d85a12d36cde1649a7b1ce06b0a7a8303230ff1ea",
        "lmcache/v1/multiprocess/modules/lookup.py": "37662acab242bf6a84db2e039d2773b3074c17751007985a8eda6d4aa66fbfac",
        "lmcache/integration/vllm/mp_lookup_state.py": "faf1678c4018dc8bcaa665afe56e5ee1e794f7fbeca65d476727ed60c06f1032",
        "lmcache/integration/vllm/lmcache_mp_connector.py": "3bb95c534bb8c75854618793c48953ddd469d86af211daaf7bfe58dd9ac10740",
    },
    "vllm": {
        "vllm/v1/core/sched/scheduler.py": "d76cc22257550972137df9c893505d0bd0f5d482374691e6eca4372772de501a",
        "vllm/v1/core/sched/async_scheduler.py": "e67b0005e481f614d4cc3859c0f1e345761941c61dfac7bd75223c6b5141acce",
    },
}


def check_package(name):
    package = distribution(name)
    files = {p: digest(Path(package.locate_file(p))) for p in FILES[name]}
    if files != FILES[name]:
        raise RuntimeError("Review observer against the installed upstream build")
    return files


def writer(name, filename):
    folder = Path(os.environ["KVLAB_POLL_CLOCK"])
    if not folder.is_absolute() or folder.stat().st_mode & 0o077:
        raise RuntimeError("Expected private observation folder")
    header = check_package(name)
    fd = os.open(folder / filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND, 0o600)

    def emit(kind, **fields):
        data = (
            json.dumps(dict(kind=kind, **fields), separators=(",", ":"), allow_nan=False).encode()
            + b"\n"
        )
        if os.write(fd, data) != len(data):
            raise OSError("Partial polling event")

    emit("header", files=header)
    return emit


def attach_host(controller, emit):
    publish = controller._publish_result
    query = controller.query_prefetch_result

    @wraps(publish)
    def observed_publish(self, request, result):
        a = monotonic_ns()
        out = publish(self, request, result)
        b = monotonic_ns()
        emit("publish", job=request.request_id, start=a, end=b)
        return out

    @wraps(query)
    def observed_query(self, request_id):
        a = monotonic_ns()
        out = query(self, request_id)
        b = monotonic_ns()
        emit("query", job=request_id, start=a, end=b, consumed=out is not None)
        return out

    controller._publish_result = observed_publish
    controller.query_prefetch_result = observed_query


def attach_scheduler(engine, emit):
    # Use the very same connector instance. Never call the connector to measure its state.
    connector = engine.connector
    match = connector.get_num_new_matched_tokens
    schedule = engine.schedule
    step = 0
    called = False

    @wraps(match)
    def observed_match(request, *args, **kwargs):
        nonlocal called
        called = True
        running = len(engine.running)
        a = monotonic_ns()
        out = match(request, *args, **kwargs)
        b = monotonic_ns()
        (rid,) = RID.findall(request.request_id)
        emit("poll", step=step, id=rid, start=a, end=b, matched=out[0], running=running)
        return out

    @wraps(schedule)
    def observed_schedule(*args, **kwargs):
        nonlocal step, called
        step += 1
        called = False
        pending = bool(engine._pending_probe)
        before = len(engine.running)
        a = monotonic_ns()
        result = schedule(*args, **kwargs)
        b = monotonic_ns()
        if pending or called:
            emit("schedule", step=step, start=a, end=b, before=before, after=len(engine.running))
        return result

    connector.get_num_new_matched_tokens = observed_match
    engine.schedule = observed_schedule


class PollScheduler:
    def __new__(cls, *, vllm_config, **kwargs):
        engine = AdmissionScheduler(vllm_config=vllm_config, **kwargs)
        if engine.max_num_active_reqs not in LIMITS or engine.max_num_running_reqs != RUNNER:
            raise ValueError("Unexpected publication study capacity")
        attach_scheduler(engine, writer("vllm", SCHED))
        return engine
