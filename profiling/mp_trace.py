"""Diagnostic hooks for LMCache v0.5.9. Install only in the MP service process."""

import contextvars
import json
import os
import time
from functools import wraps
from pathlib import Path

_CURRENT = contextvars.ContextVar("prefetch", default=None)
_output = None


def emit(kind, **fields):
    if _output is None:
        return
    row = {"kind": kind, "ns": time.monotonic_ns(), **fields}
    line = json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if os.write(_output, line) != len(line):
        raise OSError("Partial trace record")


def decision(**fields):
    if _output is not None:
        emit("plan", job=_CURRENT.get(), **fields)


def on_event(event):
    # Store time and scalar metrics only. Never dump tensors, key arrays or prompt text.
    values = {
        k: val
        for k, val in event.metadata.items()
        if type(val) in (int, float, str, bool)
        and len(str(val)) <= 192
        and "salt" not in k
        and "token_ids" not in k
    }
    emit(
        "event",
        event=event.event_type.name,
        ts=event.timestamp,
        session=str(event.session_id),
        meta=values,
    )


def install(path):
    global _output
    from lmcache.v1.distributed.storage_controllers.prefetch_controller import PrefetchController
    from lmcache.v1.distributed.storage_manager import StorageManager
    from lmcache.v1.mp_observability.event import EventType
    from lmcache.v1.mp_observability.event_bus import EventBus

    if _output is not None:
        raise RuntimeError("Trace hooks already installed")
    _output = os.open(Path(path), os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_WRONLY, 0o600)
    if os.getenv("KVLAB_POLL_CLOCK"):
        from profiling.poll_trace import MP, attach_host, writer

        attach_host(PrefetchController, writer("lmcache", MP))
    capture = os.getenv("KVLAB_KEYS")
    if capture:
        from lmcache.v1.distributed.api import ObjectKey

        from profiling.evidence import RID

        expected_rank = ObjectKey.ComputeKVRank(1, 0, 1, 0)
        from ops.batch import dump, read

        keep = frozenset(read(Path(path).parent / "capture.json"))

    orig_plan = PrefetchController._plan_load
    orig_submit = StorageManager.submit_prefetch_task
    orig_result = StorageManager.query_prefetch_status
    orig_load = PrefetchController._submit_load_tasks
    orig_bus = EventBus.start

    @wraps(orig_bus)
    def bus_start(bus, *args, **kwargs):
        if bus.enabled and not getattr(bus, "_kvlab_subscribed", False):
            for kind in EventType:
                if kind.name.startswith(("MP_LOOKUP", "MP_STORE", "MP_RETRIEVE", "L2_")):
                    bus.subscribe(kind, on_event)
            bus.subscribe_drops(lambda *args: emit("dropped"))
            bus._kvlab_subscribed = True
            emit("subscribed")
        return orig_bus(bus, *args, **kwargs)

    @wraps(orig_submit)
    def submit(manager, *args, **kwargs):
        t0 = time.monotonic_ns()
        handle = orig_submit(manager, *args, **kwargs)
        emit(
            "submit",
            job=handle.prefetch_request_id,
            req=handle.external_request_id,
            start_ns=t0,
            objects=handle.total_requested_keys,
        )
        if capture:
            match = RID.search(handle.external_request_id)
            if match and match[1] in keep:
                spec = args[0] if args else kwargs["spec"]
                if len(spec.key_groups) != 1:
                    raise ValueError("Expected a single full-attention group")
                keys = []
                for key in spec.key_groups[0].keys:
                    k = key.to_encoded_object_key()
                    if k.kv_rank != expected_rank:
                        raise ValueError("Expected a single TP=1 KV rank")
                    keys.append(
                        dict(
                            chunk_hash_hex=k.chunk_hash_hex,
                            model_name=k.model_name,
                            kv_rank=k.kv_rank,
                            object_group_id=k.object_group_id,
                            cache_salt=k.cache_salt,
                            tags=dict(k.tags),
                        )
                    )
                dump(Path(capture) / (match[1] + ".json"), keys)
        return handle

    @wraps(orig_plan)
    def plan(controller, request, *args, **kwargs):
        token = _CURRENT.set(request.request_id)
        try:
            return orig_plan(controller, request, *args, **kwargs)
        finally:
            _CURRENT.reset(token)

    @wraps(orig_load)
    def load(controller, request, *args, **kwargs):
        t0 = time.monotonic_ns()
        rv = orig_load(controller, request, *args, **kwargs)
        emit(
            "load",
            job=request.request_id,
            start_ns=t0,
            submitted_bytes=sum(request.load_bytes_by_adapter.values()),
            tasks=len(request.inflight_load_tasks),
        )
        return rv

    @wraps(orig_result)
    def result(manager, handle, *args, **kwargs):
        rv = orig_result(manager, handle, *args, **kwargs)
        if rv is not None:
            emit(
                "result",
                job=handle.prefetch_request_id,
                req=handle.external_request_id,
                cells=sum(row.popcount() for row in rv.hit_cells),
                l1_cells=sum(row.popcount() for row in rv.l1_hit_cells),
                l2_cells=sum(row.popcount() for row in rv.l2_hit_cells),
            )
        return rv

    EventBus.start = bus_start
    StorageManager.submit_prefetch_task = submit
    StorageManager.query_prefetch_status = result
    PrefetchController._plan_load = plan
    PrefetchController._submit_load_tasks = load
    emit("ready")
