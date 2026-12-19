"""Attribute completed loads to client outcomes. No claim about avoidable work.

MP subscribers timestamp callbacks after they are emitted. Their order relative
to an HTTP exception is observable, but does not time a physical read or prove
that the API knew about the disconnect. Never infer a server abort from a timeout.
"""

from collections import Counter

from benchmark.mixed import io_totals
from profiling.evidence import read_jsonl, trace_by_request, transfers_by_request
from profiling.storage_tail import CELL, match_tasks


def boundaries(start, last_idle, retry_ns, before, after):
    """The final observation precedes the retry. Include no part of warm-up or recovery."""
    if not (
        0
        < before["before_ns"]
        <= before["after_ns"]
        <= start
        < last_idle
        <= after["before_ns"]
        <= after["after_ns"]
        <= retry_ns
    ):
        raise ValueError("Counter brackets overlap the measured window or recovery")
    delta = {}
    for k in ("aborts", "generated", "read_bytes", "write_bytes"):
        old, new = (
            r[k] if k in ("aborts", "generated") else r["device"][k] for r in (before, after)
        )
        if any(type(x) is not int or x < 0 for x in (old, new)) or new < old:
            raise ValueError("Unusable server counter")
        delta[k] = new - old
    return delta


def request_work(r, progress, jobs, transfers, loads):
    sent = progress["sent_ns"]
    end = r["end_ns"]
    ids = progress["output_ids"]
    wanted = progress["requested"]
    observed = len(ids)
    if not sent <= end or not 0 <= observed <= wanted or r["ok"] and observed != wanted:
        raise ValueError("Inconsistent client state")
    if r["ok"]:
        outcome = "complete"
    else:
        outcome = (
            "before_token" if not observed else "partway" if observed < wanted else "after_tokens"
        )
    values = Counter()
    for j in jobs:
        tasks = loads.get(j["job"], [])
        n = j["loaded_objects"] or 0
        failed = j["failed_objects"] or 0
        submitted = sum(t["n"] for t in tasks)
        if (
            min(n, failed) < 0
            or submitted * CELL != j["submitted_bytes"]
            or n + failed > submitted
            or any(t["start_ns"] < sent for t in tasks)
        ):
            raise ValueError("Inconsistent adapter work")
        values.update(
            missing_result=int(j["cells"] is None),
            tasks=len(tasks),
            submitted=submitted,
            loaded=n,
            failed=failed,
            unconfirmed=submitted - n - failed,
            callbacks_after_end=sum(t["end_ns"] > end for t in tasks),
        )
    return dict(
        index=r["index"],
        key=r["key"],
        id=r["id"],
        client_outcome=outcome,
        timeout=not r["ok"] and r["timeout"],
        observed_tokens=observed,
        requested_tokens=wanted,
        elapsed_ms=(end - sent) / 1e6,
        jobs=len(jobs),
        no_polled_result=values["missing_result"],
        load_tasks=values["tasks"],
        submitted_cells=values["submitted"],
        completed_cells=values["loaded"],
        failed_cells=values["failed"],
        unconfirmed_cells=values["unconfirmed"],
        callbacks_after_end=values["callbacks_after_end"],
        retrieve_bytes=sum(m["bytes"] for m in transfers if m["direction"] == "retrieve"),
        store_bytes=sum(m["bytes"] for m in transfers if m["direction"] == "store"),
    )


def account(path, rows, traces, plan, start, idle, recovery):
    retry = recovery["result"]
    end = recovery["end_counters"]
    diff = boundaries(start, idle, retry["sent_ns"], recovery["start_counters"], end)
    jobs, moves = trace_by_request(path), transfers_by_request(path)
    known = {p["id"] for p in plan} | {retry["id"]}
    tasks = match_tasks(read_jsonl(path))
    if not (set(jobs) | set(moves)) <= known or not set(tasks) <= {
        j["job"] for group in jobs.values() for j in group
    }:
        raise ValueError("Unmatched request or load")
    details = []
    for r in rows:
        rid = r["id"]
        details.append(request_work(r, traces[rid], jobs.get(rid, []), moves.get(rid, []), tasks))
    totals = Counter(io_totals(path, start, end["after_ns"])["metrics"])
    counts = {
        k: sum(r[k] for r in details)
        for k in (
            "observed_tokens",
            "requested_tokens",
            "no_polled_result",
            "submitted_cells",
            "completed_cells",
            "failed_cells",
            "unconfirmed_cells",
            "callbacks_after_end",
            "retrieve_bytes",
            "store_bytes",
        )
    }
    if (
        counts["submitted_cells"] * CELL != totals["L2_LOAD_TASK_SUBMITTED.total_bytes"]
        or counts["completed_cells"] != totals["L2_PREFETCH_LOAD_COMPLETED.loaded_count"]
        or counts["failed_cells"] != totals["L2_PREFETCH_LOAD_COMPLETED.failed_count"]
        or counts["completed_cells"] * CELL > diff["read_bytes"]
    ):
        raise ValueError("Unreconciled timed adapter or device counter")
    failures = [r for r in details if r["client_outcome"] != "complete"]
    return dict(
        **counts,
        abort_counter=diff["aborts"],
        generated_counter=diff["generated"],
        device_read_bytes=diff["read_bytes"],
        device_write_bytes=diff["write_bytes"],
        l2_store_bytes=totals["L2_STORE_COMPLETED.bytes_transferred"],
        incomplete_with_load=sum(bool(r["completed_cells"]) for r in failures),
        incomplete_loaded_cells=sum(r["completed_cells"] for r in failures),
        incomplete_retrieve_bytes=sum(r["retrieve_bytes"] for r in failures),
        incomplete_store_bytes=sum(r["store_bytes"] for r in failures),
        incomplete_callbacks_after_end=sum(r["callbacks_after_end"] for r in failures),
    ), details
