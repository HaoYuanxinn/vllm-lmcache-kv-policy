"""Bound result availability from non-interfering publication and consumption observations."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import accumulate

from ops.batch import digest, read
from profiling.admission_events import probe, reconcile
from profiling.admission_split import jobs, periods
from profiling.evidence import read_jsonl
from profiling.poll_plan import LIMIT_NS
from profiling.poll_trace import FILES, MP, SCHED
from profiling.stats import quantile

MS = 1_000_000


def check_interval(r):
    if not (type(r["start"]) is int and type(r["end"]) is int and 0 < r["start"] <= r["end"]):
        raise ValueError("Invalid observer interval")


def bounds(events, submit, result):
    """Publication and the successful pop happen inside their respective calls.

    Log emission order can differ across threads. A result can even be consumed
    before the publisher returns. The lower bound is then zero.
    """
    pub = []
    success = []
    queries = []
    for r in events:
        check_interval(r)
        if r["start"] < submit:
            raise ValueError("Activity before submission")
        if r["kind"] == "publish":
            pub.append(r)
        elif r["kind"] == "query" and type(r["consumed"]) is bool:
            queries.append(r)
            if r["consumed"]:
                success.append(r)
        else:
            raise ValueError("Unknown MP observer event")
    if len(pub) != 1 or len(success) != 1 or result is None:
        raise ValueError("Expected one published and consumed prefetch")
    p, q = pub[0], success[0]
    if not p["start"] <= q["end"] <= result:
        raise ValueError("Unordered publication and successful query")
    if any(t is not q and p["end"] < t["start"] and t["end"] < q["start"] for t in queries):
        raise ValueError("Missed query entirely inside an available interval")
    lo = max(0, q["start"] - p["end"])
    hi = q["end"] - p["start"]
    return dict(
        publish_start=p["start"],
        publish_end=p["end"],
        query_start=q["start"],
        query_end=q["end"],
        to_publish_ms=(p["end"] - submit) / MS,
        lookup_ms=(result - submit) / MS,
        queries=len(queries),
        low_ms=lo / MS,
        high_ms=hi / MS,
        long=int(lo >= LIMIT_NS),
    )


class SchedulerLog:
    """Find complete scheduling calls contained in [publication return, pop entry]."""

    def __init__(self, events, clients, limit=8):
        self.polls = defaultdict(list)
        self.schedule = []
        slots = {}
        previous = 0
        for r in events:
            check_interval(r)
            key = r["step"]
            if type(key) is not int or key < 1:
                raise ValueError("Missing scheduler step")
            if r["kind"] == "schedule":
                if (
                    key <= previous
                    or (self.schedule and r["start"] < self.schedule[-1]["end"])
                    or not 0 <= r["before"] <= limit
                    or not 0 <= r["after"] <= limit
                ):
                    raise ValueError("Overlapping or invalid scheduler calls")
                previous = key
                self.schedule.append(r)
                slots[key] = r
            elif r["kind"] == "poll":
                if (
                    r["id"] not in clients
                    or not 0 <= r["running"] <= limit
                    or (
                        r["matched"] is not None
                        and (type(r["matched"]) is not int or r["matched"] < 0)
                    )
                ):
                    raise ValueError("Invalid request check")
                self.polls[r["id"]].append(r)
            else:
                raise ValueError("Unknown scheduler observer event")
        for rid, items in self.polls.items():
            client = clients[rid]
            for r in items:
                s = slots.get(r["step"])
                if not s or not (
                    s["start"] <= r["start"] <= r["end"] <= s["end"]
                    and client["sent_ns"] <= r["start"] <= r["end"] <= client["end_ns"]
                ):
                    raise ValueError("Poll outside the scheduler call or request")
        self.begins = [r["start"] for r in self.schedule]
        self.ends = [r["end"] for r in self.schedule]
        self.full = list(
            accumulate((r["before"] == r["after"] == limit for r in self.schedule), initial=0)
        )

    def interval(self, rid, left, right):
        a = bisect_left(self.begins, left)
        b = max(a, bisect_right(self.ends, right))
        missing = (
            self.schedule[b - 1]["step"] - self.schedule[a]["step"] + 1 - (b - a) if b > a else 0
        )
        checks = self.polls.get(rid, [])
        if not checks:
            raise ValueError("Real MP task without connector check")
        return dict(
            steps=b - a,
            full_steps=self.full[b] - self.full[a],
            skipped_serials=missing,
            polls=len(checks),
            inside=sum(left <= r["start"] and r["end"] <= right for r in checks),
            overlapping=sum(max(left, r["start"]) < min(right, r["end"]) for r in checks),
        )


def capture(work):
    meta = read(work / "poll-capture.json")
    if meta["source"]["kind"] != "tmpfs" or set(meta["files"]) != {MP, SCHED}:
        raise ValueError("Wrong capture storage")
    for name, source in ((MP, "lmcache"), (SCHED, "vllm")):
        f = work / name
        if meta["files"][name] != dict(bytes=f.stat().st_size, sha256=digest(f)):
            raise ValueError("Changed clock capture")
        header, *items = read_jsonl(f)
        if header != dict(kind="header", files=FILES[source]) or not items:
            raise ValueError("Missing events or different observer sources")
        yield items


def audit(work, samples, limit):
    """Check all submitted tasks including warmup; summaries only include measured requests."""
    backend, modules, assignments = probe(work, limit)
    clients = read_jsonl(work / "requests.jsonl")
    timing = reconcile(assignments, clients, limit)
    by_id = {r["id"]: r for r in clients}
    host, events = capture(work)
    scheduler = SchedulerLog(events, by_id, limit)
    trace = read_jsonl(work / "mp.jsonl")
    prefetch = jobs(trace)
    starts = defaultdict(list)
    end_events = defaultdict(list)
    for ev in trace:
        if ev["kind"] == "load":
            starts[ev["job"]].append(ev["start_ns"])
        elif ev.get("event") == "L2_PREFETCH_LOAD_COMPLETED":
            end_events[ev["meta"]["request_id"]].append(ev["ns"])
    by_job = defaultdict(list)
    for ev in host:
        by_job[ev["job"]].append(ev)
    if (
        set(by_job) != set(prefetch)
        or set(starts) - set(prefetch)
        or set(end_events) - set(prefetch)
    ):
        raise ValueError("Unmatched prefetch jobs")
    clocks = {}
    for job, (rid, submitted, done) in prefetch.items():
        info = bounds(by_job[job], submitted, done)
        if (
            rid not in by_id
            or not by_id[rid]["sent_ns"] <= submitted <= done <= by_id[rid]["end_ns"]
        ):
            raise ValueError("Prefetch outside request clock")
        clocks[job] = info
    output = []
    matched = set()
    first_steps = {a["id"]: a["start_ns"] for a in assignments}
    active = {r["id"] for r in samples}
    for r in samples:
        rid = r["id"]
        periods(r, prefetch)
        for j in r["jobs"]:
            job = j["job"]
            info = clocks[job]
            if job in matched or j["lookup_ms"] != info["lookup_ms"]:
                raise ValueError("Repeated job or different reported lookup")
            matched.add(job)
            calls = scheduler.interval(rid, info["publish_end"], info["query_start"])
            cells = j["loaded_objects"] or 0
            load = min(starts[job], default=None)
            event = max(end_events[job], default=None)
            if (cells and (load is None or event is None)) or (
                load is not None and load > info["publish_end"]
            ):
                raise ValueError("No matching load timing")
            output.append(
                dict(
                    id=rid,
                    line=int(r["key"].split("-")[-1]),
                    job=job,
                    cells=cells,
                    ttft_ms=(r["first_ns"] - r["sent_ns"]) / MS,
                    wait_step_ms=timing[rid]["wait_for_step_ms"],
                    query_to_step_ms=(first_steps[rid] - info["query_end"]) / MS,
                    to_load_ms=(load - prefetch[job][1]) / MS if load is not None else None,
                    load_to_event_ms=(event - load) / MS
                    if event is not None and load is not None
                    else None,
                    event_to_publish_ms=(info["publish_end"] - event) / MS
                    if event is not None
                    else None,
                    **info,
                    **calls,
                    load_submit_ns=load,
                    load_event_ns=event,
                    load_to_publish_end_ms=(info["publish_end"] - load) / MS
                    if load is not None
                    else None,
                    event_to_result_ms=(prefetch[job][2] - event) / MS
                    if event is not None
                    else None,
                )
            )
    expected = {k for k, (rid, _, _) in prefetch.items() if rid in active}
    if not output or matched != expected:
        raise ValueError("Missing jobs in timed sample")
    return dict(
        backend=backend,
        modules=modules,
        steps_recorded=len(scheduler.schedule),
        checked_jobs=len(prefetch),
        timed_jobs=len(output),
        over_8=sum(timing[rid]["running"] > 8 for rid in active),
        peak=max(timing[rid]["running"] for rid in active),
    ), output


def summary(items):
    rows = [r for r in items if r["long"]]
    waits = [r["low_ms"] for r in items]
    return dict(
        jobs=len(items),
        cells=sum(r["cells"] for r in items),
        long=len(rows),
        long_no_matching_call=sum(not r["overlapping"] for r in rows),
        long_all_observed_full=sum(
            bool(r["steps"]) and r["steps"] == r["full_steps"] and not r["skipped_serials"]
            for r in rows
        ),
        long_steps=sum(r["steps"] for r in rows),
        long_full_steps=sum(r["full_steps"] for r in rows),
        long_skipped_serials=sum(r["skipped_serials"] for r in rows),
        lookup_ms=sum(r["lookup_ms"] for r in items),
        lower_total_ms=sum(waits),
        lower_p50_ms=quantile(waits, 0.5) if waits else None,
        lower_p95_ms=quantile(waits, 0.95) if waits else None,
        lower_max_ms=max(waits, default=None),
    )
