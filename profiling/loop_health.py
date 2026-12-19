"""Check event-loop progress, matched event positions, and a shifted time control."""

import re
from collections import Counter
from dataclasses import dataclass

from benchmark.delivery import NS
from profiling.pulse import HEADER, PERIOD_NS, POLL_NS

MIN_NS = 20 * NS
SHIFT_NS = 1_000_000_000


def overlap(left, right, start, end):
    return max(0, min(right, end) - max(left, start))


@dataclass
class Clock:
    intervals: list
    collections: list
    coverage: dict


def loop_records(records, role, pid, origin, finish):
    h, *events = records
    if (
        {k: h[k] for k in HEADER} != HEADER
        or h["role"] != role
        or not pid
        or pid != h["pid"]
        or h["tid"] != pid
        or type(h["gc_enabled"]) is not bool
        or not h["loop"]
    ):
        raise ValueError("Wrong observation point")
    if len(events) < 2 or not events[0][6] <= origin < finish <= events[-1][1]:
        raise ValueError("Incomplete timer coverage")
    long = []
    garbage = []
    peak = 0
    count = 0
    for i, e in enumerate(events):
        if (
            len(e) != 8
            or any(type(x) is not int or x < 0 for x in e[:7])
            or e[0] != i
            or e[1] > e[6]
        ):
            raise ValueError("Malformed timer sample")
        for gen, begin, end, tid in e[7]:
            if gen not in (0, 1, 2) or not 0 < begin <= end <= e[6] or tid <= 0:
                raise ValueError("Malformed GC trace")
            if overlap(begin, end, origin, finish):
                garbage.append((begin, end, gen, tid))
        if i == 0:
            continue
        p = events[i - 1]
        if p[6] > e[1] or any(e[k] < p[k] for k in (2, 3, 4, 5)):
            raise ValueError("Reversed timer or decreasing counter")
        if not overlap(p[6], e[1], origin, finish):
            continue
        count += 1
        earliest = p[6] + PERIOD_NS
        late = max(0, e[1] - earliest)
        peak = max(peak, late)
        if late >= MIN_NS:
            long.append(
                dict(
                    left=earliest,
                    right=e[1],
                    sample_ms=(e[1] - p[1]) / NS,
                    cpu_ms=(e[2] - p[2]) / NS,
                    process_ms=(e[3] - p[3]) / NS,
                    runqueue_ms=(e[4] - p[4]) / NS,
                    slices=e[5] - p[5],
                )
            )
    return Clock(
        long,
        garbage,
        dict(
            role=role,
            loop=h["loop"],
            enabled=h["gc_enabled"],
            samples=count,
            late=len(long),
            worst_late_ms=peak / NS,
            collections=len(garbage),
            gc_long=sum(b - a >= MIN_NS for a, b, *_ in garbage),
            gc_max_ms=max((b - a for a, b, *_ in garbage), default=0) / NS,
        ),
    )


def states(records, api_pid, origin, finish):
    h, *sample = records
    if (
        h["api"] != api_pid
        or h["client"] == h["api"]
        or h["poll_ns"] != POLL_NS
        or not sample
        or not sample[0][3] <= origin < finish <= sample[-1][0]
    ):
        raise ValueError("Incomplete process observations")
    last = 0
    for t, client, api, end in sample:
        if not last <= t <= end:
            raise ValueError("Reversed process observation")
        for s, w in (client, api):
            if not re.fullmatch("[A-Za-z]", s) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_.]{0,78}", w
            ):
                raise ValueError("Invalid thread state")
        last = end
    return h["client"], sample


def follow(clock, points, start, end):
    """Summarize one common client silence. CPU deltas span the entire timer bracket."""
    ranked = [
        (overlap(start, end, r["left"], r["right"]), i) for i, r in enumerate(clock.intervals)
    ]
    hit, i = max(ranked, default=(0, -1))
    gc_time = max((overlap(start, end, a, b) for a, b, *_ in clock.collections), default=0)
    counts = Counter(s for s, w in points)
    waits = Counter(w for s, w in points if s == "D")
    result = dict(
        late=hit >= MIN_NS,
        overlap_ms=hit / NS,
        gc=gc_time >= MIN_NS,
        gc_ms=gc_time / NS,
        observations=len(points),
        runnable=counts["R"],
        sleeping=counts["S"],
        uninterruptible=counts["D"],
        waits=" ".join(f"{w}={n}" for w, n in sorted(waits.items())),
    )
    for field in ("sample_ms", "cpu_ms", "process_ms", "runqueue_ms", "slices"):
        result[field] = clock.intervals[i][field] if hit else None
    return result


def align(episode, origin, finish, api, client, sample):
    start, end = origin + episode["start_ns"], origin + episode["end_ns"]
    if not origin <= start < end <= finish:
        raise ValueError("Outside measurement")
    # Prefer +1s. Near the end use the same length 1s earlier. Never wrap.
    delta = SHIFT_NS if end + SHIFT_NS <= finish else -SHIFT_NS
    for name, dt in (("real", 0), ("shift", delta)):
        a, b = start + dt, end + dt
        if not origin <= a < b <= finish or (dt and overlap(a, b, start, end)):
            yield dict(**episode, window=name, offset_ms=None)
            continue
        group = [p for p in sample if a <= p[0] <= p[3] <= b]
        details = {}
        for role, records, k in (("api", api, 2), ("client", client, 1)):
            d = follow(records, [p[k] for p in group], a, b)
            details.update({role + "_" + k: v for k, v in d.items()})
        yield dict(**episode, window=name, offset_ms=dt / NS, **details)


def summarize(rows):
    usable = [r for r in rows if r["offset_ms"] is not None]
    return dict(
        episodes=len(rows),
        compared=len(usable),
        api=sum(r["api_late"] for r in usable),
        client=sum(r["client_late"] for r in usable),
        both=sum(r["api_late"] and r["client_late"] for r in usable),
        gc=sum(r["api_gc"] or r["client_gc"] for r in usable),
        d_api=sum(r["api_uninterruptible"] > 0 for r in usable),
        d_client=sum(r["client_uninterruptible"] > 0 for r in usable),
        missing_watch=sum(not r["client_observations"] for r in usable),
    )
