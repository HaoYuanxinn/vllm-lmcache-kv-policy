"""Distinguish affected answers, separate long gaps, and elapsed silent time.

An interval between two successive token-bearing SSE events [a,b) contributes
only [a+100 ms,b) here. The initial response, final drain and one-frame
answers never create a synthetic inter-event gap. All arithmetic within a
deployment uses the same client monotonic clock.
"""

from collections import Counter, defaultdict
from itertools import pairwise

from ops.batch import read
from profiling import admission_plan as active
from profiling.evidence import raw
from profiling.public_plan import API, CHAT, REPEATS
from profiling.refinement_figures import records
from profiling.stats import write_csv

MS = 1_000_000
CUTOFF = 100 * MS


def partition(rows, start, stop):
    """Histogram of numbers of simultaneous silences, plus its independent integral."""
    marks = Counter({start: 0, stop: 0})
    ids = set()
    gaps = missing = affected = total = worst = 0
    for r in rows:
        times = r["event_ns"]
        if (
            not times
            or r["id"] in ids
            or not start <= times[0] <= times[-1] <= stop
            or times[0] != r["first_ns"]
            or times[-1] != r["last_ns"]
            or len(r["event_counts"]) != len(times)
            or sum(r["event_counts"]) != r["output_n"]
            or min(r["event_counts"]) < 1
            or not r["ok"]
        ):
            raise ValueError("Invalid observed stream")
        ids.add(r["id"])
        missing += len(times) == 1
        had_gap = False
        for left, right in pairwise(times):
            if left > right:
                raise ValueError("Out of order")
            extra = right - left - CUTOFF
            if extra > 0:
                marks[left + CUTOFF] += 1
                marks[right] -= 1
                total += extra
                worst = max(worst, extra)
                gaps += 1
                had_gap = True
        affected += had_gap
    histogram = Counter()
    active_count = 0
    previous = start
    for t, change in sorted(marks.items()):
        if t > previous:
            histogram[active_count] += t - previous
        active_count += change
        previous = t
    if (
        not ids
        or stop <= start
        or active_count
        or min(histogram) < 0
        or max(histogram) > len(ids)
        or sum(histogram.values()) != stop - start
        or sum(n * span for n, span in histogram.items()) != total
    ):
        raise ValueError("Elapsed and per-answer silence differ")
    union = stop - start - histogram[0]
    return dict(
        n=len(ids),
        missing=missing,
        over=affected,
        gaps=gaps,
        elapsed_ns=stop - start,
        excess_ns=total,
        union_ns=union,
        shared_ns=union - histogram[1],
        max_excess_ns=worst,
        peak=max(histogram),
    ), histogram


def pool(rows):
    if not rows:
        raise ValueError("No deployments to combine")
    sums = {
        k: sum(r[k] for r in rows)
        for k in (
            "n",
            "missing",
            "over",
            "gaps",
            "elapsed_ns",
            "excess_ns",
            "union_ns",
            "shared_ns",
        )
    }
    return dict(
        **sums,
        peak=max(r["peak"] for r in rows),
        max_excess_ns=max(r["max_excess_ns"] for r in rows),
    )


def row(measurement):
    r = measurement
    return dict(
        n=r["n"],
        missing=r["missing"],
        over=r["over"],
        gaps=r["gaps"],
        elapsed_s=r["elapsed_ns"] / 1e9,
        excess_ms=r["excess_ns"] / MS,
        union_ms=r["union_ns"] / MS,
        shared_ms=r["shared_ns"] / MS,
        max_excess_ms=r["max_excess_ns"] / MS,
        peak=r["peak"],
        wall_fraction=r["union_ns"] / r["elapsed_ns"],
        concurrent_when_silent=r["excess_ns"] / r["union_ns"] if r["union_ns"] else None,
    )


def analyze(stage, folder):
    logs = stage.startswith("logs-")
    admission = stage.startswith("active-")
    directory = folder / "raw" / folder.name
    studies = records(folder / "report", "service.csv" if logs else "delivery.csv")
    out = []
    hist = []
    by = defaultdict(list)
    groups = {r["id"] for r in read(directory / "manifest.json")["groups"]}
    for s in studies:
        mode = s.get("mode", "")
        window = s["seed"] if logs else s["window"]
        arm = s["group"] if admission else s["arm"]
        trace = s.get("trace", "")
        if window == "all":
            continue
        ident = f"{arm}-{mode}-{window}" if logs else f"{trace}-{window}-{arm}"
        if ident not in groups:
            raise ValueError("Missing or duplicated deployment in report")
        groups.remove(ident)
        d = directory / ident
        w = raw(d, "window.json")
        cases = raw(d, "samples.jsonl")
        m, h = partition(cases, w["first_ns"], w["last_ns"])
        if (
            int(s["n"]) != m["n"]
            or m["elapsed_ns"] / 1e9 != w["elapsed_s"]
            or (logs and any(int(s[k]) != m[k] for k in ("over", "missing", "gaps")))
            or (
                not logs
                and (
                    int(s["sse_observed"]) != m["n"] - m["missing"]
                    or int(s["sse_over"] or 0) != m["over"]
                )
            )
        ):
            raise ValueError("SSE counts or durations differ from measured reports")
        by[trace, mode, arm].append(m)
        meta = dict(study=stage, trace=trace, mode=mode, arm=arm, window=window)
        out.append(dict(**meta, **row(m)))
        for n, ns in sorted(h.items()):
            hist.append(dict(**meta, simultaneous=n, ns=ns))
    if groups or not by:
        raise ValueError("Incomplete deployment coverage")
    for (trace, mode, arm), parts in sorted(by.items()):
        out.append(
            dict(study=stage, trace=trace, mode=mode, arm=arm, window="all", **row(pool(parts)))
        )
    return out, hist


def render(steps, out):
    measures, counts = [], []
    for name in ("logs-grid", "logs-check", CHAT, API, *REPEATS, active.CHAT, active.API):
        if name not in steps:
            continue
        totals, detail = analyze(name, steps[name])
        measures.extend(totals)
        counts.extend(detail)
    if measures:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "quiet-windows.csv", measures)
        write_csv(out / "quiet-concurrency.csv", counts)
