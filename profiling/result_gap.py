"""Separate the host callbacks from the later observation of a usable MP result.

The event bus may deliver a callback after a query returned. Keep signed
differences. Its wall-clock timestamp is not subtracted from monotonic_ns.
"""

from collections import defaultdict

from profiling.poll_plan import LIMIT_NS
from profiling.stats import quantile, write_csv

MS = 10**6


def capture(events, records, prefetch):
    starts = defaultdict(list)
    ends = defaultdict(list)
    for e in events:
        if e["kind"] == "load":
            starts[e["job"]].append(e["start_ns"])
        if e.get("event") == "L2_PREFETCH_LOAD_COMPLETED":
            ends[e["meta"]["request_id"]].append((e["ns"], e["meta"]["loaded_count"]))
    seen = set()
    for r in records:
        for j in r["jobs"]:
            k = j["job"]
            n = j["loaded_objects"] or 0
            if k in seen or n != sum(count for _, count in ends[k]):
                raise ValueError("Unmatched or duplicate completion")
            seen.add(k)
            if not n:
                continue
            rid, submitted, done = prefetch[k]
            if not starts[k] or rid != r["id"]:
                raise ValueError("Unmatched public load submission")
            start = min(starts[k])
            callback = max(t for t, _ in ends[k])
            if (
                not (submitted <= start <= callback)
                or (None if done is None else (done - start) / MS) != j["load_to_result_ms"]
            ):
                raise ValueError("Unmatched public load timing")
            yield dict(
                id=rid,
                line=int(r["key"].split("-")[-1]),
                job=k,
                cells=n,
                submissions=len(starts[k]),
                notifications=len(ends[k]),
                start_ns=start,
                callback_ns=callback,
                result_ns=done,
                to_callback_ms=(callback - start) / MS,
                callback_to_result_ms=(done - callback) / MS if done is not None else None,
                load_to_result_ms=j["load_to_result_ms"],
            )


def summarize(rows):
    known = [r for r in rows if r["result_ns"] is not None]
    result = dict(
        jobs=len(rows),
        cells=sum(r["cells"] for r in rows),
        missing=len(rows) - len(known),
        negative=sum(r["result_ns"] < r["callback_ns"] for r in known),
        long=sum(r["result_ns"] - r["callback_ns"] >= LIMIT_NS for r in known),
    )
    for k in ("to_callback_ms", "callback_to_result_ms", "load_to_result_ms"):
        values = [r[k] for r in known]
        for name, q in (("p50", 0.50), ("p95", 0.95), ("max", 1)):
            result[k + "_" + name] = quantile(values, q) if values else None
    return result


def save(data, out):
    groups = defaultdict(list)
    for r in data:
        for window in (r["window"], "all"):
            groups[r["study"], r["trace"], window, r["arm"]].append(r)
    totals = []
    for (study, trace, w, arm), rows in sorted(groups.items()):
        for key, subset in (("all", rows), ("single", [r for r in rows if r["cells"] == 1])):
            totals.append(
                dict(study=study, trace=trace, window=w, arm=arm, subset=key, **summarize(subset))
            )
    write_csv(out / "result-events.csv", data)
    write_csv(out / "result-gaps.csv", totals)
