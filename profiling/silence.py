"""Locate a client silence with its matching output positions.

Analysis only. SSE deltas have a clock on the same host as the API puts, so
their difference has an exact telescoping decomposition. The core timestamps
are only subtracted from other core timestamps. No interpolation of event times.
"""

from collections import Counter

from benchmark.delivery import NS, align
from ops.batch import read
from profiling.delivery import HEADER
from profiling.emissions import LIMIT
from profiling.evidence import raw
from profiling.stats import write_csv


def spans(row, puts, limit=LIMIT):
    """One row per token-bearing SSE event. First row has no preceding SSE interval."""
    align(row, puts)
    core = [p[0] for p in puts]
    api = [p[1] for p in puts]
    threshold = limit * NS
    prev = previous_lag = None
    start = 0
    for k, (stamp, width) in enumerate(zip(row["event_ns"], row["event_counts"], strict=True)):
        last = start + width - 1
        left = max(0, start - 1)
        steps = range(left + 1, last + 1)
        c = [core[j] - core[j - 1] for j in steps]
        a = [api[j] - api[j - 1] for j in steps]
        gap = None if prev is None else stamp - prev
        lag = stamp - api[last]
        length = api[last] - api[left]
        change = None if prev is None else lag - previous_lag
        core_peak, api_peak = max(c, default=0), max(a, default=0)
        if lag < 0 or length != sum(a) or gap is not None and gap != length + change:
            raise ValueError("Collector-to-client identity failed")
        cause = "first" if prev is None else "within"
        if gap is not None and gap > threshold:
            if api_peak > threshold:
                cause = "api_gap"
            elif length > threshold:
                cause = "combined"
            else:
                cause = "delivery_delta"
        yield dict(
            event=k + 1,
            first_token=start + 1,
            last_token=last + 1,
            width=width,
            sse_ms=None if gap is None else gap / NS,
            core_peak_ms=core_peak / NS if c else None,
            api_peak_ms=api_peak / NS if a else None,
            core_over=sum(t > threshold for t in c),
            api_over=sum(t > threshold for t in a),
            # Multiple steps can share a frame. Check the exact token step as well as the frame.
            coincident_over=sum(u > threshold and v > threshold for u, v in zip(c, a, strict=True)),
            core_span_ms=(core[last] - core[left]) / NS,
            api_span_ms=length / NS,
            last_put_to_event_ms=lag / NS,
            change_ms=None if change is None else change / NS,
            component=cause,
        )
        start = last + 1
        prev, previous_lag = stamp, lag


def increment(counts, s):
    """Count intervals and token transitions separately. Include first-frame omissions."""
    over = s["component"] not in {"first", "within"}
    counts.update(
        frames=1,
        displayed_intervals=int(s["event"] > 1),
        token_intervals=s["width"] - int(s["event"] == 1),
        merged_frames=int(s["width"] > 1),
        first_merged=int(s["event"] == 1 and s["width"] > 1),
        long_displayed=int(over),
        long_api_individual=int(s["component"] == "api_gap"),
        long_api_combined=int(s["component"] == "combined"),
        long_delta=int(s["component"] == "delivery_delta"),
        long_displayed_with_core=int(over and s["core_over"] > 0),
        long_displayed_with_matching_step=int(over and s["coincident_over"] > 0),
        long_core_steps=s["core_over"],
        long_api_steps=s["api_over"],
        long_core_steps_in_first=s["core_over"] if s["event"] == 1 else 0,
        long_core_steps_in_short=s["core_over"] if s["component"] == "within" else 0,
    )


def group(folder):
    config = read(folder / "result.json")
    if config["delivery"] != "dual":
        raise ValueError("Requires the dual observer")
    meta = dict(arm=config["arm"], seed=config["seed"])
    header, *pieces = raw(folder, "delivery.jsonl")
    puts = {x["id"]: x["puts"] for x in pieces}
    records = raw(folder, "requests.jsonl")
    if header != HEADER or len(puts) != len(records) or len(pieces) != len(records):
        raise ValueError("Missing output stream")
    counts, episodes = Counter(), []
    for r in sorted(records, key=lambda v: v["index"]):
        data = puts.pop(r["id"])
        if r["index"] < 0:
            continue
        intervals = list(spans(r, data))
        counts.update(
            answers=1,
            tokens=r["output_n"],
            merged_answers=int(r["merged"]),
            long_displayed_answers=int(
                any(x["sse_ms"] is not None and x["sse_ms"] > LIMIT for x in intervals)
            ),
        )
        for s in intervals:
            increment(counts, s)
            if (
                s["component"] not in {"first", "within"}
                or s["width"] > 1
                or s["core_over"]
                or s["api_over"]
            ):
                episodes.append(dict(**meta, key=r["key"], id=r["id"], **s))
    if (
        puts
        or counts["answers"] != config["samples"]
        or counts["frames"] - counts["answers"] != counts["displayed_intervals"]
        or counts["tokens"] - counts["answers"] != counts["token_intervals"]
        or sum(counts[k] for k in ("long_api_individual", "long_api_combined", "long_delta"))
        != counts["long_displayed"]
    ):
        raise ValueError("Missing display or token interval")
    return meta, counts, episodes


def render(folder, out):
    pooled = {"C": Counter(), "T": Counter()}
    rows, cases = [], []
    directory = folder / "raw" / folder.name
    for g in read(directory / "manifest.json")["groups"]:
        if "-dual-" not in g["id"]:
            continue
        meta, counts, traces = group(directory / g["id"])
        rows.append({**meta, **counts})
        pooled[meta["arm"]].update(counts)
        cases.extend(traces)
    for arm, totals in pooled.items():
        if totals:
            rows.append(dict(arm=arm, seed="all", **totals))
    write_csv(out / "silence.csv", rows)
    if cases:
        write_csv(out / "silence-cases.csv", cases)
