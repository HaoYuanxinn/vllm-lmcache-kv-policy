"""Cluster overlapping intervals across answers without chaining distinct silences."""

from statistics import median

from benchmark.delivery import NS
from ops.batch import read
from profiling.emissions import LIMIT
from profiling.evidence import raw
from profiling.stats import write_csv


def long_intervals(rows, threshold=LIMIT):
    """Only between adjacent client SSE events that carried at least one token."""
    for r in rows:
        times = r["event_ns"]
        for i, (a, b) in enumerate(zip(times, times[1:], strict=False), 1):
            if b - a > threshold * NS:
                yield dict(
                    start=a,
                    end=b,
                    id=r["id"],
                    key=r["key"],
                    event=i + 1,
                    width=r["event_counts"][i],
                )


def overlapping(spans):
    """Greedy chronological grouping. All intervals in one group share positive time."""
    group = []
    until = 0
    seen = set()
    for interval in sorted(spans, key=lambda x: (x["start"], x["end"], x["id"])):
        a, b = interval["start"], interval["end"]
        if a >= b:
            raise ValueError("Expected a positive interval")
        if group and a >= until:
            yield group
            group = []
            seen = set()
        if interval["id"] in seen:
            raise ValueError("A response cannot have two overlapping gaps")
        until = min(until, b) if group else b
        group.append(interval)
        seen.add(interval["id"])
    if group:
        yield group


def episodes(rows, origin):
    for i, group in enumerate(overlapping(long_intervals(rows)), 1):
        start = max(g["start"] for g in group)
        end = min(g["end"] for g in group)
        yield dict(
            episode=i,
            gaps=len(group),
            merged_next=sum(g["width"] > 1 for g in group),
            start_ns=start - origin,
            end_ns=end - origin,
            common_ms=(end - start) / NS,
            max_ms=max(g["end"] - g["start"] for g in group) / NS,
            keys=" ".join(g["key"] + "#" + str(g["event"]) for g in group),
        )


def stats(items):
    return dict(
        episodes=len(items),
        gaps=sum(x["gaps"] for x in items),
        multi_answer=sum(x["gaps"] > 1 for x in items),
        max_answers=max((x["gaps"] for x in items), default=0),
        median_common_ms=median([x["common_ms"] for x in items]) if items else None,
    )


def render(folder, out):
    directory = folder / "raw" / folder.name
    runs = []
    details = []
    for item in read(directory / "manifest.json")["groups"]:
        arm, mode, seed = item["id"].split("-")
        if mode == "off":
            continue
        meta = dict(arm=arm, mode=mode, seed=seed)
        base = directory / item["id"]
        rows = raw(base, "samples.jsonl")
        origin = raw(base, "window.json")["first_ns"]
        intervals = list(episodes(rows, origin))
        runs.append(dict(**meta, **stats(intervals)))
        details.extend(dict(**meta, **x) for x in intervals)
    for mode in ("dual", "client"):
        for arm in ("C", "T", "all"):
            group = [r for r in details if r["mode"] == mode and arm in (r["arm"], "all")]
            runs.append(dict(arm=arm, mode=mode, seed="all", **stats(group)))
    write_csv(out / "episodes.csv", runs)
    if details:
        write_csv(out / "episodes-detail.csv", details)
