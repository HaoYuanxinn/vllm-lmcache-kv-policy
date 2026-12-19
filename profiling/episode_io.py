"""Post-hoc temporal co-occurrence of delivery pauses and large MP load tasks.

Only the MP subscriber's monotonic clock is used. Intervals can include notification
delay. The time-shifted view is deliberately within the same deployment.
"""

from collections import defaultdict

from ops.batch import read
from profiling.episodes import episodes
from profiling.evidence import raw
from profiling.loop_health import MIN_NS, SHIFT_NS, overlap
from profiling.stats import write_csv
from profiling.storage_tail import match_tasks


def at(left, right, rows, tasks):
    pending = [t for t in tasks if overlap(left, right, t["start_ns"], t["end_ns"]) >= MIN_NS]
    largest = max((t["n"] for t in pending), default=0)
    return dict(
        loads=len(pending),
        max_blocks=largest,
        at_least_16=largest >= 16,
        at_least_31=largest >= 31,
        streaming_at_start=sum(r["first_ns"] <= left < r["last_ns"] for r in rows),
        pending_at_start=sum(r["sent_ns"] <= left < r["first_ns"] for r in rows),
        submitted=sum(left <= r["sent_ns"] < right for r in rows),
        max_overlap_ms=max(
            (overlap(left, right, t["start_ns"], t["end_ns"]) for t in tasks), default=0
        )
        / 1e6,
    )


def windows(rows, origin, finish, tasks):
    for interval in episodes(rows, origin):
        start, end = origin + interval["start_ns"], origin + interval["end_ns"]
        if not origin <= start < end <= finish:
            raise ValueError("Client episode outside timing window")
        dt = SHIFT_NS if end + SHIFT_NS <= finish else -SHIFT_NS
        usable = start + dt >= origin and not overlap(start, end, start + dt, end + dt)
        for label, delta in (("real", 0), ("shift", dt)):
            if delta and not usable:
                continue
            yield dict(
                window=label,
                episode=interval["episode"],
                paired=usable,
                start_ns=start + delta - origin,
                end_ns=end + delta - origin,
                source_gaps=interval["gaps"],
                **at(start + delta, end + delta, rows, tasks),
            )


def aggregate(rows):
    return dict(
        episodes=len(rows),
        source_gaps=sum(r["source_gaps"] for r in rows),
        any_load=sum(r["loads"] > 0 for r in rows),
        at_least_16=sum(r["at_least_16"] for r in rows),
        at_least_31=sum(r["at_least_31"] for r in rows),
        with_stream=sum(r["streaming_at_start"] > 0 for r in rows),
        with_waiter=sum(r["pending_at_start"] > 0 for r in rows),
    )


def render(steps, out):
    groups = defaultdict(list)
    details = []
    for stage in ("delivery-cost", "pulse-grid", "logs-grid", "logs-check"):
        if stage not in steps:
            continue
        job = steps[stage]
        directory = job / "raw" / job.name
        for item in read(directory / "manifest.json")["groups"]:
            arm, mode, seed = item["id"].split("-")
            if mode == "off":
                continue
            base = directory / item["id"]
            rows = raw(base, "samples.jsonl")
            w = raw(base, "window.json")
            events = raw(base, "mp.jsonl")
            tasks = [r for group in match_tasks(events).values() for r in group]
            data = list(windows(rows, w["first_ns"], w["last_ns"], tasks))
            for key in (
                (stage, mode, arm, seed),
                (stage, mode, "all", "all"),
                (stage, "all", "all", "all"),
            ):
                groups[key].extend(data)
            details.extend(dict(stage=stage, mode=mode, seed=seed, arm=arm, **r) for r in data)
    totals = []
    for (stage, mode, arm, seed), values in sorted(groups.items()):
        for label in ("real", "shift"):
            valid = [r for r in values if r["window"] == label and r["paired"]]
            excluded = sum(r["window"] == "real" and not r["paired"] for r in values)
            totals.append(
                dict(
                    stage=stage,
                    mode=mode,
                    arm=arm,
                    seed=seed,
                    window=label,
                    unpaired=excluded,
                    **aggregate(valid),
                )
            )
    if totals:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "episode-io.csv", totals)
        if details:
            write_csv(out / "episode-io-detail.csv", details)
