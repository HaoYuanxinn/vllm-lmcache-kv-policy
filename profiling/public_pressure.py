"""Reconstruct concurrent clients over a whole measured window from three clocks.

Exact time integrals of outstanding requests can be checked from the two ends of
each interval. The server exports only aggregate queue time. Never assign it to
one response, or interpret a count of clients as the engine's scheduled batch.
"""

from collections import Counter, defaultdict

from ops.batch import read
from profiling.arrival import AtSend
from profiling.evidence import raw
from profiling.public_plan import API, CHAT, PILOT, REPEATS
from profiling.refinement_figures import records
from profiling.stats import quantile, write_csv

NS = 10**9
MS = 10**6


def integrate(rows, start, end, slots):
    if not rows or slots < 1 or start >= end:
        raise ValueError("Invalid client interval")
    events = defaultdict(Counter)
    events[start]
    events[end]
    for r in rows:
        s, f, e = (r[k] for k in ("sent_ns", "first_ns", "end_ns"))
        if not start <= s <= f <= e <= end:
            raise ValueError("Client outside measurement window")
        events[s].update(wait=1)
        events[f].update(wait=-1, reply=1)
        events[e].update(reply=-1)
    cursor = start
    state = Counter()
    area = Counter()
    peak = 0
    for t, event in sorted(events.items()):
        dt = t - cursor
        waiting, streaming = state["wait"], state["reply"]
        active = waiting + streaming
        if min(waiting, streaming) < 0:
            raise ValueError("Invalid event ordering")
        if dt:
            peak = max(peak, active)
        area.update(
            wait=dt * waiting,
            reply=dt * streaming,
            empty=dt * (active == 0),
            above=dt * (active > slots),
            waiting=dt * (waiting > 0),
        )
        state.update(event)
        cursor = t
    if (
        any(state.values())
        or area["wait"] != sum(r["first_ns"] - r["sent_ns"] for r in rows)
        or area["reply"] != sum(r["end_ns"] - r["first_ns"] for r in rows)
    ):
        raise ValueError("Outstanding area differs from individual clocks")
    return dict(duration=end - start, peak=peak, **area)


def statistics(group):
    first = sum(r["first_late"] for r in group)
    follow = sum(r["follow_late"] for r in group)
    both = sum(r["first_late"] and r["follow_late"] for r in group)
    return dict(
        n=len(group),
        good=len(group) - first - follow + both,
        only_ttft=first - both,
        only_tpot=follow - both,
        both=both,
        ttft_p95=quantile([r["ttft_ms"] for r in group], 0.95) if group else None,
    )


def fold(chunks):
    sums = Counter()
    for _, stats in chunks:
        sums.update(stats)
    duration = sums["duration"]
    rows = [r for group, _ in chunks for r in group]
    wait, stream = sums["wait"], sums["reply"]
    return dict(
        **statistics(rows),
        seconds=duration / NS,
        mean_ttft_ms=wait / len(rows) / MS,
        engine_queue_mean_ms=sums["queue_s"] * 1000 / len(rows),
        engine_prefill_mean_ms=sums["prefill_s"] * 1000 / len(rows),
        waiting_s=wait / NS,
        reply_s=stream / NS,
        mean_waiting=wait / duration,
        mean_reply=stream / duration,
        mean_active=(wait + stream) / duration,
        idle_fraction=sums["empty"] / duration,
        above_slots_fraction=sums["above"] / duration,
        waiting_fraction=sums["waiting"] / duration,
        peak=max(s["peak"] for _, s in chunks),
    )


def measure(job, trace, w, arm, slo):
    base = job / "raw" / job.name / f"{trace}-{w}-{arm}"
    a = raw(base, "stack.json")["vllm"]
    slots = int(a[a.index("--max-num-seqs") + 1])
    window = raw(base, "window.json")
    rows = raw(base, "samples.jsonl")
    first = window["first_ns"]
    end = max(r["end_ns"] for r in rows)
    stats = integrate(rows, first, end, slots)
    if stats["duration"] / NS != window["elapsed_s"] or stats["peak"] > window["peak_clients"]:
        raise ValueError("Client interval differs from public traffic measurements")
    for kind in ("queue", "prefill"):
        stats[kind + "_s"] = window["engine"][f"request_{kind}_time_seconds_sum"]
    index = AtSend(rows)
    data = []
    for r in rows:
        before = index.before(r["sent_ns"])
        n = before["pending"] + before["streaming"]
        ttft = (r["first_ns"] - r["sent_ns"]) / MS
        tpot = (r["last_ns"] - r["first_ns"]) / (r["output_n"] - 1) / MS
        data.append(
            dict(
                id=r["id"],
                offset_ms=r["offset_ns"] / MS,
                **before,
                occupied=n >= slots,
                ttft_ms=ttft,
                tpot_ms=tpot,
                first_late=ttft > slo["ttft_ms"],
                follow_late=tpot > slo["tpot_ms"],
            )
        )
    return data, stats, slots


def render(steps, out):
    pressure, groups, details = [], [], []
    for name in (PILOT, CHAT, API, *REPEATS):
        if name not in steps:
            continue
        job = steps[name]
        slo = read(job / "raw" / job.name / "manifest.json")["context"]["slo"]
        history = defaultdict(dict)
        limits = set()
        src = records(job / "report", "service.csv")
        # Match each real deployment and its pooled report. No synthetic average window.
        for r in src:
            trace, w, arm = r["trace"], r["window"], r["arm"]
            if w == "all":
                continue
            data, stats, slots = measure(job, trace, w, arm, slo)
            if w in history[trace, arm]:
                raise ValueError("Repeated deployment")
            history[trace, arm][w] = data, stats
            limits.add(slots)
            details.extend(
                dict(study=name, trace=trace, window=w, arm=arm, slots=slots, **q) for q in data
            )
        if len(limits) != 1:
            raise ValueError("Changed sequence limit")
        (slots,) = limits
        for r in src:
            trace, w, arm = r["trace"], r["window"], r["arm"]
            meta = dict(study=name, trace=trace, window=w, arm=arm, slots=slots)
            measured = history[trace, arm]
            entries = measured.values() if w == "all" else [measured[w]]
            stats = fold(entries)
            if (
                int(r["n"]) != stats["n"]
                or int(r["good"]) != stats["good"]
                or any(
                    abs(stats[key] - float(r[other])) > 1e-6
                    for key, other in [
                        ("mean_ttft_ms", "ttft_mean_ms"),
                        ("seconds", "elapsed_s"),
                        ("engine_queue_mean_ms", "engine_queue_mean_ms"),
                        ("engine_prefill_mean_ms", "engine_prefill_mean_ms"),
                        ("ttft_p95", "ttft_ms_p95"),
                    ]
                )
            ):
                raise ValueError("Client occupancy differs from service report")
            pressure.append(dict(**meta, **stats))
            for at_least in (False, True):
                matched = [q for data, _ in entries for q in data if q["occupied"] == at_least]
                groups.append(dict(**meta, peers_ge_limit=at_least, **statistics(matched)))
    if pressure:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "public-pressure.csv", pressure)
        write_csv(out / "public-at-send.csv", details)
        write_csv(out / "public-pressure-split.csv", groups)
