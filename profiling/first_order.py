"""First-response ordering in measured public replays, with ties kept separate.

An inversion compares client timestamps. Even when admission events are
available these are observations at different points, not a scheduler trace of
all decode steps and not an attribution of the delay to a single cause.
"""

from collections import Counter, defaultdict
from itertools import combinations

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import read
from profiling import admission_plan as active
from profiling import result_gap
from profiling.admission_split import MS, covered, jobs, periods
from profiling.evidence import raw
from profiling.public_plan import API, CHAT, REPEATS
from profiling.refinement_figures import records
from profiling.stats import write_csv


def measure(samples, origin, prefetch, events=None):
    data = {}
    for r in samples:
        rid = r["id"]
        s, f = r["sent_ns"], r["first_ns"]
        if (
            rid in data
            or not origin <= r["scheduled_ns"] <= s <= f
            or f != r["event_ns"][0]
            or not r["ok"]
        ):
            raise ValueError("Invalid public first response")
        spans, start, unclosed, loaded = periods(r, prefetch)
        add = step = None
        if events is not None:
            e = events[rid]
            add, step = e["added_ns"], e["start_ns"]
            if not s <= add <= step <= e["end_ns"] <= f:
                raise ValueError("Invalid assignment interval")
        data[rid] = dict(
            id=rid,
            line=int(r["key"].split("-")[-1]),
            plan_ns=r["scheduled_ns"] - origin,
            sent_ns=s - origin,
            first_ns=f - origin,
            loaded=loaded,
            submitted=len(start),
            unclosed=unclosed,
            overlap_ns=covered(s, f, spans),
            added_ns=None if add is None else add - origin,
            step_ns=None if step is None else step - origin,
            good=int(f - s <= 1150 * MS and r["last_ns"] - f <= 45 * MS * (r["output_n"] - 1)),
            ahead=0,
            behind=0,
        )
    if not data or len(set(r["line"] for r in data.values())) != len(data):
        raise ValueError("Missing or duplicate source lines")
    return data


def order(a, b):
    if a is None and b is None:
        return ""
    if a is None or b is None:
        raise ValueError("Missing assignment")
    return "same" if a == b else "reversed" if b < a else "ordered"


def inversions(data):
    """Count each strict reversal once. Only overlapping first waits can contribute."""
    rows = sorted(data.values(), key=lambda r: r["sent_ns"])
    out = []
    for x in rows:
        x["ahead"] = x["behind"] = x["open_before"] = 0
    for i, x in enumerate(rows):
        for j in range(i + 1, len(rows)):
            y = rows[j]
            if y["sent_ns"] >= x["first_ns"]:
                break
            if y["sent_ns"] == x["sent_ns"]:
                continue
            y["open_before"] += 1
            if y["first_ns"] >= x["first_ns"]:
                continue
            x["behind"] += 1
            y["ahead"] += 1
            out.append(
                dict(
                    earlier=x["line"],
                    later=y["line"],
                    send_gap_ns=y["sent_ns"] - x["sent_ns"],
                    first_gap_ns=x["first_ns"] - y["first_ns"],
                    earlier_cells=x["loaded"],
                    later_cells=y["loaded"],
                    on_entry=order(x["added_ns"], y["added_ns"]),
                    on_step=order(x["step_ns"], y["step_ns"]),
                )
            )
    if len(out) != sum(x["ahead"] for x in rows) or len(out) != sum(x["behind"] for x in rows):
        raise ValueError("First-response pair count mismatch")
    return out


def describe(data, pairs, active_run):
    r = list(data.values())
    status = {}
    if active_run:
        for field in ("on_entry", "on_step"):
            values = Counter(p[field] for p in pairs)
            if values["ordered"] + values["same"] + values["reversed"] != len(pairs):
                raise ValueError("Missing scheduler timestamps")
            status.update({field + "_" + k: values[k] for k in ("ordered", "same", "reversed")})
    return dict(
        n=len(r),
        overlapping_pairs=sum(x["open_before"] for x in r),
        opportunities_later_loaded=sum(x["open_before"] for x in r if x["loaded"]),
        inversions=len(pairs),
        involved=sum(bool(x["ahead"] + x["behind"]) for x in r),
        earlier_loaded=sum(bool(x["earlier_cells"]) for x in pairs),
        later_loaded=sum(bool(x["later_cells"]) for x in pairs),
        neither_loaded=sum(not (x["earlier_cells"] or x["later_cells"]) for x in pairs),
        no_load=sum(not x["loaded"] for x in r),
        good=sum(x["good"] for x in r),
        ttft_ns=sum(x["first_ns"] - x["sent_ns"] for x in r),
        overlap_ns=sum(x["overlap_ns"] for x in r),
        unclosed=sum(x["unclosed"] for x in r),
        **status,
    )


def changes(a, b):
    """Restrict the reversal set to pairs with unchanged strict send order.

    Never assume that a shared planned offset implies identical actual ordering.
    Count distinct involved IDs separately from pairs, and compare outcomes
    only after forming this retrospective set.
    """
    if (
        not a
        or a.keys() != b.keys()
        or any(a[k]["line"] != b[k]["line"] or a[k]["plan_ns"] != b[k]["plan_ns"] for k in a)
    ):
        raise ValueError("Different input or planned offset")
    marks = set()
    count = Counter()
    for i, j in combinations(a, 2):
        x, y, u, v = a[i], a[j], b[i], b[j]
        send = (x["sent_ns"] - y["sent_ns"]) * (u["sent_ns"] - v["sent_ns"])
        if send <= 0:
            count["send_changed" if send < 0 else "send_tie"] += 1
            continue
        first = (x["first_ns"] - y["first_ns"]) * (u["first_ns"] - v["first_ns"])
        if first < 0:
            count["reversed"] += 1
            marks.update((i, j))
        elif not first:
            count["first_tie"] += 1
    n = len(a)
    flips = {i for i in a if a[i]["good"] != b[i]["good"]}
    return dict(
        n=n,
        possible=n * (n - 1) // 2,
        send_tie=count["send_tie"],
        send_changed=count["send_changed"],
        first_tie=count["first_tie"],
        reversed=count["reversed"],
        involved=len(marks),
        flips=len(flips),
        flips_involved=len(flips & marks),
        both_no_load=sum(not (a[i]["loaded"] or b[i]["loaded"]) for i in marks),
    )


def deploy(folder, name, second):
    main = folder / "raw" / folder.name
    reports = {
        (s["window"], s["group" if second else "arm"]): s
        for s in records(folder / "report", "service.csv")
        if s["window"] != "all"
    }
    for r in read(main / "manifest.json")["groups"]:
        trace, w, arm = r["id"].split("-")
        d = main / r["id"]
        events = None
        if second:
            header, *rows = raw(d, "admission.jsonl")
            events = {v["id"]: v for v in rows}
            if len(events) != len(rows) or header["active"] != int(arm[1:]):
                raise ValueError("Invalid public admission input")
        requests = raw(d, "samples.jsonl")
        mp = raw(d, "mp.jsonl")
        active_jobs = jobs(mp)
        data = measure(requests, raw(d, "window.json")["first_ns"], active_jobs, events)
        gaps = list(result_gap.capture(mp, requests, active_jobs))
        if sum(x["cells"] for x in gaps) != sum(t["loaded"] for t in data.values()):
            raise ValueError("The timed jobs differ from the measured reads")
        pairs = inversions(data)
        stat = describe(data, pairs, second)
        s = reports.pop((w, arm))
        if (
            stat["n"] != int(s["n"])
            or stat["good"] != int(s["good"])
            or sum(row["loaded"] for row in data.values()) * CHUNK * KV_BYTES / 2**30
            != float(s["loaded_gib"])
        ):
            raise ValueError("First-response records differ from published groups")
        meta = dict(study=name, trace=trace, window=w, arm=arm)
        yield meta, data, pairs, stat, gaps
    if reports:
        raise ValueError("Missing public deployments")


def render(steps, out):
    details, inverted, summary, comparison = [], [], [], []
    recorded = []
    by = defaultdict(dict)
    for name in (CHAT, API, *REPEATS, active.CHAT, active.API):
        if name not in steps:
            continue
        second = name in active.STAGES
        for meta, data, pairs, stat, gaps in deploy(steps[name], name, second):
            recorded.extend(dict(**meta, **r) for r in gaps)
            details.extend(
                dict(**meta, **r) for r in sorted(data.values(), key=lambda x: x["line"])
            )
            inverted.extend(dict(**meta, **r) for r in pairs)
            blank = {
                s + "_" + k: None
                for s in ("on_entry", "on_step")
                for k in ("ordered", "same", "reversed")
            }
            summary.append({**meta, **blank, **stat})
            arm = meta["arm"]
            key = arm if second else arm + ("2" if name in REPEATS else "1")
            by[meta["trace"], meta["window"], second][key] = data
    for (trace, w, second), arms in sorted(by.items()):
        pairs = active.PAIRS if second else (("C1", "T1"), ("C2", "T2"), ("C1", "C2"), ("T1", "T2"))
        for x, y in pairs:
            if x in arms and y in arms:
                comparison.append(
                    dict(trace=trace, window=w, ref=x, candidate=y, **changes(arms[x], arms[y]))
                )
    if details:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "first-clocks.csv", details)
        write_csv(out / "first-order.csv", summary)
        write_csv(out / "first-changes.csv", comparison)
    if inverted:
        write_csv(out / "first-inversions.csv", inverted)
    if recorded:
        result_gap.save(recorded, out)
