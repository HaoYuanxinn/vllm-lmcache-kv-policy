"""Could a better measurement of merged responses alone reverse the strict decision?

Recount from arrival and token-bearing event clocks. The registered test uses
the candidate's lower rate minus C's upper rate. Also compute the other endpoint
so a nonpositive finding can be separated from insufficient resolution.
"""

from collections import Counter, defaultdict
from itertools import pairwise

from ops.batch import read
from profiling import admission_plan as active
from profiling.evidence import raw
from profiling.public_plan import REPEATS
from profiling.refinement_figures import records
from profiling.stats import write_csv

MS = 1_000_000
LIMIT = 100


def count(rows, slo):
    """ITL uses only unmerged answers. For SSE a single frame has no interval."""
    capacity = Counter()
    for r in rows:
        times, widths = r["event_ns"], r["event_counts"]
        n = r["output_n"]
        if not (
            r["ok"]
            and n >= 2
            and len(times) == len(widths)
            and widths
            and all(type(x) is int and x > 0 for x in widths)
            and sum(widths) == n
            and r["merged"] == (len(times) != n)
            and r["scheduled_ns"] <= r["sent_ns"] <= r["first_ns"] == times[0]
            and times[-1] == r["last_ns"] <= r["end_ns"]
            and times == sorted(times)
        ):
            raise ValueError("Invalid token-bearing delivery events")
        smooth = max((b - a for a, b in pairwise(times)), default=0) <= LIMIT * MS
        decoded = times[-1] - times[0] <= (n - 1) * MS * slo["tpot_ms"]
        cutoff = times[0] - MS * slo["ttft_ms"]
        passed = decoded and r["sent_ns"] >= cutoff
        planned = decoded and r["scheduled_ns"] >= cutoff
        capacity.update(
            n=1,
            good=int(passed),
            planned=int(planned),
            merged=int(r["merged"]),
            unknown=int(passed and r["merged"]),
            token=int(passed and not r["merged"] and smooth),
            silent=int(len(times) > 1 and not smooth),
            missing=int(len(times) < 2),
            sse=int(passed and len(times) > 1 and smooth),
            single=int(passed and len(times) == 1),
            planned_sse=int(planned and len(times) > 1 and smooth),
            planned_single=int(planned and len(times) == 1),
        )
    return dict(capacity)


def check(stats, bound):
    for key in ("n", "good", "merged", "unknown"):
        if stats[key] != int(bound[key]):
            raise ValueError("Recount differs from prior counts")
    if (
        int(bound["good_lo"]) != stats["token"]
        or int(bound["good_hi"]) != stats["token"] + stats["unknown"]
        or float(bound["goodput_lo"]) != stats["token"] / stats["seconds"]
        or float(bound["goodput_hi"]) != (stats["token"] + stats["unknown"]) / stats["seconds"]
    ):
        raise ValueError("Recount differs from prior endpoints")


def contrast(base, candidate, metric, unknown):
    """The first interval endpoint is the registered worst case only for the token metric."""

    def endpoints(r):
        good = r[metric]
        extra = r[unknown] if unknown else 0
        if not 0 <= good <= good + extra <= r["n"] or r["seconds"] <= 0:
            raise ValueError("Invalid partial outcome")
        return good / r["seconds"], (good + extra) / r["seconds"]

    if base["n"] != candidate["n"]:
        raise ValueError("Unpaired deployment")
    c0, c1 = endpoints(base)
    t0, t1 = endpoints(candidate)
    lower, upper = t0 - c1, t1 - c0
    return dict(
        metric=metric,
        base=base[metric],
        candidate=candidate[metric],
        base_unknown=base[unknown] if unknown else 0,
        candidate_unknown=candidate[unknown] if unknown else 0,
        base_seconds=base["seconds"],
        candidate_seconds=candidate["seconds"],
        low=lower,
        high=upper,
        result="ahead" if lower > 0 else "cannot_lead" if upper <= 0 else "unresolved",
    )


def comparisons(decision, mode, by, admission):
    """Join every candidate to its actual reference. T16 has two references."""
    if admission:
        if set(by) != {k for pair in active.PAIRS for k in pair}:
            raise ValueError("Unpaired active sequence grid")
        for ref, treatment in active.PAIRS:
            yield ref, treatment, decision["comparisons"][f"{treatment}/{ref}"]
        return
    gates = decision["policies"][mode] if mode else decision.get("arms", decision)
    for arm in sorted(set(by) - {"C"}):
        yield "C", arm, gates if mode else gates[arm]


def rows(step, job):
    main = job / "raw" / job.name
    report = job / "report"
    slo = read(main / "manifest.json")["context"]["slo"]
    log_test = step == "logs-check"
    admission = step in (active.CHAT, active.API)
    label = "group" if admission else "arm"
    times = {
        (r.get("mode", ""), r.get("window") or r["seed"], r[label]): r
        for r in records(report, "service.csv" if log_test else "delivery.csv")
        if (r.get("window") or r["seed"]) != "all"
    }
    seen = defaultdict(dict)
    for b in records(report, "bounds.csv"):
        if int(b["limit_ms"]) != LIMIT:
            continue
        mode = b.get("mode", "")
        window = b.get("window") or b["seed"]
        arm = b[label]
        ident = (
            f"{b['trace']}-{window}-{arm}"
            if "trace" in b
            else f"{arm}-{mode}-{window}"
            if mode
            else f"{arm}-{window}"
        )
        base = main / ident
        s = count(raw(base, "samples.jsonl"), slo)
        s["seconds"] = raw(base, "window.json")["elapsed_s"]
        check(s, b)
        info = times.pop((mode, window, arm))
        expected = {"planned" if log_test else "planned_goodput": s["planned"] / s["seconds"]}
        if s["n"] > s["missing"]:
            expected["guarded" if log_test else "sse_guarded"] = s["sse"] / s["seconds"]
            expected["over" if log_test else "sse_over"] = s["silent"]
            if not log_test:
                expected["sse_planned_guarded"] = s["planned_sse"] / s["seconds"]
        if any(float(info[k]) != v for k, v in expected.items()):
            raise ValueError("SSE or planned arrival does not match delivery report")
        group = seen[mode, window]
        if arm in group:
            raise ValueError("Duplicate interval")
        group[arm] = s
    if times or not seen:
        raise ValueError("Incomplete paired delivery data")
    decision = read(report / "decision.json")
    for (mode, window), by in sorted(seen.items()):
        for ref, arm, gate in comparisons(decision, mode, by, admission):
            for metric, missing in (
                ("good", None),
                ("planned", None),
                ("token", "unknown"),
                ("sse", "single"),
                ("planned_sse", "planned_single"),
            ):
                diff = contrast(by[ref], by[arm], metric, missing)
                if metric == "token" and diff["low"] != gate["margins"][window]:
                    raise ValueError("Recount differs from registered margin")
                yield dict(study=step, mode=mode, window=window, reference=ref, arm=arm, **diff)


def render(steps, out):
    changes = []
    for step in (
        "contention-grid",
        "public-chat",
        "public-api",
        "logs-check",
        *REPEATS,
        active.CHAT,
        active.API,
    ):
        if step in steps:
            changes.extend(rows(step, steps[step]))
    if changes:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "strict-margins.csv", changes)
