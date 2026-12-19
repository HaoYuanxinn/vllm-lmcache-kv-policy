"""Separate a policy change from rerunning the same input on the same worker.

The two rounds share windows and differ in order and time. Keep all four
measurements per request. Never pool them into additional independent windows.
"""

import json
from collections import defaultdict

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import read, spec_id
from profiling.evidence import raw
from profiling.margins import contrast
from profiling.public_plan import METRICS, REPEATS, TESTS
from profiling.refinement_figures import records
from profiling.stats import write_csv

LEGS = ("C1", "T1", "C2", "T2")
PAIRS = (("C1", "T1"), ("C2", "T2"), ("C1", "C2"), ("T1", "T2"))
GIB = CHUNK * KV_BYTES / 2**30


def environment(stack):
    """Per-run disk paths and wall clocks are expected to differ."""
    mp = stack["mp"].copy()
    index = mp.index("--l2-adapter") + 1
    adapter = json.loads(mp[index])
    if not adapter.pop("base_path") or adapter != dict(type="fs_native", use_odirect=True):
        raise ValueError("Different public storage settings")
    mp[index] = adapter
    return spec_id(dict(mp=mp, vllm=stack["vllm"], cfg=stack["cfg"], policy=stack["policy"]))


def fingerprint(proof, service, stack):
    stable = (
        "trace",
        "window",
        "arm",
        "code",
        "trajectory",
        "seed",
        "warm",
        "n",
        "input_output_sha256",
        "warm_input_output_sha256",
        "output_tokens",
    )
    return tuple(proof[k] for k in stable) + (
        service["load"],
        service["kv_capacity"],
        environment(stack),
    )


def case(rows):
    """One planned request, identified in all four measured deployments."""
    if set(rows) != set(LEGS):
        raise ValueError("Missing repeat pair")
    same = (
        "trace",
        "window",
        "id",
        "key",
        "line",
        "input_tokens",
        "output_tokens",
        "prior_prompt_tokens",
    )
    ref = rows["C1"]
    if any(any(r[k] != ref[k] for k in same) for r in rows.values()):
        raise ValueError("Different repeated request")
    data = {k: ref[k] for k in same}
    for leg in LEGS:
        r = rows[leg]
        if r["good"] not in ("True", "False") or r["arm"] != leg[0]:
            raise ValueError("Different repeat measurement label")
        data.update(
            {
                leg: int(r["good"] == "True"),
                leg + "_cells": int(r["complete_loads"]),
                leg + "_eligible": int(int(r["T_jobs"]) > 0),
            }
        )
    first = data["T1"] - data["C1"]
    second = data["T2"] - data["C2"]
    data.update(
        first=first,
        second=second,
        both_gain=int(first == second == 1),
        both_loss=int(first == second == -1),
        reversed=int(first * second == -1),
    )
    return data


def compare(cases, service, limits, before, after):
    x, y = service[before], service[after]
    n = len(cases)
    gained = sum(r[after] > r[before] for r in cases)
    lost = sum(r[after] < r[before] for r in cases)
    data = dict(
        before=before,
        after=after,
        n=n,
        gained=gained,
        lost=lost,
        net=gained - lost,
        flips=gained + lost,
        eligibility_flips=sum(r[before + "_eligible"] != r[after + "_eligible"] for r in cases),
        load_flips=sum(r[before + "_cells"] != r[after + "_cells"] for r in cases),
    )
    rates = []
    for label, r in [(before, x), (after, y)]:
        cells = sum(c[label + "_cells"] for c in cases)
        good = sum(c[label] for c in cases)
        seconds = float(r["elapsed_s"])
        if (
            not n
            or n != int(r["n"])
            or good != int(r["good"])
            or seconds <= 0
            or good / seconds != float(r["goodput"])
            or cells * GIB != float(r["loaded_gib"])
        ):
            raise ValueError("Repeat totals disagree with service report")
        lo, hi = limits[label]
        if not 0 <= lo <= hi <= good:
            raise ValueError("Invalid repeat streaming interval")
        rates.append(dict(n=n, seconds=seconds, token=lo, unknown=hi - lo))
    if data["net"] != int(y["good"]) - int(x["good"]):
        raise ValueError("Inconsistent qualification changes")
    for metric in METRICS:
        ref, alt = float(x[metric]), float(y[metric])
        data["delta_" + metric] = alt - ref
        data["ratio_" + metric] = alt / ref if ref else None
    delta = contrast(*rates, "token", "unknown")
    return dict(**data, low=delta["low"], high=delta["high"], result=delta["result"])


def study(first, repeat):
    seen, requests = {}, defaultdict(dict)
    services, bounds = defaultdict(dict), defaultdict(dict)
    orders, traces = {}, set()
    for i, job in enumerate((first, repeat), 1):
        report = job / "report"
        main = job / "raw" / job.name
        # Inputs to this function have already passed standalone per-batch replay.
        for r in records(report, "service.csv"):
            if r["arm"] in ("C", "T"):
                w, leg = r["window"], r["arm"] + str(i)
                services[w][leg] = r
        for r in records(report, "bounds.csv"):
            if r["arm"] in ("C", "T") and int(r["limit_ms"]) == 100:
                w, leg = r["window"], r["arm"] + str(i)
                bounds[w][leg] = int(r["good_lo"]), int(r["good_hi"])
        for p in records(report, "proofs.csv"):
            if p["arm"] not in ("C", "T"):
                continue
            w, arm, trace = p["window"], p["arm"], p["trace"]
            traces.add(trace)
            orders[i, w] = orders.get((i, w), "") + arm
            stack = raw(main / f"{trace}-{w}-{arm}", "stack.json")
            mark = fingerprint(p, services[w][arm + str(i)], stack)
            if mark != seen.setdefault((w, arm), mark):
                raise ValueError("Different build, deployment, trajectory, warmup or output")
        for r in records(report, "answers.csv"):
            if r["arm"] in ("C", "T"):
                key, leg = (r["window"], r["id"]), r["arm"] + str(i)
                if leg in requests[key]:
                    raise ValueError("Duplicate paired reply")
                requests[key][leg] = r
    (trace,) = traces
    if set(services) != {*TESTS, "all"} or set(bounds) != set(TESTS):
        raise ValueError("Incomplete window coverage")
    for w in TESTS:
        if orders[1, w] not in ("TC", "CT") or orders[2, w] != orders[1, w][::-1]:
            raise ValueError("Repeated C/T order did not reverse")
    for leg in LEGS:
        bounds["all"][leg] = tuple(sum(bounds[w][leg][j] for w in TESTS) for j in (0, 1))
    answers = sorted((case(r) for r in requests.values()), key=lambda r: int(r["line"]))
    changes, counts = [], []
    for w in (*TESTS, "all"):
        rows = [r for r in answers if w == "all" or r["window"] == w]
        meta = dict(
            trace=trace,
            window=w,
            first_order=orders.get((1, w), "mixed"),
            second_order=orders.get((2, w), "mixed"),
        )
        by = {}
        for a, b in PAIRS:
            item = compare(rows, services[w], bounds[w], a, b)
            by[a + b] = item
            if w != "all" and a[0] != b[0]:
                job = first if a == "C1" else repeat
                if item["low"] != read(job / "report" / "decision.json")["T"]["margins"][w]:
                    raise ValueError("Different registered repeat margin")
            changes.append(dict(**meta, **item))
        counts.append(
            dict(
                **meta,
                n=len(rows),
                c1t1=by["C1T1"]["net"],
                c2t2=by["C2T2"]["net"],
                c1c2=by["C1C2"]["net"],
                t1t2=by["T1T2"]["net"],
                first_flips=by["C1T1"]["flips"],
                second_flips=by["C2T2"]["flips"],
                c_flips=by["C1C2"]["flips"],
                t_flips=by["T1T2"]["flips"],
                both_gain=sum(r["both_gain"] for r in rows),
                both_loss=sum(r["both_loss"] for r in rows),
                reversed=sum(r["reversed"] for r in rows),
                ever_changed=sum(bool(r["first"] or r["second"]) for r in rows),
            )
        )
    return answers, changes, counts


def render(steps, out):
    answers, changes, counts = [], [], []
    for name, parent in REPEATS.items():
        if name in steps:
            a, b, c = study(steps[parent], steps[name])
            answers.extend(a)
            changes.extend(b)
            counts.extend(c)
    if changes:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "repeat-requests.csv", answers)
        write_csv(out / "repeat-comparisons.csv", changes)
        write_csv(out / "repeat-overlap.csv", counts)
