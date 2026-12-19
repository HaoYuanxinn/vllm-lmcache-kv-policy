"""One pre-specified resource-saving comparison plus matched budget and planner controls."""

import json
import math
from collections import defaultdict
from statistics import fmean, stdev

from benchmark.log_placement import ISOLATED, PLACEMENTS
from benchmark.mixed import config
from ops.batch import digest, dump, read
from ops.bundle import group_data
from profiling.branches import L1, RATE, N, linear_quantiles
from profiling.continuity import longest_gap
from profiling.emissions import delivery_rows, event_data, launch
from profiling.log_checks import verify_isolated
from profiling.protocol import GPU_BYTES, groups, item, manifest
from profiling.public_trace import selector
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row

STAGE = "resource-check"
SWEEP = "budget-sweep"
CAP = "prefill-cap"
EXTRA_SEEDS = (417151, 419167)
SEEDS = (401033, 403057, 405071, 407083, 409097, 411109, 413117, 415133)
CELLS = ("C512", "T512", "C2048", "T2048")
OLD = "T512prev"
GAPS = (50, 60, 65, 70, 100)
# One-sided 95% t critical value for the eight independent paired log ratios.
CRITICAL = 1.894578605061305
LIMITS = {
    "loaded_gib": ("upper", 0.90),
    "ttft_ms_p95": ("upper", 1.05),
    "tpot_ms_p95": ("upper", 1.05),
    "goodput": ("lower", 0.98),
    "continuous_100": ("lower", 0.98),
}


def deployments(stage=STAGE):
    if stage == CAP:
        for seed, order in zip(EXTRA_SEEDS, ("TC", "CT"), strict=True):
            for arm in order:
                yield seed, arm + "2048p512", arm, 2048
        return
    if stage == SWEEP:
        # Independent of the resource verdict. Reverse order to balance time of day.
        order = ("C512", "T512", "T256", "C256", "C2048", "T2048", "T1024", "C1024")
        for seed, cells in zip(EXTRA_SEEDS, (order, reversed(order)), strict=True):
            for cell in cells:
                yield seed, cell, cell[0], int(cell[1:])
        return
    # Two four-treatment Williams squares. Insert the old planner directly next
    # to T512 in the first square only, twice before and twice after.
    for i, seed in enumerate(SEEDS):
        order = [CELLS[(i + j) % 4] for j in (0, 1, 3, 2)]
        if i < 4:
            order.insert(order.index("T512") + i % 2, OLD)
        for cell in order:
            yield seed, cell, cell[0], int(cell[1:].removesuffix("prev"))


def design(cfg, stage=STAGE):
    plan = read(cfg / "confirm-protocol.json")
    if stage not in (STAGE, SWEEP, CAP) or plan["threshold"] != 5:
        raise ValueError("Wrong comparison or changed selection rule")
    jobs = []
    for seed, cell, arm, budget in deployments(stage):
        job = item(arm, seed, N, rate=RATE, l1_gib=L1)
        job["id"] = f"{cell}-{seed}"
        job["argv"].extend(
            [
                "--profile",
                "branches",
                "--batch-tokens",
                str(budget),
                "--progress-mode",
                "worker",
                "--delivery",
                "client",
                "--log-placement",
                ISOLATED,
            ]
        )
        if cell == OLD:
            job["argv"].append("--previous-planner")
        if stage == CAP:
            job["argv"].extend(("--prefill-cap", "512"))
        jobs.append(job)
    if stage == CAP:
        reference = cfg / (SWEEP + ".json")
        previous = design(cfg, SWEEP)
        if read(reference) != previous:
            raise ValueError("The per-request comparison requires the same budget sweep")
        context = previous["context"]
        context.update(
            phase=CAP,
            experiment="per-request-prefill-v1",
            prefill_cap=512,
            files={**context["files"], reference.name: digest(reference)},
            question="With a 2048-token batch, can a 512-token per-request cap retain TTFT and reduce interruptions? Compare TTFT P95 and joint goodput at 60 and 100 ms with 2048 and 512 in each arm.",
            limits="Exploratory. Same two trajectories as budget-sweep, run later. Applies to all concurrent long prefills, not just cache bypasses. No additional independent seeds or acceptance tests.",
        )
        return manifest(cfg, stage, jobs, context)
    if stage == SWEEP:
        return manifest(
            cfg,
            stage,
            jobs,
            dict(
                experiment="exploratory-budget-sweep-v1",
                workload="boundary-v1",
                profile="branches",
                l1_gib=L1,
                rate=RATE,
                slo=plan["slo"],
                threshold=plan["threshold"],
                seeds=list(EXTRA_SEEDS),
                tmpfs_logs=list(PLACEMENTS[ISOLATED]),
                files={n: digest(cfg / n) for n in ("final-scope.json", "resource-check.json")},
                describe_ms=list(GAPS),
                question="Does a 256-token budget reduce 60 ms gap misses without losing overall goodput? Locate 1024 between 512 and 2048 on the same inputs.",
                limits="A post-hoc diagnostic motivated by the 60 ms sensitivity of resource-check. Two fresh seeds, reversed order. Do not pool with resource-check, change acceptance or infer optimality.",
            ),
        )
    return manifest(
        cfg,
        stage,
        jobs,
        dict(
            experiment="resource-noninferiority-v1",
            workload="boundary-v1",
            profile="branches",
            l1_gib=L1,
            rate=RATE,
            slo=plan["slo"],
            threshold=5,
            seeds=list(SEEDS),
            tmpfs_logs=list(PLACEMENTS[ISOLATED]),
            files={n: digest(cfg / n) for n in ("confirm-protocol.json", "logs-check.json")},
            primary="T512 versus C512 only. Preserve the previous study's separate verdict. No automatic change of default.",
            limits={name: {side: limit} for name, (side, limit) in LIMITS.items()},
            method="Per seed use completed L2 reads, empirical within-seed latency P95s and passes per elapsed second. Require the pooled ratios AND all one-sided 95% paired log-t limits to meet their margins, zero errors and zero preemptions. No seed substitution. Undefined ratios fail. Intervals assume independent, roughly normal paired log ratios; not a population guarantee.",
            critical=CRITICAL,
            df=len(SEEDS) - 1,
            continuity="For the 100 ms joint goodput bound count merged originally passing replies against T and in favor of C. Keep separate observed SSE times. Other thresholds and length splits are descriptive only.",
            describe_ms=list(GAPS),
            controls="Compare 2048 to 512 within each policy. Compare new to archived T512 planner on only the first four input pairs. No speed or superiority gate on controls.",
            previous_mp_sha256="763bd3d3235e2b4276c7ba9391ce82386e5193d9615a71349e4a5f3fc4e7b6a2",
        ),
    )


def interval(ratios, side):
    if len(ratios) != len(SEEDS) or side not in ("lower", "upper"):
        raise ValueError("Expected all eight paired seeds and a preselected direction")
    if any(x is None or x <= 0 or not math.isfinite(x) for x in ratios):
        return None, None
    transformed = [math.log(x) for x in ratios]
    center = fmean(transformed)
    spread = CRITICAL * stdev(transformed) / math.sqrt(len(transformed))
    return math.exp(center), math.exp(center + (spread if side == "upper" else -spread))


def ratio(a, b):
    return a / b if b > 0 else None


def decide(metrics):
    pairs = [(metrics["T512", s], metrics["C512", s]) for s in (*SEEDS, "all")]
    clean = all(row["errors"] == row["preemptions"] == 0 for pair in pairs for row in pair)
    tests = {}
    for key, (side, limit) in LIMITS.items():
        num, den = ("lower_100", "upper_100") if key == "continuous_100" else (key, key)
        values = [ratio(t[num], c[den]) for t, c in pairs]
        estimate, bound = interval(values[:-1], side)
        pooled = values[-1]
        passed = (
            bound is not None
            and pooled is not None
            and (max(pooled, bound) <= limit if side == "upper" else min(pooled, bound) >= limit)
        )
        tests[key] = dict(
            direction=side,
            limit=limit,
            seed_ratios=values[:-1],
            geometric=estimate,
            bound=bound,
            pooled=pooled,
            passed=passed,
        )
    return dict(
        primary="T512/C512",
        clean=clean,
        checks=tests,
        passed=clean and all(d["passed"] for d in tests.values()),
        changes_default=False,
    )


def curve(events, seconds, meta):
    """Unresolved token spacing only widens the count among otherwise eligible replies."""
    valid = [e["gap_ms"] for e in events if e["gap_ms"] is not None]
    p50, p95, p99 = linear_quantiles(valid, (0.5, 0.95, 0.99)) if valid else (None,) * 3
    eligible = [e for e in events if e["good"]]
    unknown = sum(e["gap_ms"] is None for e in eligible)
    for limit in GAPS:
        lo = sum(e["gap_ms"] is not None and e["gap_ms"] <= limit for e in eligible)
        yield dict(
            **meta,
            limit_ms=limit,
            n=len(events),
            merged=len(events) - len(valid),
            gap_p50_ms=p50,
            gap_p95_ms=p95,
            gap_p99_ms=p99,
            over=sum(x > limit for x in valid),
            sse_over=sum(e["sse_ms"] is not None and e["sse_ms"] > limit for e in events),
            good=len(eligible),
            good_lo=lo,
            good_hi=lo + unknown,
            goodput_lo=lo / seconds,
            goodput_hi=(lo + unknown) / seconds,
        )


def describe(cell, seed, observations, events, calls, curves):
    line = summary_row(observations, RATE, seed, quantiles=linear_quantiles)
    if line["n"] != len(events) or line["good"] != sum(e["good"] for e in events):
        raise ValueError("Inconsistent joint pass count")
    meta = dict(cell=cell, seed=seed)
    points = list(curve(events, line["elapsed_s"], dict(**meta, length="all")))
    curves.extend(points)
    if seed == "all":
        for length in sorted({e["n"] for e in events}):
            subset = [e for e in events if e["n"] == length]
            curves.extend(curve(subset, line["elapsed_s"], dict(**meta, length=length)))
    guard = next(r for r in points if r["limit_ms"] == 100)
    p50, p95 = linear_quantiles(calls, (0.5, 0.95)) if calls else (None, None)
    return dict(
        cell=cell,
        **line,
        lower_100=guard["goodput_lo"],
        upper_100=guard["goodput_hi"],
        disk_plans=len(calls),
        disk_plan_p50_us=p50,
        disk_plan_p95_us=p95,
        read_write_gib=line["loaded_gib"] + line["written_gib"],
    )


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Changed resource trial")
    slo = plan["context"]["slo"]
    proofs, curves, answers, environment, signatures = [], [], [], set(), {}
    obs, costs, metrics = defaultdict(list), defaultdict(list), {}
    for dep, (ident, s, w, rows, settings) in zip(
        deployments(stage), groups(directory), strict=True
    ):
        seed, cell, arm, budget = dep
        if (
            ident != f"{cell}-{seed}"
            or (s["seed"], s["arm"], s["batch_tokens"]) != (seed, arm, budget)
            or s["profile"] != "branches"
            or s["rate"] != RATE
            or len(rows) != N
            or s["concurrency"] is not None
            or s["table_sha256"] is not None
        ):
            raise ValueError("Unmatched resource treatment")
        base = directory / ident
        work = group_data(base, read(base / "complete.json"))
        stack = read(work / "stack.json")
        model = launch(stack, cfg, arm, "client", budget, L1, GPU_BYTES, prefill_cap=stage == CAP)
        mp = stack["mp"]
        storage = json.loads(mp[mp.index("--l2-adapter") + 1])["base_path"]
        command = config(arm, GPU_BYTES, L1, False, cfg, batch_tokens=budget).server(storage)
        if cell == OLD:
            command[2] = "benchmark.previous_mp"
        if not storage or mp[1:] != command[1:]:
            raise ValueError("Unexpected planner or KV storage")
        code = read(work / "spec.json")["code"]
        logs = verify_isolated(work, s, w)
        proof = reconstruct(base, s, w, rows, settings)
        signature = s["trajectory"], proof["warm_input_output_sha256"], proof["input_output_sha256"]
        environment.add((code, model, s["kv_tokens"]))
        if len(environment) != 1 or signatures.setdefault(seed, signature) != signature:
            raise ValueError("Input, output or capacity changed within comparison")
        meta = dict(cell=cell, seed=seed)
        proofs.append(dict(cell=cell, code=code, trajectory=s["trajectory"], **logs, **proof))
        o = observe(s, w, rows, settings, slo, selector(arm, cfg))
        labels = list(delivery_rows(meta, rows, event_data(work, "client", s, rows), slo))
        for event, r in zip(labels, rows, strict=True):
            ns, _ = longest_gap(r)
            event["gap_ms"] = None if ns is None else ns / 1e6
        calls = [
            p["elapsed_ns"] / 1000
            for r in rows
            for j in r["jobs"]
            for p in j["plans"]
            if p.get("disk")
        ]
        obs[cell].append(o)
        costs[cell].extend(calls)
        answers.extend(labels)
        metrics[cell, seed] = describe(cell, seed, [o], labels, calls, curves)
    for cell, items in obs.items():
        subset = [e for e in answers if e["cell"] == cell]
        metrics[cell, "all"] = describe(cell, "all", items, subset, costs[cell], curves)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "proofs.csv", proofs)
    write_csv(out / "service.csv", list(metrics.values()))
    write_csv(out / "answers.csv", answers)
    write_csv(out / "continuity.csv", curves)
    if stage == STAGE:
        dump(out / "decision.json", decide(metrics))
