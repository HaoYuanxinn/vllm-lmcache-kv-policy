"""Keep C/T policy effects separate from 8/16 active-sequence effects."""

from collections import defaultdict
from functools import partial

from benchmark.bailian import BUDGET, check, load
from ops.batch import dump, read
from ops.bundle import group_data
from profiling.admission_events import check_launch, detail, measures, probe, reconcile
from profiling.admission_plan import PAIRS, SMOKE, TESTS, deployments, design
from profiling.branches import linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.confirm_report import guard
from profiling.emissions import delivery_rows, delivery_summary, event_data
from profiling.evidence import read_jsonl
from profiling.log_checks import verify_isolated
from profiling.protocol import groups
from profiling.public_stats import paired
from profiling.public_trace import selector, traffic
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row


def comparison(old, new, slo):
    before = {r["id"]: r for r in old}
    if not before or len(old) != len(before):
        raise ValueError("Invalid reference")
    first_gain = first_loss = later_gain = later_loss = gain = loss = 0
    for y in new:
        x = before.pop(y["id"], None)
        if x is None or any(
            x[k] != y[k] for k in ("line", "window", "input_tokens", "output_tokens")
        ):
            raise ValueError("Unpaired admission trial")
        a, b = (q["ttft_ms"] <= slo["ttft_ms"] for q in (x, y))
        d, e = (q["tpot_ms"] <= slo["tpot_ms"] for q in (x, y))
        if (a and d) != x["good"] or (b and e) != y["good"]:
            raise ValueError("Inconsistent service classification")
        first_gain += b and not a
        first_loss += a and not b
        later_gain += e and not d
        later_loss += d and not e
        gain += y["good"] and not x["good"]
        loss += x["good"] and not y["good"]
    if before:
        raise ValueError("Different number of paired replies")
    return dict(
        n=len(old),
        ttft_gained=first_gain,
        ttft_lost=first_loss,
        tpot_gained=later_gain,
        tpot_lost=later_loss,
        gained=gain,
        lost=loss,
        net=gain - loss,
    )


def judge(origin, target, full, intervals, context):
    admission = origin[0] == target[0]
    rule = context["admission_guard" if admission else "policy_guard"]
    result = guard(full[target], full[origin], rule, allow_undefined=True)
    gap = {
        w: intervals[w, target]["goodput_lo"] - intervals[w, origin]["goodput_hi"] for w in TESTS
    }
    streams = all(x > 0 for x in gap.values())
    clean = full[origin]["preemptions"] == full[target]["preemptions"] == 0
    used = full[target]["running_over_8"] > 0 if admission else None
    return dict(
        **result,
        primary=(origin, target) == PAIRS[0],
        comparison="admission" if admission else "policy",
        margins=gap,
        stream_pass=streams,
        no_preemptions=clean,
        observed_over_8=used,
        joint_pass=result["passed"] and streams and clean and used is not False,
    )


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Unexpected admission study")
    ctx = plan["context"]
    slo = ctx["slo"]
    env = set()
    signatures = {}
    results = defaultdict(list)
    proofs, services, arrivals, streams, bounds, answers, changes, sensitivity = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    rates = {}

    def summarize(trace, w, group, obs, measured):
        meta = dict(trace=trace, window=w, group=group)
        line = summary_row(obs, rates[trace], w, quantiles=linear_quantiles)
        records = [
            r
            for r in answers
            if r["trace"] == trace and r["group"] == group and (w == "all" or r["window"] == w)
        ]
        facts = measures(records)
        if line["n"] != len(records) or line["good"] != sum(r["good"] for r in records):
            raise ValueError("Admission accounting differs from the service report")
        services.append(dict(**meta, **line, **facts))
        streams.append(dict(**meta, **delivery_summary(measured, line["elapsed_s"])))

    collected = defaultdict(list)
    replay = groups(directory, trajectory_check=partial(check, cfg=cfg))
    for dep, (ident, s, window, rows, settings) in zip(
        deployments(cfg, stage), replay, strict=True
    ):
        trace, w, arm, active, rate = dep
        group = f"{arm}{active}"
        if (
            ident != f"{trace}-{w}-{group}"
            or s["arm"] != arm
            or s["active"] != active
            or s["source"]["trace"] != trace
            or s["source"]["window"] != w
            or s["batch_tokens"] != BUDGET
            or s["rate"] != rate
            or s["concurrency"] is not None
            or s["table_sha256"] is not None
            or len(rows) != load(cfg, trace, w)["timed"]
            or s["profile"] != "bailian-" + trace
        ):
            raise ValueError("Wrong public admission group")
        rates[trace] = rate
        base = directory / ident
        work = group_data(base, read(base / "complete.json"))
        logs = verify_isolated(work, s, window)
        model = check_launch(read(work / "stack.json"), cfg, arm, active)
        code = read(work / "spec.json")["code"]
        scheduler, modules, events = probe(work, active)
        proof = reconstruct(base, s, window, rows, settings)
        mark = s["trajectory"], proof["warm_input_output_sha256"], proof["input_output_sha256"]
        env.add((code, model, s["kv_tokens"], scheduler, modules))
        if len(env) != 1 or signatures.setdefault((trace, w), mark) != mark:
            raise ValueError("Admission study changed worker, model, inputs or tokens")
        meta = dict(trace=trace, window=w, group=group)
        proofs.append(
            dict(
                **meta,
                code=code,
                trajectory=s["trajectory"],
                scheduler=scheduler,
                modules=modules,
                active=active,
                **logs,
                **proof,
            )
        )
        trajectory = read_jsonl(work / "trajectory.jsonl")
        arrivals.append(dict(**meta, **traffic(s, window, rows, trajectory, load(cfg, trace, w))))
        timing = reconcile(events, read_jsonl(work / "requests.jsonl"), active)
        delivery = list(delivery_rows(meta, rows, event_data(work, "client", s, rows), slo))
        answers.extend(dict(**meta, **r) for r in detail(rows, delivery, timing, trajectory))
        bounds.extend(dict(**meta, **r) for r in answer_bounds(rows, window, slo))
        obs = observe(s, window, rows, settings, slo, selector(arm, cfg))
        results[trace, group].append(obs)
        collected[trace, group].extend(delivery)
        summarize(trace, w, group, [obs], delivery)

    verdict = dict(stage=stage, diagnostic_only=True, comparisons={})
    if stage != SMOKE:
        (trace,) = rates
        for key, obs in sorted(results.items()):
            summarize(trace, "all", key[1], obs, collected[key])
        full = {r["group"]: r for r in services if r["window"] == "all"}
        intervals = {(r["window"], r["group"]): r for r in bounds if r["limit_ms"] == 100}
        for before, after in PAIRS:
            score = judge(before, after, full, intervals, ctx)
            verdict["comparisons"][f"{after}/{before}"] = score
            rule = ctx[score["comparison"] + "_guard"]
            pair = {k: results[trace, k] for k in (before, after)}
            sensitivity.extend(paired(pair, full, rule, reference=before, windows=TESTS))
            for w in (*TESTS, "all"):
                selected = [r for r in answers if w == "all" or r["window"] == w]
                diff = comparison(
                    [r for r in selected if r["group"] == before],
                    [r for r in selected if r["group"] == after],
                    slo,
                )
                changes.append(dict(trace=trace, window=w, before=before, after=after, **diff))
    out.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("proofs", proofs),
        ("service", services),
        ("traffic", arrivals),
        ("delivery", streams),
        ("bounds", bounds),
        ("answers", answers),
        ("changes", changes),
        ("sensitivity", sensitivity),
    ):
        if values:
            write_csv(out / (name + ".csv"), values)
    dump(out / "decision.json", verdict)
