"""Does predicting a spill in isolation also predict the extra calls in a shared batch?"""

from collections import defaultdict
from itertools import permutations
from pathlib import Path

from benchmark.contention import (
    BUDGET,
    FILL_BLOCKS,
    FILLERS,
    GRID,
    PROFILE,
    RATE,
    REPEATS,
    SEEDS,
    SMOKE,
    check,
    layouts,
)
from benchmark.quanta import SCHEDULER
from ops.batch import digest, dump, read
from ops.bundle import group_data
from profiling.branches import linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.calibrate import frozen_write
from profiling.confirm_report import guard
from profiling.contention_steps import account, compare, reduce_rows
from profiling.emissions import delivery_rows, delivery_summary, event_data, launch
from profiling.evidence import read_jsonl
from profiling.protocol import groups, manifest
from profiling.public_trace import selector
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row


def deployments(stage):
    for seed, order in zip(SEEDS[stage], permutations("CEV"), strict=stage == GRID):
        for arm in order:
            yield seed, arm


def design(cfg, stage):
    if read(cfg / "selection.json")["threshold"] != 2:
        raise ValueError("E must load two or more extra blocks")
    protocol = read(cfg / "confirm-protocol.json")
    n = REPEATS[stage] * len(layouts())
    jobs = [
        dict(
            id=f"{arm}-{seed}",
            samples=n,
            stall_s=960,
            timeout_s=2400,
            retries=0,
            argv=["-m", "benchmark.contention", "--seed", str(seed), "--arm", arm],
        )
        for seed, arm in deployments(stage)
    ]
    return manifest(
        cfg,
        "Concurrent one-block step diagnostic",
        jobs,
        dict(
            experiment="contention-v1",
            stage=stage,
            workload=PROFILE,
            l1_gib=4,
            batch_tokens=BUDGET,
            rate=RATE,
            warm_documents=n + FILLERS,
            fillers=FILLERS,
            filler_blocks=FILL_BLOCKS,
            layouts=[list(p) for p in layouts()],
            repeats=REPEATS[stage],
            scheduler=SCHEDULER,
            slo=protocol["slo"],
            guard=protocol["guard"],
            source=digest(cfg / "confirm-protocol.json"),
            selection=digest(cfg / "selection.json"),
            question="Can one extra block still predict the difference in prefill steps when competing for a shared budget? All six orders of C,E,V. Use client event capture and the same diagnostic scheduler for every arm.",
            mechanism="Match the three single-block opportunities by input and output. Count exact predicted vs observed step differences E-C. Publish coverage and disagreements. Keep all unmatched requests in service metrics.",
            service="Report V mean TTFT below E in each seed, the original pooled service criteria relative to C, and V lower strictly above C upper at 100 ms in every seed. Track E separately. No policy promotion, tuning or public selection based on this synthetic diagnostic.",
        ),
    )


def decision(services, bounds, shifts, limits, stage):
    by = {r["arm"]: r for r in services if r["seed"] == "all"}
    windows = {(r["seed"], r["arm"]): r for r in bounds if r["limit_ms"] == 100}
    rules = {}
    for arm in "EV":
        margins = {
            str(seed): windows[seed, arm]["goodput_lo"] - windows[seed, "C"]["goodput_hi"]
            for seed in SEEDS[stage]
        }
        rules[arm] = dict(
            **guard(by[arm], by["C"], limits, allow_undefined=True),
            margins=margins,
            stream_pass=all(v > 0 for v in margins.values()),
        )
    net = [
        r["E_minus_V_mean_ms"] for r in shifts if r["seed"] != "all" and r["prediction"] == "all"
    ]
    if len(net) != len(SEEDS[stage]):
        raise ValueError("Missing paired seed")
    return dict(
        smoke=stage == SMOKE,
        arms=rules,
        V_earlier_seeds=sum(v > 0 for v in net),
        min_seed_E_minus_V_ms=min(net),
        changes_default=False,
    )


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if plan != read(directory / "manifest.json") or plan != read(cfg / (stage + ".json")):
        raise ValueError("Changed one-block competition design")
    slo = plan["context"]["slo"]
    proofs, services, bounds, assignments, events = [], [], [], [], []
    env = set()
    signatures = {}
    pooled = defaultdict(list)
    committed = groups(directory, trajectory_check=check)
    for (seed, arm), (ident, s, w, rows, settings) in zip(
        deployments(stage), committed, strict=True
    ):
        if ident != f"{arm}-{seed}" or s["arm"] != arm or s["seed"] != seed:
            raise ValueError("Unexpected arm or seed")
        base = directory / ident
        receipt = read(base / "complete.json")
        work = group_data(base, receipt)
        stack = read(work / "stack.json")
        model = launch(stack, cfg, arm, "client")
        args = read(work / "diagnostic_launch.json")["actual_vllm"]
        if args != [*stack["vllm"], "--scheduler-cls", SCHEDULER]:
            raise ValueError("Missing scheduler or altered launch")
        records = read_jsonl(work / "steps.jsonl")
        code = read(work / "spec.json")["code"]
        env.add((code, model, s["kv_tokens"], records[0]["base"]))
        proof = reconstruct(base, s, w, rows, settings)
        fingerprint = (
            s["trajectory"],
            proof["warm_input_output_sha256"],
            proof["input_output_sha256"],
        )
        if len(env) != 1 or signatures.setdefault(seed, fingerprint) != fingerprint:
            raise ValueError("Deployment or input/output fingerprint changed")
        proofs.append(
            dict(
                group=ident,
                code=code,
                trajectory=s["trajectory"],
                scheduler=records[0]["base"],
                **proof,
            )
        )
        obs = observe(s, w, rows, settings, slo, selector(arm, cfg))
        pooled[arm].append(obs)
        services.append(summary_row([obs], RATE, seed, quantiles=linear_quantiles))
        bounds.extend(dict(seed=seed, arm=arm, **r) for r in answer_bounds(rows, w, slo))
        details = event_data(work, "client", s, rows)
        events.extend(delivery_rows(dict(seed=seed, arm=arm), rows, details, slo))
        assignments.extend(
            account(rows, read_jsonl(work / "requests.jsonl"), records, w["engine"], seed, arm)
        )
    for _arm, obs_list in sorted(pooled.items()):
        services.append(summary_row(obs_list, RATE, "all", quantiles=linear_quantiles))
    deliveries = []
    for row in services:
        relevant = [
            e for e in events if e["arm"] == row["arm"] and row["seed"] in ("all", e["seed"])
        ]
        deliveries.append(
            dict(seed=row["seed"], arm=row["arm"], **delivery_summary(relevant, row["elapsed_s"]))
        )
    pairs = list(compare(assignments))
    shifts = list(reduce_rows(pairs))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("proofs", proofs),
        ("service", services),
        ("bounds", bounds),
        ("assignments", assignments),
        ("pairs", pairs),
        ("shifts", shifts),
        ("delivery", deliveries),
    ]:
        write_csv(out / (name + ".csv"), data)
    dump(out / "decision.json", decision(services, bounds, shifts, plan["context"]["guard"], stage))


if __name__ == "__main__":
    for stage in (SMOKE, GRID):
        cfg = Path("configs")
        frozen_write(cfg / (stage + ".json"), design(cfg, stage))
