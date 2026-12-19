"""Server and client delivery diagnostics. Keep the earlier merged-answer bounds intact."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmark.delivery import observed_config, validate
from benchmark.mixed import config
from ops.batch import digest, read
from ops.bundle import group_data
from policy.core import Selector
from profiling.branches import L1, RATE, N, linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.calibrate import frozen_write
from profiling.confirm_report import guard
from profiling.delivery import HEADER
from profiling.protocol import GPU_BYTES, groups, item, manifest
from profiling.replay import reconstruct
from profiling.stats import quantile, write_csv
from profiling.study import check_service, observe, summary_row

SMOKE, COST = "delivery-smoke", "delivery-cost"
SEEDS = (221021, 223031, 225023, 227011, 229027, 231031)
MODES = ("off", "client", "dual")
# A six-condition Williams design balances position and every ordered adjacency.
COMBINATIONS = [(a, m) for m in MODES for a in "CT"]
PROFILE = "branches"
BUDGET = 512
LIMIT = 100


def deployments(stage):
    if stage == SMOKE:
        yield 219041, "T", "dual", 96
        return
    if stage != COST:
        raise ValueError("Unexpected measurement stage")
    for i, seed in enumerate(SEEDS):
        for p in (0, 1, 5, 2, 4, 3):
            arm, mode = COMBINATIONS[(p + i) % 6]
            yield seed, arm, mode, N


def design(cfg, stage):
    protocol = read(cfg / "confirm-protocol.json")
    jobs = []
    for seed, arm, mode, n in deployments(stage):
        g = item(arm, seed, n, rate=RATE, l1_gib=L1)
        g["id"] = f"{arm}-{mode}-{seed}"
        g["argv"].extend(
            ["--profile", PROFILE, "--progress-mode", "worker", "--batch-tokens", str(BUDGET)]
        )
        if mode != "off":
            g["argv"].extend(["--delivery", mode])
        jobs.append(g)
    return manifest(
        cfg,
        "Private delta aggregation and delivery measurement",
        jobs,
        dict(
            experiment="delivery-v1",
            stage=stage,
            workload="boundary-v1",
            profile=PROFILE,
            batch_tokens=BUDGET,
            l1_gib=L1,
            slo=protocol["slo"],
            guard=protocol["guard"],
            source=digest(cfg / "confirm-protocol.json"),
            header=HEADER,
            limit_ms=LIMIT,
            modes={
                "off": "original instrumentation",
                "client": "preserve SSE times and widths",
                "dual": "also capture output batch and API put times before delta merging",
            },
            integrity=(
                "Require identical warm and timed inputs and outputs. One token per observed API put, "
                "exact pending lengths, all token-bearing client event boundaries and IDs."
            ),
            perturbation=(
                "For each policy compare pooled client/off and dual/client with every individual "
                "seed shown. Flag >5% absolute relative shift of TTFT P95, TPOT P95 or goodput, "
                "or >2 percentage points of merged answers. A small shift cannot prove equivalence."
            ),
            question=(
                "Do API delta aggregations explain multi-token SSE events? Distinguish maximum interval "
                "between token-bearing client events, API puts and engine output batches. "
                "Only use within-layer intervals. Always retain the original uncertainty bounds. "
                "Count planned as well as actual send time. No policy switch from diagnostic evidence."
            ),
        ),
    )


def launch(
    stack, cfg, arm, mode, budget=BUDGET, l1=L1, gpu=GPU_BYTES, *, pulse=False, prefill_cap=False
):
    check_service(arm, stack["cfg"], cfg, gpu, l1_gib=l1, batch_tokens=budget)
    expected = config(arm, gpu, l1, False, cfg, batch_tokens=budget)
    argv = stack["vllm"]
    if mode == "dual":
        expected = observed_config(expected, pulse=pulse)
    elif prefill_cap:
        from dataclasses import asdict

        from benchmark.decode_probe import CappedPrefillConfig

        expected = CappedPrefillConfig(**asdict(expected))
    model = argv[4 + int(pulse)] if mode == "dual" else argv[2]
    if (
        not model
        or Path(argv[0]).name
        not in (("python", "python3", "python3.12") if mode == "dual" else ("vllm",))
        or argv[1:] != expected.vllm(model)[1:]
    ):
        raise ValueError("Mismatched API launch arguments")
    return model


def event_data(work, mode, summary, rows):
    if mode == "off":
        if (
            "delivery" in summary
            or "emissions" in summary
            or (work / "delivery.jsonl").exists()
            or any("event_counts" in r or "event_ns" in r for r in rows)
        ):
            raise ValueError("Unexpected observer")
        return {}
    counts, details = validate(work, mode)
    if summary["emissions"] != counts or summary["delivery"] != mode:
        raise ValueError("Mismatched event capture")
    return details


def delivery_rows(meta, rows, details, slo):
    for r in rows:
        data = details[r["id"]]
        late_ttft = (r["first_ns"] - r["scheduled_ns"]) / 1e6
        tpot = r["tpot_ms"] <= slo["tpot_ms"]
        actual = tpot and r["ttft_ms"] <= slo["ttft_ms"]
        planned = tpot and late_ttft <= slo["ttft_ms"]
        if planned and not actual:
            raise ValueError("Scheduled-to-first cannot be shorter than send-to-first")
        yield dict(
            **meta,
            id=r["id"],
            key=r["key"],
            n=r["output_n"],
            merged=r["merged"],
            ttft_ms=r["ttft_ms"],
            planned_ttft_ms=late_ttft,
            tpot_ms=r["tpot_ms"],
            good=actual,
            planned_good=planned,
            **data,
        )


def delivery_summary(details, seconds, limit=LIMIT):
    """Not having any observable interval cannot certify a smooth answer."""

    def fraction(k):
        return sum(r[k] for r in details) / seconds

    def count(a, b):
        return sum(r[a] is not None and r[b] is not None and r[a] > limit >= r[b] for r in details)

    result = dict(
        n=len(details),
        goodput=fraction("good"),
        planned_goodput=fraction("planned_good"),
        planned_ttft_p95=quantile([r["planned_ttft_ms"] for r in details], 0.95),
        merged=sum(r["merged"] for r in details),
        merged_events=sum(r["merged_events"] for r in details),
        tokens=sum(r["n"] for r in details),
        events=sum(r["events"] for r in details),
        widest=max(r["widest"] for r in details),
        sse_only_vs_core=count("sse_ms", "core_ms"),
        core_only_vs_sse=count("core_ms", "sse_ms"),
    )
    for name in ("core", "api", "sse"):
        key = name + "_ms"
        valid = [r for r in details if r[key] is not None]
        passes = [r for r in valid if r[key] <= limit and r["good"]]
        result.update(
            {
                name + "_observed": len(valid),
                name + "_peak_p95": quantile([r[key] for r in valid], 0.95) if valid else None,
                name + "_over": sum(r[key] > limit for r in valid) if valid else None,
                name + "_guarded": len(passes) / seconds if valid else None,
                name + "_planned_guarded": sum(r["planned_good"] for r in passes) / seconds
                if valid
                else None,
            }
        )
    if not result["core_observed"]:
        result.update(sse_only_vs_core=None, core_only_vs_sse=None)
    return result


def perturbation(base, treatment):
    if base["n"] != treatment["n"] or base["arm"] != treatment["arm"]:
        raise ValueError("Unpaired measurement check")
    shifts = {
        k: treatment[k] / base[k] - 1 if base[k] > 0 else None
        for k in ("ttft_ms_p95", "tpot_ms_p95", "goodput")
    }
    fraction = (treatment["merged"] - base["merged"]) / base["n"]
    flag = any(d is None or abs(d) > 0.05 + 1e-12 for d in shifts.values()) or abs(fraction) > 0.02
    return dict(**shifts, merged_pp=100 * fraction, flag=flag)


def comparisons(services, limits):
    effects = []
    checks = []
    by = {(r["seed"], r["arm"], r["mode"]): r for r in services}
    for seed in (*SEEDS, "all"):
        for arm in "CT":
            for reference, treatment in (("off", "client"), ("client", "dual")):
                diff = perturbation(by[seed, arm, reference], by[seed, arm, treatment])
                effects.append(
                    dict(seed=seed, arm=arm, reference=reference, treatment=treatment, **diff)
                )
        for mode in MODES:
            result = guard(by[seed, "T", mode], by[seed, "C", mode], limits)
            checks.append(
                dict(seed=seed, mode=mode, **result["ratios"], service_pass=result["passed"])
            )
    return effects, checks


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Changed delivery protocol")
    slo = plan["context"]["slo"]
    services, proofs, answers, bounds, totals = [], [], [], [], []
    environments, signatures = set(), {}
    pooled = defaultdict(list)
    for dep, (ident, s, w, rows, settings) in zip(
        deployments(stage), groups(directory), strict=True
    ):
        seed, arm, mode, n = dep
        if (
            ident != f"{arm}-{mode}-{seed}"
            or (s["arm"], s["seed"], s["profile"], s["batch_tokens"])
            != (arm, seed, PROFILE, BUDGET)
            or s["rate"] != RATE
            or s["concurrency"] is not None
            or s["table_sha256"] is not None
            or len(rows) != n
        ):
            raise ValueError("Changed delivery group")
        base = directory / ident
        receipt = read(base / "complete.json")
        work = group_data(base, receipt)
        model = launch(read(work / "stack.json"), cfg, arm, mode)
        code = read(work / "spec.json")["code"]
        environments.add((code, model, s["kv_tokens"]))
        proof = reconstruct(base, s, w, rows, settings)
        fingerprint = (
            s["trajectory"],
            proof["warm_input_output_sha256"],
            proof["input_output_sha256"],
        )
        if len(environments) != 1 or signatures.setdefault(seed, fingerprint) != fingerprint:
            raise ValueError("Source, capacity, trajectory or output changed")
        meta = dict(group=ident, mode=mode, seed=seed, arm=arm)
        proofs.append(dict(group=ident, mode=mode, code=code, trajectory=s["trajectory"], **proof))
        policy = Selector() if arm == "C" else Selector("threshold", threshold=5)
        obs = observe(s, w, rows, settings, slo, policy)
        pooled[arm, mode].append(obs)
        services.append(
            dict(mode=mode, **summary_row([obs], RATE, seed, quantiles=linear_quantiles))
        )
        bounds.extend(dict(**meta, **r) for r in answer_bounds(rows, w, slo))
        if (mode == "dual") != ("delivery.jsonl" in receipt["hashes"]):
            raise ValueError("Missing or unexpected API artifact")
        details = event_data(work, mode, s, rows)
        if details:
            timed = list(delivery_rows(meta, rows, details, slo))
            answers.extend(timed)
            totals.append(dict(**meta, **delivery_summary(timed, w["elapsed_s"])))
    out.mkdir(exist_ok=True, parents=True)
    if stage == COST:
        for (arm, mode), items in sorted(pooled.items()):
            combined = summary_row(items, RATE, "all", quantiles=linear_quantiles)
            services.append(dict(mode=mode, **combined))
            if mode != "off":
                select = [r for r in answers if r["arm"] == arm and r["mode"] == mode]
                totals.append(
                    dict(
                        group="all",
                        mode=mode,
                        seed="all",
                        arm=arm,
                        **delivery_summary(select, combined["elapsed_s"]),
                    )
                )
        effects, checks = comparisons(services, plan["context"]["guard"])
        write_csv(out / "effects.csv", effects)
        write_csv(out / "comparison.csv", checks)
    for name, data in [
        ("service", services),
        ("bounds", bounds),
        ("delivery", totals),
        ("answers", answers),
        ("proofs", proofs),
    ]:
        write_csv(out / (name + ".csv"), data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg", type=Path, default=Path("configs"))
    args = ap.parse_args()
    for name in (SMOKE, COST):
        frozen_write(args.cfg / (name + ".json"), design(args.cfg, name))
