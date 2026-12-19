"""A reversible logging intervention. Keep the KV directory and MP logs on disk."""

from collections import defaultdict
from pathlib import Path

from benchmark.log_placement import MOVES
from ops.batch import digest, dump, read
from ops.bundle import group_data
from profiling.branches import L1, RATE, N, linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.calibrate import frozen_write
from profiling.confirm_report import guard
from profiling.emissions import BUDGET, PROFILE, delivery_rows, delivery_summary, event_data, launch
from profiling.episodes import episodes, stats
from profiling.log_checks import time_overlaps, verify
from profiling.protocol import groups, item, manifest
from profiling.public_trace import selector
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row

SMOKE, GRID, CHECK = "logs-smoke", "logs-grid", "logs-check"
SEEDS = {
    SMOKE: (339001,),
    GRID: (341017, 343021, 345031, 347033),
    CHECK: (351011, 353017, 355021, 357031),
}


def deployments(stage):
    if stage == SMOKE:
        yield SEEDS[SMOKE][0], "C", "both", 96
        return
    if stage == GRID:
        choices = [("C", x) for x in ("disk", "api", "client", "both")]
    elif stage == CHECK:
        choices = [(a, x) for x in ("disk", "both") for a in "CT"]
    else:
        raise ValueError("Unknown log comparison")
    for i, seed in enumerate(SEEDS[stage]):
        for j in (0, 1, 3, 2):
            arm, mode = choices[(i + j) % 4]
            yield seed, arm, mode, N


def design(cfg, stage):
    plan = read(cfg / "confirm-protocol.json")
    jobs = []
    for seed, arm, mode, n in deployments(stage):
        g = item(arm, seed, n, rate=RATE, l1_gib=L1)
        g["id"] = f"{arm}-{mode}-{seed}"
        g["argv"].extend(
            [
                "--profile",
                PROFILE,
                "--batch-tokens",
                str(BUDGET),
                "--progress-mode",
                "worker",
                "--delivery",
                "client",
                "--log-placement",
                mode,
            ]
        )
        jobs.append(g)
    return manifest(
        cfg,
        "Logging location and stream continuity",
        jobs,
        dict(
            stage=stage,
            experiment="stream-logs-v1",
            workload="boundary-v1",
            profile=PROFILE,
            batch_tokens=BUDGET,
            l1_gib=L1,
            slo=plan["slo"],
            guard=plan["guard"],
            source=digest(cfg / "confirm-protocol.json"),
            exploratory=digest(cfg / "pulse-grid.json"),
            moves={k: list(v) for k, v in MOVES.items()},
            setup="Same synthetic 256-response branches workload, client event capture and client write timing in all conditions. No loop sampling, API delta observer or scheduler tracing. MP logs and KV data stay on the original disk. Copy temporary logs after work and shutdown.",
            contrasts="Screen C in all four placements. Independently compare disk to both under C and T on new seeds regardless of screen outcome. Williams order within each stage. Never select the strongest placement after seeing data.",
            primary="Per policy: answers with any token-bearing SSE event gap strictly above 100 ms. Require a positive baseline, at least 50% pooled reduction, fewer in at least three of four seeds, P95 TTFT/TPOT and completed logical read ratios <=1.10, goodput >=0.95, no errors. Count unobservable answers against treatment only for this check.",
            secondary="Preserve original policy comparison T vs C for both placements separately in the independent check, including strict 100 ms lower T > upper C in every seed. No promotion. Report pooled and per-seed effects, common intervals, transfer accounting, and client write times separately.",
        ),
    )


def effect(base, treatment):
    if (
        base["n"] != treatment["n"]
        or base["arm"] != treatment["arm"]
        or base["seed"] != treatment["seed"]
        or base["mode"] == treatment["mode"]
    ):
        raise ValueError("Unpaired log placement effect")
    bad = base["over"]
    worst = treatment["over"] + treatment["missing"]
    return dict(
        seed=base["seed"],
        arm=base["arm"],
        reference=base["mode"],
        mode=treatment["mode"],
        n=base["n"],
        before=bad,
        after=treatment["over"],
        missing=treatment["missing"],
        fewer=worst < bad,
        worst_ratio=worst / bad if bad else None,
        **{
            k: treatment[k] / base[k] if base[k] else None
            for k in ("ttft_ms_p95", "tpot_ms_p95", "loaded_gib", "goodput")
        },
    )


def decision(services, stage):
    by = {(r["arm"], r["mode"], r["seed"]): r for r in services}
    effects = []
    result = {}
    for arm in "CT" if stage == CHECK else "C":
        contrasts = [("disk", "both")]
        if stage == GRID:
            contrasts.extend(
                [("disk", "api"), ("disk", "client"), ("api", "both"), ("client", "both")]
            )
        for old, new in contrasts:
            data = [
                effect(by[arm, old, seed], by[arm, new, seed]) for seed in (*SEEDS[stage], "all")
            ]
            effects.extend(data)
            if (old, new) != ("disk", "both"):
                continue
            r = data[-1]
            wins = sum(p["fewer"] for p in data[:-1])
            ok = (
                r["worst_ratio"] is not None
                and r["worst_ratio"] <= 0.5
                and wins >= 3
                and all(
                    r[k] is not None and r[k] <= 1.10
                    for k in ("loaded_gib", "ttft_ms_p95", "tpot_ms_p95")
                )
                and r["goodput"] is not None
                and r["goodput"] >= 0.95
                and by[arm, old, "all"]["errors"] == by[arm, new, "all"]["errors"] == 0
            )
            result[arm] = dict(**r, better_seeds=wins, passed=ok)
    return result, effects


def policies(services, bounds, limits):
    pooled = {(r["arm"], r["mode"]): r for r in services if r["seed"] == "all"}
    streams = {(r["seed"], r["arm"], r["mode"]): r for r in bounds if r["limit_ms"] == 100}
    result = {}
    for mode in ("disk", "both"):
        m = {
            str(s): streams[s, "T", mode]["goodput_lo"] - streams[s, "C", mode]["goodput_hi"]
            for s in SEEDS[CHECK]
        }
        gate = guard(pooled["T", mode], pooled["C", mode], limits, allow_undefined=True)
        result[mode] = dict(**gate, margins=m, stream_pass=all(x > 0 for x in m.values()))
    return result


def summarize(mode, seed, obs, details, intervals):
    s = summary_row(obs, RATE, seed, quantiles=linear_quantiles)
    answers = delivery_summary(details, s["elapsed_s"])
    if len(details) != s["n"] or s["goodput"] != answers["goodput"]:
        raise ValueError("Event and request accounting differ")
    return dict(
        mode=mode,
        **s,
        **stats(intervals),
        over=answers["sse_over"] or 0,
        missing=answers["n"] - answers["sse_observed"],
        guarded=answers["sse_guarded"],
        planned=answers["planned_goodput"],
        sse_peak_p95=answers["sse_peak_p95"],
        client_write_overlap=sum(e["record_ge20ms"] for e in intervals),
    )


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Wrong log placement plan")
    slo = plan["context"]["slo"]
    env = set()
    signatures = {}
    pooled = defaultdict(list)
    proofs, services, all_episodes, all_events, writes, bounds = [], [], [], [], [], []
    for (seed, arm, mode, n), (ident, s, w, rows, settings) in zip(
        deployments(stage), groups(directory), strict=True
    ):
        if (
            ident != f"{arm}-{mode}-{seed}"
            or s["arm"] != arm
            or s["seed"] != seed
            or s["log_placement"] != mode
            or s["samples"] != n
            or s["rate"] != RATE
            or s["profile"] != PROFILE
            or s["batch_tokens"] != BUDGET
            or s["concurrency"] is not None
            or s["table_sha256"] is not None
        ):
            raise ValueError("Unexpected log intervention")
        base = directory / ident
        work = group_data(base, read(base / "complete.json"))
        model = launch(read(work / "stack.json"), cfg, arm, "client")
        code = read(work / "spec.json")["code"]
        proof = reconstruct(base, s, w, rows, settings)
        verified, spans = verify(work, mode, w)
        env.add((code, model, s["kv_tokens"], verified["data_device"], verified["fs"]))
        key = s["trajectory"], proof["warm_input_output_sha256"], proof["input_output_sha256"]
        if len(env) != 1 or signatures.setdefault(seed, key) != key or len(spans) != n:
            raise ValueError("Changed deployment, cache mount, input, arrival or output")
        proofs.append(
            dict(group=ident, mode=mode, code=code, trajectory=s["trajectory"], **proof, **verified)
        )
        who = dict(arm=arm, seed=seed, mode=mode)
        writes.extend(dict(**who, **r) for r in spans)
        linked = list(time_overlaps(episodes(rows, w["first_ns"]), spans))
        all_episodes.extend(dict(**who, **r) for r in linked)
        details = event_data(work, "client", s, rows)
        events = list(delivery_rows(who, rows, details, slo))
        all_events.extend(events)
        bounds.extend(dict(**who, **r) for r in answer_bounds(rows, w, slo))
        obs = observe(s, w, rows, settings, slo, selector(arm, cfg))
        pooled[arm, mode].append(obs)
        services.append(summarize(mode, seed, [obs], events, linked))
    result = dict(stage=stage, changes_default=False)
    effects = []
    if stage != SMOKE:
        for (arm, mode), obs in sorted(pooled.items()):
            events = [r for r in all_events if r["arm"] == arm and r["mode"] == mode]
            selected = [r for r in all_episodes if r["arm"] == arm and r["mode"] == mode]
            services.append(summarize(mode, "all", obs, events, selected))
        result["placement"], effects = decision(services, stage)
        if stage == CHECK:
            result["policies"] = policies(services, bounds, plan["context"]["guard"])
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [
        ("proofs", proofs),
        ("service", services),
        ("episodes", all_episodes),
        ("answers", all_events),
        ("writes", writes),
        ("effects", effects),
        ("bounds", bounds),
    ]:
        if data:
            write_csv(out / (name + ".csv"), data)
    dump(out / "decision.json", result)


if __name__ == "__main__":
    cfg = Path("configs")
    for stage in (SMOKE, GRID, CHECK):
        frozen_write(cfg / (stage + ".json"), design(cfg, stage))
