"""Fresh held-out shared-prefix validation. A negative result is a valid outcome."""

from ops.batch import digest, read
from profiling.branches import L1, RATE, N, linear_quantiles
from profiling.budget_trial import panel
from profiling.confirm_report import guard
from profiling.continuity import LIMITS
from profiling.protocol import item, manifest
from profiling.stats import write_csv
from profiling.study import summary_row

SEEDS = (183047, 185021, 188107, 190027)
PLAN = "shared-check.json"
PROFILE = "branches"


def deployments():
    for seed, arms in zip(SEEDS, ("CT", "TC", "TC", "CT"), strict=True):
        for arm in arms:
            yield seed, arm, 512


def design(cfg):
    protocol = read(cfg / "confirm-protocol.json")
    if protocol["threshold"] != 5:
        raise ValueError("Unexpected threshold")
    jobs = []
    for seed, arm, budget in deployments():
        job = item(arm, seed, N, rate=RATE, l1_gib=L1)
        job["id"] = f"{PROFILE}-{arm}-{seed}-b{budget}"
        job["argv"].extend(
            ["--profile", PROFILE, "--progress-mode", "worker", "--batch-tokens", str(budget)]
        )
        jobs.append(job)
    return manifest(
        cfg,
        "C vs T at 512 on held-out shared roots",
        jobs,
        dict(
            experiment="shared-check-v1",
            profile=PROFILE,
            slo=protocol["slo"],
            guard=protocol["guard"],
            threshold=5,
            l1_gib=L1,
            limits_ms=list(LIMITS),
            source=digest(cfg / "confirm-protocol.json"),
            selection=digest(cfg / "budget-trial.json"),
            acceptance=(
                "Test T versus C on all four seeds pooled by arm. Use original read, "
                "TTFT P95, TPOT P95, goodput and error limits. Also require the T lower "
                "bound above the C upper bound at 100 ms for each seed. Show every result. "
                "No policy change or seed replacement. Other gap thresholds are descriptive."
            ),
        ),
    )


def verdict(service, bounds, limits):
    check = guard(service["T"], service["C"], limits)
    result = dict(**check["ratios"], **{f"pass_{k}": v for k, v in check["checks"].items()})
    for seed in SEEDS:
        pair = [r for r in bounds if r["seed"] == seed and r["limit_ms"] == 100]
        if len(pair) != 2 or {r["arm"] for r in pair} != {"C", "T"}:
            raise ValueError("Expected two 100 ms bounds per seed")
        c, t = sorted(pair, key=lambda row: row["arm"])
        result[f"margin_{seed}"] = t["goodput_lo"] - c["goodput_hi"]
    result["service_pass"] = check["passed"]
    result["gap_pass"] = all(result[f"margin_{seed}"] > 0 for seed in SEEDS)
    result["passed"] = result["service_pass"] and result["gap_pass"]
    return result


def analyze(folder, cfg, out):
    plan = design(cfg)
    observations, bounds = panel(folder, cfg, out, plan, PLAN, deployments(), PROFILE)
    service = {
        arm: summary_row(items, RATE, "all", quantiles=linear_quantiles)
        for arm, items in observations.items()
    }
    write_csv(out / "combined.csv", list(service.values()))
    write_csv(out / "decision.csv", [verdict(service, bounds, plan["context"]["guard"])])
