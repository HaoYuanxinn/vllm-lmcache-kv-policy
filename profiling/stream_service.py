"""Secondary descriptive checks for the independent mixed workloads."""

import csv
from collections import defaultdict

from ops.batch import read
from policy.core import Selector
from policy.feedback import ShortCost
from profiling.confirm_report import compare_plans
from profiling.protocol import groups
from profiling.stats import write_csv


def choices(job, cfg, report):
    """Replay S and T on the same first-plan opportunities in each actual history."""
    s = ShortCost(
        table=read(cfg / "cost.json"), margin_ms=read(cfg / "selection.json")["margin_ms"]
    )
    t = Selector("threshold", threshold=5)
    counts, all_votes = [], []
    for ident, run, _, rows, _ in groups(job):
        visits = []
        stats = compare_plans(rows, s, t, group=ident, details=visits)
        for v in visits:
            arm = run["arm"]
            if v["observed_action"] != ("full" if arm == "C" else v[f"{arm}_vote"]):
                raise ValueError("Actual action disagrees with offline replay")
        counts.append(
            dict(
                group=ident,
                profile=run["profile"],
                arm=run["arm"],
                seed=run["seed"],
                reconnect=sum(v["disk"] < v["extra"] for v in visits),
                **stats,
            )
        )
        all_votes.extend(visits)
    write_csv(report / "choices.csv", counts)
    if all_votes:
        write_csv(report / "votes.csv", all_votes)


def read_table(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def pool(services, limits):
    """Ratios use total counts / total wall time, never an average of percentiles."""
    observations = defaultdict(dict)
    bounds = defaultdict(dict)
    for r in services:
        key = (r["profile"], r.get("batch_tokens", "2048"), r["arm"])
        if r["seed"] in observations[key]:
            raise ValueError("Duplicate service seed")
        observations[key][r["seed"]] = r
    for r in limits:
        key = (r["profile"], r.get("batch_tokens", "2048"), r["arm"])
        seed = r["seed"]
        if seed not in observations.get(key, {}):
            raise ValueError("Unmatched interval bound")
        for k in ("n", "good", "elapsed_s"):
            if r[k] != observations[key][seed][k]:
                raise ValueError("Mismatched duration or denominator")
        by_seed = bounds[key, r["limit_ms"]]
        if seed in by_seed or not 0 <= int(r["good_lo"]) <= int(r["good_hi"]) <= int(r["good"]):
            raise ValueError("Duplicate seed or invalid bounds")
        by_seed[seed] = r
    results = []
    menus = sorted({k[1] for k in bounds}, key=int)
    if not menus or len({tuple(sorted(s)) for s in observations.values()}) != 1:
        raise ValueError("Missing bounds or unbalanced seed sets")
    for key, seeds in sorted(observations.items()):
        rows = seeds.values()
        sec = sum(float(r["elapsed_s"]) for r in rows)
        passed = sum(int(r["good"]) for r in rows)
        line = dict(
            profile=key[0],
            budget=key[1],
            arm=key[2],
            seeds=len(seeds),
            requests=sum(int(r["n"]) for r in rows),
            elapsed_s=sec,
            loaded_gib=sum(float(r["loaded_gib"]) for r in rows),
            good=passed,
            goodput=passed / sec,
        )
        for limit in menus:
            paired = bounds[key, limit]
            if paired.keys() != seeds.keys():
                raise ValueError("Missing seed for interval bound")
            for edge in ("lo", "hi"):
                line[f"goodput_{limit}_{edge}"] = (
                    sum(int(r["good_" + edge]) for r in paired.values()) / sec
                )
        results.append(line)
    return results


def supplement(job, cfg, report, *, branches):
    if branches:
        choices(job, cfg, report)
    service = read_table(report / "service.csv")
    bounds = read_table(report / "bounds.csv")
    write_csv(report / "pooled.csv", pool(service, bounds))
