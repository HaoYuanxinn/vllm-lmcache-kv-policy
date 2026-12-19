"""First-plan coverage of the exact table. This is a vote comparison, not a latency simulation."""

import csv
from collections import Counter
from pathlib import Path
from statistics import fmean

from ops.batch import digest, read
from policy.core import Features, Selector
from policy.exact import LIMIT, Exact, state
from policy.steps import Step512
from profiling.dynamics import opportunity
from profiling.frontier import alternatives
from profiling.protocol import groups
from profiling.stats import write_csv

HISTORY = ("dec01-branches", "dec02-budget-trial", "dec03-shared-check")


def scan(rows, cfg, meta):
    table = read(cfg / "exact.json")
    choices = alternatives(cfg, table)
    exact = Exact(table=table)
    simple = Selector("threshold", threshold=read(cfg / "selection.json")["threshold"])
    step = Step512()
    counts = Counter()
    for r in rows:
        for job in r["jobs"]:
            x = opportunity(job)
            if x is not None:
                counts[x] += 1
    for x, n in sorted(counts.items(), key=lambda pair: state(pair[0])):
        yield dict(
            **meta,
            state=state(x),
            bucket=x.key,
            extra=x.extra,
            disk=x.disk,
            unmatched=x.searched - x.full,
            covered=state(x) in table["rows"],
            exact_reason=exact.choose(x)[1],
            E=simple.choose(x)[0],
            V=step.choose(x)[0],
            n=n,
            **choices(x),
        )


def total(states):
    return dict(
        offers=sum(r["n"] for r in states),
        short=sum(r["n"] for r in states if r["extra"] <= LIMIT),
        covered=sum(r["n"] for r in states if r["covered"]),
        short_with_tail=sum(r["n"] for r in states if r["extra"] <= LIMIT and r["unmatched"] > 0),
        bridges=sum(r["n"] for r in states if r["extra"] > r["disk"]),
        short_bridges=sum(r["n"] for r in states if LIMIT >= r["extra"] > r["disk"]),
        S_diff_T=sum(r["n"] for r in states if r["S"] != r["T"]),
        U_diff_T=sum(r["n"] for r in states if r["U"] != r["T"]),
        U_diff_E=sum(r["n"] for r in states if r["U"] != r["E"]),
        V_diff_E=sum(r["n"] for r in states if r["V"] != r["E"]),
        V_diff_U=sum(r["n"] for r in states if r["V"] != r["U"]),
        V_declines=sum(r["n"] for r in states if r["V"] == "memory"),
        U_diff_S=sum(r["n"] for r in states if r["U"] != r["S"]),
        U_diff_T_covered=sum(r["n"] for r in states if r["U"] != r["T"] and r["covered"]),
        U_diff_bounded_G=sum(r["n"] for r in states if r["U"] != r["bounded_G"]),
        U_diff_bounded_ratio=sum(r["n"] for r in states if r["U"] != r["bounded_ratio"]),
        U_declines=sum(r["n"] for r in states if r["U"] == "memory"),
    )


def compare_simple(folders, cfg, out):
    """Supplement the locked comparisons with the pre-existing E (threshold 2).

    Always use the same C/D forced timing pair and count actual completed reads.
    Identical votes cannot establish an advantage for the more complicated rule.
    """
    table = read(cfg / "exact.json")
    exact = Exact(table=table)
    limit = read(cfg / "selection.json")["threshold"]
    simple = Selector("threshold", threshold=limit)
    evidence = []
    for path in folders:
        with (path / "report" / "pairs.csv").open(encoding="utf8", newline="") as file:
            pairs = list(csv.DictReader(file))
        for segment in [*sorted({p["portion"] for p in pairs}), "all"]:
            records = [p for p in pairs if p["portion"] == segment or segment == "all"]
            costs = {"E": [], "U": []}
            reads = Counter()
            changed = 0
            for r in records:
                x = Features(*map(int, r["state"].split("/")))
                e = simple.choose(x)[0]
                u = exact.choose(x)[0]
                if "U_action" in r and u != r["U_action"]:
                    raise ValueError("Inconsistent online decision")
                changed += int(e != u)
                for k, v in (("E", e), ("U", u)):
                    name = "C" if v == "full" else "D"
                    costs[k].append(float(r[name + "_ms"]))
                    reads[k] += int(r[name + "_read"])
            evidence.append(
                dict(
                    job=path.name,
                    portion=segment,
                    threshold=limit,
                    n=len(records),
                    states=len({p["state"] for p in records}),
                    different=changed,
                    E_replay_ms=fmean(costs["E"]),
                    U_replay_ms=fmean(costs["U"]),
                    E_read_bytes=reads["E"],
                    U_read_bytes=reads["U"],
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "simple-comparison.csv", evidence)


def historical(results, cfg, out):
    root = results / "continuity" / "live"
    inventory = read(root.parent / "live_index.json")["jobs"]
    states = []
    for name in HISTORY:
        base = root / name
        if digest(base / "verified.json") != inventory[name]:
            raise ValueError("Unpinned historical job")
        d = base / "raw" / name
        for ident, s, _, rows, _ in groups(d):
            experiment = dict(job=name, profile=s["profile"], budget=s.get("batch_tokens", 2048))
            meta = dict(**experiment, arm=s["arm"], seed=s["seed"], group=ident)
            states.extend(scan(rows, cfg, meta))
    by = sorted({(r["job"], r["profile"], r["budget"]) for r in states})
    summaries = []
    for job, profile, budget in by:
        data = [
            r for r in states if (r["job"], r["profile"], r["budget"]) == (job, profile, budget)
        ]
        summaries.append(dict(job=job, profile=profile, budget=budget, **total(data)))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "historical-states.csv", states)
    write_csv(out / "historical-votes.csv", summaries)


def render(steps, cfg, results, out):
    """Cross-batch analyses are supplementary and separate from server-side decisions."""
    from profiling import (
        admission_split,
        episode_io,
        episodes,
        launch_comparison,
        log_effects,
        quiet_windows,
        silence,
        step_effects,
        storage_tail,
    )
    from profiling.refinement_figures import calibration, pauses, schedule

    if {"gap-fit", "gap-check"}.issubset(steps):
        if (results / "continuity" / "live_index.json").exists():
            historical(results, cfg, out)
        fit, check = steps["gap-fit"], steps["gap-check"]
        compare_simple([fit, check], cfg, out)
        calibration(fit / "report", check / "report", out)
        storage_tail.render(fit, check, out)
    if "quantum-grid" in steps:
        out.mkdir(exist_ok=True, parents=True)
        schedule(steps["quantum-grid"] / "report", out)
        step_effects.render(steps["quantum-grid"] / "report", out)
    if "link-grid" in steps:
        out.mkdir(exist_ok=True, parents=True)
        launch_comparison.render(steps["link-grid"], out)
    if "link-smoke" in steps:
        out.mkdir(exist_ok=True, parents=True)
        launch_comparison.launch_timeline(steps["link-smoke"], out)
    if "delivery-cost" in steps:
        out.mkdir(exist_ok=True, parents=True)
        silence.render(steps["delivery-cost"], out)
        episodes.render(steps["delivery-cost"], out)
        pauses(steps["delivery-cost"] / "report", out)
    episode_io.render(steps, out)
    quiet_windows.render(steps, out)
    log_effects.render(steps, out)
    admission_split.render(steps, out)
    from profiling import (
        demand,
        first_order,
        margins,
        public_plots,
        public_pressure,
        replicate,
        service_controls,
        traffic_balance,
    )

    margins.render(steps, out)
    first_order.render(steps, out)
    public_pressure.render(steps, out)
    demand.render(steps, out)
    traffic_balance.render(steps, out)
    replicate.render(steps, out)
    service_controls.render(steps, out)
    public_plots.render(steps, out)
    if "public-pilot" in steps:
        from profiling import public_roots

        public_roots.render(steps, cfg, out)
        public_plots.pilot(out)
    if "contention-grid" in steps:
        from profiling import competition

        out.mkdir(exist_ok=True, parents=True)
        competition.render(steps["contention-grid"], out)
    if "pulse-grid" in steps:
        from profiling.clock_plot import draw

        out.mkdir(exist_ok=True, parents=True)
        draw(steps["pulse-grid"], out)
    if {"storage-grid", "storage-tail"}.issubset(steps):
        from profiling.depth_plot import draw

        out.mkdir(exist_ok=True, parents=True)
        draw(steps["storage-grid"], steps["storage-tail"], out)


if __name__ == "__main__":
    from ops.study_queue import FOLLOWUP

    root = Path("results/refinement")
    if (root / "index.json").exists():
        raise FileExistsError("Use ops.refinement to recheck sealed analyses")
    steps = {}
    for name in FOLLOWUP:
        matches = [d for d in (root / "live").glob("*-" + name) if (d / "verified.json").is_file()]
        if matches:
            (steps[name],) = matches
    render(steps, Path("configs"), root.parent, root / "analysis")
