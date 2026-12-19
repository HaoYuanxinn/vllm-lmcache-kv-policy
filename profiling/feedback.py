"""A separate, prospective test of a pressure guard using fresh documents and matched sensors."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ops.batch import digest, dump, read, spec_id
from ops.bundle import group_data
from policy.core import Features, Selector
from policy.feedback import ENTER, EXIT, MAX_AGE_MS, MODES, POLL_MS, SHORT, advance, decide
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.protocol import CAP_SEED, GPU_BYTES, PILOT_SEED, groups, item, manifest, separated
from profiling.stats import quantile, write_csv
from profiling.study import agreement, check_service, observe, paired_intervals, summary_row

SEEDS = (79337, 83639, 88379)
ORDERS = ("CFQS", "SQFC", "FSCQ")
COUNT = 500


def design(cfg):
    base = read(cfg / "protocol.json")
    if (
        digest(cfg / "cost.json") != base["table"]
        or digest(cfg / "selection.json") != base["selection"]
    ):
        raise ValueError("Changed frozen cost table or selection")
    separated((CAP_SEED, PILOT_SEED, 41117, *base["seeds"], *SEEDS))
    if any(sorted("W" + k for k in order) != sorted(MODES) for order in ORDERS):
        raise ValueError("Incomplete monitored arm order")
    return dict(
        schema=1,
        seeds=list(SEEDS),
        orders=list(ORDERS),
        n=COUNT,
        rate=base["rates"]["80"],
        modes=MODES,
        poll_ms=POLL_MS,
        expiry_ms=MAX_AGE_MS,
        enter_at_most=ENTER,
        exit_at_least=EXIT,
        wait_requires_full=True,
        short_limit=SHORT,
        comparison="Exploratory storage savings with point guardrails versus WC. WS and WF face the same guardrails.",
        max_read_ratio=0.90,
        max_ttft_p95_ratio=1.10,
        max_tpot_p95_ratio=1.10,
        min_goodput_ratio=0.95,
        min_snapshot_coverage=0.95,
        max_errors=0,
        paired_bootstrap=dict(seed=94619, draws=2000, block_size=50),
        slo=base["slo"],
        table=digest(cfg / "cost.json"),
        selection=digest(cfg / "selection.json"),
        reference=digest(cfg / "protocol.json"),
    )


def workload(cfg, plan):
    jobs = [
        item("W" + a, seed, plan["n"], rate=plan["rate"])
        for seed, order in zip(plan["seeds"], plan["orders"], strict=True)
        for a in order
    ]
    return manifest(
        cfg,
        "follow-up scheduler observations at the fixed 80 percent rate",
        jobs,
        dict(protocol=plan["reference"], feedback=digest(cfg / "feedback-protocol.json"), load=80),
    )


def freeze(cfg):
    plan = design(cfg)
    frozen_write(cfg / "feedback-protocol.json", plan)
    frozen_write(cfg / "feedback.json", workload(cfg, plan))


def history(events):
    snapshots = {}
    prev = None
    for row in events:
        if row.get("kind") != "scheduler":
            continue
        sample = advance(prev, row["start_ns"], row["end_ns"], row["running"], row["waiting"])
        if sample.end_ns > row["ns"] or any(row[k] != v for k, v in asdict(sample).items()):
            raise ValueError("Invalid sensor history or hysteresis state")
        snapshots[sample.sequence] = sample
        prev = sample
    if not snapshots:
        raise ValueError("No recorded engine samples")
    return snapshots


def validate_plan(arm, selector, p, snapshots):
    seq = p["observation"]
    snap = snapshots[seq] if seq else None
    now = p["checked_ns"]
    if now > p["ns"] or (snap and snap.end_ns > now):
        raise ValueError("Future observation")
    x = Features(p["searched"], p["memory"], p["full"], p["disk"])
    base = selector.choose(x)
    action = decide(arm, base, x, snap, now)
    if action != (p["action"], p["reason"]):
        raise ValueError(f"Guard disagrees with online decision on {p['job']}")
    return x, base[0], snap


def witness(p, snap):
    """Small, human-readable proof of the observation used for one plan."""
    evidence = dict(
        sequence=p["observation"],
        running=None,
        waiting=None,
        age_ms=None,
        calm=None,
        fresh=False,
    )
    if snap is None:
        if p["observation"]:
            raise ValueError("Missing observation")
        return evidence
    if snap.sequence != p["observation"] or snap.end_ns > p["checked_ns"]:
        raise ValueError("Wrong observation")
    evidence.update(
        running=snap.running,
        waiting=snap.waiting,
        age_ms=(p["checked_ns"] - snap.start_ns) / 1e6,
        calm=snap.calm,
        fresh=snap.fresh(p["checked_ns"]),
    )
    return evidence


def monitor_stats(ident, arm, rows, events, window, selector, examples=None):
    hist = history(events)
    during = [
        s
        for s in hist.values()
        if window["first_ns"] <= s.start_ns <= s.end_ns <= window["last_ns"]
    ]
    if not during:
        raise ValueError("No samples during service")
    counts = Counter()
    ages = []
    shown = set()
    for r in rows:
        for j in r["jobs"]:
            for i, p in enumerate(j["plans"]):
                x, base, snap = validate_plan(arm, selector, p, hist)
                if i or not x.disk:
                    continue
                counts["offered"] += 1
                counts["F_would_decline"] += base == "memory"
                counts["declined"] += p["action"] == "memory"
                counts["extra_blocks_requested"] += x.extra if p["action"] == "memory" else 0
                # Pick by occurrence, never by observed latency.
                if (
                    examples is not None
                    and arm == "WQ"
                    and base == "memory"
                    and p["reason"] not in shown
                ):
                    shown.add(p["reason"])
                    examples.append(
                        dict(
                            group=ident,
                            key=r["key"],
                            request=r["id"],
                            job=j["job"],
                            **asdict(x),
                            original=base,
                            action=p["action"],
                            reason=p["reason"],
                            observation=witness(p, snap),
                        )
                    )
                fresh = snap is not None and snap.fresh(p["checked_ns"])
                if fresh:
                    ages.append((p["checked_ns"] - snap.start_ns) / 1e6)
                    counts["fresh"] += 1
                    counts["calm"] += snap.calm
                    counts["calm_eligible"] += snap.calm and base == "memory"
                    counts["waiting"] += snap.waiting > 0
    if not counts["offered"]:
        raise ValueError("No test opportunities")
    return dict(
        group=ident,
        arm=arm,
        observed=len(during),
        errors=sum(s.running is None for s in during),
        period_ms=window["elapsed_s"] * 1000 / len(during),
        poll_ms_p95=quantile([(s.end_ns - s.start_ns) / 1e6 for s in during], 0.95),
        snapshot_ms_p95=quantile(ages, 0.95) if ages else None,
        **{
            k: counts[k]
            for k in (
                "offered",
                "fresh",
                "calm",
                "waiting",
                "F_would_decline",
                "calm_eligible",
                "declined",
                "extra_blocks_requested",
            )
        },
        coverage=counts["fresh"] / counts["offered"],
    )


def inspect(folder, cfg):
    plan = read(cfg / "feedback-protocol.json")
    run = read(folder / "manifest.json")
    if plan != design(cfg) or run != workload(cfg, plan) or run != read(cfg / "feedback.json"):
        raise ValueError("Feedback protocol or runner settings changed")
    selector = Selector(
        "cost", table=read(cfg / "cost.json"), margin_ms=read(cfg / "selection.json")["margin_ms"]
    )
    refs, proof, collection = {}, {}, defaultdict(list)
    checks, examples = [], []
    capacity = None
    for ident, s, w, rows, settings in groups(folder):
        arm, seed = s["arm"], s["seed"]
        if (
            ident != f"{arm}-{seed}"
            or s["rate"] != plan["rate"]
            or s["table_sha256"] != plan["table"]
        ):
            raise ValueError("Unexpected pressure arm")
        check_service(arm, settings, cfg, GPU_BYTES)
        capacity = capacity or s["kv_tokens"]
        if capacity != s["kv_tokens"] or capacity < 9216:
            raise ValueError("Unexpected KV budget")
        refs[seed] = agreement(refs.get(seed), rows)
        token_hash = spec_id(refs[seed])
        signature = dict(
            inputs_outputs=token_hash,
            trajectory=s["trajectory"],
            n=len(rows),
            tokens=sum(r["output_n"] for r in rows),
        )
        if proof.setdefault(str(seed), signature) != signature:
            raise ValueError("Trajectory or generated tokens changed")
        base = folder / ident
        receipt = read(base / "complete.json")
        work = group_data(base, receipt)
        if digest(work / "mp.jsonl") != receipt["hashes"]["mp.jsonl"]:
            raise ValueError("Changed scheduler records")
        checked = monitor_stats(
            ident, arm, rows, read_jsonl(work / "mp.jsonl"), w, selector, examples
        )
        checks.append(checked)
        collection[arm].append(observe(s, w, rows, settings, plan["slo"]))
    if set(collection) != set(MODES):
        raise ValueError("Missing monitored arm")
    for group in collection.values():
        if [r.seed for r in group] != plan["seeds"]:
            raise ValueError("Missing or unpaired deployment")
    return collection, dict(seeds=proof, sensors=checks, examples=examples)


def assessment(table, plan, checks):
    rows = {r["arm"]: r for r in table}
    c = rows["WC"]
    reliable = all(s["coverage"] >= plan["min_snapshot_coverage"] for s in checks)
    comparisons = {}
    for arm in sorted(set(rows) - {"WC"}):
        r = rows[arm]
        tests = {}
        ratios = {}
        for key, limit in (
            ("loaded_gib", "max_read_ratio"),
            ("ttft_ms_p95", "max_ttft_p95_ratio"),
            ("tpot_ms_p95", "max_tpot_p95_ratio"),
            ("goodput", "min_goodput_ratio"),
        ):
            if c[key] <= 0:
                raise ValueError("Undefined reference ratio")
            ratios[key] = r[key] / c[key]
            tests[key] = (
                ratios[key] >= plan[limit]
                if limit.startswith("min")
                else ratios[key] <= plan[limit]
            )
        tests["no_errors"] = r["errors"] == c["errors"] == plan["max_errors"]
        comparisons[arm] = dict(
            ratios=ratios, checks=tests, passed=all(tests.values()) and reliable
        )
    return dict(coverage_ok=reliable, against_WC=comparisons)


def render(folder, cfg, out):
    arms, proof = inspect(folder, cfg)
    plan = read(cfg / "feedback-protocol.json")
    out.mkdir(parents=True, exist_ok=True)
    summary = [summary_row(arms[k], 80, "pooled") for k in MODES]
    validation = assessment(summary, plan, proof["sensors"])
    dump(out / "agreement.json", proof["seeds"])
    dump(out / "guards.json", validation)
    dump(out / "examples.json", proof["examples"])
    write_csv(out / "sensors.csv", proof["sensors"])
    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_seed.csv", [summary_row([o], 80, o.seed) for k in MODES for o in arms[k]])
    write_csv(out / "paired.csv", paired_intervals(arms, plan["paired_bootstrap"], main="WQ"))
    return validation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path)
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.freeze:
        freeze(args.config_dir)
    elif args.folder and args.out:
        print(render(args.folder, args.config_dir, args.out))
    else:
        p.error("Specify --freeze or a run folder and --out")
