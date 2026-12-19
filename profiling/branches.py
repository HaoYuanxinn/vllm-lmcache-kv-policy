"""Matched boundary-length and shared-history replays, separate from the original study."""

import argparse
import math
from collections import Counter
from pathlib import Path

from benchmark.workload import BOUNDARY, STEM
from ops.batch import digest, read
from policy.core import Selector
from policy.feedback import ShortCost
from profiling import continuity, replay
from profiling.calibrate import frozen_write
from profiling.protocol import GPU_BYTES, groups, item, manifest
from profiling.stats import write_csv
from profiling.study import check_service, observe, summary_row

PROFILES = ("boundary", "branches")
SEEDS = (161869, 163019, 165133)
L1 = 4
N = 256
RATE = 2.032


def linear_quantiles(values, probabilities):
    """Reproduce the original NumPy linear quantiles with the standard library."""
    ordered = sorted(values)
    if not ordered or not all(map(math.isfinite, ordered)):
        raise ValueError("Expected nonempty finite timing values")
    result = []
    for p in probabilities:
        if not 0 <= p <= 1:
            raise ValueError("Expected a probability in [0, 1]")
        rank = (len(ordered) - 1) * p
        i = int(rank)
        t = rank - i
        a, b = ordered[i], ordered[math.ceil(rank)]
        # Interpolate from the nearer endpoint to match NumPy's last-bit rounding.
        result.append(a + (b - a) * t if t < 0.5 else b - (b - a) * (1 - t))
    return result


def design(cfg):
    protocol = read(cfg / "confirm-protocol.json")
    if protocol["threshold"] != 5 or protocol["short_limit"] != 4:
        raise ValueError("Unexpected confirmation settings")
    runs = []
    # Same arrival plan and length mix. Rotate execution order within each profile.
    for i, seed in enumerate(SEEDS):
        for name in PROFILES if i % 2 == 0 else reversed(PROFILES):
            for arm in ("CST", "STC", "TCS")[i]:
                job = item(arm, seed, N, rate=RATE, l1_gib=L1)
                job["id"] = name + "-" + job["id"]
                job["argv"].extend(["--profile", name, "--progress-mode", "worker"])
                runs.append(job)
    return manifest(
        cfg,
        "Boundary and shared history diagnostics",
        runs,
        dict(
            workload="boundary-v1",
            l1_gib=L1,
            stem_tokens=STEM,
            lengths_in_blocks=list(BOUNDARY),
            profile_pair=list(PROFILES),
            slo=protocol["slo"],
            limits_ms=list(continuity.LIMITS),
            source=digest(cfg / "confirm-protocol.json"),
            table=digest(cfg / "cost.json"),
            selection=digest(cfg / "selection.json"),
            question="Which decision opportunities occur with and without shared roots?",
            reporting="Compare arms within a profile. Show first-plan states, completed reads, service tails, per-answer gaps and missingness bounds. No replacement decision.",
        ),
    )


def analyze(folder, cfg, out):
    plan = design(cfg)
    if plan != read(folder / "manifest.json") or plan != read(cfg / "branches.json"):
        raise ValueError("Different input protocol")
    ctx = plan["context"]
    policies = dict(
        C=Selector(),
        T=Selector("threshold", threshold=5),
        S=ShortCost(
            table=read(cfg / "cost.json"), margin_ms=read(cfg / "selection.json")["margin_ms"]
        ),
    )
    exposures = Counter()
    perf, gaps, bounds, proofs, runs = [], [], [], [], {}
    signatures = {}
    for ident, s, w, rows, settings in groups(folder):
        arm, seed, name = s["arm"], s["seed"], s["profile"]
        if (
            ident != f"{name}-{arm}-{seed}"
            or s["rate"] != RATE
            or (arm == "S" and s["table_sha256"] != ctx["table"])
        ):
            raise ValueError("Unexpected group or cost table")
        check_service(arm, settings, cfg, GPU_BYTES, l1_gib=L1)
        proof = replay.reconstruct(folder / ident, s, w, rows, settings)
        signature = (proof["input_output_sha256"], proof["warm_input_output_sha256"])
        if signatures.setdefault((name, seed), signature) != signature:
            raise ValueError("Warm or timed outputs differ across arms")
        proofs.append(dict(group=ident, **proof))
        obs = observe(s, w, rows, settings, ctx["slo"], policies[arm])
        service = summary_row([obs], RATE, seed, quantiles=linear_quantiles)
        perf.append(dict(profile=name, **service))
        for r in rows:
            for job in r["jobs"]:
                first = job["plans"][0]
                if first["disk"]:
                    x = tuple(first[k] for k in ("searched", "memory", "full", "disk", "action"))
                    exposures[(name, seed, arm, *x)] += 1
        start = w["first_ns"]
        runs[arm] = ({r["key"]: r for r in rows}, start, w["last_ns"] - start)
        if len(runs) == 3:
            paired = continuity.match_runs(runs, ctx["slo"])
            durations = {a: v[2] for a, v in runs.items()}
            gaps.extend(dict(profile=name, **r) for r in continuity.summarize(seed, paired))
            bounds.extend(
                dict(profile=name, **r) for r in continuity.guard_bounds(seed, paired, durations)
            )
            runs.clear()
    if runs or len(perf) != len(plan["groups"]):
        raise ValueError("Incomplete comparisons")
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in [
        ("service", perf),
        ("gaps", gaps),
        ("bounds", bounds),
        ("proofs", proofs),
    ]:
        write_csv(out / (filename + ".csv"), data)
    columns = ("profile", "seed", "arm", "searched", "memory", "full", "disk", "action")
    # An empty set of opportunities is itself an admissible result.
    states = [dict(zip(columns, x, strict=True), n=n) for x, n in sorted(exposures.items())]
    if states:
        write_csv(out / "offers.csv", states)
    else:
        (out / "offers.csv").write_text(",".join(columns) + ",n\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--report", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.freeze:
        frozen_write(args.cfg / "branches.json", design(args.cfg))
    elif args.out:
        analyze(args.report, args.cfg, args.out)
    else:
        parser.error("Use --out with --report")
