"""Matched scheduler token budgets for C and T on fresh boundary workloads."""

import argparse
import re
from pathlib import Path

from benchmark.mixed import config
from benchmark.workload import BOUNDARY, STEM
from ops.batch import digest, read, spec_id
from ops.bundle import group_data
from policy.core import Selector
from profiling import continuity, replay
from profiling.branches import L1, RATE, N, linear_quantiles
from profiling.calibrate import frozen_write
from profiling.protocol import GPU_BYTES, groups, item, manifest
from profiling.stats import write_csv
from profiling.study import check_service, observe, summary_row

SEEDS = (172943, 174103)
ORDER = (("C", 2048), ("T", 2048), ("T", 512), ("C", 512))
PROFILE = "boundary"
PLAN = "budget-trial.json"


def deployments():
    for i, seed in enumerate(SEEDS):
        for arm, budget in ORDER if i == 0 else reversed(ORDER):
            yield seed, arm, budget


def design(cfg):
    protocol = read(cfg / "confirm-protocol.json")
    if protocol["threshold"] != 5 or protocol["short_limit"] != 4:
        raise ValueError("Unexpected confirmation settings")
    runs = []
    for seed, arm, budget in deployments():
        job = item(arm, seed, N, rate=RATE, l1_gib=L1)
        job["id"] = f"{PROFILE}-{arm}-{seed}-b{budget}"
        job["argv"].extend(
            ["--profile", PROFILE, "--progress-mode", "worker", "--batch-tokens", str(budget)]
        )
        runs.append(job)
    return manifest(
        cfg,
        "Matched batch token budgets on independent boundary workloads",
        runs,
        dict(
            experiment="budget-trial-v1",
            workload="boundary-v1",
            profile=PROFILE,
            l1_gib=L1,
            stem_tokens=STEM,
            lengths_in_blocks=list(BOUNDARY),
            slo=protocol["slo"],
            limits_ms=list(continuity.LIMITS),
            threshold=protocol["threshold"],
            source=digest(cfg / "confirm-protocol.json"),
            pairing="Match the entire warm and timed trajectory and outputs within each seed.",
            reporting=(
                "Per deployment, retain all timed answers and the full client window. "
                "Bound each extra maximum-gap guard by failing or passing merged answers "
                "that already met the original TTFT and TPOT limits."
            ),
        ),
    )


def check_launch(stack, cfg, arm, budget):
    """Verify the recorded command against the recipe, allowing a remote executable path."""
    settings = stack["cfg"]
    check_service(arm, settings, cfg, GPU_BYTES, l1_gib=L1, batch_tokens=budget)
    expected = config(arm, GPU_BYTES, L1, False, cfg, batch_tokens=budget)
    argv = stack["vllm"]
    if (
        len(argv) < 3
        or Path(argv[0]).name != "vllm"
        or not argv[2]
        or argv[1:] != expected.vllm(argv[2])[1:]
        or argv.count("--max-num-batched-tokens") != 1
        or argv[argv.index("--max-num-batched-tokens") + 1] != str(budget)
    ):
        raise ValueError("Unexpected vLLM launch arguments or batch token budget")


def answer_bounds(rows, window, slo):
    """Count one longest interval per answer. Missing intervals only affect original passes."""
    start, end = window["first_ns"], window["last_ns"]
    elapsed = (end - start) / 1e9
    if elapsed <= 0 or elapsed != window["elapsed_s"] or end != max(r["end_ns"] for r in rows):
        raise ValueError("Incorrect client window for goodput")
    answers = [continuity.measure(r, start, slo) for r in rows]
    good = [a for a in answers if a.good]
    known = [a.gap_ns for a in good if a.gap_ns is not None]
    unknown = len(good) - len(known)
    merged = sum(a.gap_ns is None for a in answers)
    for limit in continuity.LIMITS:
        lower = sum(gap <= limit * continuity.MS for gap in known)
        upper = lower + unknown
        yield dict(
            ttft_limit_ms=slo["ttft_ms"],
            tpot_limit_ms=slo["tpot_ms"],
            limit_ms=limit,
            n=len(answers),
            elapsed_s=elapsed,
            merged=merged,
            good=len(good),
            goodput=len(good) / elapsed,
            unknown=unknown,
            good_lo=lower,
            good_hi=upper,
            goodput_lo=lower / elapsed,
            goodput_hi=upper / elapsed,
        )


def analyze(folder, cfg, out):
    return panel(folder, cfg, out, design(cfg), PLAN, deployments(), PROFILE)


def panel(folder, cfg, out, plan, filename, order, profile):
    if plan != read(folder / "manifest.json") or plan != read(cfg / filename):
        raise ValueError("Unexpected budget trial protocol")
    slo = plan["context"]["slo"]
    policies = {"C": Selector(), "T": Selector("threshold", threshold=plan["context"]["threshold"])}
    services, bounds, proofs = [], [], []
    observations = {"C": [], "T": []}
    signatures, environments = {}, set()
    for job, deployment, data in zip(plan["groups"], order, groups(folder), strict=True):
        seed, arm, budget = deployment
        ident, s, w, rows, settings = data
        if (
            ident != job["id"]
            or type(s.get("batch_tokens")) is not int
            or (s["seed"], s["arm"], s["batch_tokens"]) != deployment
            or s["profile"] != profile
            or s["rate"] != RATE
            or s["concurrency"] is not None
            or len(rows) != N
        ):
            raise ValueError(f"Unexpected budget trial group {ident}")
        base = folder / ident
        work = group_data(base, read(base / "complete.json"))
        stack = read(work / "stack.json")
        code = read(work / "spec.json")["code"]
        check_launch(stack, cfg, arm, budget)
        environments.add((code, stack["vllm"][2], s["kv_tokens"]))
        if not re.fullmatch("[0-9a-f]{64}", code) or len(environments) != 1:
            raise ValueError("Source, model path or KV capacity changed across deployments")
        proof = replay.reconstruct(base, s, w, rows, settings)
        # groups() reconstructs offsets and verifies the full trajectory digest.
        signature = (
            s["trajectory"],
            proof["warm_input_output_sha256"],
            proof["input_output_sha256"],
        )
        if signatures.setdefault(seed, signature) != signature:
            raise ValueError(f"Trajectory, warm or timed tokens differ for seed {seed}")
        meta = dict(group=ident, profile=profile, batch_tokens=budget)
        proofs.append(
            dict(
                **meta,
                code=code,
                trajectory=s["trajectory"],
                vllm_argv_sha256=spec_id(stack["vllm"]),
                **proof,
            )
        )
        obs = observe(s, w, rows, settings, slo, policies[arm])
        observations[arm].append(obs)
        service = summary_row([obs], RATE, seed, quantiles=linear_quantiles)
        services.append(dict(**meta, **service))
        for row in answer_bounds(rows, w, slo):
            if any(row[k] != service[k] for k in ("n", "merged", "good", "elapsed_s")):
                raise ValueError("Service and per-answer denominators disagree")
            bounds.append(dict(**meta, seed=seed, arm=arm, **row))
    if out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep the report separate from measured evidence")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "service.csv", services)
    write_csv(out / "bounds.csv", bounds)
    write_csv(out / "proofs.csv", proofs)
    return observations, bounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--report", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.freeze:
        frozen_write(args.cfg / PLAN, design(args.cfg))
    elif args.out:
        analyze(args.report, args.cfg, args.out)
    else:
        parser.error("Use --out with --report")
