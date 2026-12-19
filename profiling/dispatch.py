"""Separate client progress writes from inference in an independent primary-load sensitivity."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from ops.batch import digest, dump, read, spec_id
from ops.bundle import group_data
from profiling.calibrate import frozen_write, selectors
from profiling.evidence import read_jsonl
from profiling.protocol import GPU_BYTES, SEEDS, N, groups
from profiling.stats import quantile, write_csv
from profiling.study import (
    agreement,
    assess,
    check_service,
    observe,
    paired_intervals,
    summary_row,
)
from profiling.study import (
    inspect as inspect_main,
)

ARMS = "CFG"
LATE_MS = 50


def design(cfg):
    original = read(cfg / "main80.json")
    plan = read(cfg / "protocol.json")
    if original["context"]["protocol"] != digest(cfg / "protocol.json"):
        raise ValueError("Unexpected reference protocol")
    if plan["seeds"] != list(SEEDS) or plan["n_per_seed"] != N:
        raise ValueError("Changed reference trajectories")
    return dict(
        schema=1,
        context="follow-up after high send lag in primary C and E",
        fixed_load=80,
        arms=list(ARMS),
        main_sha256=digest(cfg / "main80.json"),
        primary=plan["primary"],
        bootstrap=plan["paired_bootstrap"],
        ordered_completion_period=25,
        late_ms=LATE_MS,
        inline_control=dict(arm="C", seed=SEEDS[0]),
        timing="submit before writing. Span includes durable progress update and logging.",
        effect="Inspect >50 ms late sends. Repeat the original joint test on all worker arms.",
        limitation="Same prompts, later run. One inline timing diagnostic, no new independent seeds.",
    )


def workload(cfg, settings):
    original = read(cfg / "main80.json")
    jobs = []
    for g in original["groups"]:
        arm = g["id"].split("-")[0]
        if arm not in ARMS:
            continue
        if g["id"] == "C-" + str(settings["inline_control"]["seed"]):
            jobs.append(
                dict(g, id="inline-" + g["id"], argv=g["argv"] + ["--progress-mode", "inline"])
            )
        jobs.append(dict(g, argv=g["argv"] + ["--progress-mode", "worker"]))
    original["groups"] = jobs
    original["context"].update(
        phase="separate client progress writer with one timed inline control",
        dispatch=digest(cfg / "dispatch-protocol.json"),
    )
    return original


def freeze(cfg):
    settings = design(cfg)
    frozen_write(cfg / "dispatch-protocol.json", settings)
    frozen_write(cfg / "dispatch.json", workload(cfg, settings))


def cadence(rows):
    """No duration inferred: only the number complete when each request was due."""
    ends = sorted(r["end_ns"] for r in rows)
    flags, late = [], []
    for r in rows:
        index = bisect_right(ends, r["scheduled_ns"])
        flags.append(0 < index < len(rows) and index % 25 == 0)
        late.append(r["late_ms"] > LATE_MS)
    return dict(
        n=len(rows),
        due_after_multiple=sum(flags),
        lag_over_50_ms=sum(late),
        lag_over_50_ms_after_multiple=sum(a and b for a, b in zip(flags, late, strict=True)),
        lag_over_50_ms_elsewhere=sum(a and not b for a, b in zip(late, flags, strict=True)),
        max_lag_ms=max(r["late_ms"] for r in rows),
        p99_lag_ms=quantile([r["late_ms"] for r in rows], 0.99),
    )


def cadence_report(folders, out):
    checks = []
    for folder in folders:
        manifest = read(folder / "manifest.json")
        for group in manifest["groups"]:
            base = folder / group["id"]
            p = base / "samples.jsonl"
            if digest(p) != read(base / "complete.json")["hashes"]["samples.jsonl"]:
                raise ValueError("Changed sample file")
            rows = read_jsonl(p)
            data = read(base / "result.json")
            if not data["rate"] or len(rows) != group["samples"]:
                raise ValueError("Missing open-loop data")
            checks.append(
                dict(
                    job=folder.name,
                    group=group["id"],
                    arm=data["arm"],
                    seed=data["seed"],
                    **cadence(rows),
                )
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, checks)
    return checks


def check_spans(rows, window, timing, mode):
    spans = timing["spans"]
    if timing["mode"] != mode or mode not in {"inline", "worker"} or not spans:
        raise ValueError("Wrong progress execution mode")
    if [s["completed"] for s in spans] != list(range(25, len(rows) + 1, 25)):
        raise ValueError("Expected one span per 25 completions")
    ends = sorted(r["end_ns"] for r in rows)
    last = window["first_ns"]
    detail = []
    for s in spans:
        n = s["completed"]
        a, b, issued = s["start_ns"], s["end_ns"], s["submitted_ns"]
        if (
            not last <= a <= b <= window["drained_ns"]
            or not ends[n - 1] <= issued <= a
            or n < len(rows)
            and issued >= ends[n]
        ):
            raise ValueError("Impossible progress timeline")
        last = b
        due = [r for r in rows if a <= r["scheduled_ns"] < b]
        sent = sum(a <= r["sent_ns"] < b for r in rows)
        finished = sum(a <= t < b for t in ends)
        if mode == "inline" and (sent or finished):
            raise ValueError("Client process advanced inside a synchronous update")
        detail.append(
            dict(
                checkpoint=n,
                duration_ms=(b - a) / 1e6,
                queue_ms=(a - issued) / 1e6,
                due=len(due),
                late_over_50_ms_due=sum(r["late_ms"] > LATE_MS for r in due),
                issued_within=sent,
                finished_within=finished,
            )
        )
    elapsed = [d["duration_ms"] for d in detail]
    return detail, dict(
        progress_writes=len(detail),
        update_ms_p50=quantile(elapsed, 0.50),
        update_ms_p95=quantile(elapsed, 0.95),
        update_ms_max=max(elapsed),
        update_ms_total=sum(elapsed),
        lag_over_50_ms_due_within=sum(r["late_over_50_ms_due"] for r in detail),
        sends_during_updates=sum(r["issued_within"] for r in detail),
        responses_during_updates=sum(r["finished_within"] for r in detail),
    )


def inspect(folder, cfg):
    settings = read(cfg / "dispatch-protocol.json")
    manifest = read(folder / "manifest.json")
    if (
        settings != design(cfg)
        or manifest != workload(cfg, settings)
        or manifest != read(cfg / "dispatch.json")
    ):
        raise ValueError("Changed progress run")
    protocol = read(cfg / "protocol.json")
    table, selection = read(cfg / "cost.json"), read(cfg / "selection.json")
    if (
        digest(cfg / "cost.json") != protocol["table"]
        or digest(cfg / "selection.json") != protocol["selection"]
    ):
        raise ValueError("Changed frozen policy")
    policies = selectors(selection, table)
    refs, proof, arms = {}, {}, defaultdict(list)
    timing, checkpoints = [], []
    for ident, result, window, rows, service in groups(folder):
        arm, seed = result["arm"], result["seed"]
        inline = ident.startswith("inline-")
        key = "inline" if inline else arm
        mode = "inline" if inline else "worker"
        check_service(arm, service, cfg, GPU_BYTES)
        if (
            arm not in ARMS
            or ident != ("inline-" if inline else "") + f"{arm}-{seed}"
            or result["rate"] != protocol["rates"]["80"]
            or arm == "F"
            and result["table_sha256"] != protocol["table"]
            or result["kv_tokens"] < 9216
        ):
            raise ValueError("Changed settings")
        refs[seed] = agreement(refs.get(seed), rows)
        sig = dict(
            n=len(rows),
            tokens=sum(r["output_n"] for r in rows),
            trajectory=result["trajectory"],
            agreement_sha256=spec_id(refs[seed]),
        )
        if proof.setdefault(str(seed), sig) != sig:
            raise ValueError("Dispatch pairing mismatch")
        base = folder / ident
        receipt = read(base / "complete.json")
        work = group_data(base, receipt)
        spans = work / "progress_spans.json"
        if digest(spans) != receipt["hashes"][spans.name]:
            raise ValueError("Changed progress evidence")
        raw, audit = check_spans(rows, window, read(spans), mode)
        labels = dict(group=ident, arm=arm, seed=seed, mode=mode)
        timing.append(dict(**labels, **cadence(rows), **audit))
        checkpoints.extend(dict(**labels, **r) for r in raw)
        arms[key].append(observe(result, window, rows, service, protocol["slo"], policies[arm]))
    for key in [*ARMS, "inline"]:
        if [o.seed for o in arms[key]] != list(SEEDS[:1] if key == "inline" else SEEDS):
            raise ValueError("Unexpected arms or seeds")
    if len({o.capacity for group in arms.values() for o in group}) != 1:
        raise ValueError("GPU cache capacity changed between arms")
    return arms, dict(seeds=proof, observations=timing, updates=checkpoints)


def render(main, folder, cfg, out):
    protocol = read(cfg / "protocol.json")
    load, previous, main_proof = inspect_main(main, protocol, cfg)
    arms, report = inspect(folder, cfg)
    if load != 80 or main_proof != report["seeds"]:
        raise ValueError("Different trajectory or output from original 80% workload")
    inline = arms.pop("inline")
    metrics, matched = [], []
    for k in ARMS:
        orig = summary_row(previous[k], 80, "pooled")
        repeat = summary_row(arms[k], 80, "pooled")
        if orig["kv_capacity"] != repeat["kv_capacity"]:
            raise ValueError("Budget changed relative to original run")
        metrics.append(repeat)
        for stage, vals in (("original", orig), ("worker", repeat)):
            matched.append(dict(run=stage, **vals))
    diffs = [dict(load=80, **v) for v in paired_intervals(arms, protocol["paired_bootstrap"])]
    verdict = assess(metrics, diffs, protocol)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", matched)
    write_csv(
        out / "per_seed.csv",
        [
            dict(
                mode="inline" if obs is inline[0] else "worker", **summary_row([obs], 80, obs.seed)
            )
            for obs in [*inline, *(o for k in ARMS for o in arms[k])]
        ],
    )
    write_csv(out / "progress.csv", report["observations"])
    write_csv(out / "checkpoints.csv", report["updates"])
    write_csv(out / "paired.csv", diffs)
    dump(out / "agreement.json", report["seeds"])
    dump(out / "verdict.json", verdict)
    return verdict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--cadence", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("folders", nargs="*", type=Path)
    args = p.parse_args()
    if args.freeze:
        freeze(args.config_dir)
    elif args.cadence and args.folders and args.out:
        result = cadence_report(args.folders, args.out)
        print("Analyzed", len(result), "deployments")
    elif len(args.folders) == 2 and args.out:
        print(render(*args.folders, args.config_dir, args.out))
    else:
        p.error("Choose --freeze, --cadence or original and follow-up folders with --out")
