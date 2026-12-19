"""Freeze and audit paired decode probes from a finished run or verbose flat export."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.decode_probe import LIMITS, TOKENS, TRIGGER, WIDTH, design, reconstruct
from ops.audit import job_check, verify_bundle
from ops.batch import dump, read, spec_id
from ops.bundle import verified_groups
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.stats import write_csv

STAGES = ("smoke", "grid")
CELL = ("budget", "blocks", "observers")
COUNTS = tuple(f"{phase}_over_{limit}ms" for phase in ("pre", "post") for limit in LIMITS)
OBSERVER_FIELDS = (
    "pre_peak_ms",
    "post_peak_ms",
    "peak_change_ms",
    "pre_total_ms",
    "post_total_ms",
    "total_change_ms",
    *COUNTS,
)
FIELDS = ("ttft_ms", "read_bytes", *OBSERVER_FIELDS)
CONTRASTS = ("C", "D", "D_minus_C")
MEASURES = tuple(f"{name}_{field}" for name in CONTRASTS for field in FIELDS)
ALL_TTFT = {f"{name}_all_ttft_ms": f"{name}_ttft_ms" for name in CONTRASTS}
PER_STREAM = {
    f"{name}_per_stream_{field}": f"{name}_{field}"
    for name in CONTRASTS
    for field in OBSERVER_FIELDS
}
REQUIRED = {"design.json", "inputs.jsonl", "requests.jsonl", "mp.jsonl", "stack.json", "ready.json"}


def deployments(stage):
    if stage == "smoke":
        return [design(a, 122327, 2048, [4, 16], [0, 1, 4], 1, 1) for a in "CD"]
    if stage != "grid":
        raise ValueError("Unknown probe stage")
    result = []
    budgets = [2048, 512, 1024, 4096]
    for i, seed in enumerate((126127, 130021)):
        for j, budget in enumerate(budgets if i == 0 else budgets[::-1]):
            blocks = [2, 3, 4, 5, 6, 8, 16] if budget == 2048 else [4, 16]
            counts = [0, 1, 4] if budget == 2048 else [1]
            for arm in "CD" if j % 2 == 0 else "DC":
                result.append(design(arm, seed, budget, blocks, counts, 2, 1))
    return result


def manifest(stage):
    context = dict(
        experiment="decode-probe-v1",
        stage=stage,
        question="Does the relative cost of a forced full load vs recompute depend on concurrent observers?",
        arms={"C": "full", "D": "memory"},
        cache="cold GPU, no L1, full L2; one 256-token block is 14 MiB",
        target="256 * blocks + 32 input tokens, 1 output",
        observer_tokens=TOKENS,
        barrier_token=TRIGGER,
        window=WIDTH,
        thresholds_ms=list(LIMITS),
        pairing="Same seed, repeat, blocks and observer count across arms and shared budget cells. Match every input and output including warmups.",
        window_origin="Most recent event per observer at target dispatch. The spanning interval is post.",
        eligible="Both arms require every observer unmerged with equal complete windows and target first token by post window end. Idle pairs have no observer metrics.",
        within_trial="Worst peak and worst per-observer peak change. Sum counts and interval durations across observers.",
        aggregation="Median of eligible paired D minus C differences per seed, then median of seed medians only if each seed contributes. Retain all attempts and exclusions.",
        limitation="Exploratory client timing. No kernel attribution, production rollout or SLO selection.",
    )
    groups = []
    for d in deployments(stage):
        groups.append(
            dict(
                id=f"{d['arm']}-{d['seed']}-{d['budget']}",
                argv=[
                    "-m",
                    "benchmark.decode_probe",
                    "--arm",
                    d["arm"],
                    "--seed",
                    str(d["seed"]),
                    "--budget",
                    str(d["budget"]),
                    "--blocks",
                    *map(str, d["blocks"]),
                    "--observers",
                    *map(str, d["observers"]),
                    "--repeats",
                    str(d["repeats"]),
                    "--warm",
                    str(d["warm"]),
                ],
                samples=len(d["blocks"]) * len(d["observers"]) * d["repeats"],
                retries=0,
                stall_s=1080,
                timeout_s=2100,
            )
        )
    return dict(context=context, min_free_gib=24, groups=groups)


def freeze(cfg):
    cfg.mkdir(exist_ok=True, parents=True)
    for stage in STAGES:
        frozen_write(cfg / f"decode-{stage}.json", manifest(stage))


def verified_folders(job, spec):
    if (job / "runner.exit").exists():
        yield from verified_groups(job)
        return
    files = verify_bundle(job.parent)
    job_check(job, files, require_raw=True)
    for item in spec["groups"]:
        base = job / item["id"]
        yield item, base, read(base / "complete.json")


def collect(job, cfg):
    spec = read(job / "manifest.json")
    stage = spec["context"]["stage"]
    if spec != manifest(stage) or spec != read(cfg / f"decode-{stage}.json"):
        raise ValueError("Changed decode probe protocol")
    actual = {}
    identities = {}
    versions = set()
    for (item, base, receipt), d in zip(
        verified_folders(job, spec), deployments(stage), strict=True
    ):
        meta = read(base / "spec.json")
        code = meta["code"]
        signature = spec_id(dict(code=code, item=item, context=spec["context"]))
        versions.add(code)
        if (
            not re.fullmatch("[0-9a-f]{64}", code)
            or meta["item"] != item
            or meta["context"] != spec["context"]
            or meta["signature"] != signature
            or receipt["signature"] != signature
            or not REQUIRED.issubset(receipt["hashes"])
            or read(base / "design.json") != d
            or read(base / "stack.json")["cfg"]["gpu"] != 0
        ):
            raise ValueError(f"Inconsistent receipt, design or environment at {base}")
        rows = reconstruct(base, include_warm=True)
        kept = [r for r in rows if r["rep"] >= 0]
        if (
            len(kept) != item["samples"]
            or kept != read_jsonl(base / "samples.jsonl")
            or read(base / "result.json")["usable"] != sum(r["usable"] for r in kept)
        ):
            raise ValueError(f"Samples do not match reconstructed evidence at {base}")
        for row in rows:
            doc = row["doc"]
            if identities.setdefault(doc, row["identity"]) != row["identity"]:
                raise ValueError(
                    f"Prompt, request ID or generated token mismatch at {base.name}/{doc}"
                )
            if row["rep"] >= 0:
                key = (row["budget"], doc, row["arm"])
                if key in actual:
                    raise ValueError(f"Duplicate measurement {key}")
                actual[key] = row
    if len(versions) != 1:
        raise ValueError("Mix of deployment source snapshots")
    return stage, versions.pop(), actual


def measures(r):
    """Observer-free controls have real TTFT but no invented pause statistics."""
    result = dict(ttft_ms=r["ttft_ms"], read_bytes=r["read_bytes"])
    for field in OBSERVER_FIELDS:
        reduce = max if "peak" in field else sum
        result[field] = (
            reduce(p[field] for p in r["probes"]) if r["probes"] and r["usable"] else None
        )
    return result


def paired_observers(c, d, trial):
    """Keep every slot, including exclusions. Target metrics belong to the trial alone."""
    result = []
    for slot, (a, b) in enumerate(zip(c["probes"], d["probes"], strict=True)):
        if a["id"] != b["id"]:
            raise ValueError("Observer IDs differ at the same slot")
        row = {k: trial[k] for k in ("seed", "doc", "rep", *CELL)}
        row.update(observer=slot, id=a["id"], pair_usable=trial["usable"])
        for name, probe in (("C", a), ("D", b)):
            for field in ("status", "inside_window", *OBSERVER_FIELDS):
                row[f"{name}_{field}"] = probe[field]
        for field in OBSERVER_FIELDS:
            row[f"D_minus_C_{field}"] = b[field] - a[field] if trial["usable"] else None
        result.append(row)
    return result


def paired(c, d, *, observer_pairs=None):
    columns = ("seed", "doc", "rep", *CELL)
    if (
        c["arm"] != "C"
        or d["arm"] != "D"
        or c["identity"] != d["identity"]
        or any(c[k] != d[k] for k in columns)
        or any(r["observers"] != len(r["probes"]) for r in (c, d))
    ):
        raise ValueError("Unpaired probe samples")
    row = {k: c[k] for k in columns}
    row["usable"] = c["usable"] and d["usable"]
    for r in (c, d):
        arm = r["arm"]
        for field in ("usable", "overlap", "active_observers", "merged", "action", "delay_ms"):
            row[f"{arm}_{field}"] = r[field]
        row[f"{arm}_outside_window"] = sum(p["inside_window"] is False for p in r["probes"])
        row[f"{arm}_short_window"] = sum(p["status"] == "short_window" for p in r["probes"])
        row.update({f"{arm}_{k}": v for k, v in measures(r).items()})
    for field in FIELDS:
        a, b = row[f"C_{field}"], row[f"D_{field}"]
        row[f"D_minus_C_{field}"] = b - a if a is not None and b is not None else None
    streams = paired_observers(c, d, row)
    if observer_pairs is not None:
        observer_pairs.extend(streams)
    # Take the mean of matched slots within a trial before aggregating by seed.
    # Each trial contributes once, regardless of how many observers it contains.
    for key, source in PER_STREAM.items():
        row[key] = fmean(p[source] for p in streams) if streams and row["usable"] else None
    return row


def aggregate(pairs):
    """Keep the seed as the unit of replication, even with variable missingness."""
    groups = defaultdict(list)
    for r in pairs:
        key = tuple(r[k] for k in (*CELL, "seed"))
        groups[key].append(r)
    seeds = []
    by_cell = defaultdict(list)
    for key, rows in sorted(groups.items()):
        selected = [r for r in rows if r["usable"]]
        result = dict(zip((*CELL, "seed"), key, strict=True), pairs=len(rows), usable=len(selected))
        for k in (*MEASURES, *PER_STREAM):
            result[k] = (
                median(r[k] for r in selected) if selected and selected[0][k] is not None else None
            )
        # A slow target can miss the window. Preserve its TTFT in a separate estimate.
        for k, source in ALL_TTFT.items():
            result[k] = median(r[source] for r in rows)
        result["excluded"] = len(rows) - len(selected)
        result["exclusion_rate"] = result["excluded"] / len(rows)
        seeds.append(result)
        by_cell[key[:-1]].append(result)
    cells = []
    for key, rows in sorted(by_cell.items()):
        result = dict(
            zip(CELL, key, strict=True),
            pairs=sum(r["pairs"] for r in rows),
            usable=sum(r["usable"] for r in rows),
            seeds=len(rows),
            contributing_seeds=sum(r["usable"] > 0 for r in rows),
        )
        for k in (*MEASURES, *PER_STREAM, *ALL_TTFT):
            result[k] = median(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
        result["excluded"] = result["pairs"] - result["usable"]
        result["exclusion_rate"] = result["excluded"] / result["pairs"]
        cells.append(result)
    return seeds, cells


def evaluate(job, cfg, out):
    stage, code, rows = collect(job, cfg)
    pairs = []
    observers = []
    observer_pairs = []
    for budget, doc in sorted({(b, d) for b, d, _ in rows}):
        if not all((budget, doc, arm) in rows for arm in ("C", "D")):
            raise ValueError(f"Missing paired arm at {doc}")
        c, d = rows[budget, doc, "C"], rows[budget, doc, "D"]
        pair = paired(c, d, observer_pairs=observer_pairs)
        pairs.append(pair)
        for r in (c, d):
            meta = {k: r[k] for k in ("seed", "doc", "rep", "arm", *CELL, "usable", "ttft_ms")}
            for i, p in enumerate(r["probes"]):
                observers.append(dict(**meta, observer=i, pair_usable=pair["usable"], **p))
    per_seed, grid = aggregate(pairs)
    excluded = sum(not r["usable"] for r in pairs)
    observed = [r for r in pairs if r["observers"]]
    excluded_observed = sum(not r["usable"] for r in observed)
    summary = dict(
        stage=stage,
        code=code,
        deployments=len(deployments(stage)),
        cells=len(grid),
        paired_trials=len(pairs),
        usable_pairs=sum(r["usable"] for r in pairs),
        control_pairs=sum(r["observers"] == 0 for r in pairs),
        merged_pairs=sum(r["C_merged"] or r["D_merged"] for r in pairs),
        incomplete_overlap_pairs=sum(not (r["C_overlap"] and r["D_overlap"]) for r in pairs),
        observer_streams=len(observers),
        excluded_pairs=excluded,
        exclusion_rate=excluded / len(pairs),
        observer_trials=len(observed),
        excluded_observer_trials=excluded_observed,
        observer_exclusion_rate=excluded_observed / len(observed) if observed else None,
        paired_streams=len(observer_pairs),
        protocol=manifest(stage)["context"],
    )
    if out.resolve().is_relative_to(job.resolve()):
        raise ValueError("Keep analysis separate from the measured batch")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "paired.csv", pairs)
    write_csv(out / "observers.csv", observers)
    write_csv(out / "paired_observers.csv", observer_pairs)
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "grid.csv", grid)
    dump(out / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("freeze")
    generate.add_argument("--cfg", type=Path, default=Path("configs"))
    report = sub.add_parser("report")
    report.add_argument("job", type=Path)
    report.add_argument("--cfg", type=Path, default=Path("configs"))
    report.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "freeze":
        freeze(args.cfg)
    else:
        summary = evaluate(args.job, args.cfg, args.out)
        print(
            "Reconstructed",
            summary["paired_trials"],
            "paired trials,",
            summary["usable_pairs"],
            "usable",
        )


if __name__ == "__main__":
    main()
