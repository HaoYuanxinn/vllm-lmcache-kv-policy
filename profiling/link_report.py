"""Rejoin kernel rows to private worker launch batches and verify input identities."""

from pathlib import Path

from benchmark.decode_probe import design as replay_design
from benchmark.linked import reconstruct
from ops.batch import read, spec_id
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.probe_report import verified_folders
from profiling.stats import write_csv

SMOKE = "link-smoke"
GRID = "link-grid"


def deployments(stage):
    if stage == SMOKE:
        yield 245039, 4, "D", 512
        return
    if stage != GRID:
        raise ValueError("Not a linked launch study")
    for i, seed in enumerate((247031, 249017)):
        for blocks in (4, 16) if i == 0 else (16, 4):
            sequence = [("C", 2048), ("D", 2048), ("D", 512), ("C", 512)]
            for arm, budget in sequence if i == 0 else reversed(sequence):
                yield seed, blocks, arm, budget


def design(cfg, stage):
    ctx = read(cfg / "train.json")["context"]
    ctx.update(
        experiment="tagged-execution-v1",
        phase=stage,
        kv_bytes=4 << 30,
        l1_gib=8,
        eager=False,
        question="Which GPU kernels were submitted from a worker call containing the target?",
        attribution=(
            "Match the ordered token assignment, NVTX label, process and host thread. "
            "Match a runtime launch contained by that range to each kernel by process and "
            "correlation ID. Allow a single graph launch to have many kernels. No assignment "
            "for calls outside marked execute_model. Never split a shared batch across requests."
        ),
        reporting=(
            "Use union time within a worker batch and across target batches. Bound peak "
            "overlap by clock uncertainty. Keep missing client intervals and attempts. "
            "Diagnostic launches are intentionally excluded from service timing."
        ),
    )
    groups = [
        dict(
            id=f"{arm}-{seed}-n{n}-b{b}",
            samples=1,
            retries=0,
            stall_s=1750,
            timeout_s=1900,
            argv=[
                "-m",
                "benchmark.linked",
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--blocks",
                str(n),
                "--budget",
                str(b),
            ],
        )
        for seed, n, arm, b in deployments(stage)
    ]
    return dict(context=ctx, groups=groups, min_free_gib=65)


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if plan != read(directory / "manifest.json") or plan != read(cfg / (stage + ".json")):
        raise ValueError("Different linked diagnostic")
    identities = {}
    versions = set()
    summary, steps = [], []
    for dep, (item, work, _) in zip(
        deployments(stage), verified_folders(directory, plan), strict=True
    ):
        seed, n, arm, b = dep
        code = read(work / "spec.json")["code"]
        profiler = read(work / "observer.json")["nsys"]
        versions.add((code, profiler))
        if (
            item["id"] != f"{arm}-{seed}-n{n}-b{b}"
            or len(versions) != 1
            or read(work / "design.json") != replay_design(arm, seed, b, [n], [1], 1, 0)
        ):
            raise ValueError("Changed observer or study layout")
        sample, data = reconstruct(work)
        if read_jsonl(work / "samples.jsonl") != [sample]:
            raise ValueError("Rebuilt diagnostic differs")
        signature = spec_id(read(work / "diagnostic.json")["identity"])
        if identities.setdefault((seed, n), signature) != signature:
            raise ValueError("Different input or output token sequences")
        summary.append(dict(group=item["id"], seed=seed, identity=signature, **sample))
        steps.extend(dict(group=item["id"], **r) for r in data)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "batches.csv", steps)


if __name__ == "__main__":
    cfg = Path("configs")
    for name in (SMOKE, GRID):
        frozen_write(cfg / (name + ".json"), design(cfg, name))
