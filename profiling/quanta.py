"""Audit the change of scheduling step count across the uncached-suffix boundary."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.prompts import CHUNK, KV_BYTES
from benchmark.quanta import BUDGETS, GRID, REPEATS, SEEDS, SMOKE, WARM, grid, reconstruct
from ops.batch import digest, dump, read, spec_id
from policy.core import Features
from policy.steps import predicted_extra_steps, vote
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.probe_report import verified_folders
from profiling.stats import write_csv


def deployments(stage):
    keys = [("C", 512), ("D", 512), ("C", 768), ("D", 768)]
    orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
    for i, seed in enumerate(SEEDS[stage]):
        for k in orders[i]:
            yield seed, *keys[k]


def design(cfg, stage):
    ctx = read(cfg / "train.json")["context"]
    if read(cfg / "selection.json")["threshold"] != 2:
        raise ValueError("Original E changed")
    ctx.update(
        experiment="quantum-v1",
        phase=stage,
        kv_bytes=4 << 30,
        l1_gib=4,
        eager=False,
        source=digest(cfg / "gap-fit.json"),
        selection=digest(cfg / "selection.json"),
        budgets=list(BUDGETS),
        warm=[list(k) for k in WARM],
        repeats=REPEATS[stage],
        layouts=[list(k) for k in grid(stage)],
        seeds=list(SEEDS[stage]),
        target="One output. Cold GPU, all n eligible cells on disk and a variable nonempty uncached suffix.",
        question=(
            "Does exactly one extra 256-token block hurt when it adds a prefill call? "
            "Move the budget and vary the suffix independently of the cached prefix."
        ),
        rule=(
            "V predicts a spill iff floor((searched-memory)/slots) exceeds floor((searched-full)/slots). "
            "Slots=budget/256. Keep full for spills, bridges and more than four extra cells. "
            "No exact remainder or observed schedule used at decision time."
        ),
        reporting=(
            "Preserve every cell, including prediction errors. Compare live forced C,D, then replay "
            "E=2,T=5 and V on the same pairs. Primary domain: 512 budget with one or two extra "
            "blocks, balanced across all suffix lengths. Report separate median gains and per-seed "
            "means. For follow-up require exact predicted step differences and lower mean V TTFT "
            "than E on this domain for every seed. 768 is a mechanism control only. "
            "No comparison in this isolated trace changes the service default."
        ),
    )
    groups = [
        dict(
            id=f"{arm}-{seed}-b{budget}",
            samples=REPEATS[stage] * len(grid(stage)),
            timeout_s=2400,
            stall_s=980,
            retries=0,
            argv=[
                "-m",
                "benchmark.quanta",
                "--stage",
                stage,
                "--seed",
                str(seed),
                "--arm",
                arm,
                "--budget",
                str(budget),
            ],
        )
        for seed, arm, budget in deployments(stage)
    ]
    return dict(context=ctx, min_free_gib=65, groups=groups)


def document(arms, seed, budget):
    c, d = arms["C"], arms["D"]
    if (
        c["x"] != d["x"]
        or c["output_ids"] != d["output_ids"]
        or c["prompt_sha256"] != d["prompt_sha256"]
        or c["doc"] != d["doc"]
        or c["action"] != "full"
        or d["action"] != "memory"
        or c["budget"] != budget
        or d["budget"] != budget
    ):
        raise ValueError("Unpaired forced actions")
    x = Features(**c["x"])
    suffix = c["suffix"]
    cs, ds = len(c["steps"]), len(d["steps"])
    v, reason = vote(x, budget)
    return dict(
        seed=seed,
        doc=c["doc"],
        budget=budget,
        blocks=c["blocks"],
        suffix=suffix,
        unmatched=x.searched - x.full,
        remainder=suffix % CHUNK,
        C_assignments=" ".join(map(str, c["steps"])),
        D_assignments=" ".join(map(str, d["steps"])),
        C_steps=cs,
        D_steps=ds,
        observed=ds - cs,
        predicted=predicted_extra_steps(x, budget),
        C_ms=c["ttft_ms"],
        D_ms=d["ttft_ms"],
        gain_ms=c["ttft_ms"] - d["ttft_ms"],
        lookup_C_ms=c["jobs"][0]["lookup_ms"],
        lookup_D_ms=d["jobs"][0]["lookup_ms"],
        read_bytes=(c["jobs"][0]["loaded_objects"] or 0) * CHUNK * KV_BYTES,
        E="memory" if x.extra < 2 else "full",
        T="memory" if x.extra < 5 else "full",
        V=v,
        reason=reason,
    )


def collect(folder, plan, stage):
    records, signatures, per_seed = defaultdict(dict), {}, defaultdict(set)
    version = set()
    proofs = []
    for (item, work, _), (seed, arm, budget) in zip(
        verified_folders(folder, plan), deployments(stage), strict=True
    ):
        code = read(work / "spec.json")["code"]
        scheduler = read_jsonl(work / "steps.jsonl")[0]["base"]
        version.add((code, scheduler, read(work / "stack.json")["vllm"][2]))
        if len(version) != 1 or item["id"] != f"{arm}-{seed}-b{budget}":
            raise ValueError("Changed quantum stack")
        all_rows = reconstruct(work, stage, seed, arm, budget)
        if all_rows[len(WARM) :] != read_jsonl(work / "samples.jsonl"):
            raise ValueError("Saved samples do not reconstruct")
        raw = read_jsonl(work / "requests.jsonl")
        identity = spec_id([(r["id"], r["prompt_sha256"], r["output_ids"]) for r in raw])
        if signatures.setdefault(seed, identity) != identity:
            raise ValueError("Different warm, prime or measured prompts and tokens")
        hashes = {r["prompt_sha256"] for r in raw}
        if len(hashes) != len(raw) or any(per_seed[k] & hashes for k in per_seed if k != seed):
            raise ValueError("Duplicate prompts between or within seed trajectories")
        per_seed[seed] = hashes
        proofs.append(
            dict(
                group=item["id"],
                code=code,
                scheduler=scheduler,
                total_outputs=len(raw),
                input_output_sha256=identity,
            )
        )
        for row in all_rows[len(WARM) :]:
            records[seed, budget, row["doc"]][arm] = row
    return [
        document(arms, seed, budget) for (seed, budget, _), arms in sorted(records.items())
    ], proofs


def cells(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["budget"], r["blocks"], r["suffix"]].append(r)
    for (budget, n, s), group in sorted(groups.items()):
        r = group[0]
        gain = [x["gain_ms"] for x in group]
        yield dict(
            budget=budget,
            blocks=n,
            suffix=s,
            unmatched=r["unmatched"],
            remainder=r["remainder"],
            predicted=r["predicted"],
            observed_min=min(x["observed"] for x in group),
            observed_max=max(x["observed"] for x in group),
            n=len(group),
            errors=sum(x["predicted"] != x["observed"] for x in group),
            C_median_ms=median(x["C_ms"] for x in group),
            D_median_ms=median(x["D_ms"] for x in group),
            paired_gain_ms=median(gain),
            D_faster=sum(x > 0 for x in gain),
            V=r["V"],
        )


def score(group):
    result = dict(
        n=len(group), prediction_errors=sum(r["predicted"] != r["observed"] for r in group)
    )
    for policy in ("C", "D", "T", "E", "V"):
        actions = [
            r[policy] if policy in ("T", "E", "V") else "full" if policy == "C" else "memory"
            for r in group
        ]
        selected = list(zip(actions, group, strict=True))
        result[policy + "_ms"] = fmean(r["C_ms"] if a == "full" else r["D_ms"] for a, r in selected)
        result[policy + "_read_bytes"] = sum(r["read_bytes"] for a, r in selected if a == "full")
    result["E_minus_V_ms"] = result["E_ms"] - result["V_ms"]
    return result


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if plan != read(directory / "manifest.json") or plan != read(cfg / (stage + ".json")):
        raise ValueError("Different scheduler probe design")
    rows, proofs = collect(directory, plan, stage)
    scores = []
    for budget in BUDGETS:
        for seed in (*SEEDS[stage], "all"):
            group = [
                r
                for r in rows
                if r["budget"] == budget
                and r["blocks"] <= 2
                and (seed == "all" or r["seed"] == seed)
            ]
            scores.append(dict(seed=seed, budget=budget, **score(group)))
    primary = [r for r in scores if r["budget"] == 512 and r["seed"] != "all"]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "proofs.csv", proofs)
    write_csv(out / "pairs.csv", rows)
    write_csv(out / "cells.csv", list(cells(rows)))
    write_csv(out / "scores.csv", scores)
    dump(
        out / "decision.json",
        dict(
            rows=len(rows),
            smoke=stage == SMOKE,
            primary_errors=sum(r["prediction_errors"] for r in primary),
            primary_min_seed_E_minus_V_ms=min(r["E_minus_V_ms"] for r in primary),
            followup=stage == GRID
            and all(r["prediction_errors"] == 0 and r["E_minus_V_ms"] > 0 for r in primary),
        ),
    )


if __name__ == "__main__":
    cfg = Path("configs")
    for stage in (SMOKE, GRID):
        frozen_write(cfg / (stage + ".json"), design(cfg, stage))
