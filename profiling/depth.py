"""Reconstruct the byte-cap intervention, including adapter and device observations."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.depth import (
    CELL,
    DEFAULT_BYTES,
    FS_DIGEST,
    GRID,
    LIMITS,
    SEEDS,
    SMOKE,
    TAIL,
    WARM,
    cases,
    deployments,
    device_delta,
    reconstruct,
)
from ops.batch import digest, dump, read, spec_id
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.probe_report import verified_folders
from profiling.stats import quantile, write_csv
from profiling.storage_tail import load_window, match_tasks


def design(cfg, stage):
    ctx = read(cfg / "train.json")["context"]
    ctx.update(
        phase=stage,
        experiment="read-depth-v1",
        kv_bytes=4 << 30,
        l1_gib=4,
        eager=False,
        invariant=True,
        source=digest(cfg / "gap-fit.json"),
        module=FS_DIGEST,
        batch_tokens=512,
        chunk_bytes=CELL,
        read_workers=256,
        default_read_bytes=DEFAULT_BYTES,
        read_cells=LIMITS,
        warm=list(WARM),
        question="Can byte-limited native reads lower the tail without losing mean or long-prefix performance?",
        setup="C, one and two use the same full-prefix policy and direct IO. Only vary read_max_bytes_in_flight. D forces a cold recomputation. The last 32 input tokens are new in every case.",
        sample="Within each seed randomize lengths in matched rounds. 24 observations each for 2,3,4 blocks; 8 each for 1,8,16. Smoke: one of each. One generated token. Retain every tail.",
        primary="Pooled P95 TTFT for 2-4 blocks. Consider a separate service trial only when the same cap gives a ratio <=0.90 vs C, a pooled mean ratio <=1.05, P95 ratios <=1.10 for both 8 and 16, and smaller 2-4 P95 on at least 3 of 4 seeds. Choose smallest qualifying primary ratio then fewer bytes. Never change the default on these data.",
        boundaries="One adapter task can include many objects. Collect submission and completion by task. Device statistics bracket the call and include all IO on that disk. Keep unmatched volume visible.",
    )
    if stage == TAIL:
        ctx.update(
            experiment="read-tail-v1",
            source_grid=digest(cfg / "storage-grid.json"),
            read_cells={k: LIMITS[k] for k in ("C", "two")},
            question="Does the lower frequency of TTFT above 200 ms on two to four blocks replicate on six untouched seeds?",
            setup="New isolated input pairs with C full loading under the default cap or the 28 MiB cap. Reverse order every seed. No policy change.",
            sample="48 rounds within each seed. Randomize 2,3,4 blocks in each round and include 1,8,16 blocks in every third round. One generated token per request.",
            primary="Post-hoc hypothesis from storage-grid. TTFT strictly above 200 ms on 2-4 blocks. Report paired status changes. Require a positive baseline count, pooled count ratio <=2/3, fewer in at least five of six seeds and mean TTFT ratio <=1.05. Include the original P95 check separately. This cannot pass or revise the first trial nor authorize deployment.",
        )
    groups = [
        dict(
            id=f"{arm}-{seed}",
            samples=len(list(cases(stage, seed))) - len(WARM),
            retries=0,
            timeout_s=2400,
            stall_s=990,
            argv=["-m", "benchmark.depth", "--stage", stage, "--seed", str(seed), "--arm", arm],
        )
        for seed, arm in deployments(stage)
    ]
    return dict(context=ctx, groups=groups, min_free_gib=65)


def observation(row, arm, seed, tasks):
    [job] = row["jobs"]
    event = load_window(job, tasks)
    n = row["layout"]["blocks"]
    if (arm == "D") != (event is None) or (event is not None and event["n"] != n):
        raise ValueError("Wrong read treatment")
    delta = device_delta(row)
    engine = row["engine"]
    return dict(
        seed=seed,
        arm=arm,
        doc=row["doc"],
        blocks=n,
        bytes_limit=LIMITS[arm] * CELL or DEFAULT_BYTES,
        read_cells=job["loaded_objects"] or 0,
        external=engine["external_kv_transfer"],
        compute=engine["local_compute"],
        task_id=event["task"] if event else None,
        task_ms=event["duration_ms"] if event else None,
        outstanding_writes=event["writes"] if event else None,
        outstanding_loads=event["other_reads"] if event else None,
        lookup_ms=job["lookup_ms"],
        queue_ms=engine["request_queue_time_seconds_sum"] * 1000,
        prefill_ms=engine["request_prefill_time_seconds_sum"] * 1000,
        ttft_ms=row["ttft_ms"],
        **delta,
    )


def collect(directory, cfg, plan, stage):
    sources = set()
    signatures = {}
    seeds = {}
    proofs = []
    rows = []
    for (item, work, _), (seed, arm) in zip(
        verified_folders(directory, plan), deployments(stage), strict=True
    ):
        code = read(work / "spec.json")["code"]
        sources.add((code, read(work / "stack.json")["vllm"][2]))
        results = reconstruct(work, cfg, stage, seed, arm)
        actual = read_jsonl(work / "requests.jsonl")
        signature = spec_id([(r["id"], r["prompt_sha256"], r["output_ids"]) for r in actual])
        if (
            len(sources) != 1
            or item["id"] != f"{arm}-{seed}"
            or results != read_jsonl(work / "samples.jsonl")
            or signatures.setdefault(seed, signature) != signature
        ):
            raise ValueError("Different launch, pairing, timing or output")
        hashes = {r["prompt_sha256"] for r in actual}
        if len(hashes) != len(actual) or any(
            values & hashes for key, values in seeds.items() if key != seed
        ):
            raise ValueError("Repeated storage trial document")
        seeds[seed] = hashes
        tasks = match_tasks(read_jsonl(work / "mp.jsonl"))
        proofs.append(
            dict(
                group=item["id"],
                seed=seed,
                arm=arm,
                code=code,
                requests=len(actual),
                input_output_sha256=signature,
                **read(work / "depth.json"),
            )
        )
        rows.extend(observation(r, arm, seed, tasks) for r in results)
    return rows, proofs


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        for seed in (r["seed"], "all"):
            groups[seed, r["arm"], str(r["blocks"])].append(r)
            if 2 <= r["blocks"] <= 4:
                groups[seed, r["arm"], "2-4"].append(r)
    for (seed, arm, n), group in groups.items():
        lat = [r["ttft_ms"] for r in group]
        clean = [r for r in group if r["matched_read_volume"]]
        reads = [r["average_read_ms"] for r in clean if r["average_read_ms"] is not None]
        tasks = [r["task_ms"] for r in group if r["task_ms"] is not None]
        yield dict(
            seed=seed,
            arm=arm,
            blocks=n,
            n=len(group),
            read_mib=sum(r["read_cells"] for r in group) * CELL / (1 << 20),
            mean_ms=fmean(lat),
            median_ms=median(lat),
            p95_ms=quantile(lat, 0.95),
            max_ms=max(lat),
            task_p50_ms=median(tasks) if tasks else None,
            task_p95_ms=quantile(tasks, 0.95) if tasks else None,
            matching_device_volume=len(clean),
            read_ms_per_op_p50=median(reads) if reads else None,
            read_ms_per_op_p95=quantile(reads, 0.95) if reads else None,
            concurrent_writes=sum(bool(r["outstanding_writes"]) for r in group),
        )


def assess(table):
    cells = {(r["seed"], r["arm"], r["blocks"]): r for r in table}
    choices = {}
    qualified = []
    for name in ("one", "two"):

        def ratio(n="2-4", k="p95_ms", s="all", cap=name):
            x, y = cells[s, cap, n], cells[s, "C", n]
            if x["read_mib"] != y["read_mib"] or x["n"] != y["n"] or y[k] <= 0:
                raise ValueError("Unequal exposure or missing reference")
            return x[k] / y[k]

        primary = ratio()
        avg = ratio(k="mean_ms")
        v8, v16 = ratio("8"), ratio("16")
        seeds = [ratio(s=s) for s in SEEDS[GRID]]
        passed = (
            primary <= 0.90
            and avg <= 1.05
            and max(v8, v16) <= 1.10
            and sum(r < 1 for r in seeds) >= 3
        )
        choices[name] = dict(
            primary=primary, mean=avg, eight=v8, sixteen=v16, seeds=seeds, passed=passed
        )
        if passed:
            qualified.append((primary, LIMITS[name], name))
    return dict(
        ratios=choices, followup=min(qualified)[2] if qualified else None, changes_default=False
    )


def analyze(directory, cfg, out, stage):
    spec = design(cfg, stage)
    if read(directory / "manifest.json") != spec or read(cfg / (stage + ".json")) != spec:
        raise ValueError("Changed read-depth experiment")
    rows, proofs = collect(directory, cfg, spec, stage)
    table = list(aggregate(rows))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "tasks.csv", rows)
    write_csv(out / "proofs.csv", proofs)
    write_csv(out / "cells.csv", table)
    if stage == GRID:
        dump(out / "decision.json", assess(table))
    if stage == TAIL:
        from profiling.read_tail import report

        report(rows, table, out)


if __name__ == "__main__":
    cfg = Path("configs")
    for stage in (SMOKE, GRID, TAIL):
        frozen_write(cfg / (stage + ".json"), design(cfg, stage))
