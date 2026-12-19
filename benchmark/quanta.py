"""Separate the cost of an extra scheduler call from the number of cached blocks.

Change only the forced route or the batch budget within a matched document.
The target has a nonempty, variable uncached suffix. Every input is serialized.
"""

import argparse
import asyncio
import os
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from benchmark.frontier import check_plans, config, selector
from benchmark.gaps import Layout, evict_known_keys, validate
from benchmark.matrix import append_jsonl, folder_bytes, measure, wait_store
from benchmark.mixed import settle
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, Pair, ids_digest
from benchmark.stream import Client
from ops.batch import dump, now, read
from ops.stack import Stack
from profiling.evidence import read_jsonl, request_id, trace_by_request, transfers_by_request
from profiling.replay import check_clock

SMOKE = "quantum-smoke"
GRID = "quantum-grid"
SEEDS = {SMOKE: (235031,), GRID: (237041, 239053, 241051, 243071)}
REPEATS = {SMOKE: 1, GRID: 3}
BUDGETS = (512, 768)
SCHEDULER = "profiling.step_trace.DiagnosticScheduler"
WARM = ((1, 32), (2, 288), (4, 255))


def grid(stage):
    if stage == SMOKE:
        return [(blocks, suffix) for blocks in (1, 2) for suffix in (32, 255, 257, 513, 800)]
    if stage != GRID:
        raise ValueError("Unexpected quantum study")
    return [
        (blocks, u * CHUNK + residual)
        for blocks in (1, 2)
        for u in range(6)
        for residual in (1, 32, 255)
    ] + [(blocks, 32) for blocks in (3, 4, 5, 6)]


def cases(stage, seed):
    if seed not in SEEDS[stage]:
        raise ValueError("Different seed")
    rng = random.Random(seed)
    for i, (n, s) in enumerate(WARM):
        yield f"q-{seed}-warm-{i}", n, s
    for rep in range(REPEATS[stage]):
        cells = grid(stage)
        rng.shuffle(cells)
        for n, s in cells:
            yield f"q-{seed}-{rep}-{n}-{s}", n, s


def prompts(corpus, doc, n, suffix):
    base = corpus.pair(doc, n * CHUNK)
    b = base.b[: n * CHUNK + suffix]
    if suffix > 32:
        b.extend(corpus.document(doc + "/suffix", suffix - 32))
    return Pair(doc, base.a, b, n * CHUNK)


class DiagnosticStack(Stack):
    def _launch(self, tag, args, env):
        if tag == "vllm":
            args = [*args, "--scheduler-cls", SCHEDULER]
            paths = [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]
            env = dict(
                env,
                KVLAB_PRIVATE_CAPTURE=str(self.out),
                PYTHONPATH=os.pathsep.join(p for p in paths if p),
            )
            dump(self.out / "diagnostic_launch.json", dict(actual_vllm=args))
        return super()._launch(tag, args, env)


async def run(stack, corpus, plan):
    async with Client(stack.cfg.http) as client:
        with (
            (stack.out / "inputs.jsonl").open("x") as inputs,
            (stack.out / "requests.jsonl").open("x") as log,
        ):
            for i, (doc, n, suffix) in enumerate(plan):
                pair = prompts(corpus, doc, n, suffix)
                layout = Layout(n, 0, n)
                append_jsonl(
                    inputs, dict(doc=doc, a=pair.a, b=pair.b, positions=layout.positions())
                )
                await client.reset_gpu()
                goal = folder_bytes(stack.storage) + n * CHUNK * KV_BYTES
                a = await measure(client, stack, doc, "prime", pair.a, n * CHUNK)
                append_jsonl(log, a)
                await wait_store(stack, goal)
                await client.reset_gpu()
                receipt = await evict_known_keys(stack, client, a["id"], layout)
                b = await measure(client, stack, doc, "target", pair.b, n * CHUNK)
                b.update(layout=vars(layout), eviction=receipt)
                append_jsonl(log, b)
                # A long suffix can create new disk objects. Drain before priming the next input.
                await settle(stack, client)
                dump(
                    stack.out / "progress.json",
                    dict(finished=i + 1, total=len(plan), updated=now()),
                )
                print(doc, "ms", round(b["ttft_ms"], 3), flush=True)


def schedules(records, raw, budget):
    header, *steps = records
    if header["base"] not in ("AsyncScheduler", "Scheduler") or type(header["pid"]) is not int:
        raise ValueError("Unexpected scheduler")
    index = {r["id"]: r for r in raw}
    if len(index) != len(raw):
        raise ValueError("Duplicate request in private schedule")
    assigned = defaultdict(list)
    end = -1
    for entry in steps:
        if len(entry["assigned"]) != 1:
            raise ValueError("Expected one isolated assignment")
        ((rid, count),) = entry["assigned"].items()
        start = entry["start_ns"]
        if (
            rid not in index
            or not end <= start <= entry["end_ns"]
            or not index[rid]["sent_ns"] <= start <= entry["end_ns"] <= index[rid]["first_ns"]
            or type(count) is not int
            or not 0 <= count <= budget
        ):
            raise ValueError("Unidentified request or assignment outside client window")
        end = entry["end_ns"]
        if count:
            assigned[rid].append(count)
    for rid, r in index.items():
        if not assigned[rid] or sum(assigned[rid]) != r["engine"]["local_compute"]:
            raise ValueError("Scheduled totals disagree with engine prompt sources")
    return assigned


def reconstruct(out, stage, seed, arm, budget):
    from dataclasses import asdict

    cfg = Path("configs")
    policy = selector(arm, cfg)
    expected = replace(config(arm, cfg), max_num_batched_tokens=budget)
    stack = read(out / "stack.json")
    launch = read(out / "diagnostic_launch.json")["actual_vllm"]
    if (
        stack["cfg"] != asdict(expected)
        or stack["vllm"][1:] != expected.vllm(stack["vllm"][2])[1:]
        or launch != [*stack["vllm"], "--scheduler-cls", SCHEDULER]
    ):
        raise ValueError("Mismatched budget, scheduler or action")
    raw = read_jsonl(out / "requests.jsonl")
    inputs = read_jsonl(out / "inputs.jsonl")
    jobs = trace_by_request(out / "mp.jsonl")
    moves = transfers_by_request(out / "mp.jsonl")
    if len(raw) != len(inputs) * 2 or not (set(jobs) | set(moves)) <= {r["id"] for r in raw}:
        raise ValueError("Different request and prefetch identities")
    assignments = schedules(read_jsonl(out / "steps.jsonl"), raw, budget)
    results = []
    last = -1
    for i, ((doc, n, suffix), entry) in enumerate(zip(cases(stage, seed), inputs, strict=True)):
        pair = Pair(doc, entry["a"], entry["b"], n * CHUNK)
        a, b = raw[2 * i : 2 * i + 2]
        layout = Layout(n, 0, n)
        if (
            entry["doc"] != doc
            or entry["positions"] != layout.positions()
            or b["layout"] != vars(layout)
            or len(pair.a) != n * CHUNK + 32
            or len(pair.b) != n * CHUNK + suffix
            or b["eviction"]["deleted"] != n
            or b["eviction"]["ok"] is not True
            or b["eviction"]["skipped"]
            or a["engine"]["local_compute"] != len(pair.a)
        ):
            raise ValueError("Wrong prime, evictions or suffix")
        for row, ids, role in [(a, pair.a, "prime"), (b, pair.b, "target")]:
            check_clock(dict(row, index=0, offset_ns=None), None, 0)
            engine = row["engine"]
            if (
                row["role"] != role
                or row["doc"] != doc
                or row["id"] != request_id(doc, role)
                or row["prompt_sha256"] != ids_digest(ids)
                or row["prompt_n"] != len(ids)
                or row["mode"] != expected.mode
                or row["tier"] != "tiered"
                or row["output_n"] != 1
                or row["sent_ns"] < last
                or row["shared"] != n * CHUNK
                or row["skip"]
                or engine["local_compute"] + engine["external_kv_transfer"] != len(ids)
                or engine["local_cache_hit"]
                or engine["num_preemptions_total"]
            ):
                raise ValueError("Input, mode or path changed")
            last = row["end_ns"]
        rid = b["id"]
        validate(b, jobs[rid], moves.get(rid, []), searched=len(pair.b) // CHUNK)
        job = jobs[rid][0]
        check_plans(job, policy)
        if job["requested"] != len(pair.b) // CHUNK or (job["loaded_objects"] or 0) != job["l2"]:
            raise ValueError("Missing search or completed load")
        b.update(steps=assignments[rid], suffix=suffix, blocks=n, budget=budget)
        results.append(b)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=SEEDS, required=True)
    ap.add_argument("--arm", choices=("C", "D"), required=True)
    ap.add_argument("--budget", choices=BUDGETS, type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    out = Path(os.environ["KVLAB_ATTEMPT"]).resolve(strict=True)
    root = Path(os.environ["KVLAB_ROOT"]).resolve(strict=True)
    if not out.is_relative_to(root / "runs") or not out.name.startswith("attempt-"):
        raise ValueError("Requires an isolated measurement directory")
    out.chmod(0o700)
    model = Path(os.environ["MODEL_DIR"])
    plan = list(cases(args.stage, args.seed))
    dump(out / "capture.json", [request_id(k, "prime") for k, _, _ in plan])
    settings = replace(config(args.arm, Path("configs")), max_num_batched_tokens=args.budget)
    with DiagnosticStack(settings, out, model) as stack:
        stack.start()
        asyncio.run(run(stack, Corpus.from_dir(model), plan))
        stack.check()
    rows = reconstruct(out, args.stage, args.seed, args.arm, args.budget)[len(WARM) :]
    with (out / "samples.jsonl").open("x") as handle:
        for row in rows:
            append_jsonl(handle, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows),
            artifacts=[
                "stack.json",
                "ready.json",
                "diagnostic_launch.json",
                "steps.jsonl",
                "inputs.jsonl",
                "requests.jsonl",
                "mp.jsonl",
            ],
        ),
    )


if __name__ == "__main__":
    main()
