"""Compare forced load and recompute while a known number of independent clients decode.

Use one service per (arm, batch token budget, seed). Pair trials by doc across
services. Client overlap is observable, actual scheduler membership is not.
"""

import argparse
import asyncio
import os
import random
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from itertools import accumulate, product
from pathlib import Path

from benchmark.gaps import Layout, evict_known_keys, validate
from benchmark.matrix import append_jsonl, folder_bytes, measure, wait_store
from benchmark.neighbor import TOKENS, TRIGGER, WIDTH
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, Pair, ids_digest
from benchmark.stream import Client
from ops.batch import dump, now, read
from ops.stack import Stack, StackConfig
from profiling.evidence import (
    block_io,
    delta,
    metrics,
    read_jsonl,
    request_id,
    trace_by_request,
    transfers_by_request,
    verify_sources,
)
from profiling.replay import check_clock

MODES = {"C": "full", "D": "memory"}
LIMITS = (100, 120, 150)


@dataclass(frozen=True)
class ProbeConfig(StackConfig):
    max_num_batched_tokens: int = 2048

    def vllm(self, model):
        return super().vllm(model, max_num_batched_tokens=self.max_num_batched_tokens)


class CappedPrefillConfig(ProbeConfig):
    """Same runner and batch budget. Limit each concurrent long prefill independently."""

    def vllm(self, model):
        if self.max_num_batched_tokens != 2048:
            raise ValueError("Use a 2048-token batch for the per-request comparison")
        return [*super().vllm(model), "--long-prefill-token-threshold", "512"]


class PreviousPlannerConfig(ProbeConfig):
    """Benchmark only. Keep the production service identical except for planner registration."""

    def server(self, storage):
        args = super().server(storage)
        args[args.index("policy.serve")] = "benchmark.previous_mp"
        return args


def design(arm, seed, budget, blocks, observers, repeats, warm):
    """Freeze the full grid before startup. Each repeat permutes the same cells."""
    for values, lo, hi in [(blocks, 1, 32), (observers, 0, 7)]:
        if (
            not values
            or len(values) != len(set(values))
            or any(type(n) is not int or not lo <= n <= hi for n in values)
        ):
            raise ValueError("Use distinct block counts 1..32 and observer counts 0..7")
    if (
        arm not in MODES
        or type(seed) is not int
        or type(budget) is not int
        or not 256 <= budget <= 9216
        or type(repeats) is not int
        or repeats < 1
        or type(warm) is not int
        or warm < 0
    ):
        raise ValueError("Invalid arm, seed, budget or number of trials")
    return dict(
        arm=arm,
        seed=seed,
        budget=budget,
        blocks=list(blocks),
        observers=list(observers),
        repeats=repeats,
        warm=warm,
        tokens=TOKENS,
        trigger=TRIGGER,
        width=WIDTH,
        thresholds_ms=list(LIMITS),
        schema=1,
    )


def trials(d):
    rng = random.Random(d["seed"])
    cases = []
    for rep in range(-d["warm"], d["repeats"]):
        grid = list(product(d["blocks"], d["observers"]))
        if rep < 0:
            grid = [(max(d["blocks"]), max(d["observers"]))]
        else:
            rng.shuffle(grid)
        for blocks, observers in grid:
            doc = f"probe-{d['seed']}-{rep}-{blocks}-{observers}"
            cases.append(dict(doc=doc, rep=rep, blocks=blocks, observers=observers))
    return cases


async def coupled(client, doc, probes, target, *, evidence=None):
    """Issue the competitor once every observer has reached the trigger event."""
    crossings = []
    if evidence is not None:
        evidence.update(crossings_ns=crossings, target_scheduled=False)
    newcomer = None
    async with asyncio.TaskGroup() as tasks:

        def launch():
            nonlocal newcomer
            newcomer = tasks.create_task(client.request(request_id(doc, "target"), target))
            if evidence is not None:
                evidence["target_scheduled"] = True

        def reached(stamp):
            crossings.append(stamp)
            if len(crossings) == len(probes):
                launch()

        observers = [
            tasks.create_task(
                client.request(
                    request_id(doc, "observer", j),
                    prompt,
                    TOKENS,
                    after_token=(TRIGGER, reached),
                    record_events=True,
                )
            )
            for j, prompt in enumerate(probes)
        ]
        if not probes:
            launch()
    if newcomer is None or len(crossings) != len(probes):
        raise ValueError(f"Missing trigger event for {doc}")
    return [task.result() for task in observers], newcomer.result(), max(crossings, default=None)


async def replay(stack, corpus, cases):
    async with Client(stack.cfg.http) as client:
        with (
            (stack.out / "inputs.jsonl").open("x", encoding="utf-8") as inputs,
            (stack.out / "requests.jsonl").open("x", encoding="utf-8") as raw,
        ):
            for i, case in enumerate(cases):
                doc, blocks = case["doc"], case["blocks"]
                layout = Layout(blocks, 0, blocks)
                pair = corpus.pair(doc, blocks * CHUNK)
                probes = [
                    corpus.document(f"{doc}-observer-{j}", 96) + corpus.question(2)
                    for j in range(case["observers"])
                ]
                append_jsonl(inputs, dict(**vars(pair), probes=probes))
                await client.reset_gpu()
                goal = folder_bytes(stack.storage) + pair.prefix * KV_BYTES
                prime = await measure(client, stack, doc, "prime", pair.a, pair.prefix)
                append_jsonl(raw, prime)
                await wait_store(stack, goal)
                await client.reset_gpu()
                receipt = await evict_known_keys(stack, client, prime["id"], layout)
                before, device = await metrics(client), block_io(stack.storage)
                evidence = dict(case=case, target_id=request_id(doc, "target"), eviction=receipt)
                try:
                    observers, target, trigger = await coupled(
                        client, doc, probes, pair.b, evidence=evidence
                    )
                except Exception as exc:
                    # Scheduling the task does not prove it reached the server.
                    evidence.update(error=type(exc).__name__, updated=now())
                    dump(stack.out / "probe_failure.json", evidence)
                    raise
                target.update(
                    trigger_ns=trigger,
                    eviction=receipt,
                    block=delta(block_io(stack.storage), device),
                )
                for observer in observers:
                    append_jsonl(raw, observer)
                target["engine"] = await verify_sources(
                    client, before, len(pair.b) + sum(map(len, probes))
                )
                append_jsonl(raw, target)
                dump(
                    stack.out / "progress.json",
                    dict(
                        finished=i + 1,
                        total=len(cases),
                        doc=doc,
                        updated=now(),
                    ),
                )
                print(doc, "target ms", round(target["ttft_ms"], 2), flush=True)


def windows(row, target):
    """Anchor both equal windows on this observer's last event at target dispatch.

    With several observers, the first to reach the trigger may already have
    generated more tokens. Do not impute missing intervals or trim late trials.
    """
    times, counts = row["event_ns"], row["event_counts"]
    if (
        not times
        or len(times) != len(counts)
        or times[0] != row["first_ns"]
        or times[-1] != row["last_ns"]
        or times != sorted(times)
        or any(type(n) is not int or n < 1 for n in counts)
        or sum(counts) != TOKENS
        or row["merged"] != (max(counts) > 1)
    ):
        raise ValueError("Invalid observer events")
    positions = list(accumulate(counts))
    crossing = bisect_left(positions, TRIGGER)
    sent, returned = target["sent_ns"], target["first_ns"]
    if sent < times[crossing]:
        raise ValueError("Target sent before observer reached trigger")
    k = bisect_right(times, sent) - 1
    active = sent < times[-1]
    result = dict(
        id=row["id"],
        merged=row["merged"],
        tpot_ms=row["tpot_ms"],
        trigger_ns=times[crossing],
        trigger_position=positions[crossing],
        at_dispatch=positions[k],
        active_when_sent=active,
        overlap=active and returned <= times[-1],
        inside_window=None,
        pre_peak_ms=None,
        post_peak_ms=None,
        peak_change_ms=None,
        peak_end_ns=None,
        pre_total_ms=None,
        post_total_ms=None,
        total_change_ms=None,
        peak_gap=None,
        max_itl_ms=None,
        status="merged" if row["merged"] else "short_window",
    )
    for phase in ("pre", "post"):
        for limit in LIMITS:
            result[f"{phase}_over_{limit}ms"] = None
    if row["merged"]:
        if row["itl_ms"] is not None:
            raise ValueError("Cannot infer ITLs from merged events")
        return result
    gaps = [(b - a) / 1e6 for a, b in zip(times, times[1:], strict=False)]
    if gaps != row["itl_ms"] or row["token_ns"] != times:
        raise ValueError("Observer clocks disagree")
    result["max_itl_ms"] = max(gaps)
    if k < WIDTH or k + WIDTH >= len(times):
        return result
    pre, post = gaps[k - WIDTH : k], gaps[k : k + WIDTH]
    peak = k + post.index(max(post))
    result.update(
        pre_peak_ms=max(pre),
        post_peak_ms=max(post),
        peak_change_ms=max(post) - max(pre),
        peak_end_ns=times[peak + 1],
        peak_gap=peak + 1,
        pre_total_ms=sum(pre),
        post_total_ms=sum(post),
        total_change_ms=sum(post) - sum(pre),
        inside_window=returned <= times[k + WIDTH],
        status="observed",
    )
    for phase, values in (("pre", pre), ("post", post)):
        for limit in LIMITS:
            result[f"{phase}_over_{limit}ms"] = sum(v > limit for v in values)
    return result


def sample(d, case, item, rows, jobs, moves):
    doc, blocks, n = case["doc"], case["blocks"], case["observers"]
    prime, *observers, target = rows
    pair = Pair(item["doc"], item["a"], item["b"], item["prefix"])
    receipt = target["eviction"]
    if (
        pair.doc != doc
        or pair.prefix != blocks * CHUNK
        or len(pair.a) != pair.prefix + 32
        or len(pair.b) != pair.prefix + 32
        or len(observers) != n
        or len(item["probes"]) != n
        or any(len(p) != 128 for p in item["probes"])
        or prime["engine"]["local_compute"] != len(pair.a)
        or prime["end_ns"] >= min(r["sent_ns"] for r in rows[1:])
        or not receipt["ok"]
        or receipt["skipped"]
        or receipt["deleted"] != blocks
    ):
        raise ValueError(f"Unexpected priming state for {doc}")
    identities = []
    specs = [
        (request_id(doc, "prime"), pair.a, 1),
        *((request_id(doc, "observer", j), p, TOKENS) for j, p in enumerate(item["probes"])),
        (request_id(doc, "target"), pair.b, 1),
    ]
    for row, (rid, prompt, count) in zip(rows, specs, strict=True):
        if (
            row["id"] != rid
            or row["prompt_n"] != len(prompt)
            or row["prompt_sha256"] != ids_digest(prompt)
            or row["skip"]
        ):
            raise ValueError(f"Unexpected input {rid}")
        check_clock(dict(row, output_n=count, offset_ns=None, index=0), None, 0)
        identities.append([rid, row["prompt_sha256"], row["output_ids"]])
    engine = target["engine"]
    if (
        engine.get("num_preemptions_total", 0)
        or sum(engine[k] for k in ("local_compute", "external_kv_transfer", "local_cache_hit"))
        != n * 128 + len(pair.b)
        or any(
            moves.get(r["id"]) or any(j["requested"] for j in jobs.get(r["id"], []))
            for r in observers
        )
    ):
        raise ValueError(f"Unexpected preemption, observer reuse or token accounting {doc}")
    rid = target["id"]
    proof = dict(
        doc=doc,
        mode=MODES[d["arm"]],
        layout=vars(Layout(blocks, 0, blocks)),
        block=target["block"],
        engine=engine,
    )
    validate(proof, jobs.get(rid, []), moves.get(rid, []))
    job = proof["jobs"][0]
    if job["requested"] != blocks or (job["loaded_objects"] or 0) != job["l2"]:
        raise ValueError("Unverified target load")
    probes = [windows(r, target) for r in observers]
    trigger = max((p["trigger_ns"] for p in probes), default=None)
    if target["trigger_ns"] != trigger:
        raise ValueError("Dispatch does not match final trigger")
    return dict(
        ok=True,
        id=rid,
        **case,
        arm=d["arm"],
        seed=d["seed"],
        budget=d["budget"],
        identity=identities,
        action=proof["action"],
        first_plan=job["plans"][0],
        read_bytes=(job["loaded_objects"] or 0) * KV_BYTES * CHUNK,
        submitted_bytes=job["submitted_bytes"],
        device_read_bytes=target["block"]["read_bytes"],
        trigger_ns=trigger,
        sent_ns=target["sent_ns"],
        first_ns=target["first_ns"],
        delay_ms=(target["sent_ns"] - trigger) / 1e6 if n else None,
        ttft_ms=target["ttft_ms"],
        probes=probes,
        merged=any(p["merged"] for p in probes),
        active_observers=sum(p["active_when_sent"] for p in probes),
        overlap=all(p["overlap"] for p in probes),
        usable=all(p["status"] == "observed" and p["inside_window"] for p in probes),
    )


def reconstruct(folder, *, include_warm=False):
    """Recompute all fields using the recorded input, traffic and server evidence."""
    d = read(folder / "design.json")
    expected = design(
        *(d[k] for k in ("arm", "seed", "budget", "blocks", "observers", "repeats", "warm"))
    )
    stack = read(folder / "stack.json")
    args = stack["vllm"]
    if (
        d != expected
        or stack["cfg"] != asdict(setup(d, stack["cfg"]["gpu"]))
        or args.count("--max-num-batched-tokens") != 1
        or args[args.index("--max-num-batched-tokens") + 1] != str(d["budget"])
    ):
        raise ValueError("Inconsistent deployment configuration")
    jobs = trace_by_request(folder / "mp.jsonl")
    moves = transfers_by_request(folder / "mp.jsonl")
    raw = read_jsonl(folder / "requests.jsonl")
    docs = read_jsonl(folder / "inputs.jsonl")
    plan = trials(d)
    if len(raw) != sum(2 + c["observers"] for c in plan):
        raise ValueError("Incomplete request records")
    results = []
    offset = 0
    for case, item in zip(plan, docs, strict=True):
        end = offset + case["observers"] + 2
        result = sample(d, case, item, raw[offset:end], jobs, moves)
        if include_warm or case["rep"] >= 0:
            results.append(result)
        offset = end
    return results


def setup(d, gpu):
    return ProbeConfig(
        "tiered",
        gpu=gpu,
        mode=MODES[d["arm"]],
        max_num_batched_tokens=d["budget"],
        gpu_bytes=4 << 30,
        eager=False,
        invariant=True,
        capture_keys=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    ap.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    ap.add_argument("--arm", choices=MODES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--blocks", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--observers", type=int, nargs="+", default=[0, 1, 4])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=1)
    args = ap.parse_args()
    if args.model is None or args.out is None:
        ap.error("Set MODEL_DIR and KVLAB_ATTEMPT or supply --model and --out")
    d = design(
        args.arm, args.seed, args.budget, args.blocks, args.observers, args.repeats, args.warm
    )
    cases = trials(d)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("design.json", "stack.json", "requests.jsonl")):
        raise FileExistsError("Use a new attempt folder")
    dump(out / "design.json", d)
    dump(out / "capture.json", [request_id(c["doc"], "prime") for c in cases])
    with Stack(setup(d, args.gpu), out, args.model) as stack:
        stack.start()
        asyncio.run(replay(stack, Corpus.from_dir(args.model), cases))
        stack.check()
    rows = reconstruct(out)
    with (out / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            append_jsonl(stream, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows),
            usable=sum(r["usable"] for r in rows),
            artifacts=[
                "design.json",
                "inputs.jsonl",
                "requests.jsonl",
                "mp.jsonl",
                "stack.json",
                "ready.json",
            ],
        ),
    )


if __name__ == "__main__":
    main()
