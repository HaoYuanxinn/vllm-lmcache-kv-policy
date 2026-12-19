"""Issue one disk-eligible request while an unrelated, cache-ineligible request decodes."""

import argparse
import asyncio
import os
from pathlib import Path

from benchmark.gaps import Layout, evict_known_keys, validate
from benchmark.matrix import append_jsonl, folder_bytes, measure, wait_store
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, Pair, ids_digest
from benchmark.stream import Client
from ops.batch import digest, dump, now, read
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

SEEDS = (59359, 60077, 61643, 62971, 63103, 64919)
ORDERS = ("CF", "FC", "FC", "CF", "CF", "FC")
MODES = {"C": "full", "F": "cost"}
LAYOUT = Layout(16, 0, 16)
PREFIX = CHUNK * LAYOUT.blocks
WARM, N = 2, 8
TOKENS, TRIGGER, WIDTH = 96, 48, 40


def design(cfg):
    return dict(
        context=dict(
            experiment="neighbor-v1",
            question="Effect of another request's loading choice on ongoing decode",
            cost=digest(cfg / "cost.json"),
            selection=digest(cfg / "selection.json"),
            probe_prompt=128,
            probe_tokens=TOKENS,
            trigger_token=TRIGGER,
            before_and_after_intervals=WIDTH,
            other_prefix=PREFIX,
            other_question=32,
            other_tokens=1,
            warm_pairs=WARM,
            measured_pairs=N,
            primary="(post max ITL - pre max ITL) for F minus C, ms",
            estimate="median across six within-seed medians of paired differences",
            secondary="total over the same intervals, probe TPOT and other TTFT",
            decision="exploratory, keep all pairs and report late triggers and incomplete overlap",
        ),
        min_free_gib=24,
        groups=[
            dict(
                id=f"{arm}-{seed}",
                argv=["-m", "benchmark.neighbor", "--arm", arm, "--seed", str(seed)],
                samples=N,
                retries=0,
                stall_s=540,
                timeout_s=1200,
            )
            for seed, order in zip(SEEDS, ORDERS, strict=True)
            for arm in order
        ],
    )


def documents(seed):
    return [f"neighbor-{seed}-{i}" for i in range(WARM + N)]


async def coupled(client, doc, probe, other):
    """Start the second client task from the exact trigger event. No timer or busy polling."""
    target = None
    async with asyncio.TaskGroup() as tasks:

        def launch(_):
            nonlocal target
            target = tasks.create_task(client.request(request_id(doc, "other"), other, 1))

        victim = await client.request(
            request_id(doc, "probe"), probe, TOKENS, after_token=(TRIGGER, launch)
        )
    return victim, target.result()


async def replay(stack, corpus, docs):
    async with Client(stack.cfg.http) as client:
        with (
            (stack.out / "inputs.jsonl").open("x") as inputs,
            (stack.out / "requests.jsonl").open("x") as records,
        ):
            for i, doc in enumerate(docs):
                pair = corpus.pair(doc, PREFIX)
                probe = corpus.document(doc + "-probe", 96) + corpus.question(2)
                append_jsonl(inputs, dict(**vars(pair), probe=probe))
                await client.reset_gpu()
                goal = folder_bytes(stack.storage) + PREFIX * KV_BYTES
                prime = await measure(client, stack, doc, "prime", pair.a, PREFIX)
                append_jsonl(records, prime)
                await wait_store(stack, goal)
                await client.reset_gpu()
                receipt = await evict_known_keys(stack, client, prime["id"], LAYOUT)
                stack.check()
                before, dev = await metrics(client), block_io(stack.storage)
                observer, other = await coupled(client, doc, probe, pair.b)
                after = block_io(stack.storage)
                observer["combined"] = await verify_sources(
                    client, before, len(probe) + len(pair.b)
                )
                observer.update(eviction=receipt, device=delta(after, dev))
                append_jsonl(records, observer)
                append_jsonl(records, other)
                dump(
                    stack.out / "progress.json",
                    dict(finished=i + 1, total=len(docs), updated=now()),
                )


def windows(observer, other):
    t, intervals = observer["token_ns"], observer["itl_ms"]
    if (
        len(t) != TOKENS
        or t[0] != observer["first_ns"]
        or t[-1] != observer["last_ns"]
        or [(b - a) / 1e6 for a, b in zip(t, t[1:], strict=False)] != intervals
        or observer["merged"]
    ):
        raise ValueError("Cannot locate individual probe intervals")
    k = TRIGGER - 1  # interval k runs from token 48 to token 49
    pre, post = intervals[k - WIDTH : k], intervals[k : k + WIDTH]
    if other["sent_ns"] < t[k]:
        raise ValueError("Request dispatched before the trigger")
    return dict(
        trigger_ns=t[k],
        delay_ms=(other["sent_ns"] - t[k]) / 1e6,
        sent_in_first_gap=other["sent_ns"] < t[k + 1],
        other_inside_window=other["first_ns"] <= t[k + WIDTH],
        pre_peak_ms=max(pre),
        post_peak_ms=max(post),
        peak_change_ms=max(post) - max(pre),
        pre_total_ms=sum(pre),
        post_total_ms=sum(post),
        total_change_ms=sum(post) - sum(pre),
        probe_tpot_ms=observer["tpot_ms"],
        other_ttft_ms=other["ttft_ms"],
    )


def reconstruct(folder, arm, seed):
    """Rebuild each record from raw streams and MP events, including warmups."""
    raw = read_jsonl(folder / "requests.jsonl")
    docs = read_jsonl(folder / "inputs.jsonl")
    job = trace_by_request(folder / "mp.jsonl")
    move = transfers_by_request(folder / "mp.jsonl")
    if len(raw) != 3 * len(docs):
        raise ValueError("Expected one prime, one observer and one competitor per trial")
    results, identity = [], []
    for i, (doc, item) in enumerate(zip(documents(seed), docs, strict=True)):
        pair = Pair(doc, item["a"], item["b"], item["prefix"])
        prime, probe, other = raw[3 * i : 3 * i + 3]
        if (
            item["doc"] != doc
            or pair.prefix != PREFIX
            or len(item["probe"]) != 128
            or len(pair.a) != PREFIX + 32
            or len(pair.b) != PREFIX + 32
            or prime["engine"]["local_compute"] != len(pair.a)
            or prime["end_ns"] >= probe["sent_ns"]
            or probe["eviction"]["deleted"] != LAYOUT.missing
            or probe["eviction"]["skipped"]
            or not probe["eviction"]["ok"]
        ):
            raise ValueError(f"Wrong priming state {doc}")
        for role, row, inp, n in (
            ("prime", prime, pair.a, 1),
            ("probe", probe, item["probe"], TOKENS),
            ("other", other, pair.b, 1),
        ):
            if (
                row["id"] != request_id(doc, role)
                or row["prompt_sha256"] != ids_digest(inp)
                or row["prompt_n"] != len(inp)
                or row["skip"]
            ):
                raise ValueError(f"Unexpected input {doc} {role}")
            check_clock(dict(row, output_n=n, offset_ns=None, index=i), None, 0)
            identity.append((row["id"], row["prompt_sha256"], row["output_ids"]))
        engine = probe["combined"]
        if (
            any(j["requested"] for j in job.get(probe["id"], []))
            or move.get(probe["id"])
            or engine.get("num_preemptions_total", 0)
            or sum(engine[k] for k in ("local_compute", "local_cache_hit", "external_kv_transfer"))
            != probe["prompt_n"] + other["prompt_n"]
        ):
            raise ValueError(f"Unexpected probe reuse, preemption or token accounting {doc}")
        # The observer has no complete external block. Combined external tokens all belong to other.
        q = dict(
            doc=doc, mode=MODES[arm], layout=vars(LAYOUT), engine=engine, block=probe["device"]
        )
        validate(q, job.get(other["id"], []), move.get(other["id"], []))
        if q["action"] != ("full" if arm == "C" else "memory"):
            raise ValueError("Expected different actions on an identical 16-block gap")
        sample = dict(
            ok=True,
            id=probe["id"],
            other=other["id"],
            seed=seed,
            doc=doc,
            arm=arm,
            action=q["action"],
            read_bytes=q["jobs"][0]["submitted_bytes"],
            **windows(probe, other),
        )
        if i >= WARM:
            results.append(sample)
    return results, identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    ap.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    ap.add_argument("--arm", choices=MODES, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = ap.parse_args()
    cfg = Path("configs")
    if design(cfg) != read(cfg / "neighbor.json"):
        raise ValueError("Changed neighbor protocol")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    setup = StackConfig(
        "tiered",
        mode=MODES[args.arm],
        gpu_bytes=4 * 2**30,
        eager=False,
        invariant=True,
        capture_keys=True,
        margin_ms=read(cfg / "selection.json")["margin_ms"],
        table_path=str((cfg / "cost.json").resolve()) if args.arm == "F" else None,
    )
    docs = documents(args.seed)
    dump(out / "capture.json", [request_id(doc, "prime") for doc in docs])
    with Stack(setup, out, args.model) as stack:
        stack.start()
        asyncio.run(replay(stack, Corpus.from_dir(args.model), docs))
        stack.check()
    rows, _ = reconstruct(out, args.arm, args.seed)
    with (out / "samples.jsonl").open("x") as stream:
        for row in rows:
            append_jsonl(stream, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows),
            artifacts=["inputs.jsonl", "requests.jsonl", "stack.json", "mp.jsonl", "ready.json"],
        ),
    )


if __name__ == "__main__":
    main()
