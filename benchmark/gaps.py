"""Controlled L1-hole experiment. Deletes only synthetic KV entries of this private test server."""

import argparse
import asyncio
import os
import random
from dataclasses import dataclass
from pathlib import Path

from benchmark.matrix import append_jsonl, folder_bytes, measure, wait_store
from benchmark.prompts import CHUNK, KV_BYTES, Corpus
from benchmark.stream import Client
from benchmark.transfer import grid
from ops.batch import dump, now, read
from ops.stack import Stack, StackConfig
from policy.core import Features
from policy.extension import EXTENDED_MODES
from profiling.evidence import request_id, trace_by_request, transfers_by_request


@dataclass(frozen=True)
class Layout:
    blocks: int
    retained: int
    missing: int

    def __post_init__(self):
        if (
            not 0 <= self.retained < self.blocks <= 32
            or not 1 <= self.missing <= self.blocks - self.retained
        ):
            raise ValueError("Invalid L1 hole")

    def positions(self):
        return list(range(self.retained, self.retained + self.missing))

    def features(self):
        return Features(self.blocks, self.retained, self.blocks, self.missing)


PROBE = [(4, 0, 1), (16, 4, 1), (16, 4, 8), (16, 0, 16)]
MAIN = [
    (1, 0, 1),
    (4, 0, 1),
    (4, 0, 4),
    (16, 0, 1),
    (16, 0, 4),
    (16, 0, 8),
    (16, 0, 16),
    (16, 8, 1),
    (16, 8, 8),
    (32, 0, 1),
    (32, 0, 8),
    (32, 0, 16),
    (32, 0, 32),
    (32, 16, 1),
    (32, 16, 16),
]


def cases(seed, repeats, probe=False, transfer=False):
    if transfer and probe:
        raise ValueError("Choose one layout distribution")
    rng = random.Random(seed)
    for rep in range(repeats):
        entries = grid() if transfer else list(PROBE if probe else MAIN)
        rng.shuffle(entries)
        for n, m, d in entries:
            yield f"hole-{seed}-{rep}-{n}-{m}-{d}", Layout(n, m, d)


async def evict_known_keys(stack, client, prime_id, layout):
    """Prepare a controlled state outside the timed request. Never force a locked deletion."""
    stack.check()
    if not stack.cfg.capture_keys or stack.cfg.tier != "tiered" or "mp" not in stack.procs:
        raise RuntimeError("Expected a private calibration server")
    keys = read(stack.out / "keys" / f"{prime_id}.json")
    if len(keys) != layout.blocks or len({k["chunk_hash_hex"] for k in keys}) != len(keys):
        raise ValueError("Wrong chunk count or duplicate chunk key")
    if not all(
        k["kv_rank"] == keys[0]["kv_rank"]
        and k["object_group_id"] == 0
        and k["model_name"] == str(stack.model)
        and not k["cache_salt"]
        and not k["tags"]
        for k in keys
    ):
        raise ValueError("Unexpected model, shard, salt or tags")
    selected = [keys[i] for i in layout.positions()]
    url = f"http://127.0.0.1:{stack.cfg.admin}/cache/objects"
    async with client.session.delete(
        url, json={"tier": "l1", "keys": selected, "force": False}, allow_redirects=False
    ) as response:
        if response.status != 200:
            raise RuntimeError(
                f"Failed L1 preparation {response.status} {(await response.text())[:300]}"
            )
        receipt = await response.json()
    if receipt.get("ok") is not True or receipt["skipped"] or receipt["deleted"] != layout.missing:
        raise ValueError(f"L1 was busy or had already evicted the wrong keys: {receipt}")
    return receipt


async def replay(stack, plan, corpus, output, *, record_positions=False, target_measure=measure):
    rows = []
    async with Client(stack.cfg.http) as client:
        with (
            (stack.out / "requests.jsonl").open("x") as requests,
            (stack.out / "inputs.jsonl").open("x") as inputs,
        ):
            for i, (doc, layout) in enumerate(plan):
                n = layout.blocks * CHUNK
                prompt = corpus.pair(doc, n)
                entry = dict(doc=doc, a=prompt.a, b=prompt.b, layout=vars(layout))
                if record_positions:
                    entry["positions"] = layout.positions()
                append_jsonl(inputs, entry)
                await client.reset_gpu()
                goal = folder_bytes(stack.storage) + n * KV_BYTES
                a = await measure(client, stack, doc, "prime", prompt.a, n)
                append_jsonl(requests, a)
                if a["engine"]["local_compute"] != len(prompt.a):
                    raise ValueError("Priming request was not cold")
                await wait_store(stack, goal)
                await client.reset_gpu()
                receipt = await evict_known_keys(stack, client, a["id"], layout)
                b = await target_measure(client, stack, doc, "target", prompt.b, n, output)
                b.update(layout=vars(layout), eviction=receipt)
                append_jsonl(requests, b)
                rows.append(b)
                print(
                    doc,
                    f"{b['ttft_ms']:.2f} ms",
                    "MP tokens",
                    b["engine"]["external_kv_transfer"],
                    "read B",
                    b["block"]["read_bytes"],
                    flush=True,
                )
                dump(
                    stack.out / "progress.json",
                    dict(finished=i + 1, total=len(plan), updated=now()),
                )
                await asyncio.sleep(0.12)
    return rows


def validate(row, jobs, moves, *, searched=None):
    layout = Layout(**row["layout"])
    x = layout.features()
    if searched is not None:
        x = Features(searched, x.memory, x.full, x.disk)
    if len(jobs) != 1 or not jobs[0]["plans"]:
        raise ValueError(f"Unexpected lookup count for {row['doc']}")
    job = jobs[0]
    initial = job["plans"][0]
    if any(initial[k] != v for k, v in vars(x).items()):
        raise ValueError(f"Did not reproduce intended L1 hole: {initial} vs {x}")
    action = initial["action"]
    if row["mode"] in {"full", "memory", "none"} and row["mode"] != action:
        raise ValueError("Forced plan disagrees with policy trace")
    expect = {"full": x.full, "memory": x.memory, "none": 0}[action]
    disk = x.disk if action == "full" else 0
    actual = row["engine"]
    if (
        actual["local_cache_hit"]
        or actual["external_kv_transfer"] != expect * CHUNK
        or job["cells"] != expect
        or job["l2"] != disk
        or job["l1"] != expect - disk
    ):
        raise ValueError(f"Wrong prefix after {action}: {actual}, {job}")
    if job["submitted_bytes"] != disk * CHUNK * KV_BYTES or job["failed_objects"]:
        raise ValueError("Submitted bytes or L2 failures do not match plan")
    if disk and (
        row["block"]["read_bytes"] < disk * CHUNK * KV_BYTES or job["loaded_objects"] != disk
    ):
        raise ValueError("Missing completed L2 load or insufficient device traffic")
    retrieved = sum(m["bytes"] for m in moves if m["direction"] == "retrieve")
    if retrieved != expect * CHUNK * KV_BYTES:
        raise ValueError("Retrieve payload mismatch")
    row.update(jobs=jobs, transfers=moves, action=action, x=vars(x), key=x.key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    p.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    p.add_argument(
        "--mode",
        choices=("full", "memory", "none", "threshold", "bridge", "cost", *EXTENDED_MODES),
        required=True,
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--tokens", type=int, choices=(1, 32), default=1)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--threshold", type=int, default=1)
    p.add_argument("--table", type=Path)
    p.add_argument("--margin-ms", type=float, default=0.5)
    args = p.parse_args()
    plan = [
        (f"warm-hole-{args.seed}", Layout(16, 0, 4)),
        *cases(args.seed, args.repeats, args.probe, args.transfer),
    ]
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cfg = StackConfig(
        "tiered",
        mode=args.mode,
        capture_keys=True,
        invariant=True,
        threshold=args.threshold,
        margin_ms=args.margin_ms,
        table_path=str(args.table.resolve()) if args.table else None,
    )
    dump(out / "capture.json", [request_id(k, "prime") for k, _ in plan])
    with Stack(cfg, out, args.model) as stack:
        stack.start()
        rows = asyncio.run(replay(stack, plan, Corpus.from_dir(args.model), args.tokens))
        stack.check()
    jobs = trace_by_request(out / "mp.jsonl")
    moves = transfers_by_request(out / "mp.jsonl")
    with (out / "samples.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            validate(row, jobs.get(row["id"], []), moves.get(row["id"], []))
            if i:
                append_jsonl(f, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows) - 1,
            artifacts=["inputs.jsonl", "requests.jsonl", "stack.json", "mp.jsonl", "ready.json"],
        ),
    )


if __name__ == "__main__":
    main()
