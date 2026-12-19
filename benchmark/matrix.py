"""Rebuild a known cache state and measure the same tokenized B prompt in every arm."""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from benchmark.prompts import KV_BYTES, Corpus, paired_cases
from benchmark.stream import Client
from ops.batch import dump, now
from ops.stack import Stack, StackConfig
from profiling.evidence import (
    block_io,
    delta,
    metrics,
    path_check,
    request_id,
    trace_by_request,
    transfers_by_request,
    verify_sources,
)


def append_jsonl(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    handle.flush()


def folder_bytes(root):
    return sum(file.stat().st_size for file in root.rglob("*") if file.is_file())


async def wait_store(stack, goal, timeout=45):
    if stack.cfg.tier not in {"tiered", "disk"}:
        await asyncio.sleep(0.12)
        return
    start = time.monotonic()
    stable = 0
    while True:
        stack.check()
        try:
            payload = folder_bytes(stack.storage)
        except FileNotFoundError:
            payload = 0
        if payload >= goal and block_io(stack.storage)["pending"] == 0:
            stable += 1
            if stable >= 3:
                return
        else:
            stable = 0
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Store did not settle. Observed {payload}, expected >= {goal}")
        await asyncio.sleep(0.06)


async def measure(client, stack, doc, role, ids, n, output=1, skip=False):
    stack.check()
    rid = request_id(doc, role)
    before = await metrics(client)
    host = block_io(stack.out)
    row = await client.request(rid, ids, output, skip=skip)
    row["block"] = delta(block_io(stack.out), host)
    row["engine"] = await verify_sources(client, before, len(ids))
    row.update(
        doc=doc, role=role, shared=n, tier=stack.cfg.tier, mode=stack.cfg.mode, output_n=output
    )
    return row


async def exercise(args, stack, corpus, cases):
    cfg, out = stack.cfg, stack.out
    rows = []
    async with (
        Client(cfg.http) as client,
        _Writer(out / "requests.jsonl") as records,
        _Writer(out / "inputs.jsonl") as prompts,
    ):
        for i, (doc, n) in enumerate(cases):
            warm = i < args.warmups
            pair = corpus.pair(doc, n)
            append_jsonl(prompts, dict(doc=doc, shared=n, a=pair.a, b=pair.b, warm=warm))
            await client.reset_gpu()
            goal = (folder_bytes(stack.storage) if stack.storage.exists() else 0) + n * KV_BYTES
            a = await measure(client, stack, doc, "prime", pair.a, n)
            append_jsonl(records, a)
            await wait_store(stack, goal)
            gpu = await measure(client, stack, doc, "gpu", pair.b, n, args.tokens)
            append_jsonl(records, gpu)
            await asyncio.sleep(0.06)
            await client.reset_gpu()
            b = await measure(client, stack, doc, "target", pair.b, n, args.tokens)
            append_jsonl(records, b)
            if cfg.tier != "native" and args.skip_control:
                await asyncio.sleep(0.08)
                await client.reset_gpu()
                control = await measure(client, stack, doc, "skip", pair.b, n, args.tokens, True)
                append_jsonl(records, control)
            else:
                control = None
            rows.append((warm, a, gpu, b, control))
            print(
                doc,
                "GPU/target ms",
                round(gpu["ttft_ms"], 2),
                round(b["ttft_ms"], 2),
                "local/external",
                b["engine"]["local_cache_hit"],
                b["engine"]["external_kv_transfer"],
                "device_B",
                b["block"]["read_bytes"],
                flush=True,
            )
            dump(
                out / "progress.json",
                dict(finished=i + 1, total=len(cases), doc=doc, updated=now()),
            )
            await asyncio.sleep(0.08)
    return rows


class _Writer:
    def __init__(self, path):
        self.path = path

    async def __aenter__(self):
        self.handle = self.path.open("x", encoding="utf-8")
        return self.handle

    async def __aexit__(self, *_):
        self.handle.close()


def evaluate(cfg, out, rows):
    jobs = trace_by_request(out / "mp.jsonl") if cfg.tier != "native" else {}
    transfers = transfers_by_request(out / "mp.jsonl") if cfg.tier != "native" else {}
    results = []
    for warm, a, gpu, b, control in rows:
        for row in (a, gpu, b, control):
            if row:
                row["jobs"] = jobs.get(row["id"], [])
                row["transfers"] = transfers.get(row["id"], [])
        b["prime_transfers"] = a["transfers"]
        if (
            cfg.tier == "native"
            or cfg.mode == "none"
            or (cfg.mode == "memory" and cfg.tier == "disk")
        ):
            want = "compute"
        elif cfg.tier == "disk":
            want = "disk"
        else:
            want = "l1"
        for row, path in ((a, "compute"), (gpu, "gpu"), (b, want), (control, "compute")):
            if row:
                row["path"] = path_check(row, path)
        if (
            gpu["output_ids"] != b["output_ids"]
            or control
            and control["output_ids"] != b["output_ids"]
        ):
            raise ValueError(f"Greedy tokens differ on {b['doc']}. Inspect requests.jsonl")
        if cfg.tier != "native" and not b["jobs"]:
            raise ValueError("No external request association on a cold GPU")
        if cfg.mode in {"none", "memory"} and cfg.tier == "disk":
            if not any(
                p["disk"] and p["action"] == cfg.mode for j in b["jobs"] for p in j["plans"]
            ):
                raise ValueError("Expected actual post-lookup decline on a disk candidate")
        if not warm:
            b.update(
                gpu_ttft_ms=gpu["ttft_ms"],
                prime_ttft_ms=a["ttft_ms"],
                skip_ttft_ms=control["ttft_ms"] if control else None,
                gpu_id=gpu["id"],
                prime_id=a["id"],
            )
            results.append(b)
    with (out / "samples.jsonl").open("x", encoding="utf-8") as handle:
        for row in results:
            append_jsonl(handle, row)
    artifacts = ["stack.json", "ready.json", "inputs.jsonl", "requests.jsonl"]
    if cfg.tier != "native":
        artifacts.append("mp.jsonl")
    dump(out / "result.json", dict(ok=True, samples=len(results), artifacts=artifacts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", choices=("native", "l1", "disk", "tiered"), required=True)
    p.add_argument("--mode", choices=("full", "memory", "none"), default="full")
    p.add_argument("--seed", type=int, default=811)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--tokens", type=int, choices=(1, 8, 32, 128), default=1)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--skip-control", action="store_true")
    p.add_argument("--graphs", action="store_true")
    p.add_argument("--invariant", action="store_true")
    p.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    p.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    args = p.parse_args()
    if args.model is None or args.out is None:
        p.error("Specify --model and --out or MODEL_DIR and KVLAB_ATTEMPT")
    if args.warmups < 0 or any(n % 256 or n < 256 or n > 8192 for n in args.lengths):
        p.error("Use aligned lengths between 256 and 8192")
    args.out.mkdir(exist_ok=True, parents=True)
    warmup = [(f"warm-{args.seed}-{i}", max(args.lengths)) for i in range(args.warmups)]
    cases = warmup + paired_cases(args.seed, args.lengths, args.repeats)
    corpus = Corpus.from_dir(args.model)
    cfg = StackConfig(
        args.tier,
        mode=args.mode,
        gpu=args.gpu,
        http=args.port,
        eager=not args.graphs,
        invariant=args.invariant,
    )
    with Stack(cfg, args.out, args.model) as stack:
        stack.start()
        rows = asyncio.run(exercise(args, stack, corpus, cases))
        stack.check()
    evaluate(cfg, args.out, rows)


if __name__ == "__main__":
    main()
