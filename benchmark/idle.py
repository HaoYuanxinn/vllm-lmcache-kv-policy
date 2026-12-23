"""Replay the expensive part of the fixed trace, one prompt at a time."""

import json

from benchmark.mooncake import load
from benchmark.precision_run import percentile
from benchmark.prompts import ids_digest
from benchmark.stream import Client
from ops.batch import dump
from profiling.evidence import request_id


async def run(stack, args):
    async with Client(stack.cfg.http, max_model_len=16384) as client:
        if args.recall:
            from benchmark.recall import check

            await check(stack, client, args)
        if not args.floor_from:
            return
        with args.floor_from.open() as f:
            previous = sorted((r for r in map(json.loads, f) if r["index"] >= 128),
                              key=lambda r: r["index"])
        plan = load(args.data / "toolagent_trace.jsonl")
        cases = [r for r in previous if r["prompt_n"] - r["cached"] >= 9300]
        if len(previous) != 512 or len(cases) != 41:
            raise ValueError("Expected the first-stage mixed precision trace")
        rows = []
        # Compile the prefill path before measuring. Salts isolate shared blocks.
        await client.request(request_id("warm"), plan[0][1], cache_salt="idle-warmup")
        for r in cases:
            index, cached = r["index"], r["cached"]
            ids = plan[index][1]
            if ids_digest(ids) != r["prompt_sha256"]:
                raise ValueError(f"Prompt mismatch at {index}")
            salt = request_id("idle", index)
            # Prime exactly the previous hit, followed by an unrelated partial block.
            await client.request(request_id("prime", index), ids[:cached] + [77], cache_salt=salt)
            row = await client.request(request_id("single", index), ids, cache_salt=salt)
            if row["cached"] != cached:
                raise RuntimeError(f"Unexpected prefix for {index}: {row['cached']} vs {cached}")
            rows.append(dict(index=index, new=len(ids)-cached, cached=cached, ttft_ms=row["ttft_ms"]))
            print("idle", rows[-1], flush=True)
        times = [r["ttft_ms"] for r in rows]
        result = dict(budget=args.budget, n=len(rows), p95_ms=percentile(times, 95),
                      min_ms=min(times), max_ms=max(times), misses=sum(t > 1150 for t in times))
        dump(stack.out / "idle.json", dict(**result, rows=rows))
        print("idle result", result, flush=True)
