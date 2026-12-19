"""Reproduce an APC vs recomputation disagreement, preserving per-token top-k scores."""

import argparse
import asyncio
import os
from pathlib import Path

from benchmark.matrix import append_jsonl
from benchmark.prompts import Corpus, prefix_length
from benchmark.stream import Client
from ops.batch import dump
from ops.stack import Stack, StackConfig
from profiling.evidence import metrics, request_id, verify_sources


async def replay(stack, out, args):
    doc = f"s{args.seed}-r0-d{args.length}"
    case = Corpus.from_dir(args.model).pair(doc, args.length)
    dump(out / "case.json", vars(case))
    rows = []
    with (out / "samples.jsonl").open("x", encoding="utf-8") as f:
        async with Client(stack.cfg.http) as client:
            for i in range(args.repeats):
                await client.reset_gpu()
                await client.request(request_id(doc, "prime", i), case.a)
                for path in ["gpu", "cold", "repeat_cold"]:
                    if path != "gpu":
                        await client.reset_gpu()
                    before = await metrics(client)
                    r = await client.request(
                        request_id(doc, path, i), case.b, args.tokens, logprobs=5 if i != 0 else 0
                    )
                    r.update(
                        path=path,
                        repeat=i,
                        engine=await verify_sources(client, before, len(case.b)),
                    )
                    if r["engine"]["local_cache_hit"] != (args.length if path == "gpu" else 0):
                        raise ValueError("Wrong APC path")
                    rows.append(r)
                    append_jsonl(f, r)
                gpu, cold, again = rows[-3:]
                j = prefix_length(gpu["output_ids"], cold["output_ids"])
                cmp2 = prefix_length(cold["output_ids"], again["output_ids"])
                print(
                    f"rep={i} common outputs hot/cold={j} cold/cold={cmp2} out of {args.tokens}",
                    flush=True,
                )
                if j < args.tokens and i:
                    print(j, gpu["top"][j], cold["top"][j], flush=True)
    dump(
        out / "result.json",
        {
            "ok": True,
            "samples": len(rows),
            "artifacts": ["case.json", "stack.json"],
            "matched": all(r["output_ids"] == rows[0]["output_ids"] for r in rows),
            "invariant": os.getenv("VLLM_BATCH_INVARIANT", "0"),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=1789)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    p.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    p.add_argument("--invariant", action="store_true")
    args = p.parse_args()
    os.environ["VLLM_BATCH_INVARIANT"] = str(int(args.invariant))
    with Stack(StackConfig("native", invariant=args.invariant), args.out, args.model) as stack:
        stack.start()
        asyncio.run(replay(stack, args.out, args))


if __name__ == "__main__":
    main()
