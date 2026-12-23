"""Paired, single-request CacheBlend generation on one RTX 4090."""

import argparse
import asyncio
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer

from benchmark.blend_data import generate
from benchmark.hotpot import f1
from benchmark.stream import Client
from ops.stack import Stack, StackConfig


class SingleConfig(StackConfig):
    def transfer(self):
        return dict(super().transfer(), kv_connector="BlendConnector",
                    kv_connector_module_path="policy.blend_connector")

    def server(self, storage):
        return super().server(storage) + ["--engine-type", "blend"]

    def vllm(self, model):
        args = super().vllm(model, max_num_batched_tokens=16384, kv_dtype="fp8_e4m3",
                            max_model_len=16384, max_num_seqs=1, chunked=False)
        args[args.index("--block-size") + 1] = "32"
        return args + ["--attention-backend", "FLASHINFER", "--kv-cache-dtype-skip-layers", "0",
                       "--worker-cls", "policy.blend_runtime.BlendWorker"]


def summary(rows):
    def p95(numbers):
        return sorted(numbers)[math.ceil(len(numbers)*.95) - 1]

    total = sum(r["n"] for r in rows)
    out = dict(group=rows[0]["group"], count=len(rows), tokens=total,
               matched_pct=100 * sum(r["matched"] for r in rows) / total,
               skipped_pct=100 * (1 - sum(r["deep_rows"] for r in rows) / (26 * total)))
    for path in ("full", "blend"):
        ms = [r[path]["ttft_ms"] for r in rows]
        out[path+"_median_ms"] = median(ms)
        out[path+"_p95_ms"] = p95(ms)
        out[path+"_f1"] = 100 * mean(r[path]["f1"] for r in rows)
    for stat in ("median", "p95"):
        out[stat+"_speedup"] = out[f"full_{stat}_ms"] / out[f"blend_{stat}_ms"]
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


async def run(stack, samples, tokenizer, trace):
    ends = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    async with Client(stack.cfg.http, max_model_len=16384) as api:
        async def pair(s, tag, warm=False):
            await api.request("kvseed-"+tag, s.source)
            await api.reset_gpu()
            # STORE queues an asynchronous fingerprint index update.
            await asyncio.sleep(1 if warm else .1)
            paths = ("full", "blend") if s.index % 2 == 0 else ("blend", "full")
            n = len(s.target)
            rec = dict(group=s.group, index=s.index, n=n, answers=s.answers)
            for path in paths:
                result = await api.request("kv"+path+"-"+tag, s.target, 2 if warm else 32)
                await api.reset_gpu()
                if result["cached"]:
                    raise RuntimeError("Unexpected GPU/prefix hit")
                ids = result["output_ids"]
                stop = next((j for j, tok in enumerate(ids) if tok in ends), len(ids))
                text = tokenizer.decode(ids[:stop]).strip()
                rec[path] = dict(ttft_ms=result["ttft_ms"], answer=text,
                                 f1=f1(text, s.answers), ids=ids, sha=result["prompt_sha256"])
            stat = json.loads(trace.read_text().splitlines()[-1])
            if "kvblend-"+tag not in stat["rid"] or stat["n"] != n:
                raise RuntimeError("Missing worker evidence for "+tag)
            active = stat["shapes"][0][1]
            if stat["shapes"] != [[n, active, active]] + [[active]*3]*26:
                raise RuntimeError("Inconsistent projection, attention or MLP row counts")
            rec.update(matched=stat["matched"], deep_rows=sum(x[0] for x in stat["shapes"][1:]))
            print(tag, n, stat["matched"], active, *(round(rec[p]["ttft_ms"], 2) for p in ("full","blend")))
            return rec

        warm = await pair(next(s for s in samples if s.group == "8k"), "warm", True)
        if warm["deep_rows"] == 26 * warm["n"]:
            raise RuntimeError("Warmup did not exercise sparse generation")
        with (stack.out / "pairs.jsonl").open("x") as fp, (stack.out / "summary.csv").open("x", newline="") as out:
            writer = None
            for group in ("8k", "12k", "hotpot"):
                rows = []
                for s in samples:
                    if s.group == group:
                        rec = await pair(s, f"{group}-{s.index}")
                        fp.write(json.dumps(rec) + "\n")
                        fp.flush()
                        rows.append(rec)
                report = summary(rows)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(report))
                    writer.writeheader()
                writer.writerow(report)
                out.flush()
                print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/phase1_hotpot.jsonl"))
    parser.add_argument("--v-diff-pct", type=int, choices=(15, 20),
                        help="Rank by V difference at this percentage instead of K at 15%%")
    args = parser.parse_args()
    model = Path(os.environ["MODEL_DIR"])
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    samples = list(generate(args.data, tokenizer))
    cfg = SingleConfig("tiered", gpu_bytes=4 << 30, l1_gib=4, eager=True, stock_policy=True, trace=False)
    args.out.mkdir(parents=True)
    trace = args.out.resolve() / "shapes.jsonl"
    os.environ["KVLAB_BLEND_V_PCT"] = str(args.v_diff_pct or 0)
    (args.out / "selection.json").write_text(json.dumps({
        "score": "V" if args.v_diff_pct else "K", "recompute_pct": args.v_diff_pct or 15
    }))
    os.environ["KVLAB_BLEND_ROWS"] = str(trace)
    with Stack(cfg, args.out, model) as stack:
        stack.start()
        asyncio.run(run(stack, samples, tokenizer, trace))


if __name__ == "__main__":
    main()
