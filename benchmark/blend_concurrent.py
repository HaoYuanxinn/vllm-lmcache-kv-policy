"""Replay the same 64 long QA requests during two ongoing decode streams."""

import argparse
import asyncio
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer

from benchmark.blend_data import generate_long
from benchmark.hotpot import f1
from benchmark.stream import Client
from ops.stack import Stack, StackConfig


@dataclass(frozen=True)
class ConcurrentConfig(StackConfig):
    arm: str = "full"

    def transfer(self):
        connector = "BlendConnector" if self.arm == "full" else "BatchBlendConnector"
        return dict(super().transfer(), kv_connector=connector,
                    kv_connector_module_path="policy.blend_connector")

    def server(self, storage):
        return super().server(storage) + ["--engine-type", "blend"]

    def vllm(self, model):
        chunked = self.arm != "whole"
        args = super().vllm(model, max_num_batched_tokens=2048 if chunked else 16384,
                            kv_dtype="fp8_e4m3", max_model_len=16384,
                            max_num_seqs=16, chunked=chunked)
        args[args.index("--block-size") + 1] = "32"
        # No approximate or half-populated pages can enter global APC.
        args[args.index("--enable-prefix-caching")] = "--no-enable-prefix-caching"
        args += ["--attention-backend", "FLASHINFER", "--kv-cache-dtype-skip-layers", "0",
                 "--worker-cls", "policy.blend_runtime.BatchBlendWorker",
                 "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}']
        if chunked:
            args += ["--scheduler-cls", "policy.scheduler.JointScheduler"]
        return args


def quantile(values, p):
    return sorted(values)[math.ceil(len(values)*p) - 1]


def passed(row):
    return row["ttft_ms"] <= max(1150, .14*row["prompt_n"]) and row["tpot_ms"] <= 45


def summarize(arm, rows, graph):
    targets = [r["target"] for r in rows]
    bg = [q for r in rows for q in r["background"]]
    requests = targets + bg
    ttft = [q["ttft_ms"] for q in targets]
    itl = [ms for q in requests for ms in q["itl_ms"]]
    enabled = [r for r in rows if r["skipped"] > 0]
    return dict(arm=arm, n=len(rows), enabled=len(enabled),
                fallback=len(rows)-len(enabled) if arm != "full" else 0,
                ttft_p50_ms=median(ttft), ttft_p95_ms=quantile(ttft, .95),
                itl_p99_ms=quantile(itl, .99),
                bg_itl_p99_ms=quantile([ms for q in bg for ms in q["itl_ms"]], .99),
                slo=sum(map(passed, requests)), requests=len(requests),
                qa_slo=sum(map(passed, targets)), f1=100*mean(r["f1"] for r in rows),
                enabled_f1=100*mean(r["f1"] for r in enabled) if enabled else None,
                overlap=sum(r["overlap"] for r in rows), decode_graph=graph,
                merged=sum(q["merged"] for q in requests),
                mixed_steps=sum(r["mixed"] for r in rows),
                skipped_pct=100*sum(r["skipped"] for r in rows)/sum(r["prompt_n"] for r in targets))


async def replay(stack, samples, tokenizer):
    arm = stack.cfg.arm
    mode = "kvfull" if arm == "full" else "kvblend"
    eos = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    prompts = [tokenizer.encode("List the first hundred " + subject + " in order.").ids
               for subject in ("prime numbers", "positive integers")]
    events = stack.out / "steps.jsonl"
    events.touch()
    graph = False
    async with Client(stack.cfg.http, max_model_len=16384) as api:
        with events.open() as traces, (stack.out / "requests.jsonl").open("x") as fp:
            rows = []
            for i, sample in enumerate([samples[1], *samples], start=-1):
                tag = "warm" if i < 0 else f"qa{i:02d}"
                await api.request("kvseed-"+tag, sample.source)
                await asyncio.sleep(1 if i < 0 else .1)
                # Fixed arrivals within each episode. No dependence on
                # predicted output length, completion order or cache hits.
                async def submit(tag, sample):
                    await asyncio.sleep(.150)
                    return await api.request(f"{mode}-{tag}", sample.target, 32, record_events=True)

                target, *bg = await asyncio.gather(submit(tag, sample), *(
                    api.request(f"kvfull-bg{j}-{tag}", prompt, 64, record_events=True)
                    for j, prompt in enumerate(prompts)))
                for q in [target, *bg]:
                    if q["merged"]:
                        # Same client-visible ITL convention as the Mooncake run.
                        # Tokens in one SSE delta share a receipt timestamp.
                        events = zip(q["event_ns"], q["event_counts"], strict=True)
                        times = [t for t, count in events for _ in range(count)]
                        q["itl_ms"] = [(b-a)/1e6 for a, b in zip(times, times[1:], strict=False)]
                overlap = all(q["first_ns"] < target["sent_ns"] < q["last_ns"] for q in bg)
                records = [json.loads(line) for line in traces]
                graph |= any(e.get("decode_graph", False) for e in records)
                matches = [e["matched"] for e in records if f"kvblend-{tag}" in e.get("rid","")]
                steps = [e for e in records if "active" in e]
                if arm != "full" and len(matches) != 1:
                    raise RuntimeError(f"Missing Blend decision for {tag}: {records[:2]}")
                ids = target["output_ids"]
                end = next((j for j, t in enumerate(ids) if t in eos), len(ids))
                answer = tokenizer.decode(ids[:end]).strip()
                row = dict(index=i, group=sample.group, target=target, background=bg,
                           overlap=overlap, answer=answer, gold=sample.answers,
                           f1=f1(answer, sample.answers), matched=sum(matches),
                           skipped=sum(sum(e["counts"])-e["active"] for e in steps),
                           mixed=sum(e["decode"] > 0 for e in steps), chunks=len(steps))
                print(tag, sample.group, round(target["ttft_ms"]), row["matched"],
                      row["skipped"], row["chunks"], row["mixed"], overlap, graph, flush=True)
                if i < 0:
                    if arm != "full" and not row["skipped"]:
                        raise RuntimeError("Warmup did not use Blend")
                    continue
                rows.append(row)
                fp.write(json.dumps(row)+"\n")
                fp.flush()
    return summarize(arm, rows, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["full", "whole", "joint"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/phase1_hotpot.jsonl"))
    args = parser.parse_args()
    model = Path(os.environ["MODEL_DIR"])
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    samples = list(generate_long(args.data, tokenizer))
    cfg = ConcurrentConfig("tiered", arm=args.arm, gpu_bytes=2 << 30, l1_gib=4,
                           eager=False, stock_policy=True, trace=False)
    args.out.mkdir(parents=True)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["KVLAB_BLEND_ROWS"] = str(args.out.resolve() / "steps.jsonl")
    os.environ["KVLAB_BUDGET_LOG"] = str(args.out.resolve() / "budgets.json")
    with Stack(cfg, args.out, model) as stack:
        stack.start()
        report = asyncio.run(replay(stack, samples, tokenizer))
    print(report)
    with (args.out / "summary.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(report))
        writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in report.items()})


if __name__ == "__main__":
    main()
