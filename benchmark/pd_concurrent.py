"""One fixed load: two simultaneous long questions during eight resident decodes."""

import argparse
import asyncio
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer

from benchmark.blend_concurrent import ConcurrentConfig, passed, quantile
from benchmark.blend_data import generate_long
from benchmark.hotpot import f1
from benchmark.pd_probe import Node, Pair, events, measure, notifications, settled
from benchmark.stream import Client
from ops.stack import Stack
from profiling.evidence import metrics, verify_sources


class Replica(Stack):
    def _launch(self, tag, args, env):
        if tag == "vllm":
            args = args + ["--shutdown-timeout", "20"]
            env = dict(env, KVLAB_BLEND_ROWS=str(self.out / "steps.jsonl"))
        return super()._launch(tag, args, env)


@dataclass(frozen=True)
class SplitNode(Node):
    blend: bool = False

    def transfer(self):
        producer = self.blend and not self.gpu
        return dict(super().transfer(), kv_connector_module_path="policy.pd_concurrent",
                    kv_connector="WholeProducer" if producer else "SplitConnector")

    def server(self, storage):
        args = super().server(storage)
        if self.blend:
            args[args.index("policy.serve")] = "policy.pd_concurrent"
            args += ["--engine-type", "blend"]
        return args

    def vllm(self, model):
        args = super().vllm(model)
        # One whole prompt per P forward. D has room for all ten streams.
        args[args.index("--max-num-seqs")+1] = "16" if self.gpu else "1"
        if self.gpu or self.blend:
            args += ["--worker-cls", "policy.blend_runtime.BatchBlendWorker"]
        return args


def stream(*parts):
    """Use client receipt times including the first-to-second token gap across GPUs."""
    stamps = [t for q in parts for t, n in zip(q["event_ns"], q["event_counts"], strict=True)
              for _ in range(n)]
    itl = [(b-a)/1e6 for a, b in zip(stamps, stamps[1:], strict=False)]
    q = dict(prompt_n=parts[0]["prompt_n"], ttft_ms=parts[0]["ttft_ms"],
             tpot_ms=mean(itl), itl_ms=itl, parts=parts)
    q["strict"] = passed(q) and quantile(itl, .99) <= 50
    return q


async def handoffs(p, d, pair, ready):
    waiting = {tag: asyncio.Event() for tag, _ in pair}

    async def dispatch():
        for _ in pair:
            rid = await asyncio.wait_for(ready.get(), 30)
            tag, = [t for t in waiting if "pdstore-"+t in rid]
            if waiting[tag].is_set():
                raise RuntimeError("Duplicate P completion")
            waiting[tag].set()

    async def request(tag, sample):
        salt = "handoff-" + tag
        first = await p.request("pdstore-"+tag, sample.target, 1,
                                cache_salt=salt, record_events=True)
        await waiting[tag].wait()
        rest = await d.request("pdload-"+tag, sample.target + first["output_ids"], 31,
                               cache_salt=salt, record_events=True)
        return stream(first, rest)

    _, *qa = await asyncio.gather(dispatch(), *(request(*item) for item in pair))
    return qa


def transfer(path, tag, n):
    start, written, stored, _ = measure(events(path, "pdstore-"+tag, "STORE"))
    read, end, loaded, restored = measure(events(path, "pdload-"+tag, "RETRIEVE"))
    if restored != n or not loaded or not stored or read < written:
        raise RuntimeError(f"Invalid transfer {tag}: {restored}/{n} tokens")
    return dict(store_bytes=stored, load_bytes=loaded, restored=restored,
                transfer_ms=1e3*((written-start)+(end-read)), handoff_ms=1e3*(end-start))


async def replay(arm, out, samples, tokenizer):
    dp = arm == "dp"
    eos = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    prompts = [tokenizer.encode("List the first hundred " + subject + " in order.").ids
               for subject in ("prime numbers", "positive integers", "even numbers", "squares",
                               "odd numbers", "multiples of three", "cubes", "powers of two")]
    rows = []
    async with AsyncExitStack() as ctx:
        clients = [await ctx.enter_async_context(Client(port, max_model_len=16384))
                   for port in (8016, 8017)]
        p, d = clients
        ready = None if dp else await ctx.enter_async_context(notifications(8097))
        paths = [out/"gpu0", out/"gpu1"] if dp else [out]
        logs = []
        for folder in paths:
            path = folder/"steps.jsonl"
            path.touch()
            logs.append(ctx.enter_context(path.open()))
        graph = [False]*len(paths)
        fp = ctx.enter_context((out/"requests.jsonl").open("x"))
        for j in [-1, *range(0, 64, 2)]:
            pair = [(f"qa{i:02d}" if j >= 0 else f"warm{i}", samples[i])
                    for i in ([1, 2] if j < 0 else [j, j+1])]
            if arm != "pd":
                await asyncio.gather(*(
                    (clients[i] if dp else p).request("kvseed-"+tag, sample.source)
                    for i, (tag, sample) in enumerate(pair)))
                await asyncio.sleep(1 if j < 0 else .1)
                for i in range(len(paths)):
                    await settled(clients[i], 8096+i)
            before = None if dp else await metrics(d)

            async def submit(pair):
                await asyncio.sleep(.150)
                if not dp:
                    return await handoffs(p, d, pair, ready)
                answers = await asyncio.gather(*(
                    clients[i].request("kvblend-"+tag, s.target, 32, record_events=True)
                    for i, (tag, s) in enumerate(pair)))
                return [stream(q) for q in answers]

            qa, *resident = await asyncio.gather(submit(pair), *(
                (clients[k % 2] if dp else d).request(
                    f"kvfull-bg{k}-{pair[0][0]}", ids, 96, record_events=True)
                for k, ids in enumerate(prompts)))
            overlap = all(b["first_ns"] < q["parts"][0]["sent_ns"] < b["last_ns"]
                          for b in resident for q in qa)
            record = dict(qa=qa, background=[stream(b) for b in resident], overlap=overlap)
            if not dp:
                n = sum(len(s.target) for _, s in pair)
                local = sum(map(len, prompts)) + len(pair)
                src = await verify_sources(d, before, n+local)
                if src["external_kv_transfer"] != n or src["local_compute"] != local:
                    raise RuntimeError(f"D recomputed prompt tokens: {src}")
                record.update(sources=src, state=await settled(d, 8096))
            steps = []
            for i, log in enumerate(logs):
                batch = [json.loads(line) for line in log]
                graph[i] |= any(e.get("decode_graph", False) for e in batch)
                steps.extend(batch)
            for (tag, s), q in zip(pair, qa, strict=True):
                ids = [t for part in q["parts"] for t in part["output_ids"]]
                end = next((k for k, t in enumerate(ids) if t in eos), len(ids))
                answer = tokenizer.decode(ids[:end]).strip()
                target_id = ("kvblend-" if dp else "pdstore-") + tag
                chunks = [e for e in steps if "active" in e
                          and any(target_id in x for x in e["batch"])]
                matches = [e["matched"] for e in steps if tag in e.get("rid", "")]
                if arm != "pd" and len(matches) != 1:
                    raise RuntimeError(f"Missing Blend decision for {tag}")
                if not dp and any(e["counts"] != [len(s.target)] for e in chunks):
                    raise RuntimeError("P did not execute a whole prompt")
                q.update(tag=tag, group=s.group, answer=answer, gold=s.answers,
                         f1=f1(answer, s.answers), matched=sum(matches), chunks=len(chunks),
                         skipped=sum(sum(e["counts"])-e["active"] for e in chunks))
                if j < 0 and arm != "pd" and not q["skipped"]:
                    raise RuntimeError("Warmup did not use Blend")
            print(pair[0][0], [round(q["ttft_ms"]) for q in qa], [q["skipped"] for q in qa],
                  overlap, graph, flush=True)
            if j >= 0:
                rows.append(record)
                fp.write(json.dumps(record)+"\n")
                fp.flush()
    return rows, all(graph)


def report(arm, rows, graph, out):
    qa = [q for r in rows for q in r["qa"]]
    bg = [q for r in rows for q in r["background"]]
    ttft = [q["ttft_ms"] for q in qa]
    first_gaps = [q["itl_ms"][0] for q in qa]
    bg_itl = [t for q in bg for t in q["itl_ms"]]
    itl = bg_itl + [t for q in qa for t in q["itl_ms"]]
    transfers = [transfer(out/"mp.jsonl", q["tag"], q["prompt_n"]) for q in qa] if arm != "dp" else []
    if transfers:
        with (out/"handoffs.jsonl").open("x") as fp:
            for q, x in zip(qa, transfers, strict=True):
                fp.write(json.dumps(dict(x, tag=q["tag"], group=q["group"]))+"\n")
    return dict(arm=arm, qa=len(qa), background=len(bg), enabled=sum(q["skipped"] > 0 for q in qa),
                overlap_pairs=sum(r["overlap"] for r in rows), decode_graph=graph,
                ttft_p50_ms=median(ttft), ttft_p95_ms=quantile(ttft, .95),
                itl_p99_ms=quantile(itl, .99), bg_itl_p99_ms=quantile(bg_itl, .99),
                strict_slo=sum(q["strict"] for q in qa+bg), requests=len(qa+bg),
                qa_slo=sum(q["strict"] for q in qa), bg_slo=sum(q["strict"] for q in bg),
                handoff_p50_ms=median(x["handoff_ms"] for x in transfers) if transfers else None,
                handoff_p95_ms=quantile([x["handoff_ms"] for x in transfers], .95) if transfers else None,
                transfer_mean_ms=mean(x["transfer_ms"] for x in transfers) if transfers else None,
                store_mean_bytes=mean(x["store_bytes"] for x in transfers) if transfers else None,
                load_mean_bytes=mean(x["load_bytes"] for x in transfers) if transfers else None,
                f1=100*mean(q["f1"] for q in qa),
                qa_ttft_pass=sum(q["ttft_ms"] <= max(1150, .14*q["prompt_n"]) for q in qa),
                first_gap_p50_ms=round(median(first_gaps), 3),
                first_gap_p95_ms=round(quantile(first_gaps, .95), 3),
                first_gap_over_50_ms=sum(ms > 50 for ms in first_gaps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("dp", "pd", "pd-blend"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/phase1_hotpot.jsonl"))
    args = parser.parse_args()
    model = Path(os.environ["MODEL_DIR"])
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    samples = list(generate_long(args.data, tokenizer))
    out = args.out.resolve()
    out.mkdir(parents=True)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    common = dict(gpu_bytes=2 << 30, eager=False, stock_policy=True)
    with ExitStack() as ctx:
        if args.arm == "dp":
            replicas = []
            for i in range(2):
                folder = out/f"gpu{i}"
                folder.mkdir()
                cfg = ConcurrentConfig("l1", gpu=i, arm="joint", l1_gib=4, trace=False,
                                       http=8016+i, admin=8096+i, mp=5576+i, **common)
                replicas.append(ctx.enter_context(Replica(cfg, folder, model)))
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(Stack.start, replicas))
        else:
            os.environ["KVLAB_BLEND_ROWS"] = str(out/"steps.jsonl")
            cfg = SplitNode("l1", blend=args.arm == "pd-blend", l1_gib=8, trace=True,
                            http=8016, admin=8096, mp=5576, **common)
            stack = ctx.enter_context(Pair(cfg, out, model))
            stack.start()
        rows, graph = asyncio.run(replay(args.arm, out, samples, tokenizer))
    result = report(args.arm, rows, graph, out)
    print(result)
    with (out/"summary.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(result))
        writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})


if __name__ == "__main__":
    main()
