"""Two independent TP=1 services sharing one host MP L1. Controlled correctness diagnostics."""

import argparse
import asyncio
import os
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

from benchmark.matrix import append_jsonl
from benchmark.mixed import settle
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, ids_digest
from benchmark.stream import Client
from ops.batch import dump, now
from ops.stack import Stack, StackConfig, check_port_free, wait_service
from profiling.evidence import (
    metrics,
    request_id,
    trace_by_request,
    transfers_by_request,
    verify_sources,
)

LENGTHS = (1024, 4096, 8192)
REPEATS = 3
CONTENTION = 8


class PairStack(Stack):
    """Bind both physical devices in MP, but expose exactly one to each model worker."""

    def _launch(self, tag, args, env):
        if tag == "mp":
            env = dict(env, CUDA_VISIBLE_DEVICES="0,1")
        elif tag == "vllm":
            self.primary_env = env.copy()
        return super()._launch(tag, args, env)

    def start(self):
        second = replace(self.cfg, gpu=1, http=8001)
        check_port_free(second.http)
        super().start()
        args = second.vllm(self.model)
        proc = self._launch("vllm1", args, dict(self.primary_env, CUDA_VISIBLE_DEVICES="1"))
        wait_service(proc, 780, lambda: self.models(second.http), "vllm1")
        self.check()
        info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        if len(info) != 2 or any(int(s.split(",")[2]) < 14000 for s in info):
            raise ValueError("Both model instances must be resident")
        dump(
            self.out / "pair.json",
            dict(
                primary=asdict(self.cfg),
                secondary=asdict(second),
                vllm1=args,
                mp_devices=[0, 1],
                models=[[0], [1]],
                ready=now(),
                devices=info,
                pids={k: p.pid for k, p in self.procs.items()},
            ),
        )
        return self


async def send(client, doc, role, ids, count, salt, expected, log):
    before = await metrics(client)
    tok = await client.request(request_id(doc, role), ids, count, cache_salt=salt)
    e = await verify_sources(client, before, len(ids))
    tok.update(engine=e, doc=doc, role=role, output_n=count, cohort=salt)
    append_jsonl(log, tok)
    if (
        e["local_cache_hit"] != 0
        or e["external_kv_transfer"] != expected
        or e["local_compute"] != len(ids) - expected
    ):
        raise ValueError(f"{doc}/{role}: expected cold APC and {expected} external tokens, got {e}")
    return tok


def inputs(corpus, out):
    """Keep the actual prefixes and questions for offline verification."""
    layout = {f"peer-{rep}-{i}-{n}": n for rep in range(REPEATS) for i in (0, 1) for n in LENGTHS}
    layout.update({f"peer-contend-{rep}-{i}": 4096 for rep in range(CONTENTION) for i in (0, 1)})
    pairs = {k: corpus.pair(k, n) for k, n in layout.items()}
    if len({ids_digest(p.a[:CHUNK]) for p in pairs.values()}) != len(pairs):
        raise ValueError("Two dual cases share a first chunk")
    with (out / "inputs.jsonl").open("x", encoding="utf-8") as stream:
        for pair in pairs.values():
            append_jsonl(stream, asdict(pair))
    return pairs


async def run(stack, pairs):
    out = stack.out
    results = []
    async with Client(8000) as c0, Client(8001) as c1:
        clients = [c0, c1]
        with (out / "requests.jsonl").open("x", encoding="utf-8") as log:
            for rep in range(REPEATS):
                for n in LENGTHS:
                    for source in (0, 1) if rep % 2 == 0 else (1, 0):
                        dest = 1 - source
                        doc = f"peer-{rep}-{source}-{n}"
                        pair = pairs[doc]
                        a = await send(clients[source], doc, "writer", pair.a, 1, "lab-A", 0, log)
                        await settle(stack, c0)
                        # Same token prefix in a different synthetic namespace must not hit.
                        other = await send(
                            clients[dest], doc, "isolated", pair.b, 32, "lab-B", 0, log
                        )
                        await settle(stack, c0)
                        await clients[dest].reset_gpu()
                        shared = await send(
                            clients[dest], doc, "reader", pair.b, 32, "lab-A", n, log
                        )
                        if (
                            shared["output_ids"] != other["output_ids"]
                            or shared["prompt_sha256"] != other["prompt_sha256"]
                        ):
                            raise ValueError("Same input did not reproduce the isolated output")
                        shared.update(
                            check="reuse",
                            source=source,
                            dest=dest,
                            shared=n,
                            writer=a["id"],
                            isolated=other["id"],
                            isolated_ms=other["ttft_ms"],
                        )
                        results.append(shared)
                        dump(out / "progress.json", dict(finished=len(results), updated=now()))
                        print(
                            doc,
                            "shared ms",
                            round(shared["ttft_ms"], 2),
                            "cold",
                            round(other["ttft_ms"], 2),
                            flush=True,
                        )
            for rep in range(CONTENTION):
                n = 4096
                prompts = [pairs[f"peer-contend-{rep}-{i}"] for i in (0, 1)]
                writers = await asyncio.gather(
                    *[
                        send(clients[i], p.doc, "writer", p.a, 1, "lab-C", 0, log)
                        for i, p in enumerate(prompts)
                    ]
                )
                observations = {}
                for simultaneous in (False, True) if rep % 2 == 0 else (True, False):
                    await settle(stack, c0)
                    await asyncio.gather(c0.reset_gpu(), c1.reset_gpu())
                    tag = "paired" if simultaneous else "single"

                    async def issue(index, role=tag, inputs=prompts):
                        p = inputs[index]
                        return await send(
                            clients[1 - index], p.doc, role, p.b, 32, "lab-C", p.prefix, log
                        )

                    measured = (
                        await asyncio.gather(issue(0), issue(1))
                        if simultaneous
                        else [await issue(0), await issue(1)]
                    )
                    if simultaneous and max(r["sent_ns"] for r in measured) >= min(
                        r["first_ns"] for r in measured
                    ):
                        raise ValueError("Did not overlap the two TTFT intervals")
                    observations[tag] = measured
                for i, row in enumerate(observations["paired"]):
                    ref = observations["single"][i]
                    if row["output_ids"] != ref["output_ids"]:
                        raise ValueError("Contention replay mismatch")
                    row.update(
                        check="contention",
                        source=i,
                        dest=1 - i,
                        shared=n,
                        writer=writers[i]["id"],
                        single=ref["id"],
                        single_ms=ref["ttft_ms"],
                        rep=rep,
                    )
                    results.append(row)
                dump(out / "progress.json", dict(finished=len(results), updated=now()))
            post = await settle(stack, c0)
    dump(out / "post.json", post)
    return results


def confirm(row, jobs, transfers):
    writes = [t for t in transfers[row["writer"]] if t["direction"] == "store"]
    reads = [t for t in transfers[row["id"]] if t["direction"] == "retrieve"]
    n = row["shared"]
    for records, index in ((writes, row["source"]), (reads, row["dest"])):
        if (
            not records
            or sum(t["bytes"] for t in records) != n * KV_BYTES
            or {t["device"] for t in records} != {f"cuda:{index}"}
        ):
            raise ValueError(f"{row['doc']}: wrong device or payload {records}")
    src, dst = ({t["engine_id"] for t in rs} for rs in (writes, reads))
    if len(src) != 1 or len(dst) != 1 or None in src | dst or src & dst:
        raise ValueError("Missing distinct engine IDs")
    if sum(q["l1"] for q in jobs[row["id"]]) * 256 != n:
        raise ValueError("No matching L1 prefetch hit")
    if row["check"] == "reuse" and any(
        t["direction"] == "retrieve" for t in transfers.get(row["isolated"], [])
    ):
        raise ValueError("Unexpected Retrieve on the isolated request")
    row.update(write=writes, read=reads, jobs=jobs[row["id"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    p.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    a = p.parse_args()
    out = a.out.resolve()
    pairs = inputs(Corpus.from_dir(a.model), out)
    cfg = StackConfig("l1", gpu_bytes=4 << 30, eager=False, invariant=True, reset=True)
    with PairStack(cfg, out, a.model) as stack:
        stack.start()
        rows = asyncio.run(run(stack, pairs))
        stack.check()
    jobs = trace_by_request(out / "mp.jsonl")
    transfers = transfers_by_request(out / "mp.jsonl")
    with (out / "samples.jsonl").open("x", encoding="utf-8") as file:
        for r in rows:
            confirm(r, jobs, transfers)
            append_jsonl(file, r)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows),
            artifacts=[
                "inputs.jsonl",
                "requests.jsonl",
                "ready.json",
                "stack.json",
                "pair.json",
                "mp.jsonl",
                "post.json",
            ],
        ),
    )


if __name__ == "__main__":
    main()
