"""Single P→D handoffs via one host-resident LMCache MP server, no load sweep."""

import argparse
import asyncio
import csv
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

from aiohttp import web
from tokenizers import Tokenizer

from benchmark.blend_data import generate_long
from benchmark.mixed import occupancy
from benchmark.stream import Client
from ops.batch import dump
from ops.stack import Stack, StackConfig, check_port_free, wait_service
from profiling.evidence import metrics, verify_sources


@dataclass(frozen=True)
class Node(StackConfig):
    mixed: bool = True

    def transfer(self):
        config = super().transfer()
        config.update(kv_connector="ProbeConnector", kv_connector_module_path="policy.pd_probe",
                      kv_role="kv_consumer" if self.gpu else "kv_producer")
        config["kv_connector_extra_config"]["lmcache.mp.save_unfull_chunk"] = True
        return config

    def vllm(self, model):
        args = super().vllm(model, max_num_batched_tokens=2048 if self.gpu else 16384,
                            max_model_len=16384, max_num_seqs=4, chunked=bool(self.gpu),
                            kv_dtype="fp8_e4m3" if self.mixed else "auto")
        args[args.index("--block-size")+1] = "32"
        args[args.index("--enable-prefix-caching")] = "--no-enable-prefix-caching"
        args += ["--attention-backend", "FLASHINFER", "--shutdown-timeout", "20",
                 "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}']
        if self.mixed:
            args += ["--kv-cache-dtype-skip-layers", "0"]
        return args


class Pair(Stack):
    def _launch(self, tag, args, env):
        if tag == "mp":
            return super()._launch(tag, args, dict(env, CUDA_VISIBLE_DEVICES="0,1"))
        self.decode = replace(self.cfg, gpu=1, http=self.cfg.http+1)
        check_port_free(self.decode.http)
        cmd = self.decode.vllm(self.model)
        dump(self.out / "decode.json", cmd)
        super()._launch("decode", cmd, dict(env, CUDA_VISIBLE_DEVICES="1"))
        return super()._launch(tag, args, dict(
            env, LMCACHE_REQUEST_TELEMETRY_TYPE="fastapi",
            LMCACHE_REQUEST_TELEMETRY_ENDPOINT=f"http://127.0.0.1:{self.cfg.admin+1}/stored"))

    def start(self):
        super().start()
        wait_service(self.procs["decode"], 360, lambda: self.models(self.decode.http), "decode")


def events(path, rid, phase):
    rows = [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n") and rid in line]
    return [r for r in rows if rid in r.get("session", "") and
            r.get("event", "").startswith("MP_"+phase+"_")]


def measure(rows):
    starts = [r for r in rows if r["event"].endswith("_START")]
    ends = [r for r in rows if r["event"].endswith("_END")]
    if not starts or len(starts) != len(ends):
        raise RuntimeError(f"Incomplete transfer trace: {rows}")
    return (min(r["ts"] for r in starts), max(r["ts"] for r in ends),
            sum(r["meta"]["total_bytes"] for r in ends),
            sum(r["meta"]["num_tokens"] for r in ends))


@asynccontextmanager
async def notifications(port):
    # The event trace is drained in batches. Trigger D from the producer's
    # completion notification instead, then check actual hit counts separately.
    ready = asyncio.Queue()

    async def stored(request):
        message = await request.json()
        if message["event"] == "request_store_finished":
            for rid in message["request_ids_set"]:
                if "pdstore-" in rid:
                    ready.put_nowait(rid)
        return web.Response()

    app = web.Application()
    app.router.add_post("/stored", stored)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        yield ready
    finally:
        await runner.cleanup()


async def settled(api, admin):
    deadline = time.monotonic()+5
    while True:
        state = await occupancy(api, admin)
        if not any(state[k] for k in ("read_locked_count", "write_locked_count",
                                      "active_prefetch_jobs", "temporary_count")):
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Outstanding MP locks or tasks: {state}")
        await asyncio.sleep(.02)


async def probe(stack, samples):
    path = stack.out / "mp.jsonl"
    rows = []
    async with notifications(stack.cfg.admin+1) as ready, \
            Client(stack.cfg.http, max_model_len=16384) as p, \
            Client(stack.decode.http, max_model_len=16384) as d:
        for sample in [None, *samples]:
            group = sample.group if sample else "warm"
            ids = sample.target if sample else samples[0].source[:1027]
            n = len(ids)
            ref = await p.request("pdref-"+group, ids, 32)
            before = await metrics(d)
            first = await p.request("pdstore-"+group, ids, 1)
            if "pdstore-"+group not in await asyncio.wait_for(ready.get(), 10):
                raise RuntimeError("Unexpected producer completion")
            decoded = await d.request("pdload-"+group, ids + first["output_ids"], 31)
            sources = await verify_sources(d, before, n+1)
            state = await settled(d, stack.cfg.admin)
            reply = first["output_ids"] + decoded["output_ids"]
            dump(stack.out / (group+".json"), dict(reference=ref, p=first, d=decoded,
                                                   sources=sources, state=state))
            for _ in range(100):
                if any(r["event"].endswith("_END") for r in events(path, "pdload-"+group, "RETRIEVE")):
                    break
                await asyncio.sleep(.01)
            start, written, stored, _ = measure(events(path, "pdstore-"+group, "STORE"))
            read, end, loaded, tokens = measure(events(path, "pdload-"+group, "RETRIEVE"))
            row = dict(dtype="mixed" if stack.cfg.mixed else "bf16", group=group, prompt=n,
                       store_bytes=stored, load_bytes=loaded,
                       store_ms=round((written-start)*1e3, 3), load_ms=round((end-read)*1e3, 3),
                       transfer_ms=round(((written-start)+(end-read))*1e3, 3),
                       handoff_ms=round((end-start)*1e3, 3), restored=tokens,
                       external=sources["external_kv_transfer"], computed=sources["local_compute"],
                       equal_tokens=sum(a == b for a,b in zip(ref["output_ids"], reply, strict=True)),
                       read_locks=state["read_locked_count"], write_locks=state["write_locked_count"])
            print(row, flush=True)
            if tokens != n or row["external"] != n or row["computed"] != 1:
                raise RuntimeError("D did not restore the complete prompt")
            if sample:
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dtype", choices=("mixed", "bf16"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/phase1_hotpot.jsonl"))
    args = parser.parse_args()
    model = Path(os.environ["MODEL_DIR"])
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    samples = list(islice(generate_long(args.data, tokenizer), 3))
    cfg = Node("l1", mixed=args.dtype == "mixed", gpu_bytes=2 << 30, l1_gib=4,
               eager=False, stock_policy=True, trace=True, http=8016, admin=8096, mp=5576)
    args.out.mkdir(parents=True)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    with Pair(cfg, args.out, model) as stack:
        stack.start()
        rows = asyncio.run(probe(stack, samples if cfg.mixed else samples[1:]))
    with (args.out/"probe.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
