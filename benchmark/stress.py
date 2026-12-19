"""Open-loop transport diagnostics. No batch receipt or successful-study artifacts are produced."""

import argparse
import asyncio
import math
import os
import time
from collections import Counter
from pathlib import Path

from benchmark.cancellation import CancellationStack, protect
from benchmark.edges import abort_metric
from benchmark.log_placement import TRANSPORT
from benchmark.matrix import append_jsonl
from benchmark.mixed import Execution, config, settle
from benchmark.progress import ProgressRecorder
from benchmark.prompts import Corpus
from benchmark.stream import Client, HTTPStatusError
from benchmark.workload import PROFILES, prepare
from ops.batch import dump
from policy.feedback import parse_gauges
from profiling.evidence import block_io, request_id


class DiagnosticClient(Client):
    """Collect partial client progress without turning partial requests into successes."""

    def __init__(self, port, timeout):
        super().__init__(port, timeout=timeout)
        self.partial = {}

    async def request(self, rid, *args, **kw):
        if rid in self.partial:
            raise ValueError("Repeated diagnostic request")
        self.partial[rid] = trace = {}
        return await super().request(rid, *args, progress=trace, **kw)


async def drained(stack, client):
    """Wait outside the client timing window. Require scheduler and MP idle together."""
    readings = []
    async with asyncio.timeout(120):
        while True:
            mp = await settle(stack, client, timeout=75)
            async with client.session.get(client.root + "/metrics") as response:
                response.raise_for_status()
                running, waiting = parse_gauges(await response.text())
            readings.append([time.monotonic_ns(), running, waiting])
            if len(readings) >= 3 and not any(a or b for _, a, b in readings[-3:]):
                return dict(samples=readings, mp=mp)


async def boundary(stack, client):
    """Read window counters while idle, outside the request or retry timing."""
    before = time.monotonic_ns()
    aborts, generated = await abort_metric(client)
    block = block_io(stack.out)
    return dict(
        before_ns=before,
        after_ns=time.monotonic_ns(),
        aborts=aborts,
        generated=generated,
        device=block,
    )


async def recover(stack, plans, rows):
    """Retry one exact input after draining. This is excluded from measured counts and time."""
    failed = next((i for i, r in enumerate(rows) if not r["ok"]), None)
    p = plans[0 if failed is None else failed]
    rid = request_id("after-drain", p.query.rid)
    async with Client(stack.cfg.http, timeout=180) as check:
        before = await drained(stack, check)
        end_counters = await boundary(stack, check)
        result = await check.request(rid, p.ids, p.query.output, record_events=True)
        after = await drained(stack, check)
    stack.check()
    if result["prompt_sha256"] != p.digest or rid not in result["response_id"]:
        raise ValueError("Incorrect recovery request")
    result.update(output_n=len(result["output_ids"]), index=p.query.index, offset_ns=None)
    return dict(
        before=before,
        after=after,
        original=p.query.rid,
        retry=failed is not None,
        result=result,
        end_counters=end_counters,
    )


def summarize(plans, rows, start):
    """Failures consume a scheduled arrival and time in the denominator."""
    if not rows or len(plans) != len(rows):
        raise ValueError("Lost scheduled requests")
    for p, r in zip(plans, rows, strict=True):
        if (
            p.query.rid != r["id"]
            or start + p.offset_ns != r["scheduled_ns"]
            or r["scheduled_ns"] > r["end_ns"]
        ):
            raise ValueError("Wrong response or arrival")
    failed = [r for r in rows if not r["ok"]]
    elapsed = (max(r["end_ns"] for r in rows) - start) / 1e9
    if elapsed <= 0 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid measurement window")
    return dict(
        diagnostic_only=True,
        planned=len(rows),
        succeeded=len(rows) - len(failed),
        failures=len(failed),
        timeouts=sum(r["timeout"] for r in failed),
        failure_fraction=len(failed) / len(rows),
        elapsed_s=elapsed,
        successes_per_second=(len(rows) - len(failed)) / elapsed,
        errors=dict(Counter(r["error"] for r in failed)),
        http_status=dict(Counter(str(r["status"]) for r in failed if r["status"] is not None)),
    )


async def run(stack, warm, timed, args):
    import aiohttp

    async with Client(stack.cfg.http, timeout=180) as client:
        with stack.request_records() as log:
            ex = Execution(stack, client, len(timed), log)
            for p in warm:
                await ex.send(p)
                await asyncio.sleep(0.16)
            await settle(stack, client)
            start_counters = await boundary(stack, client)
    # Only the timed window tolerates transport failures. Keep integrity checks strict.
    async with DiagnosticClient(stack.cfg.http, timeout=args.timeout) as client:
        with stack.request_records("diagnostic.jsonl") as log:
            errors = (
                TimeoutError,
                ConnectionError,
                HTTPStatusError,
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
            )
            ex = Execution(stack, client, len(timed), log, transport_errors=errors)
            with ProgressRecorder("worker") as ex.recorder:
                start = time.monotonic_ns()
                rows = await ex.open_loop(timed, start)
            summary = summarize(timed, rows, start)
            stack.check()
    dump(stack.out / "partial.json", client.partial)
    recovery = await recover(stack, timed, rows)
    recovery["start_counters"] = start_counters
    dump(stack.out / "recovery.json", recovery)
    summary.update(
        start_ns=start,
        seed=args.seed,
        arm=args.arm,
        rate=args.rate,
        timeout_s=args.timeout,
        profile=args.profile,
    )
    dump(stack.out / "diagnostic.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    parser.add_argument("--arm", choices=("C", "S", "T"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="original")
    parser.add_argument("--batch-tokens", type=int, choices=(512, 2048))
    parser.add_argument("--l1-gib", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    if not args.model or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Set MODEL_DIR and a positive finite timeout")
    warm, timed = prepare(
        Corpus.from_dir(args.model), args.seed, args.count, args.rate, profile=args.profile
    )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "trajectory.jsonl").open("x", encoding="utf-8") as log:
        for p in warm + timed:
            append_jsonl(log, p.spec())
    cfg = config(
        args.arm, 4 << 30, args.l1_gib, False, Path("configs"), batch_tokens=args.batch_tokens
    )
    with CancellationStack(protect(cfg), args.out, args.model, placement=TRANSPORT) as stack:
        stack.start()
        asyncio.run(run(stack, warm, timed, args))


if __name__ == "__main__":
    main()
