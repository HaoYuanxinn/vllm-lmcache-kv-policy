"""Exercise disk recovery and quality, then replay at a fixed offered load."""

import asyncio
import json
import math
import time
from statistics import fmean

from tokenizers import Tokenizer

from benchmark import hotpot, mooncake
from benchmark.stream import Client
from ops.batch import dump
from profiling.evidence import metrics, request_id, trace_by_request, verify_sources


async def clear(stack, client):
    await client.reset_gpu()
    async with client.session.post(
        f"http://127.0.0.1:{stack.cfg.admin}/cache/clear", json={"tier": "l1", "force": False}
    ) as response:
        response.raise_for_status()
        if (await response.json())["status"] != "ok":
            raise RuntimeError("L1 clear failed")


async def quality(stack, client, args):
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    samples = hotpot.load(args.data / "phase1_hotpot.jsonl", tokenizer)

    async def answer(phase, i):
        ids, gold = samples[i]
        body = dict(model="qwen-kvlab", prompt=ids, temperature=0.0, max_tokens=32,
                    add_special_tokens=False, request_id=request_id(phase, i))
        async with client.session.post(client.root + "/v1/completions", json=body) as resp:
            if resp.status != 200:
                raise RuntimeError((await resp.text())[:500])
            text = (await resp.json())["choices"][0]["text"].strip()
        return dict(answer=text, f1=hotpot.f1(text, gold))

    scores = {}
    for phase in ("fresh", "restored"):
        if phase == "restored":
            await clear(stack, client)
        before = await metrics(client)
        rows = []
        for start in range(0, len(samples), 4):
            rows.extend(await asyncio.gather(*(answer(phase, i) for i in range(start, start + 4))))
        counters = await verify_sources(client, before, sum(len(ids) for ids, _ in samples))
        dump(stack.out / f"{phase}.json", rows)
        scores[phase + "_f1"] = fmean(row["f1"] for row in rows)
        print(phase, scores[phase + "_f1"], counters, flush=True)
        if phase == "fresh":
            expected = sum(len(ids) // 256 for ids, _ in samples)
            # fs_native publishes each chunk by renaming a temporary file.
            for _ in range(240):
                files = [p for p in stack.storage.rglob("*") if p.suffix != ".tmp" and p.is_file()]
                if len(files) >= expected:
                    break
                await asyncio.sleep(0.25)
            else:
                raise RuntimeError(f"Only {len(files)}/{expected} complete KV files persisted")
            sizes = [p.stat().st_size for p in files]
            scores["disk_bytes_per_chunk"] = sorted(sizes)[len(sizes) // 2]
            print("disk chunks", len(files), "bytes/chunk", scores["disk_bytes_per_chunk"], flush=True)

    await asyncio.sleep(0.3)
    jobs = trace_by_request(stack.out / "mp.jsonl")
    reads = [j for i in range(len(samples)) for j in jobs.get(request_id("restored", i), [])]
    scores["l2_chunks"] = sum(j["l2"] or 0 for j in reads)
    scores["external_tokens"] = counters["external_kv_transfer"]
    scores["l2_bytes"] = sum(j["submitted_bytes"] for j in reads)
    # After the reset, later questions can reuse the shared ChatML instruction
    # from earlier questions in this same pass. Check actual reads per question.
    scores["l2_questions"] = sum(
        any(j["l2"] for j in jobs.get(request_id("restored", i), []))
        for i in range(len(samples))
    )
    if scores["l2_questions"] != len(samples) or not scores["external_tokens"]:
        raise RuntimeError(f"Expected real L2 recovery: {scores}")
    scores["transfer_bytes_per_token"] = scores["l2_bytes"] / (256 * scores["l2_chunks"])
    dump(stack.out / "quality.json", scores)
    print("quality", scores, flush=True)
    await clear(stack, client)
    return scores


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1]


def deadlines(reference):
    """Freeze the per-request allowance using the *same* reference hit lengths for every arm."""
    with reference.open() as f:
        return {r["index"]: (r["prompt_sha256"], max(1150, 0.14 * (r["prompt_n"] - r["cached"])))
                for r in map(json.loads, f) if r["index"] >= 128}


def meets_slo(row, limits=None):
    limit = 1150
    if limits is not None:
        digest, limit = limits[row["index"]]
        if digest != row["prompt_sha256"]:
            raise ValueError("Replay does not match the SLO reference")
    return row["ttft_ms"] <= limit and (row["tpot_ms"] or 0) <= 45


def summarize(rows, limits=None):
    """Measure the stream and check for a growing queue of unserved requests."""
    gaps = [ms for r in rows for ms in r["itl_ms"]]
    on_time = sum(meets_slo(r, limits) for r in rows)
    start = rows[0]["scheduled_ns"]
    final = max(r["end_ns"] for r in rows)
    # Sample pending first tokens at regular intervals during arrivals. Exclude
    # the drain, when a growing queue would otherwise appear to recover.
    times = range(start, rows[-1]["scheduled_ns"], 1_000_000_000)
    queue = [sum(r["scheduled_ns"] <= t < r["first_ns"] for r in rows) for t in times]
    quarters = [fmean(queue[i * len(queue) // 4:(i + 1) * len(queue) // 4]) for i in range(4)]
    growing = quarters[-1] > quarters[0] + 1 and quarters[-1] > quarters[-2] > quarters[1]
    return dict(
        n=len(rows), ttft_p95_ms=percentile([r["ttft_ms"] for r in rows], 95),
        fixed_slo_count=sum(meets_slo(r) for r in rows),
        itl_p99_ms=percentile(gaps, 99), slo_ratio=on_time / len(rows),
        delivered_rps=len(rows) * 1e9 / (final - start),
        arrival_rps=(len(rows) - 1) * 1e9 / (rows[-1]["scheduled_ns"] - start),
        merged_requests=sum(r["merged"] for r in rows),
        max_arrival_lag_ms=max(r["late_ms"] for r in rows),
        pending_first_token=quarters, passed=on_time >= 0.95 * len(rows) and not growing,
    )


async def run(stack, args):
    if getattr(args, "quality_only", False):
        async with Client(stack.cfg.http, timeout=300, max_model_len=16384) as client:
            await quality(stack, client, args)
        return
    warm = 128
    plan = mooncake.load(args.data / "toolagent_trace.jsonl", warm, args.count, args.rate)
    limits = deadlines(args.reference) if args.reference else None
    failed = asyncio.Event()
    misses = 0
    async with Client(stack.cfg.http, timeout=300, max_model_len=16384) as client:
        scores = await quality(stack, client, args)
        if min(scores["fresh_f1"], scores["restored_f1"]) < args.min_f1:
            print("Quality below threshold, skipping replay", flush=True)
            return
        start = time.monotonic_ns()

        async def send(i, offset, ids, length):
            nonlocal misses
            when = start + int(offset * 1e9)
            delay = max(0, (when - time.monotonic_ns()) / 1e9)
            if args.capacity:
                try:
                    await asyncio.wait_for(failed.wait(), delay)
                    return None
                except TimeoutError:
                    if failed.is_set():
                        return None
            else:
                await asyncio.sleep(delay)
            row = await client.request(request_id("moon", i), ids, length, scheduled_ns=when,
                                       record_events=True)
            events = row.pop("event_ns")
            counts = row.pop("event_counts")
            if row["merged"]:
                # Client-visible delivery: tokens in one SSE event arrive together.
                # Preserve packet sizes rather than inferring engine token times.
                row["event_counts"] = counts
                times = [t for t, n in zip(events, counts, strict=True) for _ in range(n)]
                row["itl_ms"] = [(b - a) / 1e6 for a, b in zip(times, times[1:], strict=False)]
            row["index"] = i
            if i >= warm and not meets_slo(row, limits):
                misses += 1
                if args.capacity and misses > args.count // 20:
                    failed.set()
            row.pop("output_ids")
            log.write(json.dumps(row, separators=(",", ":")) + "\n")
            log.flush()
            if i % 32 == 0:
                print("replay", i, "ttft_ms", round(row["ttft_ms"]), flush=True)
            return row

        with (stack.out / "requests.jsonl").open("x") as log:
            rows = await asyncio.gather(*(send(i, *sample) for i, sample in enumerate(plan)))
    if any(r is None for r in rows):
        # Already issued requests were drained. A partial window gives a bound,
        # never a latency percentile or a successful capacity measurement.
        result = dict(rate=args.rate, budget=args.budget, dynamic=args.dynamic, passed=False,
                      n=sum(r is not None for r in rows[warm:]), misses=misses, early_stop=True)
        dump(stack.out / "result.json", result)
        print("SLO impossible", result, flush=True)
        return
    perf = summarize(rows[warm:], limits)
    jobs = trace_by_request(stack.out / "mp.jsonl")
    perf["l2_requests"] = sum(
        any(job["l2"] for job in jobs.get(row["id"], [])) for row in rows[warm:]
    )
    result = dict(precision=args.precision, rate=args.rate, budget=args.budget, dynamic=args.dynamic,
                  scaled_slo=bool(args.reference), **scores, **perf)
    dump(stack.out / "result.json", result)
    print("result", result, flush=True)
