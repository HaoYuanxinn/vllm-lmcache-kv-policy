"""Boundary, mixed APC, same-document concurrency and cancellation checks on real services."""

import argparse
import asyncio
import os
import re
import time
from pathlib import Path

from benchmark.matrix import append_jsonl, measure
from benchmark.mixed import config, settle
from benchmark.prompts import CHUNK, Corpus, prefix_length
from benchmark.stream import Client, Stream
from ops.batch import dump, now
from ops.stack import Stack
from profiling.evidence import (
    metrics,
    request_id,
    trace_by_request,
    transfers_by_request,
    verify_sources,
)

CASES = [(n, 0) for n in (255, 256, 257, 511, 512, 513)] + [
    (1024, 16),
    (1024, 240),
    (1024, 256),
    (1024, 272),
    (1024, 496),
    (1024, 512),
    (4096, 528),
]
WIDTH, REPEATS = 4, 3


def abort_count(text):
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("vllm:request_success_total{") and 'finished_reason="abort"' in line
    ]
    if not lines:
        raise ValueError("Missing abort metric")
    return sum(int(float(line.split()[-1])) for line in lines)


def abort_evidence(text, rid):
    # vLLM can remove the output state before accounting for an aborted request.
    # Match the exact synthetic id, even when the engine adds a prefix or suffix.
    marker = re.compile(rf"(?<![a-zA-Z0-9]){re.escape(rid)}(?![a-zA-Z0-9])")
    return [
        line.strip()
        for line in text.splitlines()
        if ("Aborted request(s) " in line or ("Request " in line and " aborted." in line))
        and marker.search(line)
    ]


def cancellation_stats(text):
    generated = [
        int(float(line.split()[-1]))
        for line in text.splitlines()
        if line.startswith("vllm:generation_tokens_total{")
    ]
    if not generated:
        raise ValueError("Missing generation token counter")
    return abort_count(text), sum(generated)


async def abort_metric(client):
    async with client.session.get(client.root + "/metrics") as resp:
        resp.raise_for_status()
        return cancellation_stats(await resp.text())


async def cancel_after_first(client, doc, ids, server_log):
    before, initial = await abort_metric(client)
    offset = server_log.stat().st_size
    rid = request_id(doc, "cancel")
    body = dict(
        model="qwen-kvlab",
        prompt=ids,
        max_tokens=256,
        ignore_eos=True,
        temperature=0.0,
        seed=17,
        request_id=rid,
        stream=True,
        stream_options={"include_usage": True},
        add_special_tokens=False,
        return_token_ids=True,
    )
    stream = Stream(ids, 256)
    async with client.session.post(client.root + "/v1/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.content:
            stream.feed(line.decode(), time.monotonic_ns())
            if stream.tokens:
                resp.close()
                break
    if not 0 < len(stream.tokens) < 256 or stream.stop or rid not in (stream.response_id or ""):
        raise ValueError("Did not interrupt an active stream")
    deadline = time.monotonic() + 20
    while True:
        after, final = await abort_metric(client)
        with server_log.open("rb") as f:
            f.seek(offset)
            events = abort_evidence(f.read().decode("utf-8", "replace"), rid)
        if events and after - before in (0, 1) and len(stream.tokens) <= final - initial < 256:
            return dict(
                id=rid,
                doc=doc,
                tokens_received=len(stream.tokens),
                prefix=stream.tokens,
                abort_before=before,
                abort_after=after,
                server_events=events,
                generated_delta=final - initial,
            )
        if time.monotonic() > deadline or after > before + 1:
            raise ValueError(
                f"Missing or inconsistent cancellation {rid}: abort={after - before}, "
                f"generated={final - initial}, events={events}"
            )
        await asyncio.sleep(0.15)


def expected(n, hint, native):
    if n < 1 or hint < 0 or hint >= n:
        raise ValueError("Expected an APC prefix shorter than the document")
    local = hint // 16 * 16
    mp = 0 if native else max(0, n // CHUNK * CHUNK - local)
    return local, mp, n + 32 - local - mp


async def edges(client, stack, corpus, log):
    native = stack.cfg.tier == "native"
    rows = []
    for n, part in CASES:
        key = f"edge-{n}-{part}"
        pair = corpus.pair(key, n)
        await client.reset_gpu()
        a = await measure(client, stack, key, "prime", pair.a, n)
        append_jsonl(log, a)
        await settle(stack, client)
        await client.reset_gpu()
        if part:
            primer = corpus.pair(key, part, 3).b
            if prefix_length(primer, pair.b) != part:
                raise ValueError("Primer shares wrong prefix")
            p = await measure(client, stack, key, "gpu-part", primer, part)
            append_jsonl(log, p)
            await settle(stack, client)
        b = await measure(client, stack, key, "target", pair.b, n, 32)
        b.update(hint=part, check="boundary")
        append_jsonl(log, b)
        e = b["engine"]
        actual = tuple(e[k] for k in ("local_cache_hit", "external_kv_transfer", "local_compute"))
        print(key, actual, flush=True)
        if actual != expected(n, part, native):
            raise ValueError(f"{key} expected {expected(n, part, native)} got {actual}")
        rows.append(b)
        dump(stack.out / "progress.json", dict(finished=len(rows), updated=now()))
    return rows


def concurrent_prompts(corpus, key, n):
    prefix = corpus.document(key, n)
    marker = corpus.encode("戊　请从本文提取一条可用于复查的记录，列出步骤和依据。" * 3)[:32]
    tails = [marker, *(corpus.question(i) for i in range(WIDTH))]
    if len({tail[0] for tail in tails}) != WIDTH + 1 or any(len(t) != 32 for t in tails):
        raise ValueError("Concurrent questions must diverge at the first token")
    return prefix + marker, [prefix + t for t in tails[1:]]


async def shared(client, stack, corpus, log):
    """Overlap completions, then replay every prompt serially to detect cross-request mixing."""
    key, n = "concurrent-same-doc", 4096
    primer, prompts = concurrent_prompts(corpus, key, n)
    a = await measure(client, stack, key, "prime", primer, n)
    append_jsonl(log, a)
    await settle(stack, client)
    await client.reset_gpu()
    before = await metrics(client)
    rows = await asyncio.gather(
        *[client.request(request_id(key, i), p, 32) for i, p in enumerate(prompts)]
    )
    summary = await verify_sources(client, before, sum(map(len, prompts)))
    if max(r["sent_ns"] for r in rows) >= min(r["end_ns"] for r in rows):
        raise ValueError("Requests did not overlap")
    await settle(stack, client)
    for i, (r, p) in enumerate(zip(rows, prompts, strict=True)):
        ref = await client.request(request_id(key, "ref", i), p, 32)
        append_jsonl(log, ref)
        r.update(
            check="overlap",
            doc=f"{key}-{i}",
            output_n=32,
            shared=n,
            reference=ref["id"],
            serial_identical=r["output_ids"] == ref["output_ids"],
        )
        append_jsonl(log, r)
        if not r["serial_identical"]:
            raise ValueError(f"Greedy replay mismatch {r['id']}")
    print("shared", len(rows), "MP tokens", summary["external_kv_transfer"], flush=True)
    return rows, summary


async def cancelled(client, stack, corpus, log):
    rows, probes = [], []
    for i in range(REPEATS):
        key, n = f"cancel-{i}", 2048
        pair = corpus.pair(key, n)
        a = await measure(client, stack, key, "prime", pair.a, n)
        append_jsonl(log, a)
        await settle(stack, client)
        await client.reset_gpu()
        check = await cancel_after_first(client, key, pair.b, stack.out / "vllm.log")
        check["post"] = await settle(stack, client)
        await client.reset_gpu()
        r = await measure(client, stack, key, "recover", pair.b, n, 32)
        if check["prefix"] != r["output_ids"][: check["tokens_received"]]:
            raise ValueError("Prefix changed after cancellation")
        r.update(check="cancel", cancellation=check["id"])
        append_jsonl(log, r)
        probes.append(check)
        rows.append(r)
    return rows, probes


async def replay(stack, corpus):
    async with Client(stack.cfg.http) as client:
        with (stack.out / "requests.jsonl").open("x", encoding="utf-8") as log:
            rows = await edges(client, stack, corpus, log)
            parallel, window = await shared(client, stack, corpus, log)
            retry, probes = await cancelled(client, stack, corpus, log)
            post = await settle(stack, client)
        dump(stack.out / "checks.json", dict(concurrent=window, cancellations=probes, post=post))
    return rows + parallel + retry


def main():
    from dataclasses import replace

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["A", "C", "F", "G"], required=True)
    p.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    p.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cfg = replace(
        config(args.arm, 4 << 30, 8, False, Path("configs")), reset=True, log_abort_probe=True
    )
    with Stack(cfg, out, args.model) as stack:
        stack.start()
        rows = asyncio.run(replay(stack, Corpus.from_dir(args.model)))
        stack.check()
    files = ["checks.json", "ready.json", "stack.json", "requests.jsonl"]
    jobs, moves = {}, {}
    if cfg.tier != "native":
        jobs, moves = trace_by_request(out / "mp.jsonl"), transfers_by_request(out / "mp.jsonl")
        files.append("mp.jsonl")
    with (out / "samples.jsonl").open("x", encoding="utf-8") as f:
        for r in rows:
            r.update(jobs=jobs.get(r["id"], []), transfers=moves.get(r["id"], []))
            if r.get("engine", {}).get("external_kv_transfer", 0) and not r["transfers"]:
                raise ValueError("Expected an MP transfer")
            append_jsonl(f, r)
    dump(out / "result.json", dict(ok=True, samples=len(rows), artifacts=files))


if __name__ == "__main__":
    main()
