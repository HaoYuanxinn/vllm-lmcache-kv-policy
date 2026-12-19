"""Disconnect after an observed MP load submission or refusal on a private stack.

The API abort log supports an upper bound on when the API noticed the disconnect.
It does not imply cancellation of a disk operation. A correctly completed read after
an abort is acceptable if all resources drain and a fresh retry matches cold output.
"""

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmark.edges import abort_evidence, abort_metric
from benchmark.gaps import Layout, evict_known_keys
from benchmark.matrix import append_jsonl, folder_bytes, measure, wait_store
from benchmark.mixed import config, idle, settle
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, ids_digest
from benchmark.stream import Client
from ops.batch import dump, now, read
from ops.stack import Stack
from profiling.evidence import RID, block_io, delta, read_jsonl, request_id

BLOCKS = (4, 16)
ARMS = "CST"
OUTPUT = 32
MAX_TOKENS = 256
GUARD_NS = 1_000_000
REQUIRED = {
    "active_prefetch_jobs",
    "read_locked_count",
    "write_locked_count",
    "temporary_count",
    "staging_bytes",
    "pending_keys_count",
    "queued_keys_count",
    "in_flight_task_count",
    "submission_queue_size",
    "pending_queue_size",
}


def cases(repeats):
    for i in range(repeats):
        for n in BLOCKS:
            yield f"inflight-{i}-{n}", n


def design(repeats):
    return dict(
        context=dict(
            experiment="inflight-v1",
            blocks=list(BLOCKS),
            repeats=repeats,
            clock_guard_ns=GUARD_NS,
            trigger="MP load hook after submission (zero bytes on refusal)",
            coverage="Count API abort seen before L2 task completion separately from client close.",
            recovery="Require drained queues, locks and staging, then cold-identical retry.",
        ),
        min_free_gib=24,
        groups=[
            dict(
                id=arm,
                argv=["-m", "benchmark.inflight", "--arm", arm, "--repeats", str(repeats)],
                samples=len(BLOCKS) * repeats,
                stall_s=1050,
                timeout_s=1050 + 250 * len(BLOCKS) * repeats,
                retries=0,
            )
            for arm in ARMS
        ],
    )


def single(rows, label):
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one {label}, got {len(rows)}")
    return rows[0]


def submission(events, rid, arm, blocks):
    """A job id can appear in plan/load before its submit wrapper logs the request id."""
    subs = [r for r in events if r["kind"] == "submit" and RID.findall(r["req"]) == [rid]]
    if not subs:
        return None
    sub = single(subs, "MP job")
    job = sub["job"]
    loads = [r for r in events if r["kind"] == "load" and r["job"] == job]
    if not loads:
        return None
    load = single(loads, "load hook")
    plans = [r for r in events if r["kind"] == "plan" and r["job"] == job]
    action = "memory" if arm in ("S", "T") and blocks == 4 else "full"
    disk = blocks if action == "full" else 0
    if (
        sub["objects"] != blocks
        or not plans
        or any(plans[0][k] != v for k, v in vars(Layout(blocks, 0, blocks).features()).items())
        or plans[0]["action"] != action
        or not sub["start_ns"] <= plans[0]["ns"] <= load["start_ns"] <= load["ns"]
        or load["submitted_bytes"] != disk * CHUNK * KV_BYTES
        or load["tasks"] != int(disk > 0)
    ):
        raise ValueError(f"Unexpected initial plan or submission for {rid}")
    return job, plans, load


async def watch_load(stream, rid, arm, blocks):
    events = []
    async with asyncio.timeout(20):
        while True:
            line = stream.readline()
            if line.endswith(b"\n"):
                events.append(json.loads(line))
                if submission(events, rid, arm, blocks):
                    return
            else:
                stream.seek(-len(line), 1)
                await asyncio.sleep(0.001)


async def watch_abort(path, offset, rid):
    """Observe the matching API log before awaiting potentially much slower metrics."""
    async with asyncio.timeout(20):
        with path.open("rb") as log:
            log.seek(offset)
            while True:
                line = log.readline()
                if not line.endswith(b"\n"):
                    log.seek(-len(line), 1)
                    await asyncio.sleep(0.001)
                    continue
                events = abort_evidence(line.decode("utf-8", "replace"), rid)
                if events:
                    return time.monotonic_ns(), events[0]


async def interrupt(stack, client, doc, arm, blocks, ids):
    rid = request_id(doc, "cancel")
    body = json.dumps(
        dict(
            model="qwen-kvlab",
            prompt=ids,
            request_id=rid,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            temperature=0.0,
            seed=17,
            stream=True,
            add_special_tokens=False,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
    ).encode("ascii")
    # Own the loopback socket so cancellation works even before HTTP response headers.
    headers = (
        f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{stack.cfg.http}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    server = stack.out / "vllm.log"
    # Diagnostic checkpoints never enter requests.jsonl or the batch receipts.
    checkpoint = stack.out / "latest_abort.json"
    marker = dict(ok=False, arm=arm, blocks=blocks)
    probe = dict(id=rid, doc=doc, prompt_sha256=ids_digest(ids))
    offset = server.stat().st_size
    before, generated = await abort_metric(client)
    device = block_io(stack.storage)
    with (stack.out / "mp.jsonl").open("rb") as stream:
        stream.seek(0, 2)
        async with asyncio.timeout(25):
            reader, writer = await asyncio.open_connection("127.0.0.1", stack.cfg.http)
            triggered = False
            start = time.monotonic_ns()
            probe.update(sent_ns=start, offset_start=time.time_ns() - start)
            try:
                writer.write(headers + body)
                await writer.drain()
                await watch_load(stream, rid, arm, blocks)
                if reader.at_eof() or writer.is_closing():
                    raise RuntimeError("Peer closed before client disconnect")
                triggered = True
            finally:
                probe["close_start_ns"] = time.monotonic_ns()
                try:
                    writer.close()
                    await writer.wait_closed()
                except BaseException:
                    dump(checkpoint, dict(probe, **marker, stage="close_unconfirmed"))
                    raise
                closed = time.monotonic_ns()
                probe.update(closed_ns=closed, offset_close=time.time_ns() - closed)
                if not triggered:
                    dump(checkpoint, dict(probe, **marker, stage="trigger_unconfirmed"))
    # Start the atomic write immediately, but do not wait for fsync before timing
    # the API log. Join even on timeout so the checkpoint survives a failed probe.
    pending = dict(probe, **marker, stage="client_closed")
    saved = asyncio.get_running_loop().run_in_executor(None, dump, checkpoint, pending)
    try:
        observed, event = await watch_abort(server, offset, rid)
        probe.update(
            abort_seen_ns=observed, server_event=event, offset_abort=time.time_ns() - observed
        )
    finally:
        await saved
    dump(checkpoint, dict(probe, **marker, stage="api_abort_observed"))
    drained = await settle(stack, client, timeout=45)
    after, final = await abort_metric(client)
    return dict(
        **probe,
        abort_delta=after - before,
        generated_delta=final - generated,
        drained=drained,
        device=delta(block_io(stack.storage), device),
        drained_ns=time.monotonic_ns(),
        offset_end=time.time_ns() - time.monotonic_ns(),
    )


async def replay(stack, corpus, arm, repeats):
    async with Client(stack.cfg.http, timeout=30) as client:
        with (stack.out / "requests.jsonl").open("x", encoding="utf-8") as log:
            for i, (doc, blocks) in enumerate(cases(repeats), 1):
                async with asyncio.timeout(250):
                    prefix = blocks * CHUNK
                    ids = corpus.pair(doc, prefix).b
                    await client.reset_gpu()
                    goal = folder_bytes(stack.storage) + prefix * KV_BYTES
                    prime = await measure(client, stack, doc, "prime", ids, prefix, OUTPUT)
                    append_jsonl(log, prime)
                    await wait_store(stack, goal)
                    await settle(stack, client, timeout=30)
                    await client.reset_gpu()
                    receipt = await evict_known_keys(
                        stack, client, prime["id"], Layout(blocks, 0, blocks)
                    )
                    check = await interrupt(stack, client, doc, arm, blocks, ids)
                    append_jsonl(log, dict(check, eviction=receipt))
                    await client.reset_gpu()
                    retry = await measure(client, stack, doc, "retry", ids, prefix, OUTPUT)
                    retry["drained"] = await settle(stack, client, timeout=45)
                    append_jsonl(log, retry)
                    dump(stack.out / "progress.json", dict(finished=i, updated=now()))
                    print(arm, doc, "abort observed, retry finished", flush=True)


def timing(events, check, arm, blocks):
    """Compare clock bounds to task completion, never to the event subscriber alone."""
    match = submission(events, check["id"], arm, blocks)
    if not match:
        raise ValueError("No matching submission evidence")
    job, plans, load = match
    if not check["sent_ns"] < plans[0]["ns"] <= load["ns"] <= check["close_start_ns"]:
        raise ValueError("Disconnect did not follow the matching MP load hook")
    keyed = [
        r
        for r in events
        if r["kind"] == "event"
        and r["meta"].get("request_id") == job
        and r["event"].startswith(("L2_LOAD_TASK_", "L2_PREFETCH_LOAD_"))
    ]
    base = dict(
        job=job,
        action=plans[0]["action"],
        plan_ns=plans[0]["ns"],
        load_ns=load["ns"],
        submitted_bytes=load["submitted_bytes"],
        closed_ns=check["closed_ns"],
        abort_seen_ns=check["abort_seen_ns"],
        device_read_bytes=check["device"]["read_bytes"],
    )
    if plans[0]["action"] == "memory":
        if keyed:
            raise ValueError("Unexpected L2 activity after refusal")
        return dict(**base, timing="refusal", loaded_objects=0)

    def event(name):
        return single([r for r in keyed if r["event"] == name], name)

    start = event("L2_LOAD_TASK_SUBMITTED")
    end = event("L2_LOAD_TASK_COMPLETED")
    total = event("L2_PREFETCH_LOAD_COMPLETED")
    if (
        any(start["meta"][k] != end["meta"][k] for k in ("adapter_index", "task_id", "l2_name"))
        or start["meta"]["l2_name"] != "fs_native"
        or start["meta"]["total_bytes"] != load["submitted_bytes"]
        or start["meta"]["key_count"] != blocks
        or total["meta"]["loaded_count"] != blocks
        or total["meta"]["failed_count"] != 0
        or check["device"]["read_bytes"] < load["submitted_bytes"]
    ):
        raise ValueError("Wrong task identity, incomplete L2 read or missing device traffic")
    # EventBus delivery is asynchronous. Anchor the original task timestamps on this
    # host's wall/monotonic offsets. Require stability, cross-check submission against
    # the synchronous hook, and err on the early side if a second plan is visible.
    offsets = [check["offset_" + key] for key in ("start", "close", "abort", "end")]
    submitted = round(start["ts"] * 1e9) - max(offsets)
    completed = round(end["ts"] * 1e9) - max(offsets)
    earliest = min(completed, end["ns"], total["ns"], *(p["ns"] for p in plans[1:])) - GUARD_NS
    if (
        max(offsets) - min(offsets) > GUARD_NS
        or not load["start_ns"] - GUARD_NS <= submitted <= load["ns"] + GUARD_NS
        or not start["ts"] < end["ts"] <= total["ts"]
        or completed > end["ns"] + GUARD_NS
    ):
        status = "clock_uncertain"
    elif check["abort_seen_ns"] < earliest:
        status = "api_abort_inflight"
    elif check["closed_ns"] < earliest:
        status = "client_only_inflight"
    else:
        status = "window_missed"
    return dict(
        **base,
        timing=status,
        loaded_objects=total["meta"]["loaded_count"],
        task_id=start["meta"]["task_id"],
        completed_estimate_ns=completed,
        conservative_cutoff_ns=earliest,
        clock_spread_ns=max(offsets) - min(offsets),
    )


def verify_probe(prime, check, retry, doc, blocks):
    if check.get("ok") is False:
        raise ValueError("Unverified disconnect checkpoint")
    rid = request_id(doc, "cancel")
    receipt = check["eviction"]
    if (
        check["doc"] != doc
        or check["id"] != rid
        or not receipt["ok"]
        or receipt["deleted"] != blocks
        or receipt["skipped"]
        or not abort_evidence(check["server_event"], rid)
        or check["abort_delta"] not in (0, 1)
        or not 0 <= check["generated_delta"] < MAX_TOKENS
        or not (
            prime["end_ns"]
            < check["sent_ns"]
            < check["close_start_ns"]
            <= check["closed_ns"]
            <= check["abort_seen_ns"]
            <= check["drained_ns"]
            < retry["sent_ns"]
        )
    ):
        raise ValueError(f"Missing API abort or bad event order for {doc}")
    for gauges in (check["drained"], retry["drained"]):
        if not REQUIRED.issubset(gauges) or not idle(gauges):
            raise ValueError(f"Missing gauges or outstanding work for {doc}")
    for row, role in ((prime, "prime"), (retry, "retry")):
        if (
            not row["ok"]
            or row["doc"] != doc
            or row["skip"]
            or row["id"] != request_id(doc, role)
            or row["id"] not in row["response_id"]
            or row["prompt_sha256"] != check["prompt_sha256"]
            or row["prompt_n"] != blocks * CHUNK + 32
            or len(row["output_ids"]) != OUTPUT
            or row["engine"]["local_cache_hit"] != 0
        ):
            raise ValueError(f"Invalid {role} input, output or APC state for {doc}")
    if (
        prime["engine"]["local_compute"] != prime["prompt_n"]
        or prime["output_ids"] != retry["output_ids"]
    ):
        raise ValueError(f"Retry does not match cold reference for {doc}")


def reconstruct(folder, arm, repeats):
    if arm not in tuple(ARMS) or type(repeats) is not int or not 1 <= repeats <= 8:
        raise ValueError("Unknown probe arm or invalid repeat count")
    events = read_jsonl(folder / "mp.jsonl")
    if any(r["kind"] == "dropped" for r in events):
        raise ValueError("Incomplete MP trace")
    requests = read_jsonl(folder / "requests.jsonl")
    if len(requests) != 3 * len(BLOCKS) * repeats:
        raise ValueError("Expected one cold prime, interruption and retry per probe")
    samples = []
    for i, (doc, blocks) in enumerate(cases(repeats)):
        prime, check, retry = requests[3 * i : 3 * i + 3]
        verify_probe(prime, check, retry, doc, blocks)
        samples.append(
            dict(
                ok=True,
                # Standard cross-arm comparison concerns the successful retry only.
                id=retry["id"],
                cancellation_id=check["id"],
                prompt_sha256=retry["prompt_sha256"],
                prompt_n=retry["prompt_n"],
                output_n=OUTPUT,
                output_ids=retry["output_ids"],
                arm=arm,
                doc=doc,
                blocks=blocks,
                generated_delta=check["generated_delta"],
                retry_matches_cold=True,
                **timing(events, check, arm, blocks),
            )
        )
    return samples


def summary(rows):
    return dict(Counter(r["timing"] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--arm", choices=list(ARMS))
    which.add_argument("--verify", type=Path, help="Offline check of one group with raw MP trace")
    which.add_argument("--manifest", type=Path, help="Write a fresh ops.batch manifest")
    ap.add_argument("--repeats", type=int, default=2, choices=range(1, 9))
    ap.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    ap.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    args = ap.parse_args()
    if args.manifest:
        with args.manifest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(design(args.repeats), f, indent=2, sort_keys=True)
            f.write("\n")
        return
    if args.verify:
        result = read(args.verify / "result.json")
        rows = reconstruct(args.verify, result["arm"], result["repeats"])
        if (
            not result["ok"]
            or result["samples"] != len(rows)
            or rows != read_jsonl(args.verify / "samples.jsonl")
            or result["timing"] != summary(rows)
        ):
            raise ValueError("Exported probes differ from raw evidence")
        print(summary(rows))
        return
    if not args.out or not args.model:
        ap.error("Need --model and --out or MODEL_DIR and KVLAB_ATTEMPT")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cfg = replace(
        config(args.arm, 4 << 30, 8, False, Path("configs")),
        capture_keys=True,
        reset=True,
        log_abort_probe=True,
    )
    dump(out / "capture.json", [request_id(doc, "prime") for doc, _ in cases(args.repeats)])
    with Stack(cfg, out, args.model) as stack:
        stack.start()
        asyncio.run(replay(stack, Corpus.from_dir(args.model), args.arm, args.repeats))
        stack.check()
    rows = reconstruct(out, args.arm, args.repeats)
    with (out / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            append_jsonl(stream, row)
    # ok checks cancellation, cleanup and correct retries. Inspect timing for coverage.
    dump(
        out / "result.json",
        dict(
            ok=True,
            arm=args.arm,
            repeats=args.repeats,
            timing=summary(rows),
            samples=len(rows),
            artifacts=["requests.jsonl", "mp.jsonl", "ready.json", "stack.json"],
        ),
    )
    print(summary(rows))


if __name__ == "__main__":
    main()
