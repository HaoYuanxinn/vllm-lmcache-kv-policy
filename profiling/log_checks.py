"""Verify per-process log placement, copy integrity and client write intervals."""

import re

from benchmark.log_placement import ISOLATED, MOVES, PLACEMENTS
from ops.batch import digest, read
from profiling.evidence import read_jsonl
from profiling.stats import quantile

NS = 1_000_000


def placements(record, mode):
    if record["schema"] != 1 or record["placement"] != mode or mode not in PLACEMENTS:
        raise ValueError("Unexpected log placement mode")
    disk, tmp = record["output"], record["tmp"]
    if (
        tmp["kind"] != "tmpfs"
        or disk["kind"] == "tmpfs"
        or tmp["device"] == disk["device"]
        or any(not re.fullmatch(r"[0-9]+:[0-9]+", d["device"]) for d in (disk, tmp))
        or record["storage"] != disk
    ):
        raise ValueError("Expected separate temporary files with KV on the original data disk")
    files = MOVES["both"] if mode in MOVES else PLACEMENTS[mode]
    targets = {name: tmp if name in PLACEMENTS[mode] else disk for name in (*files, "mp.log")}
    if targets != record["descriptors"]:
        raise ValueError("Changed server or client log device")
    if set(record["logs"]) != set(files) or any(
        f["bytes"] <= 0 or not re.fullmatch("[0-9a-f]{64}", f["sha256"])
        for f in record["logs"].values()
    ):
        raise ValueError("Incomplete log receipt")


def write_details(rows, spans, w, copy_start, copy_end):
    if not w["last_ns"] <= w["drained_ns"] <= copy_start <= copy_end:
        raise ValueError("Log copy inside measurement")
    last = 0
    timed = []
    for r, (a, b) in zip(rows, spans, strict=True):
        if not max(last, r["end_ns"]) <= a <= b <= copy_start:
            raise ValueError("Client write not in completion order")
        if r["index"] >= 0:
            timed.append(
                dict(
                    key=r["key"],
                    index=r["index"],
                    start_ns=a - w["first_ns"],
                    end_ns=b - w["first_ns"],
                    ms=(b - a) / NS,
                )
            )
        elif b > w["first_ns"]:
            raise ValueError("Late warmup record")
        last = b
    return timed


def check_logs(work, mode):
    receipt = read(work / "log-placement.json")
    placements(receipt, mode)
    names = receipt["logs"]
    for name, proof in names.items():
        log = work / name
        if name.endswith(".log") and not log.exists():
            continue  # The exported bundle excludes server console logs.
        if proof != dict(bytes=log.stat().st_size, sha256=digest(log)):
            raise ValueError(f"Changed copied log {name}")
    return receipt


def verify(work, mode, w):
    receipt = check_logs(work, mode)
    names = receipt["logs"]
    start = receipt["copy_start_ns"]
    end = receipt["copy_end_ns"]
    times = write_details(read_jsonl(work / "requests.jsonl"), receipt["spans"], w, start, end)
    v = [r["ms"] for r in times]
    meta = dict(
        data_device=receipt["storage"]["device"],
        fs=receipt["storage"]["kind"],
        api_fs=receipt["descriptors"]["vllm.log"]["kind"],
        client_fs=receipt["descriptors"]["requests.jsonl"]["kind"],
        api_bytes=names["vllm.log"]["bytes"],
        client_bytes=names["requests.jsonl"]["bytes"],
        copied_bytes=sum(names[name]["bytes"] for name in PLACEMENTS[mode]),
        finalize_ms=(end - start) / NS,
        max_client_write_ms=max(v),
        client_write_p95_ms=quantile(v, 0.95),
        client_writes_ge20ms=sum(x >= 20 for x in v),
        client_writes_gt100ms=sum(x > 100 for x in v),
    )
    return meta, times


def verify_isolated(work, result, window):
    if result.get("log_placement") != ISOLATED:
        raise ValueError("Service trial missing isolated logging")
    meta, _ = verify(work, ISOLATED, window)
    return dict(log_placement=ISOLATED, client_write_p95_ms=meta["client_write_p95_ms"])


def time_overlaps(episodes, writes):
    for e in episodes:
        duration = max(
            (min(e["end_ns"], s["end_ns"]) - max(e["start_ns"], s["start_ns"]) for s in writes),
            default=0,
        )
        yield dict(**e, record_overlap_ms=max(0, duration) / NS, record_ge20ms=duration >= 20 * NS)
