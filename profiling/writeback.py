"""Separate logical store requests from newly credited KV bytes in LMCache fs_native."""

import argparse
from collections import Counter
from pathlib import Path

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import read
from profiling.evidence import read_jsonl

OBJECT_BYTES = CHUNK * KV_BYTES


def reconcile(stores):
    """Pair adapter tasks by their own IDs. Refuse missing, failed, and partial-key writes."""
    submitted, completed = {}, {}
    for e in stores:
        meta = e["meta"]
        task = meta["adapter_index"], meta["task_id"]
        if task[0] != 0 or meta["l2_name"] != "fs_native":
            raise ValueError(f"Unexpected store adapter {task}")
        if e["event"] == "L2_STORE_SUBMITTED":
            side = submitted
        elif e["event"] == "L2_STORE_COMPLETED":
            side = completed
        else:
            raise ValueError("Unknown store event")
        if task in side:
            raise ValueError(f"Duplicate store event {task}")
        side[task] = e
    if submitted.keys() != completed.keys():
        raise ValueError("Unpaired L2 store tasks")
    rows = []
    for key, submit in sorted(submitted.items()):
        done = completed[key]
        a, b = submit["meta"], done["meta"]
        n, volume = a["key_count"], b["bytes_transferred"]
        if not (
            done["ns"] >= submit["ns"]
            and type(n) is int
            and n > 0
            and a["total_bytes"] == n * OBJECT_BYTES
            and b["failed_count"] == 0
            and b["succeeded_count"] == n
            and type(volume) is int
            and 0 <= volume <= a["total_bytes"]
            and volume % OBJECT_BYTES == 0
        ):
            raise ValueError(f"Unreconciled write for adapter/task {key}")
        # LMCache v0.5.9 NativeConnectorL2Adapter counts a known key as zero new bytes.
        rows.append(
            dict(
                adapter=key[0],
                task=key[1],
                submitted_ns=submit["ns"],
                completed_ns=done["ns"],
                keys=n,
                succeeded=b["succeeded_count"],
                failed=b["failed_count"],
                submitted_bytes=a["total_bytes"],
                new_bytes=volume,
            )
        )
    return rows


def audit_receipts(report, window):
    """Reconcile the exported pairs against event counters without requiring a service."""
    events = Counter(report["events"])
    metrics = Counter(report["metrics"])
    records = report["writebacks"]
    tally = Counter()
    tasks = set()
    for r in records:
        key = r["adapter"], r["task"]
        n, new = r["keys"], r["new_bytes"]
        if not (
            key not in tasks
            and key[0] == 0
            and window["first_ns"] <= r["submitted_ns"] <= r["completed_ns"] <= window["drained_ns"]
            and n == r["succeeded"] > 0
            and r["failed"] == 0
            and r["submitted_bytes"] == n * OBJECT_BYTES
            and 0 <= new <= r["submitted_bytes"]
            and not new % OBJECT_BYTES
        ):
            raise ValueError(f"Invalid store receipt {key}")
        tasks.add(key)
        tally["write_tasks"] += 1
        tally["write_keys"] += n
        tally["write_submitted_B"] += r["submitted_bytes"]
        tally["write_new_B"] += new
        tally["write_repeated_keys"] += n - new // OBJECT_BYTES
        tally["write_zero_tasks"] += int(new == 0)
        tally["write_mixed_tasks"] += int(0 < new < r["submitted_bytes"])
    if not (
        len(records) == events["L2_STORE_SUBMITTED"] == events["L2_STORE_COMPLETED"]
        and tally["write_keys"]
        == metrics["L2_STORE_SUBMITTED.key_count"]
        == metrics["L2_STORE_COMPLETED.succeeded_count"]
        and not metrics["L2_STORE_COMPLETED.failed_count"]
        and tally["write_submitted_B"] == metrics["L2_STORE_SUBMITTED.total_bytes"]
        and tally["write_new_B"] == metrics["L2_STORE_COMPLETED.bytes_transferred"]
    ):
        raise ValueError("Store task and adapter totals disagree")
    return tally


def replay(folder):
    """Recheck a failed batch without admitting it to a performance table."""
    data = read(folder / "final02-main80.json")
    groups = data["groups"]
    if len({(g["n"], g["generated"], g["agreement_sha256"]) for g in groups.values()}) != 1:
        raise ValueError("Different answers in the incident summary")
    for arm in ("C", "F"):
        pairs = reconcile(read_jsonl(folder / f"{arm}-events.jsonl"))
        w = read(folder / f"{arm}-window.json")
        stats = audit_receipts(dict(groups[arm], writebacks=pairs), w)
        print(
            arm,
            "tasks",
            stats["write_tasks"],
            "keys",
            stats["write_keys"],
            "repeated",
            stats["write_repeated_keys"],
            "new MiB",
            stats["write_new_B"] // 2**20,
            "device MiB",
            round(w["host_drained"]["write_bytes"] / 2**20, 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path)
    replay(parser.parse_args().incident)
