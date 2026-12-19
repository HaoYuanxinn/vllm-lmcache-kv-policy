"""Keep engine accounting, MP results and host block traffic separate."""

import asyncio
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, read

TOKEN_SOURCES = {"local_compute", "local_cache_hit", "external_kv_transfer"}
RID = re.compile(r"(?<![a-zA-Z0-9])(kv[0-9a-f]{24})(?![a-zA-Z0-9])")


def request_id(*fields):
    f = json.dumps(fields, separators=(",", ":")).encode("utf-8")
    return "kv" + hashlib.sha256(f).hexdigest()[:24]


def parse_metrics(text):
    out = Counter()
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0]
        if name == "vllm:prompt_tokens_by_source_total":
            source = re.search(r'\bsource="([^"]+)"', line)
            if source and source[1] in TOKEN_SOURCES:
                out[source[1]] += int(float(line.split()[-1]))
        elif name in {
            "vllm:num_preemptions_total",
            "vllm:external_prefix_cache_queries_total",
            "vllm:external_prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
            "vllm:request_prefill_time_seconds_sum",
            "vllm:request_queue_time_seconds_sum",
        }:
            out[name[5:]] += float(line.split()[-1])
    if not TOKEN_SOURCES.issubset(out):
        raise ValueError(f"Missing vLLM source counters {TOKEN_SOURCES - out.keys()}")
    return dict(out)


async def metrics(client):
    async with client.session.get(client.root + "/metrics") as resp:
        resp.raise_for_status()
        return parse_metrics(await resp.text())


def delta(after, before):
    return {k: value - before.get(k, 0) for k, value in after.items()}


async def verify_sources(client, before, prompt_tokens, timeout=3):
    deadline = time.monotonic() + timeout
    while True:
        diff = delta(await metrics(client), before)
        total = sum(diff[k] for k in TOKEN_SOURCES)
        if any(diff[k] < 0 for k in TOKEN_SOURCES) or total > prompt_tokens:
            raise ValueError("Unexpected concurrent request or restarted statistics")
        if total == prompt_tokens:
            return diff
        if time.monotonic() > deadline:
            raise ValueError(f"Incomplete engine accounting {total}/{prompt_tokens}: {diff}")
        await asyncio.sleep(0.02)


def block_io(path):
    st = os.stat(path)
    source = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}/stat")
    fields = [int(v) for v in source.read_text().split()]
    return dict(
        read_bytes=fields[2] * 512,
        write_bytes=fields[6] * 512,
        reads=fields[0],
        writes=fields[4],
        pending=fields[8],
    )


def raw(folder, name):
    if digest(folder / name) != read(folder / "complete.json")["hashes"][name]:
        raise ValueError(f"Changed benchmark input {folder.name}/{name}")
    return read_jsonl(folder / name) if name.endswith(".jsonl") else read(folder / name)


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def trace_by_request(path):
    by_job, by_rid = defaultdict(list), defaultdict(list)
    for row in read_jsonl(path):
        if row["kind"] == "dropped":
            raise RuntimeError("MP event trace dropped records")
        if row.get("job") == -1:
            # GPU-only and skip_load can poll a synthetic, already-empty handle.
            # It has no submit event and its sentinel ID is shared across requests.
            if (
                row["kind"] != "result"
                or row["cells"]
                or row["l1_cells"]
                or row["l2_cells"]
                or len(RID.findall(row["req"])) != 1
            ):
                raise ValueError("Invalid synthetic empty handle")
            continue
        if row.get("job") is not None:
            by_job[row["job"]].append(row)
        elif row["kind"] == "event":
            meta = row.get("meta") or {}
            if row["event"] == "L2_PREFETCH_LOAD_COMPLETED" and isinstance(
                meta.get("request_id"), int
            ):
                by_job[meta["request_id"]].append(row)
    for job, rows in by_job.items():
        submissions = [r for r in rows if r["kind"] == "submit"]
        if len(submissions) != 1:
            raise ValueError(f"Prefetch job {job} has {len(submissions)} submit records")
        sub = submissions[0]
        found = RID.findall(sub["req"])
        if len(found) != 1:
            raise ValueError(f"Request ID not found once in {sub['req']!r}")
        results = [r for r in rows if r["kind"] == "result"]
        if len(results) > 1 or (results and results[0]["req"] != sub["req"]):
            raise ValueError("Inconsistent prefetch result")
        result = results[0] if results else {}
        plans = [r for r in rows if r["kind"] == "plan"]
        loads = [r for r in rows if r["kind"] == "load"]
        completed = [r for r in rows if r.get("event") == "L2_PREFETCH_LOAD_COMPLETED"]
        by_rid[found[0]].append(
            dict(
                job=job,
                req=sub["req"],
                requested=sub["objects"],
                plans=plans,
                lookup_ms=(result["ns"] - sub["start_ns"]) / 1e6 if result else None,
                load_to_result_ms=(result["ns"] - loads[0]["start_ns"]) / 1e6
                if result and loads
                else None,
                l1=result.get("l1_cells"),
                l2=result.get("l2_cells"),
                cells=result.get("cells"),
                submitted_bytes=sum(r["submitted_bytes"] for r in loads),
                loaded_objects=sum(r["meta"]["loaded_count"] for r in completed)
                if completed
                else None,
                failed_objects=sum(r["meta"]["failed_count"] for r in completed)
                if completed
                else None,
            )
        )
    return dict(by_rid)


def transfers_by_request(path):
    """Pair asynchronous GPU events by request and transfer key, independent of arrival order."""
    pairs = defaultdict(dict)
    for row in read_jsonl(path):
        if row["kind"] != "event":
            continue
        name = row["event"]
        if name not in {"MP_STORE_START", "MP_STORE_END", "MP_RETRIEVE_START", "MP_RETRIEVE_END"}:
            continue
        _, direction, phase = name.split("_")
        key = (row["session"], row["meta"]["transfer_key"], direction.lower())
        if phase in pairs[key]:
            raise ValueError("Duplicate transfer event")
        pairs[key][phase] = row
    by_id = defaultdict(list)
    for (session, key, direction), pair in pairs.items():
        found = RID.findall(session)
        if len(found) != 1 or set(pair) != {"START", "END"}:
            raise ValueError(f"Incomplete transfer {key}")
        start, end = pair["START"], pair["END"]
        ms = (end["ts"] - start["ts"]) * 1000
        if ms < 0:
            raise ValueError("Non-monotone transfer timestamps")
        meta = end["meta"]
        by_id[found[0]].append(
            dict(
                key=key,
                direction=direction,
                device=meta.get("device"),
                engine_id=meta.get("engine_id"),
                ms=ms,
                tokens=meta["num_tokens"],
                bytes=meta["total_bytes"],
                count=meta["retrieved_count" if direction == "retrieve" else "stored_count"],
            )
        )
    return dict(by_id)


def path_check(row, path):
    n = row["shared"]
    local = row["engine"]["local_cache_hit"]
    external = row["engine"]["external_kv_transfer"]
    compute = row["engine"]["local_compute"]
    if local + external + compute != row["prompt_n"]:
        raise ValueError("Mismatch in local/remote accounting")
    if row.get("cached") is not None and row["cached"] != local + external:
        raise ValueError("OpenAI usage differs from vLLM")
    expected = {"gpu": (n, 0), "compute": (0, 0), "l1": (0, n), "disk": (0, n)}
    if (local, external) != expected[path]:
        raise ValueError(f"{row['id']}: wanted {path}, saw GPU={local}, MP={external}, n={n}")
    jobs = row.get("jobs", [])
    submitted = sum(q["submitted_bytes"] for q in jobs)
    if "transfers" in row:
        retrieves = [t for t in row["transfers"] if t["direction"] == "retrieve"]
        if (
            sum(t["tokens"] for t in retrieves) != external
            or sum(t["bytes"] for t in retrieves) != external * KV_BYTES
        ):
            raise ValueError("Retrieve and engine accounting differ")
    if path == "disk":
        if any(q["failed_objects"] for q in jobs):
            raise ValueError("L2 load failure")
        if submitted != n * KV_BYTES or sum(q["l2"] or 0 for q in jobs) * CHUNK != n:
            raise ValueError(f"No matching L2 submission and hit cells for {row['id']}")
        if row["block"]["read_bytes"] < n * KV_BYTES:
            raise ValueError("Insufficient device read delta")
    elif submitted:
        raise ValueError(f"Unexpected L2 read on {path}")
    if path == "l1":
        if sum(q["l1"] or 0 for q in jobs) * CHUNK != n or any(q["l2"] for q in jobs):
            raise ValueError("No matching L1 prefetch result")
    return path
