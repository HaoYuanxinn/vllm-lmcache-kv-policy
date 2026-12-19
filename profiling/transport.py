"""Recount censored requests, response prefixes and recovery on an intentionally short timeout."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from benchmark.cancellation import TRACE, protect
from benchmark.delivery import align
from benchmark.log_placement import PLACEMENTS, TRANSPORT
from benchmark.mixed import config, idle
from benchmark.stress import summarize
from benchmark.workload import offsets, workload
from ops.batch import digest, read, spec_id
from profiling.branches import L1, RATE
from profiling.evidence import RID, read_jsonl, request_id
from profiling.log_checks import check_logs, write_details
from profiling.replay import check_clock
from profiling.stats import quantile, write_csv
from profiling.timeout_work import account

N = 96
SEEDS = (257017, 259013)
BUDGET = 512
PROFILE = "branches"
WIDE = 15.0
TIGHT = 1.5
FILES = (
    TRACE,
    "log-placement.json",
    "mp.jsonl",
    "diagnostic.json",
    "diagnostic.jsonl",
    "partial.json",
    "requests.jsonl",
    "recovery.json",
    "trajectory.jsonl",
    "stack.json",
    "ready.json",
)
NAME = "transport-trial.json"


def design(cfg):
    order = [("C", WIDE), ("T", TIGHT), ("C", TIGHT), ("T", WIDE)]
    groups = []
    for i, seed in enumerate(SEEDS):
        for arm, seconds in order if not i else order[::-1]:
            groups.append(
                dict(
                    name=f"{arm}-{seed}-" + ("wide" if seconds == WIDE else "tight"),
                    arm=arm,
                    seed=seed,
                    timeout_s=seconds,
                )
            )
    return dict(
        schema=2,
        tmpfs_logs=list(PLACEMENTS[TRANSPORT]),
        diagnostic_only=True,
        groups=groups,
        n=N,
        rate=RATE,
        profile=PROFILE,
        batch_tokens=BUDGET,
        l1_gib=L1,
        gpu_bytes=4 << 30,
        source=digest(cfg / "confirm-protocol.json"),
        protocol=read(cfg / "confirm-protocol.json")["slo"],
        question="Do we keep the scheduled denominator and recover an exact response after timeouts?",
        timing="Count every scheduled arrival through last completion or error. Use aiohttp total timeout; actual expiry can differ. Include no recovery in timing.",
        recovery="Check three scheduler idle samples and MP drainage. Repeat the first failed input in arrival order, or the first timed input if none failed. Check partial token IDs against a complete wide-window response when available.",
        limits="One isolated service per group. Do not issue regular success receipts or estimate production failure rates.",
    )


def progress(trace, row, plan, origin):
    """Return observed client token IDs. Even a full token count is not a completed response."""
    ns, widths = trace["event_ns"], trace["event_counts"]
    ids = trace["output_ids"]
    start, end = trace["sent_ns"], row["end_ns"]
    response = trace["response_id"]
    if (
        row["id"] != plan["id"]
        or row["index"] != plan["index"]
        or row["key"] != plan["key"]
        or trace["requested"] != plan["output"]
        or trace["prompt_sha256"] != plan["prompt_sha256"]
        or row["scheduled_ns"] != origin + plan["offset_ns"]
        or not row["scheduled_ns"] <= start <= end
        or any(not start <= t <= end for t in ns)
        or sorted(ns) != ns
        or len(widths) != len(ns)
        or sum(widths) != len(ids)
        or any(type(n) is not int or n < 1 for n in widths)
        or any(type(n) is not int or n < 0 for n in ids)
        or len(ids) > plan["output"]
        or (ids and not response)
        or (response and plan["id"] not in response)
    ):
        raise ValueError("Different partial delivery or timing")
    if row["ok"]:
        check_clock(row, plan["offset_ns"], origin)
        if (
            row["sent_ns"] != start
            or row["response_id"] != response
            or ids != row["output_ids"]
            or len(ids) != plan["output"]
            or row["prompt_sha256"] != plan["prompt_sha256"]
        ):
            raise ValueError("Different observed completion")
        align(dict(row, event_ns=ns, event_counts=widths))
    elif (
        not row["error"]
        or type(row["timeout"]) is not bool
        or row["status"] is not None
        and not 100 <= row["status"] < 600
    ):
        raise ValueError("Missing diagnostic error")
    return ids


def check_drained(record, low, high=None):
    rows = record["samples"]
    if len(rows) < 3 or any(a or b for _, a, b in rows[-3:]) or not idle(record["mp"]):
        raise ValueError("Missing scheduler or MP drainage")
    for stamp, n, waiting in rows:
        if stamp <= low or high is not None and stamp > high or min(n, waiting) < 0:
            raise ValueError("Drainage samples outside of the verified recovery")
        low = stamp
    return low


def check_releases(events, requests, start, drained):
    """Count FREE acknowledgements separately from measured MP drainage."""
    if not events or events[0] != {"schema": 1}:
        raise ValueError("Missing cancellation trace")
    by_id = {r["id"]: r for r in requests}
    seen = set()
    matches = 0
    elapsed = 0
    for row in events[1:]:
        (rid,) = RID.findall(row["req"])
        request = by_id[rid]
        a, b, hit = row["start"], row["end"], row["hit"]
        if (
            rid in seen
            or row["status"] != "ack"
            or request["client_outcome"] == "complete"
            or request["retrieve_bytes"]
            or not start <= row["begin_ns"] <= row["end_ns"] <= drained
            or not 0 <= a <= b
            or a % 256
            or b % 256
            or hit is not None
            and not 0 <= hit <= b
        ):
            raise ValueError("Unconfirmed or conflicting cancellation release")
        seen.add(rid)
        matches += hit is not None and hit > a
        elapsed += row["end_ns"] - row["begin_ns"]
    return dict(cancel_ack=len(seen), cancel_known_hit=matches, cancel_wait_ms=elapsed / 1e6)


def inspect(folder, group, cfg):
    seed, arm = group["seed"], group["arm"]
    plan = read_jsonl(folder / "trajectory.jsonl")
    warm, timed = workload(seed, N, PROFILE)
    schedule = offsets(seed, N, RATE)
    for q, p in zip(warm + timed, plan, strict=True):
        offset = schedule[q.index] if q.index >= 0 else None
        if (
            any(p[k] != v for k, v in asdict(q).items())
            or p["offset_ns"] != offset
            or p["id"] != q.rid
            or not q.shared < p["prompt_n"] < q.shared + 256
        ):
            raise ValueError("Incorrect transport workload")
    spec = read(folder / "diagnostic.json")
    start = spec["start_ns"]
    primed = read_jsonl(folder / "requests.jsonl")
    for r, p in zip(primed, plan[: len(warm)], strict=True):
        check_clock(r, None, start)
        if r["id"] != p["id"] or r["prompt_sha256"] != p["prompt_sha256"] or r["output_n"] != 1:
            raise ValueError("Incomplete warmup")
    stack = read(folder / "stack.json")
    expected = protect(config(arm, 4 << 30, L1, False, cfg, batch_tokens=BUDGET))
    if stack["cfg"] != asdict(expected) or stack["vllm"][1:] != expected.vllm(stack["vllm"][2])[1:]:
        raise ValueError("Different transport configuration")
    recorded = read_jsonl(folder / "diagnostic.jsonl")
    logs = check_logs(folder, TRANSPORT)
    last = max(r["end_ns"] for r in recorded)
    write_details(
        primed + recorded,
        logs["spans"],
        dict(first_ns=start, last_ns=last, drained_ns=last),
        logs["copy_start_ns"],
        logs["copy_end_ns"],
    )
    rows = sorted(recorded, key=lambda r: r["index"])
    prepared = [
        SimpleNamespace(query=q, offset_ns=offset)
        for q, offset in zip(timed, schedule, strict=True)
    ]
    rebuilt = summarize(prepared, rows, start)
    if spec != dict(
        **rebuilt,
        start_ns=start,
        seed=seed,
        arm=arm,
        rate=RATE,
        timeout_s=group["timeout_s"],
        profile=PROFILE,
    ):
        raise ValueError("Transport result differs from recomputation")
    partial = read(folder / "partial.json")
    if set(partial) != {q.rid for q in timed}:
        raise ValueError("Missing or duplicated trace")
    answer = {}
    for row, p in zip(rows, plan[len(warm) :], strict=True):
        answer[p["id"]] = progress(partial[p["id"]], row, p, start)
    recovery = read(folder / "recovery.json")
    retried = recovery["result"]
    failed = [r for r in rows if not r["ok"]]
    target = (failed or rows)[0]
    rid = target["id"]
    check_clock(retried, None, 0)
    align(retried)
    if (
        recovery["original"] != rid
        or recovery["retry"] != bool(failed)
        or retried["id"] != request_id("after-drain", rid)
        or retried["index"] != target["index"]
        or retried["prompt_sha256"] != partial[rid]["prompt_sha256"]
        or retried["output_n"] != partial[rid]["requested"]
        or retried["output_ids"][: len(answer[rid])] != answer[rid]
    ):
        raise ValueError("Recovery content mismatch")
    end = max(r["end_ns"] for r in rows)
    when = check_drained(recovery["before"], end, retried["sent_ns"])
    check_drained(recovery["after"], retried["end_ns"])
    work, requests = account(folder / "mp.jsonl", rows, partial, plan, start, when, recovery)
    work.update(check_releases(read_jsonl(folder / TRACE), requests, start, when))
    return dict(
        work=work,
        requests=requests,
        plan=spec_id(plan),
        warm=spec_id([r["output_ids"] for r in primed]),
        summary=rebuilt,
        rows=rows,
        outputs=answer,
        origin=start,
        retry=retried["output_ids"],
        key=rid,
        drain_ms=(when - end) / 1e6,
        partial=partial,
        was_retry=bool(failed),
    )


def analyze(root, cfg, out):
    plan = design(cfg)
    if read(cfg / NAME) != plan or read(root / "manifest.json")["design"] != plan:
        raise ValueError("Changed diagnostic design")
    refs = {}
    rows = []
    costs = []
    requests = []
    slo = plan["protocol"]
    for g in plan["groups"]:
        info = inspect(root / g["name"], g, cfg)
        costs.append({**g, **info["work"]})
        requests.extend({**g, **detail} for detail in info["requests"])
        signatures, wide, values = refs.setdefault(g["seed"], (set(), {}, []))
        signatures.add((info["plan"], info["warm"]))
        if len(signatures) != 1:
            raise ValueError("Mismatched warmup, inputs or arrivals")
        bad = late = good = partial = delivered = 0
        lag = []
        for r in info["rows"]:
            rid = r["id"]
            ids = info["outputs"][rid]
            trace = info["partial"][rid]
            lag.append((trace["sent_ns"] - r["scheduled_ns"]) / 1e6)
            values.append((rid, ids))
            if r["ok"]:
                if g["timeout_s"] == WIDE:
                    wide[rid] = ids
                good += r["ttft_ms"] <= slo["ttft_ms"] and r["tpot_ms"] <= slo["tpot_ms"]
            else:
                bad += not ids
                partial += 0 < len(ids) < trace["requested"]
                late += len(ids) == trace["requested"]
                delivered += len(ids)
        values.append((info["key"], info["retry"]))
        s = info["summary"]
        if s["failures"] != bad + late + partial:
            raise ValueError("Incomplete failure accounting")
        rows.append(
            dict(
                **g,
                planned=s["planned"],
                complete=s["succeeded"],
                failures=s["failures"],
                timeouts=s["timeouts"],
                before_token=bad,
                partway=partial,
                after_tokens=late,
                incomplete_tokens=delivered,
                good=good,
                elapsed_s=s["elapsed_s"],
                goodput=good / s["elapsed_s"],
                late_p95=quantile(lag, 0.95),
                idle_check_ms=info["drain_ms"],
                retry=info["was_retry"],
                recovered_id=info["key"],
                checked_tokens=len(info["retry"]),
            )
        )
    for _, wide, values in refs.values():
        if len(wide) != N or any(wide[rid][: len(ids)] != ids for rid, ids in values):
            raise ValueError("Unverified partial or recovery tokens")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "transport.csv", rows)
    write_csv(out / "work.csv", costs)
    write_csv(out / "requests.csv", requests)
    return rows


if __name__ == "__main__":
    from profiling.calibrate import frozen_write

    cfg = Path("configs")
    frozen_write(cfg / NAME, design(cfg))
