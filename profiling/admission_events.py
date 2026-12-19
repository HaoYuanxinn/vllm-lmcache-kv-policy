"""Audit the active sequence limit as seen by the scheduler, then join each client clock."""

import json
import re
from dataclasses import asdict
from statistics import fmean

from benchmark.admission import RUNNER, prepare_config
from benchmark.bailian import BUDGET, GPU_BYTES, L1
from benchmark.mixed import config
from ops.batch import digest, read, spec_id
from profiling.admission_trace import MODULES
from profiling.arrival import AtSend
from profiling.evidence import read_jsonl
from profiling.stats import quantile

MS = 1_000_000


def check_launch(stack, cfg, arm, active, *, poll=False):
    expected = prepare_config(config(arm, GPU_BYTES, L1, False, cfg, batch_tokens=BUDGET), active)
    if poll:
        from benchmark.poll import PollConfig

        expected = PollConfig(**asdict(expected))
    argv = stack["vllm"]
    mp = stack["mp"]
    storage = json.loads(mp[mp.index("--l2-adapter") + 1])["base_path"]
    if (
        not storage
        or not argv[2]
        or stack["cfg"] != asdict(expected)
        or argv[1:] != expected.vllm(argv[2])[1:]
        or mp[1:] != expected.server(storage)[1:]
        or any(
            stack["policy"][k] != getattr(expected, k)
            for k in ("mode", "threshold", "allow_none", "table_path", "margin_ms")
        )
    ):
        raise ValueError("Changed admission service or policy")
    return argv[2]


def probe(work, active, *, runner=RUNNER):
    path = work / "admission.jsonl"
    meta = read(work / "admission.json")
    if meta["source"]["kind"] != "tmpfs" or meta["copy"] != dict(
        bytes=path.stat().st_size, sha256=digest(path)
    ):
        raise ValueError("Unverified admission capture")
    header, *events = read_jsonl(path)
    if (
        header["version"] != "0.33.0"
        or header["base"] not in ("Scheduler", "AsyncScheduler")
        or header["runner"] != runner
        or header["active"] != active
        or header["budget"] != BUDGET
        or set(header["files"]) != set(MODULES)
        or any(not re.fullmatch("[a-f0-9]{64}", v) for v in header["files"].values())
    ):
        raise ValueError("Wrong runtime admission settings")
    return header["base"], spec_id(header["files"]), events


def reconcile(events, requests, active):
    by_id = {r["id"]: r for r in requests}
    if len(by_id) != len(requests) or not requests:
        raise ValueError("Missing or duplicate request")
    previous = None
    first_count = first_tokens = 0
    observed = {}
    for ev in events:
        rid = ev["id"]
        if rid not in by_id:
            raise ValueError("Unknown or duplicate observed request")
        r = by_id.pop(rid)
        join, a, b = (ev[k] for k in ("added_ns", "start_ns", "end_ns"))
        running, n, assigned, total = (
            ev[k] for k in ("running", "tokens", "assigned", "step_tokens")
        )
        if not (
            r["sent_ns"] <= join <= a <= b <= r["first_ns"]
            and 1 <= assigned <= running <= active
            and 1 <= n <= total <= BUDGET
            and all(type(x) is int for x in (join, a, b, running, n, assigned, total))
        ):
            raise ValueError("Inconsistent first positive step")
        stamp = (a, b, running, assigned, total)
        if previous != stamp:
            if previous and previous[1] > a:
                raise ValueError("Overlapping scheduler calls")
            first_count = first_tokens = 0
        first_count += 1
        first_tokens += n
        if first_count > assigned or first_tokens > total:
            raise ValueError("Inconsistent shared step")
        previous = stamp
        observed[rid] = dict(
            send_to_added_ms=(join - r["sent_ns"]) / MS,
            wait_for_step_ms=(a - join) / MS,
            schedule_ms=(b - a) / MS,
            step_to_first_ms=(r["first_ns"] - b) / MS,
            running=running,
            assigned=assigned,
            first_tokens=n,
            step_tokens=total,
        )
    if by_id:
        raise ValueError("Unobserved first assignment")
    return observed


def detail(rows, events, timing, with_source):
    index = AtSend(rows)
    line = {p["id"]: p["source_line"] for p in with_source}
    for r, e in zip(rows, events, strict=True):
        rid = r["id"]
        snap = index.before(r["sent_ns"])
        clock = timing[rid]
        total = sum(v for k, v in clock.items() if k.endswith("_ms"))
        if e["id"] != rid or abs(total - r["ttft_ms"]) > 1e-6:
            raise ValueError("First response time does not add up")
        yield dict(
            id=rid,
            line=line[rid],
            input_tokens=r["prompt_n"],
            output_tokens=r["output_n"],
            **snap,
            **clock,
            ttft_ms=r["ttft_ms"],
            tpot_ms=r["tpot_ms"],
            good=e["good"],
            planned_good=e["planned_good"],
            merged=r["merged"],
            sse_ms=e["sse_ms"],
            cells=sum(j["loaded_objects"] or 0 for j in r["jobs"]),
        )


def measures(rows):
    wait = [r["wait_for_step_ms"] for r in rows]
    return dict(
        peak_at_first=max(r["running"] for r in rows),
        running_over_8=sum(r["running"] > 8 for r in rows),
        assigned_over_8=sum(r["assigned"] > 8 for r in rows),
        peers_ge_8=sum(r["pending"] + r["streaming"] >= 8 for r in rows),
        send_to_added_mean_ms=fmean(r["send_to_added_ms"] for r in rows),
        wait_for_step_mean_ms=fmean(wait),
        wait_for_step_p95_ms=quantile(wait, 0.95),
        schedule_mean_ms=fmean(r["schedule_ms"] for r in rows),
        step_to_first_mean_ms=fmean(r["step_to_first_ms"] for r in rows),
    )
