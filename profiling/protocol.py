"""Freeze workloads before testing. Regeneration with different inputs requires a new directory."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

from benchmark.workload import offsets, workload
from ops.batch import digest, read, spec_id
from ops.bundle import BATCH_NAME, group_data
from profiling.calibrate import frozen_write, selectors
from profiling.evidence import read_jsonl
from profiling.stats import quantile

CAP_SEED = 15370
PILOT_SEED = 15299
SEEDS = (18791, 23833, 32963)
ARMS = "ABCDEFG"
LOADS = (80, 50, 95)
GPU_BYTES = 4 << 30
L1_GIB = 8
N = 1000


def check_trajectory(summary, trace, rows, warm_n):
    """Audit the schedule and request mix offline, even without the tokenizer."""
    seed, n, rate = summary["seed"], len(rows), summary["rate"]
    warm, timed = workload(seed, n, summary.get("profile", "original"))
    if warm_n != len(warm) or len(trace) != warm_n + n or spec_id(trace) != summary["trajectory"]:
        raise ValueError("Missing warmup or invalid trajectory digest")
    schedule = offsets(seed, n, rate) if rate is not None else [None] * n
    for q, p in zip(warm + timed, trace, strict=True):
        dt = schedule[q.index] if q.index >= 0 else None
        expected = dict(**asdict(q), id=q.rid, offset_ns=dt)
        if (
            any(p.get(k) != v for k, v in expected.items())
            or not q.shared < p["prompt_n"] < q.shared + 256
        ):
            raise ValueError(f"Changed planned request {q.key}")
        if q.index < 0:
            continue
        r = rows[q.index]
        keys = (
            "id",
            "index",
            "key",
            "doc",
            "kind",
            "phase",
            "offset_ns",
            "prompt_n",
            "prompt_sha256",
        )
        if (
            any(p[k] != r[k] for k in keys)
            or q.rid not in r["response_id"]
            or r["shared"] != q.shared
            or r["output_n"] != q.output
            or r["skip"]
            or not r["ok"]
        ):
            raise ValueError(f"Request is not the planned input or length {q.key}")
    if len({p["prompt_sha256"] for p in trace}) != len(trace):
        raise ValueError("Unexpected duplicate prompt")


def expected_profile(argv):
    if argv[:2] == ["-m", "benchmark.bailian"]:
        return "bailian-" + argv[argv.index("--trace") + 1]
    if argv[:2] == ["-m", "benchmark.contention"]:
        from benchmark.contention import PROFILE

        return PROFILE
    return argv[argv.index("--profile") + 1] if "--profile" in argv else "original"


def groups(folder, *, preview=None, trajectory_check=check_trajectory):
    """Read one committed group at a time to bound report memory."""
    spec = read(folder / "manifest.json")
    items = spec["groups"]
    if preview is not None and not 1 <= preview <= len(items):
        raise ValueError("Preview must name a nonempty prefix of this batch")
    for item in items[:preview]:
        if not BATCH_NAME.fullmatch(item["id"]):
            raise ValueError("Invalid group ID")
        base = folder / item["id"]
        if preview is not None and not (base / "complete.json").is_file():
            raise ValueError(f"No committed receipt for {item['id']} yet")
        receipt = read(base / "complete.json")
        work = group_data(base, receipt, preview=preview is not None)
        record = read(work / "spec.json")
        signed = dict(code=record["code"], context=spec["context"], item=item)
        if (
            record["signature"] != receipt["signature"]
            or spec_id(signed) != receipt["signature"]
            or any(record[k] != v for k, v in signed.items())
        ):
            raise ValueError(f"Different manifest or attempt for {item['id']}")
        files = receipt["hashes"]
        for p in ("result.json", "window.json", "samples.jsonl", "trajectory.jsonl", "stack.json"):
            if digest(work / p) != files[p]:
                raise ValueError(f"Digest mismatch for {work}/{p}")
        summary = read(work / "result.json")
        if expected_profile(item["argv"]) != summary.get("profile", "original"):
            raise ValueError("Wrong workload profile")
        rows = read_jsonl(work / "samples.jsonl")
        window = read(work / "window.json")
        trajectory_check(summary, read_jsonl(work / "trajectory.jsonl"), rows, window["warm_n"])
        if (
            not summary["ok"]
            or not item["samples"] == summary["samples"] == len(rows)
            or [r["index"] for r in rows] != list(range(len(rows)))
            or len(set(r["id"] for r in rows)) != len(rows)
            or not all(r["ok"] for r in rows)
        ):
            raise ValueError("Invalid, uncommitted or unordered results")
        if (
            abs(window["elapsed_s"] - (max(r["end_ns"] for r in rows) - window["first_ns"]) / 1e9)
            > 1e-6
        ):
            raise ValueError("Inconsistent measurement duration")
        if (
            window["errors"]
            or window["timeouts"]
            or any(len(r["output_ids"]) != r["output_n"] for r in rows)
        ):
            raise ValueError("Incomplete or failed requests detected")
        yield item["id"], summary, window, rows, read(work / "stack.json")["cfg"]


def separated(seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate trajectory seed")
    all_docs = set()
    for s in seeds:
        warm, timed = workload(s, N)
        docs = {p.doc for p in warm + timed}
        if all_docs.intersection(docs):
            raise ValueError("Overlapping calibration and test documents")
        all_docs.update(docs)


def item(arm, seed, n, *, rate=None, k=None, gpu_bytes=GPU_BYTES, l1_gib=L1_GIB, eager=False):
    if (k is None) == (rate is None):
        raise ValueError("Choose an arrival model")
    options = ["--concurrency", str(k)] if k else ["--rate", str(rate)]
    opts = ["--gpu-bytes", "auto" if gpu_bytes is None else str(gpu_bytes), "--l1-gib", str(l1_gib)]
    return dict(
        id=f"{arm}-{seed}" + (f"-k{k}" if k else ""),
        samples=n,
        stall_s=960,
        timeout_s=max(2400, int(1100 + 2 * n / (rate or 0.6))),
        retries=0,
        argv=[
            "-m",
            "benchmark.mixed",
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--count",
            str(n),
            *opts,
            *options,
            *(["--eager"] if eager else []),
        ],
    )


def manifest(folder, phase, jobs, extra=None):
    ctx = read(folder / "paths.json")["context"]
    ctx.update(
        phase=phase,
        kv_bytes=GPU_BYTES,
        eager=False,
        l1_gib=L1_GIB,
        invariant=True,
        workload="qa-v1",
        warm_documents=64,
        disk_direct=True,
    )
    ctx.update(extra or {})
    return dict(context=ctx, groups=jobs, min_free_gib=65)


def automatic_budget(folder):
    """Re-run the same load, order, directions and prompts. Change sizing alone."""
    fixed = read(folder / "main80.json")
    if fixed["context"]["protocol"] != digest(folder / "protocol.json"):
        raise ValueError("Changed primary protocol")
    fixed["context"].update(
        phase="automatic GPU KV sizing sensitivity at 80 percent",
        kv_bytes=None,
        reference_sha256=digest(folder / "main80.json"),
    )
    for group in fixed["groups"]:
        argv = group["argv"]
        index = argv.index("--gpu-bytes") + 1
        if argv[index] != str(GPU_BYTES):
            raise ValueError("Changed reference budget")
        argv[index] = "auto"
    return fixed


def capacity(folder):
    separated([CAP_SEED, PILOT_SEED, *SEEDS])
    jobs = [item("C", CAP_SEED, 160, k=k) for k in (4, 1, 8)]
    frozen_write(
        folder / "capacity.json", manifest(folder, "independent closed-loop calibration", jobs)
    )


def measure_capacity(folder):
    trials = {}
    trace = None
    for ident, s, w, rows, c in groups(folder):
        k = s["concurrency"]
        if s["arm"] != "C" or s["seed"] != CAP_SEED or k in trials or w["peak_clients"] != k:
            raise ValueError(f"Unexpected capacity group {ident}")
        if (
            not c["invariant"]
            or c["eager"]
            or c["gpu_bytes"] != GPU_BYTES
            or c["l1_gib"] != L1_GIB
            or c["mode"] != "full"
            or c["tier"] != "tiered"
            or c["reset"]
        ):
            raise ValueError("Bad serving configuration")
        trace = trace or s["trajectory"]
        if trace != s["trajectory"]:
            raise ValueError("Different calibration trajectories")
        trials[k] = dict(
            n=len(rows),
            req_s=len(rows) / w["elapsed_s"],
            kv_tokens=s["kv_tokens"],
            preemptions=w["engine"]["num_preemptions_total"],
            ttft_p90=quantile([r["ttft_ms"] for r in rows], 0.90),
            tpot_p90=quantile([r["tpot_ms"] for r in rows], 0.90),
            ttft_p95=quantile([r["ttft_ms"] for r in rows], 0.95),
            tpot_p95=quantile([r["tpot_ms"] for r in rows], 0.95),
        )
    if set(trials) != {1, 4, 8}:
        raise ValueError("Incomplete capacity calibration")
    return trials


def propose(cap, folder):
    trials = measure_capacity(cap)
    # k=4 can underfill a service that admits eight sequences. Challenge 95% of the
    # best observed closed-loop rate on an independent, bursty open-loop pilot.
    reference = math.floor(95 * max(trials[k]["req_s"] for k in (4, 8))) / 100
    if reference <= 0:
        raise ValueError("Zero service rate")
    proposal = dict(
        reference=reference,
        trials={str(k): v for k, v in sorted(trials.items())},
        ttft_ms=math.ceil(trials[4]["ttft_p90"] / 50) * 50,
        tpot_ms=math.ceil(trials[4]["tpot_p90"] / 5) * 5,
    )
    frozen_write(folder / "proposal.json", proposal)
    pilot = [item("C", PILOT_SEED, 320, rate=reference)]
    frozen_write(
        folder / "pilot.json", manifest(folder, "open-loop rate check before testing", pilot)
    )
    return proposal


def pilot_metrics(pilot, expected):
    data = list(groups(pilot))
    if len(data) != 1:
        raise ValueError("Expected one pilot")
    _, s, w, rows, _ = data[0]
    if s["arm"] != "C" or s["seed"] != PILOT_SEED or expected != s["rate"]:
        raise ValueError("Wrong pilot")
    duration = (len(rows) - 1) / expected
    lag = quantile([r["late_ms"] for r in rows], 0.95)
    last_quarter = [r["ttft_ms"] for r in rows[-len(rows) // 4 :]]
    all_times = [r["ttft_ms"] for r in rows]
    return dict(
        achieved=len(rows) / w["elapsed_s"],
        offered=expected,
        peak_clients=w["peak_clients"],
        p95_late_ms=lag,
        elapsed=w["elapsed_s"],
        planned_s=duration,
        p95_ms=quantile(all_times, 0.95),
        p95_end_ms=quantile(last_quarter, 0.95),
        preemptions=w["engine"]["num_preemptions_total"],
        drain_ratio=(w["elapsed_s"] - duration) / duration,
    )


def freeze(pilot, folder):
    initial = read(folder / "proposal.json")
    pilot_result = pilot_metrics(pilot, initial["reference"])
    if pilot_result["p95_late_ms"] > 50:
        raise ValueError("Check client saturation before running the study")
    reference = initial["reference"]
    # One deterministic rate guard. Never use held-out groups to select rate or SLOs.
    if pilot_result["drain_ratio"] > 0.08 or pilot_result["preemptions"]:
        reference = math.floor(100 * min(0.85 * reference, 0.9 * pilot_result["achieved"])) / 100
    params = read(folder / "selection.json")
    selectors(params, read(folder / "cost.json"))
    rates = {str(load): round(load / 100 * reference, 4) for load in LOADS}
    protocol = dict(
        schema=1,
        calibration=initial,
        pilot=pilot_result,
        reference=reference,
        rates=rates,
        n_per_seed=N,
        seeds=list(SEEDS),
        groups=list(ARMS),
        slo=dict(ttft_ms=initial["ttft_ms"], tpot_ms=initial["tpot_ms"]),
        primary=dict(
            load=80,
            metric="TTFT P95",
            compare=["C", params["best_simple"]],
            decision="both paired bootstrap lower 95% bounds for reference minus F > 0",
            max_tpot_p95_ratio=1.10,
            min_goodput_ratio=0.95,
            max_errors=0,
        ),
        paired_bootstrap=dict(block_size=50, draws=2000, seed=31261),
        selection=digest(folder / "selection.json"),
        table=digest(folder / "cost.json"),
    )
    frozen_write(folder / "protocol.json", protocol)
    for load in LOADS:
        jobs = []
        for i, seed in enumerate(SEEDS):
            # Each arm appears once near the front, middle and back across the three seeds.
            order = "CAFGDEB"
            order = order[2 * i :] + order[: 2 * i]
            jobs.extend(item(arm, seed, N, rate=rates[str(load)]) for arm in order)
        frozen_write(
            folder / f"main{load}.json",
            manifest(
                folder,
                f"open-loop test {load} percent",
                jobs,
                dict(protocol=digest(folder / "protocol.json"), load=load),
            ),
        )
    extra = [
        item(k, 41117, 350, rate=rates["80"])
        for k in ("stock", "C", "untraced", "plain", "prefetch", "F", "G")
    ]
    frozen_write(
        folder / "extras.json",
        manifest(
            folder,
            "trace, planner and eager-prefetch diagnostics",
            extra,
            dict(protocol=digest(folder / "protocol.json")),
        ),
    )
    return protocol


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("capacity", "propose", "freeze", "auto"))
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("--out", type=Path, default=Path("configs"))
    a = p.parse_args()
    if a.op == "capacity":
        capacity(a.out)
    elif a.op == "auto":
        frozen_write(a.out / "auto80.json", automatic_budget(a.out))
    elif a.op == "propose":
        print(propose(a.input, a.out))
    else:
        print(freeze(a.input, a.out))
