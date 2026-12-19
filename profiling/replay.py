"""Rejoin the verbose client and MP evidence and compare every reconstructed request."""

import argparse
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from benchmark.mixed import idle, join
from ops.batch import digest, read, spec_id
from ops.bundle import group_data
from profiling.evidence import read_jsonl
from profiling.protocol import groups
from profiling.stats import write_csv
from profiling.writeback import audit_receipts

# This early export had transfer IDs, times, sizes and counts, but no device labels.
EARLY_TRANSFER_SCHEMA = "c36ef898b7405a2bebbd667581d822168a510a8a8d961f905601a4ab91c395e6"
PILOT_SCHEMA = "146c0ea57d4a1201f7a7631c16dbc390a0b5fdf61f6c8b8bc5a2d2468ce543bc"


def check_clock(row, offset, origin):
    s, f, last, end = (row[k] for k in ("sent_ns", "first_ns", "last_ns", "end_ns"))
    n = len(row["output_ids"])
    if (
        not s <= f <= last <= end
        or not row["ok"]
        or n < 1
        or row["output_n"] != n
        or row["finish_reason"] not in ("length", "stop")
        or row["id"] not in row["response_id"]
    ):
        raise ValueError(f"Invalid response or timestamps on {row['id']}")
    if row["offset_ns"] != offset or (n > 1 and s < origin) or (row["index"] < 0 and end > origin):
        raise ValueError(f"Wrong measurement window for {row['id']}")
    expected = {
        "scheduled_ns": None if offset is None else origin + offset,
        "late_ms": None if offset is None else (s - origin - offset) / 1e6,
        "ttft_ms": (f - s) / 1e6,
        "tpot_ms": (last - f) / (n - 1) / 1e6 if n > 1 else None,
    }
    if any(row[k] != v for k, v in expected.items()):
        raise ValueError(f"Incorrect stream timing for {row['id']}")
    itl = row["itl_ms"]
    if row["merged"]:
        if itl is not None:
            raise ValueError("Token-level latency is undefined on merged chunks")
    elif len(itl) != n - 1 or any(t < 0 for t in itl) or abs(sum(itl) - (last - f) / 1e6) > 1e-6:
        raise ValueError(f"Inconsistent token intervals on {row['id']}")


def reconstruct(base, summary, window, rows, cfg, *, preview=False):
    receipt = read(base / "complete.json")
    d = group_data(base, receipt, preview=preview)
    code = read(d / "spec.json")["code"]
    started = datetime.fromisoformat(read(d / "stack.json")["started"])
    ready = datetime.fromisoformat(read(d / "ready.json")["ready"])
    if started > ready:
        raise ValueError("Service became ready before launch")
    tracing = cfg["trace"] and cfg["tier"] != "native"
    required = ["requests.jsonl", "ready.json"] + (["mp.jsonl"] if tracing else [])
    for filename in required:
        if not (d / filename).is_file() or digest(d / filename) != receipt["hashes"][filename]:
            raise ValueError(f"Missing or changed {base.name}/{filename}, export with --verbose")
    raw = read_jsonl(d / "requests.jsonl")
    by_id = {r["id"]: r for r in raw}
    plans = read_jsonl(d / "trajectory.jsonl")
    if len(raw) != len(by_id) or set(by_id) != {p["id"] for p in plans}:
        raise ValueError(f"Missing or duplicate raw response in {d}")
    timed = []
    for p in plans:
        r = by_id[p["id"]]
        if (
            any(
                p[k] != r[k]
                for k in ("index", "key", "doc", "kind", "phase", "prompt_n", "prompt_sha256")
            )
            or p["output"] != r["output_n"]
        ):
            raise ValueError(f"Raw response and request differ at {p['key']}")
        check_clock(r, p["offset_ns"], window["first_ns"])
        if p["index"] >= 0:
            timed.append(r)
    if not idle(window["pre"]) or not idle(window["post"]):
        raise ValueError("Unsettled measurement boundary")
    stack = SimpleNamespace(cfg=SimpleNamespace(**cfg), out=d)
    result = join(stack, timed, window)
    jobs, stores = None, None
    if tracing:
        jobs = sum(len(r["jobs"]) for r in timed)
        stores = audit_receipts(result, window)["write_tasks"]
        if code in (EARLY_TRANSFER_SCHEMA, PILOT_SCHEMA):
            # Closed-loop calibration and the pilot stored totals only. Re-audit their raw tasks too.
            result.pop("writebacks")
    if result != summary["events"]:
        raise ValueError(f"Adapter event totals do not match in {base}")
    if code == EARLY_TRANSFER_SCHEMA:
        for record in timed:
            for move in record["transfers"]:
                if move.pop("device") != "cuda:0" or not move.pop("engine_id"):
                    raise ValueError("Wrong source device in the early transfer log")
    if timed != rows:
        idx = next(i for i, (a, b) in enumerate(zip(timed, rows, strict=True)) if a != b)
        raise ValueError(f"Joined sample differs from the raw events in {base} at {idx}")
    return dict(
        seed=summary["seed"],
        arm=summary["arm"],
        warm=len(raw) - len(rows),
        n=len(rows),
        launch_to_ready_s=(ready - started).total_seconds(),
        warm_s=window["warm_s"],
        client_window_s=window["elapsed_s"],
        drain_s=window["drain_s"],
        peak_clients=window["peak_clients"],
        joined_jobs=jobs,
        store_tasks=stores,
        input_output_sha256=spec_id(
            [(r["id"], r["prompt_sha256"], r["output_ids"]) for r in timed]
        ),
        warm_input_output_sha256=spec_id(
            [
                (p["id"], p["prompt_sha256"], by_id[p["id"]]["output_ids"])
                for p in plans
                if p["index"] < 0
            ]
        ),
        output_tokens=sum(r["output_n"] for r in timed),
    )


def inspect_groups(folders, *, preview=None):
    if preview is not None and len(folders) != 1:
        raise ValueError("Preview one batch at a time")
    fingerprints, proofs = {}, []
    for folder in folders:
        for ident, s, w, rows, cfg in groups(folder, preview=preview):
            info = reconstruct(folder / ident, s, w, rows, cfg, preview=preview is not None)
            key = (info["seed"], info["n"], s.get("profile", "original"))
            value = (info["input_output_sha256"], info["warm_input_output_sha256"])
            if fingerprints.setdefault(key, value) != value:
                raise ValueError(f"Unpaired request or output across schedules: {folder}/{ident}")
            proofs.append(dict(job=folder.name, group=ident, **info))
    return proofs


def render(folders, out):
    proofs = inspect_groups(folders)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, proofs)
    return proofs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument(
        "--preview", type=int, help="Read the first N committed groups, no output file"
    )
    a = p.parse_args()
    if a.preview is not None:
        rows = inspect_groups(a.folders, preview=a.preview)
        print("PREVIEW ONLY. No final report written.")
    else:
        rows = render(a.folders, a.out)
    print(
        "Reconstructed",
        len(rows),
        "groups,",
        sum(r["n"] for r in rows),
        "timed responses and",
        sum(r["warm"] for r in rows),
        "warmups.",
    )
