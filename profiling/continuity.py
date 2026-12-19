"""Post-hoc client-side stream analysis, separate from the frozen confirmation verdict."""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from ops.batch import digest, dump, read
from profiling.stats import quantile

ROOT = Path("results/confirm/confirm01")
PROTOCOL = Path("configs/confirm-protocol.json")
OUT = Path("results/continuity/offline")
ARMS = ("C", "S", "T")
LIMITS = (100, 120, 150)
MS = 1_000_000
AUDIT_FIELDS = (
    "seed",
    "arm",
    "key",
    "gap_ms",
    "gap_end_ns",
    "peer",
    "peer_action",
    "peer_first_ns",
    "delta_ms",
    "minus250_delta_ms",
    "plus250_delta_ms",
)


@dataclass(frozen=True)
class Answer:
    key: str
    shared: int
    output_n: int
    good: bool
    no_jobs: bool
    first_ns: int
    gap_ns: int | None
    gap_end_ns: int | None
    four_action: str | None


def longest_gap(row):
    """Reconstruct the first maximum's endpoint from the client's integer clock."""
    itl = row["itl_ms"]
    if type(row["merged"]) is not bool or row["merged"] != (itl is None):
        raise ValueError("Inconsistent merged stream")
    if itl is None:
        return None, None
    if len(itl) != row["output_n"] - 1 or not itl:
        raise ValueError("Missing token interval")
    gaps = []
    for ms in itl:
        if not math.isfinite(ms) or ms < 0 or round(ms * MS) / MS != ms:
            raise ValueError("Invalid interval on the nanosecond clock")
        gaps.append(round(ms * MS))
    if sum(gaps) != row["last_ns"] - row["first_ns"]:
        raise ValueError("Token intervals disagree with response duration")
    gap = max(gaps)
    return gap, row["first_ns"] + sum(gaps[: gaps.index(gap) + 1])


def measure(row, start_ns, slo):
    n = row["output_n"]
    if not row["ok"] or n < 2 or len(row["output_ids"]) != n:
        raise ValueError("Expected a successful, complete multi-token answer")
    scheduled, sent, first, last, end = (
        row[k] for k in ("scheduled_ns", "sent_ns", "first_ns", "last_ns", "end_ns")
    )
    if (
        scheduled != start_ns + row["offset_ns"]
        or not start_ns <= scheduled <= sent <= first <= last <= end
        or (first - sent) / MS != row["ttft_ms"]
        # Two divisions in the stream recorder can differ by a floating-point ULP.
        or not math.isclose((last - first) / MS / (n - 1), row["tpot_ms"], rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("Inconsistent client clocks")
    good = first - sent <= slo["ttft_ms"] * MS and last - first <= slo["tpot_ms"] * MS * (n - 1)
    gap, gap_end = longest_gap(row)
    action = None
    for job in row["jobs"]:
        if not job["plans"]:
            raise ValueError("Missing first plan")
        plan = job["plans"][0]
        if tuple(plan[k] for k in ("searched", "memory", "full", "disk")) == (4, 0, 4, 4):
            action = plan["action"]
            break
    return Answer(row["key"], row["shared"], n, good, not row["jobs"], first, gap, gap_end, action)


def load_run(root, seed, arm, protocol, fingerprint):
    path = root / f"{arm}-{seed}"
    receipt = read(path / "complete.json")
    for file in ("samples.jsonl", "window.json", "result.json", "stack.json"):
        if digest(path / file) != receipt["hashes"][file]:
            raise ValueError(f"Digest mismatch for {path / file}")
    spec, result = read(path / "spec.json"), read(path / "result.json")
    cfg = read(path / "stack.json")["cfg"]
    if (
        spec["context"]["confirmation"] != fingerprint
        or spec["signature"] != receipt["signature"]
        or not cfg["trace"]
        or cfg["mode"] != protocol["arms"][arm]
        or not result["ok"]
        or (result["seed"], result["arm"], result["samples"]) != (seed, arm, protocol["n"])
    ):
        raise ValueError(f"Wrong deployment or missing trace in {path}")
    window = read(path / "window.json")
    start = window["first_ns"]
    rows = {}
    latest = start
    with (path / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["key"] in rows:
                raise ValueError(f"Duplicate question in {path}")
            latest = max(latest, row["end_ns"])
            rows[row["key"]] = row
    duration = latest - start
    if (
        len(rows) != protocol["n"]
        or window["timeouts"]
        or window["errors"]
        or latest != window["last_ns"]
        or duration <= 0
        or duration / 1e9 != window["elapsed_s"]
    ):
        raise ValueError(f"Incomplete measurement window in {path}")
    return rows, start, duration


def match_runs(runs, slo):
    """Use logical IDs across deployments and never compare their absolute timestamps."""
    keys = runs["C"][0].keys()
    if any(rows.keys() != keys for rows, _, _ in runs.values()):
        raise ValueError("Different request sets")
    fields = ("shared", "prompt_sha256", "prompt_n", "offset_ns", "output_ids")
    pairs = []
    for key in sorted(keys):
        reference = runs["C"][0][key]
        answers = {}
        for arm in ARMS:
            rows, start, _ = runs[arm]
            row = rows[key]
            if any(row[k] != reference[k] for k in fields):
                raise ValueError(f"Unpaired input, schedule or output for {arm} {key}")
            answers[arm] = measure(row, start, slo)
        pairs.append(answers)
    return pairs


def cohorts(pairs):
    yield "all", pairs
    for attr in ("shared", "output_n"):
        for value in sorted({getattr(p["C"], attr) for p in pairs}):
            yield f"{attr}_{value}", [p for p in pairs if getattr(p["C"], attr) == value]
    idle = [p for p in pairs if all(a.no_jobs for a in p.values())]
    yield "no_jobs", idle
    yield "no_jobs_good", [p for p in idle if all(a.good for a in p.values())]


def summarize(seed, pairs):
    for name, cohort in cohorts(pairs):
        common = [p for p in cohort if all(a.gap_ns is not None for a in p.values())]
        for arm in ARMS:
            gaps = [p[arm].gap_ns / MS for p in common]
            row = dict(
                seed=seed,
                arm=arm,
                cohort=name,
                n=len(cohort),
                good=sum(p[arm].good for p in cohort),
                merged=sum(p[arm].gap_ns is None for p in cohort),
                common=len(common),
                max_itl_p50_ms=quantile(gaps, 0.5) if gaps else None,
                max_itl_p95_ms=quantile(gaps, 0.95) if gaps else None,
            )
            for limit in LIMITS:
                n = sum(gap > limit for gap in gaps)
                row[f"over_{limit}"] = n
                row[f"over_{limit}_pct"] = 100 * n / len(common) if common else None
            yield row


def guard_bounds(seed, pairs, durations):
    """All requests, with merged ITL unknown only where both original guards passed."""
    for arm in ARMS:
        elapsed = durations[arm] / 1e9
        good = [p[arm] for p in pairs if p[arm].good]
        known = [a.gap_ns for a in good if a.gap_ns is not None]
        unknown = len(good) - len(known)
        for limit in LIMITS:
            lower = sum(gap <= limit * MS for gap in known)
            upper = lower + unknown
            yield dict(
                seed=seed,
                arm=arm,
                limit_ms=limit,
                n=len(pairs),
                elapsed_s=elapsed,
                good=len(good),
                goodput=len(good) / elapsed,
                unknown=unknown,
                good_lo=lower,
                good_hi=upper,
                goodput_lo=lower / elapsed,
                goodput_hi=upper / elapsed,
            )


def nearest(peers, when):
    peer = min(peers, key=lambda a: (abs(a.first_ns - when), a.key), default=None)
    return peer, (peer.first_ns - when) / MS if peer else None


def alignment_audit(seed, pairs):
    """Nearest four-block offer in this deployment only. Multiple observers can share it."""
    for arm in ARMS:
        peers = [p[arm] for p in pairs if p[arm].four_action]
        for pair in pairs:
            if any(not a.no_jobs or a.gap_ns is None for a in pair.values()):
                continue
            target = pair[arm]
            if not 100 * MS < target.gap_ns <= 120 * MS:
                continue
            end = target.gap_end_ns

            peer, delta = nearest(peers, end)
            yield dict(
                seed=seed,
                arm=arm,
                key=target.key,
                gap_ms=target.gap_ns / MS,
                gap_end_ns=end,
                peer=peer.key if peer else None,
                peer_action=peer.four_action if peer else None,
                peer_first_ns=peer.first_ns if peer else None,
                delta_ms=delta,
                minus250_delta_ms=nearest(peers, end - 250 * MS)[1],
                plus250_delta_ms=nearest(peers, end + 250 * MS)[1],
            )


def alignment(seed, audit):
    for arm in ARMS:
        rows = [r for r in audit if r["arm"] == arm]
        for width in (1, 2, 5):
            counts = {}
            for prefix in ("", "minus250_", "plus250_"):
                deltas = [r[prefix + "delta_ms"] for r in rows]
                counts[prefix + "matches"] = sum(d is not None and abs(d) <= width for d in deltas)
            unique = {
                (r["seed"], r["peer"])
                for r in rows
                if r["delta_ms"] is not None and abs(r["delta_ms"]) <= width
            }
            yield dict(
                seed=seed,
                arm=arm,
                tolerance_ms=width,
                n=len(rows),
                distinct_peers=len(unique),
                **counts,
            )


def analyze(root=ROOT, protocol=PROTOCOL):
    plan = read(protocol)
    fingerprint = digest(protocol)
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Expected distinct confirmation seeds")
    summary, bounds, matches, audit = [], [], [], []
    pooled = []
    total = dict.fromkeys(ARMS, 0)
    for seed in plan["seeds"]:
        runs = {arm: load_run(root, seed, arm, plan, fingerprint) for arm in ARMS}
        pairs = match_runs(runs, plan["slo"])
        durations = {arm: runs[arm][2] for arm in ARMS}
        detail = list(alignment_audit(seed, pairs))
        summary.extend(summarize(seed, pairs))
        bounds.extend(guard_bounds(seed, pairs, durations))
        matches.extend(alignment(seed, detail))
        audit.extend(detail)
        pooled.extend(pairs)
        for arm in ARMS:
            total[arm] += durations[arm]
    summary.extend(summarize("pooled", pooled))
    bounds.extend(guard_bounds("pooled", pooled, total))
    matches.extend(alignment("pooled", audit))
    return {
        "summary.csv": summary,
        "guard_bounds.csv": bounds,
        "alignment.csv": matches,
        "alignment_audit.csv": audit,
        "method.json": dict(
            role="Post-hoc diagnostics. Original confirmation decision unchanged.",
            protocol_sha256=fingerprint,
            seeds=plan["seeds"],
            slo=plan["slo"],
            summary="n, good and merged use all responses in the cohort. Gap metrics use only "
            "common unmerged C/S/T triples. Count each response once.",
            no_jobs="No recorded prefetch jobs in any arm. no_jobs_good also passes the "
            "original two limits in all three arms.",
            bounds="Also require max ITL <= limit_ms. Treat originally good merged answers as "
            "all failing or all passing. Missing-data bounds, not confidence intervals.",
            alignment="For common unmerged no_jobs triples with arm max ITL in (100,120] ms, "
            "delta_ms = nearest peer first token minus first maximum gap end. Peers "
            "have at least one (4,0,4,4) first plan in the same run. Controls move "
            "the target endpoint by -250 or +250 ms before matching again. Client "
            "coincidence cannot establish GPU causality. Matches share peers.",
        ),
    }


def write_report(reports, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for name, data in reports.items():
        if name.endswith(".json"):
            dump(out / name, data)
        else:
            fields = AUDIT_FIELDS if name == "alignment_audit.csv" else list(data[0])
            with (out / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report = analyze(args.input, args.protocol)
    write_report(report, args.out)
    print(f"Wrote {len(report)} exploratory reports to {args.out}")
