"""Reconstruct the order of accepted deployments from their receipts, in Beijing time.

The time between receipts may include debugging, packing or failed attempts.
Only the accepted attempts enter the cumulative sample count.
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ops.batch import digest, read, spec_id
from profiling.stats import write_csv

BEIJING = timezone(timedelta(hours=8))


def timepoint(stamp):
    point = datetime.fromisoformat(stamp)
    if point.utcoffset() is None:
        raise ValueError("Receipt without UTC offset")
    return point.astimezone(BEIJING)


def deployments(data, manifest):
    for g in read(manifest)["groups"]:
        folder = manifest.parent / g["id"]
        if folder.parent != manifest.parent or folder.name in ("", ".", ".."):
            raise ValueError("Invalid deployment path")
        spec = read(folder / "spec.json")
        complete = read(folder / "complete.json")
        if spec["item"] != g or spec["signature"] != complete["signature"]:
            raise ValueError(f"Mismatched deployment {folder}")
        yield dict(
            job=manifest.parent.name,
            group=g["id"],
            start=timepoint(spec["started"]),
            stop=timepoint(complete["completed"]),
            n=g["samples"],
            attempt=complete["attempt"],
            source=spec["code"],
            path=folder.relative_to(data).as_posix(),
        )


def receipts(data):
    """Preserve the original set of 24 batches for bytewise report reproduction."""
    for index in sorted(data.glob("*/SHA256.json")):
        for manifest in sorted(index.parent.glob("*/manifest.json")):
            yield from deployments(data, manifest)


def verified(data, index):
    """Only include a later batch if its receipt and the time-bearing files agree."""
    folder = index.parent
    job = folder.name
    raw = folder / "raw"
    main = raw / job
    stamp = read(index)
    receipt = read(folder / "receipt.json")
    if (
        stamp["job"] != job
        or receipt["job"] != job
        or stamp["receipt"] != digest(folder / "receipt.json")
        or stamp["evidence"] != digest(raw / "SHA256.json")
    ):
        raise ValueError(f"Changed timeline receipt for {job}")
    hashes = read(raw / "SHA256.json")

    def verify(file):
        key = file.relative_to(raw).as_posix()
        if hashes.get(key) != digest(file):
            raise ValueError(f"Changed time evidence {key}")
        return hashes[key]

    manifest = main / "manifest.json"
    verify(manifest)
    rows = list(deployments(data, manifest))
    n = sum(r["n"] for r in rows)
    completed = {}
    for row in rows:
        group = main / row["group"]
        verify(group / "spec.json")
        completed[row["group"]] = verify(group / "complete.json")
        if row["source"] != stamp["code"]:
            raise ValueError(f"Unexpected worker in {job}")
    if (
        not rows
        or len(rows) != stamp["groups"]
        or len(rows) != len(completed)
        or n != stamp["samples"]
        or n != receipt["samples"]
        or spec_id(completed) != receipt["receipts"]
    ):
        raise ValueError(f"Changed timeline totals for {job}")
    return rows


def all_receipts(data):
    yield from receipts(data)
    for section in ("continuity", "refinement"):
        for index in sorted((data / section / "live").glob("*/verified.json")):
            yield from verified(data, index)


def summarize(records):
    ordered = sorted(records, key=lambda r: (r["start"], r["path"]))
    rows, jobs, seen = [], {}, set()
    previous = None
    total = 0
    for r in ordered:
        job, group = r["job"], r["group"]
        a, b = r["start"], r["stop"]
        if (job, group) in seen or b < a or (previous and a < previous):
            raise ValueError(f"Repeated, reversed or overlapping deployment {job}/{group}")
        seen.add((job, group))
        elapsed = int((b - a).total_seconds())
        gap = int((a - previous).total_seconds()) if previous else None
        previous = b
        total += r["n"]
        rows.append(
            dict(
                seq=len(rows) + 1,
                job=job,
                group=group,
                start_cst=a.isoformat(),
                stop_cst=b.isoformat(),
                duration_s=elapsed,
                gap_before_s=gap,
                samples=r["n"],
                cumulative=total,
                attempt=r["attempt"],
                source=r["source"],
                path=r["path"],
            )
        )
        entry = jobs.setdefault(
            job,
            dict(
                job=job,
                start_cst=a.isoformat(),
                stop_cst=None,
                deployments=0,
                samples=0,
                deployment_s=0,
            ),
        )
        entry["stop_cst"] = b.isoformat()
        entry["deployments"] += 1
        entry["samples"] += r["n"]
        entry["deployment_s"] += elapsed
    return rows, list(jobs.values())


def render(data, out, *, include_followup=False):
    rows, jobs = summarize(all_receipts(data) if include_followup else receipts(data))
    if not rows:
        raise ValueError("No accepted deployments")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "deployments.csv", rows)
    write_csv(out / "jobs.csv", jobs)
    print(len(jobs), "jobs,", len(rows), "accepted deployments,", rows[-1]["cumulative"], "targets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("scratch/timeline"))
    ap.add_argument(
        "--all", action="store_true", help="Also include verified follow-up deployments"
    )
    args = ap.parse_args()
    render(args.root, args.out, include_followup=args.all)
