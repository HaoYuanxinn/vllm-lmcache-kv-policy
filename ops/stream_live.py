"""Verify the extra GPU evidence from a clean extraction using only the standard library."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.audit import job_check, verify_bundle
from ops.batch import digest, dump, read, spec_id
from ops.provenance import verify_zip
from ops.study_queue import REPLAY, STREAM, check_stream, guard

TARGET = Path("results/continuity/live")


def tree(path):
    return {
        p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()
    }


def validate_supplement(folder, files):
    """Rebuild the compact inventory after an optional, explicitly recorded full export."""
    path = folder / "supplement.json"
    if not path.exists():
        return {}
    meta = read(path)
    keys = {"compact_archive", "compact_index", "full_archive", "restored"}
    if (
        set(meta) != keys
        or not re.fullmatch("[0-9a-f]{64}", meta["full_archive"])
        or meta["compact_archive"] != read(folder / "receipt.json")["sha256"]
        or not meta["restored"]
        or meta["restored"] != sorted(set(meta["restored"]))
    ):
        raise ValueError("Invalid supplemental transfer")
    compact = files.copy()
    for name in meta["restored"]:
        job, group, filename = name.split("/")
        if (
            job != folder.name
            or filename not in {"mp.jsonl", "requests.jsonl", "inputs.jsonl"}
            or name not in compact
            or compact.pop(name)
            != read(folder / "raw" / job / group / "complete.json")["hashes"].get(filename)
        ):
            raise ValueError("Restored file differs from the original completion")
    encoded = json.dumps(compact, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    if hashlib.sha256((encoded + "\n").encode()).hexdigest() != meta["compact_index"]:
        raise ValueError("Different compact inventory after supplementation")
    return {"supplement": digest(path)}


def audit(folder, cfg, rebuilt, sources):
    receipt = read(folder / "receipt.json")
    job = folder.name
    step = next(t for t in REPLAY if job.endswith("-" + t))
    guard(job.removesuffix("-" + step), [step])
    if receipt["job"] != job:
        raise ValueError("Wrong batch receipt")
    raw = folder / "raw"
    files = verify_bundle(raw)
    if tree(raw) != {**files, "SHA256.json": digest(raw / "SHA256.json")}:
        raise ValueError("Unlisted raw evidence")
    data = raw / job
    groups, count = job_check(data, files, require_raw=True)
    if len(set(groups.values())) != 1:
        raise ValueError("Different sources in one batch")
    code = next(iter(groups.values()))
    archive = sources / (code + ".zip")
    verify_zip(archive, code)
    stamp = spec_id({g: files[f"{job}/{g}/complete.json"] for g in groups})
    if receipt["receipts"] != stamp or count != receipt["samples"]:
        raise ValueError("Different completion receipts or sample count")
    samples, proof = check_stream(step, data, cfg, rebuilt)
    if samples != count or proof != receipt["proof"]:
        raise ValueError(f"Independent reconstruction differs from server receipt in {job}")
    if step == "decode-grid":
        from profiling.probe_effects import generate

        generate(rebuilt)
    if step in ("branches", "budget-trial", "shared-check"):
        from profiling.stream_service import supplement

        supplement(data, cfg, rebuilt, branches=step == "branches")
    if step == "budget-trial":
        from profiling.budget_plot import draw

        draw(rebuilt)
    if step == "inflight":
        rebuilt.mkdir(parents=True, exist_ok=True)
        dump(rebuilt / "summary.json", proof)
    return dict(
        job=job,
        code=code,
        source_sha256=digest(archive),
        samples=count,
        groups=len(groups),
        raw_files=len(files),
        evidence=digest(raw / "SHA256.json"),
        receipt=digest(folder / "receipt.json"),
        reports=tree(rebuilt),
        **validate_supplement(folder, files),
    )


def verify(root, cfg, scratch, *, freeze=False, only_job=None):
    """Every exported job keeps an immutable receipt and independent report index."""
    folders = sorted(p.parent for p in root.glob("*/receipt.json"))
    batches = sorted(p.parent for p in root.glob("*/raw"))
    if not folders or batches != folders:
        raise ValueError("Missing exported data or receipt")
    if only_job is not None:
        folders = [p for p in folders if p.name == only_job]
        if len(folders) != 1:
            raise ValueError("Unknown batch")
    scratch.mkdir(exist_ok=True, parents=True)
    rows = []
    for folder in folders:
        report = folder / "report"
        index = folder / "verified.json"
        with TemporaryDirectory(dir=scratch) as temp:
            rebuilt = Path(temp) / "report"
            row = audit(folder, cfg, rebuilt, root / "sources")
            if freeze and not index.exists():
                if not report.exists():
                    shutil.copytree(rebuilt, report)
                if tree(report) != row["reports"]:
                    raise ValueError(f"Keep prior output {report}")
                dump(index, row)
            if not index.exists() or read(index) != row or tree(report) != row["reports"]:
                raise ValueError(f"Evidence or report changed in {folder}")
            rows.append(row)
    return rows


def diagnostics(folder, sources):
    from profiling.diag_export import verify as replay

    index = read(folder / "index.json")
    if not index or set(index) != {p.name for p in folder.iterdir() if p.is_dir()}:
        raise ValueError("Incomplete diagnostics")
    cases = 0
    for name, meta in index.items():
        path = folder / name
        archive = sources / (meta["code"] + ".zip")
        verify_zip(archive, meta["code"])
        if (
            digest(path / "manifest.json") != meta["manifest"]
            or digest(path / "summary.csv") != meta["summary"]
        ):
            raise ValueError(f"Changed diagnostic receipt {name}")
        replay(path)
        cases += len([p for p in path.iterdir() if p.is_dir()])
    return cases


def inventory(root, rows, *, seal=False):
    """Pin the complete set so even the loss of an entire verified batch is detected."""
    folder = root.parent / "diagnostics"
    path = root.parent / "live_index.json"
    cases = diagnostics(folder, root / "sources")
    summary = dict(
        batches=len(rows),
        groups=sum(r["groups"] for r in rows),
        samples=sum(r["samples"] for r in rows),
        reports=sum(len(r["reports"]) for r in rows),
        diagnostic_cases=cases,
    )
    actual = dict(
        schema=1,
        summary=summary,
        diagnostics=digest(folder / "index.json"),
        jobs={r["job"]: digest(root / r["job"] / "verified.json") for r in rows},
    )
    shutdown = root.parent / "exit.json"
    reconnect = root.parent / "reconnect.json"
    if shutdown.exists() or reconnect.exists():
        from ops.teardown import review

        status = review(root, read(shutdown), pattern="*/raw/*/manifest.json")
        if status["groups"] != summary["groups"]:
            raise ValueError("Different process audit scope")
        actual.update(exit=digest(shutdown), reconnect=digest(reconnect))
    if seal and not path.exists():
        if {s for s in STREAM if any(r["job"].endswith("-" + s) for r in rows)} != set(STREAM):
            raise ValueError("Cannot seal a partial stream study")
        dump(path, actual)
    if path.exists() and read(path) != actual:
        raise ValueError("Different experiment inventory")
    if not path.exists() and not seal:
        print("Partial check only. No final live inventory.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze", action="store_true", help="Initialize missing indexes after verification"
    )
    ap.add_argument("--seal", action="store_true", help="Pin the finished study once")
    args = ap.parse_args()
    records = verify(TARGET, Path("configs"), Path("scratch"), freeze=args.freeze)
    for record in records:
        print(
            record["job"],
            record["groups"],
            "deployments,",
            record["samples"],
            "samples,",
            len(record["reports"]),
            "files rebuilt",
        )
    print(inventory(TARGET, records, seal=args.seal))
