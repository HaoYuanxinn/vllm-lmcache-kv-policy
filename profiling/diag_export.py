"""Export synthetic paired diagnostics without service logs or raw profiler databases.

Kernel counts describe time overlap, not attribution to a request or scheduler call.
Recompute the extracted archive with python -S -m profiling.diag_export --verify DIR.
"""

import argparse
import csv
import io
import shutil
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import digest, dump, read
from ops.bundle import BATCH_NAME
from profiling.capture import align, diagnostic_sample
from profiling.step_trace import correlate

CORE = {
    "inputs.jsonl",
    "requests.jsonl",
    "mp.jsonl",
    "stack.json",
    "design.json",
    "diagnostic.json",
}
STEPS = {"steps.jsonl", "step_alignment.json"}
CLOCK = {"anchors.json", "alignment.json"}
GPU = "gpu_intervals.json"
TABLES = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")


def files(folder, *, private=False):
    if folder.is_symlink() or not folder.is_dir() or not BATCH_NAME.fullmatch(folder.name):
        raise ValueError(f"Invalid diagnostic directory: {folder}")
    names = {p.name for p in folder.iterdir()}
    wanted = CORE.copy()
    if names & STEPS:
        wanted.update(STEPS)
    clock = CLOCK | {"trace.sqlite" if private else GPU}
    if names & clock:
        wanted.update(clock)
    if not private and names != wanted:
        raise ValueError(f"Unexpected diagnostic files: {names ^ wanted}")
    for name in wanted:
        p = folder / name
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Missing or unsafe diagnostic evidence: {p}")
    return sorted(wanted)


def stage(source, dest):
    selected = files(source, private=True)
    dest.mkdir(mode=0o700)
    for name in selected:
        if name not in ("stack.json", "trace.sqlite"):
            shutil.copyfile(source / name, dest / name)
    # Omit the MP launch (private storage path), executable and model directories.
    stack = read(source / "stack.json")
    argv = stack["vllm"]
    if argv[1] != "serve":
        raise ValueError("Unexpected launch format")
    argv[0], argv[2] = "<vllm>", "<model>"
    dump(dest / "stack.json", dict(cfg=stack["cfg"], vllm=argv))
    if "trace.sqlite" in selected:
        uri = (source / "trace.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            mapping = align(db, read(dest / "anchors.json"), diagnostic_sample(dest))
            if mapping != read(dest / "alignment.json"):
                raise ValueError("Private trace disagrees with recorded alignment")
            start, end = mapping["overlap_window_ns"]
            kernels = {}
            for table in TABLES:
                if table in mapping["overlapping_kernel_rows"]:
                    kernels[table] = db.execute(
                        f"SELECT start, end FROM {table} WHERE start < ? AND end > ? "
                        "ORDER BY start, end",
                        (end, start),
                    ).fetchall()
        dump(dest / GPU, dict(markers=mapping["marker_times_ns"], kernels=kernels))


def gpu_alignment(folder, sample):
    raw = read(folder / GPU)
    kernels = raw["kernels"]
    if set(raw) != {"markers", "kernels"} or set(kernels) - set(TABLES):
        raise ValueError("Unexpected profiler evidence")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE NVTX_EVENTS(start INTEGER, text TEXT)")
        db.executemany("INSERT INTO NVTX_EVENTS(text, start) VALUES (?, ?)", raw["markers"].items())
        for table, intervals in kernels.items():
            if any(type(a) is not int or type(b) is not int or a > b for a, b in intervals):
                raise ValueError("Invalid kernel interval")
            db.execute(f"CREATE TABLE {table}(start INTEGER, end INTEGER)")
            db.executemany(f"INSERT INTO {table} VALUES (?, ?)", intervals)
        mapping = align(db, read(folder / "anchors.json"), sample)
    counts = {k: len(v) for k, v in kernels.items()}
    if (
        not any(counts.values())
        or counts != mapping["overlapping_kernel_rows"]
        or raw["markers"] != mapping["marker_times_ns"]
        or mapping != read(folder / "alignment.json")
    ):
        raise ValueError("Invalid or inconsistent GPU alignment")
    return mapping


def summarize(folder, identities):
    sample = diagnostic_sample(folder)
    if sample != read(folder / "diagnostic.json"):
        raise ValueError(f"Diagnostic differs from replay in {folder.name}")
    if identities.setdefault(sample["doc"], sample["identity"]) != sample["identity"]:
        raise ValueError(f"Unpaired inputs or outputs for {sample['doc']}")
    mapping = gpu_alignment(folder, sample) if (folder / GPU).exists() else None
    steps = None
    if (folder / "steps.jsonl").exists():
        steps = correlate(folder / "steps.jsonl", sample, mapping)
        if steps != read(folder / "step_alignment.json"):
            raise ValueError("Host schedule disagrees with recorded assignments")
    [observer] = sample["probes"]
    shared = [r for r in steps["target_steps"] if r["coassigned"]] if steps else []
    peak = mapping["post_peak_kernel_rows"] if mapping else {}
    return dict(
        case=folder.name,
        doc=sample["doc"],
        budget=sample["budget"],
        arm=sample["arm"],
        blocks=sample["blocks"],
        ttft_ms=sample["ttft_ms"],
        observer_status=observer["status"],
        usable=sample["usable"],
        post_peak_ms=observer["post_peak_ms"],
        expected_local_tokens=sample["expected_local_tokens"],
        target_tokens_total=steps["target_tokens_total"] if steps else None,
        coassigned_steps=steps["coassigned_steps"] if steps else None,
        coassigned_target_tokens=sum(s["target_tokens"] for s in shared) if steps else None,
        coassigned_observer_tokens=sum(s["observer_tokens"] for s in shared) if steps else None,
        overlapping_kernel_rows=sum(mapping["overlapping_kernel_rows"].values())
        if mapping
        else None,
        peak_possible_rows=sum(x["possible"] for x in peak.values()) if peak else None,
        peak_certain_rows=sum(x["certain"] for x in peak.values()) if peak else None,
    )


def rebuild(root):
    cases, identities, rows = {}, {}, []
    for folder in sorted(root.iterdir(), key=lambda p: p.name):
        if folder.name in ("manifest.json", "summary.csv"):
            continue
        cases[folder.name] = {name: digest(folder / name) for name in files(folder)}
        rows.append(summarize(folder, identities))
    if not rows or len({name.casefold() for name in cases}) != len(rows):
        raise ValueError("Need distinct diagnostic directories")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return dict(schema=1, cases=cases), buf.getvalue()


def verify(root):
    manifest, summary = rebuild(root)
    if read(root / "manifest.json") != manifest or (root / "summary.csv").read_bytes() != (
        summary.encode("utf8")
    ):
        raise ValueError("Changed diagnostic manifest or summary")
    return summary


def export(out, sources):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        for source in sources:
            stage(source, root / source.name)
        manifest, summary = rebuild(root)
        dump(root / "manifest.json", manifest)
        (root / "summary.csv").write_bytes(summary.encode("utf8"))
        with tarfile.open(out, "x:gz") as bundle:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    info = tarfile.TarInfo(p.relative_to(root).as_posix())
                    info.size, info.mode = p.stat().st_size, 0o600
                    with p.open("rb") as f:
                        bundle.addfile(info, f)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    ap.add_argument("sources", nargs="*", type=Path)
    args = ap.parse_args()
    if bool(args.out) != bool(args.sources):
        ap.error("Specify source folders only with --out")
    print(export(args.out, args.sources) if args.out else verify(args.verify), end="")


if __name__ == "__main__":
    main()
