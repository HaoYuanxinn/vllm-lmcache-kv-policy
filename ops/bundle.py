"""Collect only hashed receipts and data, never model weights, KV buffers, keys or service logs."""

import argparse
import re
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import check_artifacts, digest, dump, read, spec_id

BATCH_NAME = re.compile("[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
ALLOWED = {".json", ".jsonl", ".csv", ".txt"}


def group_data(base, receipt, *, preview=False):
    """Resolve the committed attempt or its flat export, without guessing from exit time."""
    name = receipt["attempt"]
    if not re.fullmatch(r"attempt-[0-9]+", name):
        raise ValueError("Invalid attempt in group receipt")
    attempt = base / name
    flat = (base / "spec.json").is_file()
    if attempt.is_symlink() or flat == attempt.is_dir():
        raise ValueError(f"Ambiguous or absent group data in {base}")
    exit_file = base.parent / "runner.exit"
    if flat:
        if exit_file.exists():
            raise ValueError("Live batch should reference a committed attempt")
        return base
    if not preview and (not exit_file.is_file() or exit_file.read_text().strip() != "0"):
        raise ValueError("Batch has not succeeded. Use --preview N to inspect completed groups.")
    return attempt


def verified_groups(folder):
    manifest = read(folder / "manifest.json")
    if (
        read(folder / "status.json")["state"] != "complete"
        or (folder / "runner.exit").read_text().strip() != "0"
    ):
        raise ValueError(f"Incomplete job {folder.name}")
    for item in manifest["groups"]:
        base = folder / item["id"]
        receipt = read(base / "complete.json")
        if not re.fullmatch(r"attempt-\d+", receipt["attempt"]):
            raise ValueError(receipt["attempt"])
        attempt = base / receipt["attempt"]
        group_spec = read(attempt / "spec.json")
        check = spec_id(dict(code=group_spec["code"], context=manifest.get("context"), item=item))
        if (
            check != receipt["signature"]
            or check_artifacts(attempt, item["samples"]) != receipt["hashes"]
        ):
            raise ValueError(f"Altered results in {attempt}")
        yield item, attempt, receipt


def collect(job, target, verbose=False):
    """Export a flat group directory. Keep complete trace for diagnoses when requested."""
    target.mkdir()
    manifest = read(job / "manifest.json")
    dump(target / "manifest.json", manifest)
    for item, attempt, receipt in verified_groups(job):
        group = target / item["id"]
        group.mkdir()
        dump(group / "complete.json", receipt)
        paths = set(receipt["hashes"]) | {"spec.json"}
        needs_raw = (
            item["argv"][:2]
            in (
                ["-m", "benchmark.dual"],
                ["-m", "benchmark.edges"],
                ["-m", "benchmark.neighbor"],
                ["-m", "benchmark.decode_probe"],
                ["-m", "benchmark.inflight"],
                ["-m", "benchmark.frontier"],
                ["-m", "benchmark.depth"],
                ["-m", "benchmark.bailian"],
                ["-m", "benchmark.quanta"],
                ["-m", "benchmark.linked"],
                ["-m", "benchmark.contention"],
            )
            or "--skip-control" in item["argv"]
            or "--profile" in item["argv"]
            or "feedback" in manifest.get("context", {})
        )
        if not verbose and not needs_raw:
            paths -= {"inputs.jsonl", "mp.jsonl"}
            if "trajectory.jsonl" in paths:
                # Mixed samples retain all timed output IDs and joined events. Raw warmups
                # and redundant unjoined copies can be exported explicitly with --verbose.
                paths.discard("requests.jsonl")
        for rel in paths:
            source = attempt / rel
            if source.parent != attempt or source.suffix not in ALLOWED or source.is_symlink():
                raise ValueError(rel)
            (group / rel).write_bytes(source.read_bytes())
        # Extract only selected quantitative lines. Prevent accidental service configuration leakage.
        if (attempt / "vllm.log").is_file():
            selected = []
            for ln in (attempt / "vllm.log").read_text(errors="replace").splitlines():
                m = re.search(
                    r"(?:GPU KV cache size:|Model loading took |Maximum concurrency for |"
                    r"Using FLASH_ATTN attention backend|Graph capturing finished|"
                    r"Cudagraph is disabled|torch.compile takes|Available KV cache memory:)"
                    r"[^\x1b]{0,165}",
                    ln,
                )
                if m:
                    selected.append(m.group(0))
            dump(group / "startup.json", selected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    with TemporaryDirectory(dir=a.root) as work:
        export = Path(work)
        for job in a.jobs:
            if not BATCH_NAME.fullmatch(job):
                raise ValueError(job)
            collect(a.root / "runs" / job, export / job, a.verbose)
        hashes = {
            p.relative_to(export).as_posix(): digest(p) for p in export.rglob("*") if p.is_file()
        }
        dump(export / "SHA256.json", hashes)
        with tarfile.open(a.out, "x:gz", compresslevel=5) as tar:
            for p in sorted(export.rglob("*")):
                if p.is_file():
                    tar.add(p, arcname=p.relative_to(export).as_posix(), recursive=False)
    print(digest(a.out), a.out.name, a.out.stat().st_size)


if __name__ == "__main__":
    main()
