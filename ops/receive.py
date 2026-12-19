"""Import one trusted follow-up archive only after independently reproducing its reports.

Run from the project root, with the three files collected by authenticated transfer.
Digests detect inconsistent artifacts. They do not authenticate an untrusted sender.
Archive permissions, symlinks, special files and owner information are never restored.
"""

import argparse
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.audit import verify_bundle
from ops.batch import digest, dump, read
from ops.provenance import verify_zip
from ops.refinement import CFG, ROOT
from ops.stream_live import tree, validate_supplement, verify
from ops.study_queue import FOLLOWUP, guard

PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
RESERVED = re.compile(r"(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\..*)?", re.I)
MAX_BATCH = 2 << 30


def unpack(archive, dest, job):
    """Only accept the exact three-level tree written by ops.bundle."""
    seen = set()
    total = 0
    dest.mkdir()
    with tarfile.open(archive, "r|gz") as bundle:
        for entry in bundle:
            name = entry.name
            parts = name.split("/")
            total += entry.size
            if (
                not entry.isfile()
                or entry.size <= 0
                or total > MAX_BATCH
                or len(seen) >= 20000
                or name.lower() in seen
                or any(
                    not PART.fullmatch(s) or s.endswith(".") or RESERVED.fullmatch(s) for s in parts
                )
                or not (
                    name in ("SHA256.json", job + "/manifest.json")
                    or len(parts) == 3
                    and parts[0] == job
                    and parts[-1].endswith((".json", ".jsonl", ".txt", ".csv"))
                )
            ):
                raise ValueError("Unexpected study archive member or size")
            seen.add(name.lower())
            target = dest.joinpath(*parts)
            target.parent.mkdir(exist_ok=True, parents=True)
            with bundle.extractfile(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    manifest = read(dest / job / "manifest.json")
    if not manifest["groups"]:
        raise ValueError("Empty study manifest")
    groups = {r["id"] for r in manifest["groups"]}
    actual = tree(dest)
    if groups != {name.split("/")[1] for name in actual if name.count("/") == 2} or set(actual) != {
        "SHA256.json",
        *read(dest / "SHA256.json"),
    }:
        raise ValueError("Unexpected archive groups or digest inventory")
    codes = {read(dest / job / g / "spec.json")["code"] for g in groups}
    if len(codes) != 1 or not re.fullmatch("[a-f0-9]{64}", next(iter(codes))):
        raise ValueError("Expected one source digest")
    return codes.pop()


def supplement(folder, partial, archive, sha):
    """Only extend a compact export with precommitted files from the same attempts."""
    original = verify_bundle(partial)
    raw = folder / "raw"
    unpack(archive, raw, folder.name)
    complete = verify_bundle(raw)
    if not original.items() < complete.items():
        raise ValueError("Full archive does not strictly extend the original")
    dump(
        folder / "supplement.json",
        dict(
            compact_archive=read(folder / "receipt.json")["sha256"],
            compact_index=digest(partial / "SHA256.json"),
            full_archive=sha,
            restored=sorted(complete.keys() - original.keys()),
        ),
    )
    validate_supplement(folder, complete)


def receive(
    archive,
    receipt,
    source,
    *,
    live=ROOT,
    cfg=CFG,
    scratch=Path("scratch"),
    full=None,
    full_sha256=None,
):
    meta = read(receipt)
    job = meta["job"]
    (step,) = (s for s in FOLLOWUP if job.endswith("-" + s))
    guard(job.removesuffix("-" + step), [step])
    if digest(archive) != meta["sha256"]:
        raise ValueError("Transfer differs from the server receipt")
    if (full is None) != (full_sha256 is None) or (
        full is not None and digest(full) != full_sha256
    ):
        raise ValueError("Supply a full export and its matching SHA256 together")
    final = live / job
    if final.exists():
        [row] = verify(live, cfg, scratch, only_job=job)
        if full and (
            "supplement" not in row
            or read(final / "supplement.json")["full_archive"] != full_sha256
        ):
            raise ValueError("Refusing a different supplemental import")
        if digest(receipt) != row["receipt"] or digest(source) != row["source_sha256"]:
            raise ValueError("Refusing a different import for an existing study")
        return row
    if (live.parent / "index.json").exists():
        raise ValueError("Study is sealed. Use a fresh output directory.")
    scratch.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=scratch) as temp:
        base = Path(temp)
        folder = base / job
        folder.mkdir()
        shutil.copyfile(receipt, folder / "receipt.json")
        partial = base / "compact" if full else folder / "raw"
        code = unpack(archive, partial, job)
        if full:
            supplement(folder, partial, full, full_sha256)
        verify_zip(source, code)
        original = base / "sources" / (code + ".zip")
        original.parent.mkdir()
        shutil.copyfile(source, original)
        [row] = verify(base, cfg, scratch, freeze=True, only_job=job)
        target = live / "sources" / original.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != row["source_sha256"]:
                raise ValueError("Source archive changed")
        else:
            original.rename(target)
        if final.exists():
            raise FileExistsError(final)
        folder.rename(final)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--full", type=Path, help="Optional re-export with ops.bundle --verbose")
    parser.add_argument("--full-sha256", help="SHA256 of the full export from the same server")
    parser.add_argument(
        "--live",
        type=Path,
        default=ROOT,
        help="Fresh results subdirectory for an independent reproduction",
    )
    args = parser.parse_args()
    row = receive(
        args.archive,
        args.receipt,
        args.source,
        live=args.live,
        full=args.full,
        full_sha256=args.full_sha256,
    )
    print(
        row["job"],
        row["groups"],
        "deployments,",
        row["samples"],
        "samples,",
        len(row["reports"]),
        "reports matched",
    )
