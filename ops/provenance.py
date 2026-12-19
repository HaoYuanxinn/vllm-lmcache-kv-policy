"""Export the exact code hashed for each run. No model, process environment or cache data."""

import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from ops.batch import build_id, digest, dump, read, source_order, spec_id
from ops.bundle import BATCH_NAME

PACKAGES = ("ops", "benchmark", "policy", "profiling", "scripts", "configs")
AUXILIARY = ("tests",)
SUFFIXES = {".py", ".sh", ".json", ".txt", ".toml"}
TEMPLATES = {"configs/requirements.in"}


def source_files(root):
    for group in (*PACKAGES, *AUXILIARY):
        for f in source_order(root / group):
            if f.is_file() and (
                f.suffix in SUFFIXES or f.relative_to(root).as_posix() in TEMPLATES
            ):
                if f.is_symlink() or not f.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Unexpected source link")
                yield f


def verify_zip(path, code):
    h = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        names = set()
        for info in archive.infolist():
            p = PurePosixPath(info.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in info.filename
                or ":" in info.filename
                or info.filename in names
                or not p.parts
                or p.parts[0] not in (*PACKAGES, *AUXILIARY)
                or (p.suffix not in SUFFIXES and info.filename not in TEMPLATES)
                or info.file_size > 2**23
            ):
                raise ValueError(f"Unexpected source member {info.filename}")
            names.add(info.filename)
            data = archive.read(info)
            if p.parts[0] in PACKAGES and p.suffix in SUFFIXES:
                h.update(info.filename.encode() + b"\0" + hashlib.sha256(data).hexdigest().encode())
    if h.hexdigest() != code:
        raise ValueError("Code fingerprint does not match source archive")


def pack(root, out, jobs):
    sources = {
        build_id(f): f
        for f in sorted((root / "src").iterdir())
        if f.is_dir() and not f.is_symlink()
    }
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        versions = {}
        for job in jobs:
            if not BATCH_NAME.fullmatch(job):
                raise ValueError("Invalid experiment name")
            d = root / "runs" / job
            if (d / "runner.exit").read_text().strip() != "0" or read(d / "status.json")[
                "state"
            ] != "complete":
                raise ValueError(f"Unfinished {job}")
            cfg = read(d / "manifest.json")
            for item in cfg["groups"]:
                g = d / item["id"]
                receipt = read(g / "complete.json")
                invocation = read(g / receipt["attempt"] / "spec.json")
                code = invocation["code"]
                expected = spec_id(dict(code=code, context=cfg["context"], item=item))
                if receipt["signature"] != expected:
                    raise ValueError(f"Invalid signature for {job}/{item['id']}")
                versions.setdefault(code, {}).setdefault(job, []).append(item["id"])
        for code in versions:
            folder = sources[code]
            filename = staging / (code + ".zip")
            with zipfile.ZipFile(filename, "x") as archive:
                for file in source_files(folder):
                    name = file.relative_to(folder).as_posix()
                    archive.writestr(
                        zipfile.ZipInfo(name), file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED
                    )
            verify_zip(filename, code)
        dump(staging / "index.json", versions)
        dump(staging / "SHA256.json", {f.name: digest(f) for f in staging.iterdir() if f.is_file()})
        with tarfile.open(out, "x:gz") as tar:
            for f in sorted(staging.iterdir()):
                tar.add(f, arcname=f.name, recursive=False)
    print("Archived", len(versions), "source snapshots for", len(jobs), "experiments")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    pack(a.root, a.out, a.jobs)
