"""Create a fresh, source-only snapshot for the GPU runner and its provenance collector."""

import argparse
import shutil
from pathlib import Path

from ops.batch import build_id, digest
from ops.bundle import BATCH_NAME
from ops.provenance import source_files


def stage(source, root, name):
    """Never merge into or replace a previous snapshot, even on a retry."""
    if not BATCH_NAME.fullmatch(name):
        raise ValueError("Expected one snapshot name without path separators")
    source = Path(source).resolve(strict=True)
    root = Path(root).resolve(strict=True)
    parent = root / "src"
    if parent.is_symlink() or parent.resolve() != parent:
        raise ValueError("Use a physical snapshot directory")
    files = {p.relative_to(source): digest(p) for p in source_files(source)}
    required = ("configs/model.lock.json", "scripts/env.sh", "scripts/run.sh", "ops/batch.py")
    if not all(Path(entry) in files for entry in required):
        raise ValueError("Incomplete project tree")
    code = build_id(source)
    parent.mkdir(exist_ok=True)
    target = parent / name
    target.mkdir(mode=0o750)  # exclusive, no overwrites or activation symlinks
    for rel, sha in files.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with (source / rel).open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(path) != sha:
            raise ValueError(f"Source changed while copying {rel}. Use another snapshot name.")
    if build_id(target) != code:
        raise ValueError("Source changed during staging. Use another snapshot name.")
    return target, code


if __name__ == "__main__":
    from ops.doctor import validate_workdir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    validate_workdir(args.root, 4)
    dest, fingerprint = stage(Path(__file__).resolve().parents[1], args.root, args.name)
    print("Snapshot", dest)
    print("Code", fingerprint)
