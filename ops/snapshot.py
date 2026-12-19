"""Create a portable execution snapshot, or a fresh project copy for a new calibration.

No results, experiment logs, environment, private model files or access credentials
are part of an execution snapshot. A new trial starts without the derived decisions.
"""

import argparse
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ops.batch import build_id, digest
from ops.provenance import source_files, verify_zip

DERIVED = {
    "exact.json",
    "fit-prompts.json",
    "gap-check.json",
    "public-capacity.json",
    "public-load.json",
    "public-pilot.json",
    "public-offer.json",
    "public-chat.json",
    "public-api.json",
    "repeat-chat.json",
    "repeat-api.json",
    "active-smoke.json",
    "active-chat.json",
    "active-api.json",
    "poll-smoke.json",
    "poll-clock.json",
}


def new_trial(root, target):
    """Create a new working copy. Never change the original experiment or copy downstream rates."""
    files = list(source_files(root))
    target = target.resolve()
    if any(target.is_relative_to((root / f.relative_to(root).parts[0]).resolve()) for f in files):
        raise ValueError("Keep the new trial outside existing runtime packages")
    target.mkdir(parents=True, exist_ok=False)
    for f in files:
        name = f.relative_to(root)
        if name.parent == Path("configs") and name.name in DERIVED:
            continue
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    return target


def write(root, destination):
    """Generate the same canonical ZIP format accepted by the offline verifier."""
    code = build_id(root)
    destination.mkdir(exist_ok=True, parents=True)
    path = destination / (code + ".zip")
    with ZipFile(path, "x") as z:
        for f in source_files(root):
            name = f.relative_to(root).as_posix()
            z.writestr(ZipInfo(name), f.read_bytes(), compress_type=ZIP_DEFLATED)
    verify_zip(path, code)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument(
        "--new-trial", type=Path, help="Create an empty trial workspace at a new path"
    )
    kind.add_argument(
        "--out", type=Path, help="Export the current execution files under this directory"
    )
    a = p.parse_args()
    base = Path(__file__).resolve().parents[1]
    if a.new_trial:
        print(new_trial(base, a.new_trial))
    else:
        archive = write(base, a.out)
        print(digest(archive), archive)
