"""Rebuild the stream timing and cache placement reports from raw traces."""

import argparse
import tempfile
from pathlib import Path

from ops.batch import digest, dump, read
from profiling import arrival, continuity, store_followup

TARGET = Path("results/continuity")
FOLDERS = ("offline", "placement", "arrival")


def generate(out):
    streams = continuity.analyze()
    continuity.write_report(streams, out / "offline")
    store_followup.write_report(store_followup.analyze(), out / "placement")
    signals, example = arrival.analyze(streams["alignment_audit.csv"])
    continuity.write_report(signals, out / "arrival")
    arrival.draw(example, out / "arrival" / "timeline.svg")


def fingerprints(folder):
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for name in FOLDERS
        for p in sorted((folder / name).rglob("*"))
        if p.is_file()
    }


def verify(folder, expected):
    found = fingerprints(folder)
    diff = sorted(k for k in set(expected) | set(found) if found.get(k) != expected.get(k))
    if diff:
        raise ValueError(f"Different stream addendum artifacts: {diff}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze", action="store_true", help="Initialize once, never overwrite a changed addendum"
    )
    args = parser.parse_args()
    scratch = Path("scratch")
    scratch.mkdir(exist_ok=True)
    index = TARGET / "index.json"
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        generate(work)
        reference = dict(
            schema=1,
            derived=fingerprints(work),
            protocol_sha256=digest(continuity.PROTOCOL),
        )
        if args.freeze and not index.exists():
            for name in reference["derived"]:
                dst = TARGET / name
                if dst.exists() and digest(dst) != reference["derived"][name]:
                    raise FileExistsError(f"Keep prior output {dst}")
            for name in reference["derived"]:
                dst = TARGET / name
                if not dst.exists():
                    dst.parent.mkdir(exist_ok=True, parents=True)
                    with dst.open("xb") as f:
                        f.write((work / name).read_bytes())
            verify(TARGET, reference["derived"])
            dump(index, reference)
        if read(index) != reference:
            raise ValueError("Addendum inputs or outputs have changed")
        verify(TARGET, reference["derived"])
        print("Verified", len(reference["derived"]), "supplemental files from historical evidence.")


if __name__ == "__main__":
    main()
