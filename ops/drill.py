"""Exercise bounded retries, independent progress and verification without a GPU."""

import argparse
import json
import os
import time
from pathlib import Path

from ops.batch import dump, now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--delay", type=float, default=1)
    parser.add_argument("--fail-first", action="store_true")
    args = parser.parse_args()
    folder = Path(os.environ["KVLAB_ATTEMPT"])
    if args.fail_first and not any(folder.parent.glob("attempt-*/failed.json")):
        print("Simulating a transient worker exit before completion", flush=True)
        return 75
    with (folder / "samples.jsonl").open("x") as handle:
        for i in range(args.samples):
            row = dict(id=f"probe-{i}", ok=True, iso=now())
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            dump(folder / "progress.json", dict(finished=i + 1, total=args.samples, updated=now()))
            time.sleep(args.delay)
    dump(folder / "result.json", dict(ok=True, samples=args.samples, artifacts=["progress.json"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
