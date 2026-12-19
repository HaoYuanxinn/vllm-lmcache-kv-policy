"""Derive disjoint arrival windows from the public anonymized Bailian traces.

No real token text, session IDs, or download credentials are needed. The files
under configs/bailian are sufficient to reproduce the experiments offline.
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from ops.batch import digest

REPO = "alibaba-edu/qwen-bailian-usagetraces-anon"
COMMIT = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
HOME = "https://github.com/" + REPO + "/tree/" + COMMIT
BASE = "https://media.githubusercontent.com/media/" + REPO + "/" + COMMIT + "/"
LICENSE = "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd"
FILES = {
    "A": ("07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17", 56354493, 43058),
    "B": ("68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59", 96209982, 172800),
}
BLOCK = 16
WARM = 128
TIMED = 768
# The first raw row is floor(fraction * file lines), independent of any latency measurements.
WINDOWS = {
    "capacity": (0, 16, 256),
    "pilot": (1, 16, 192),
    **{f"test{i}": (2 * i - 1, 8, TIMED) for i in range(1, 5)},
}
# A separate set between the original windows. Retain the first manifest unchanged.
ADMISSION_WINDOWS = {
    "check": (1, 32, 32),
    **{f"slot{i}": (4 * i - 1, 16, 256) for i in range(1, 5)},
}
SCHEMA = "bailian-prefix-v1"
FIELDS = ("source_line", "arrival_ns", "input", "output", "hash_ids")


def filename(trace):
    if trace not in FILES:
        raise ValueError("Unknown trace")
    return "qwen_trace" + trace + "_blksz_16.jsonl"


def extract(index, row):
    n, k = row["input_length"], row["output_length"]
    t = Decimal(str(row["timestamp"])) * 10**9
    ids = row["hash_ids"]
    if (
        type(n) is not int
        or type(k) is not int
        or min(n, k) < 1
        or t < 0
        or t != int(t)
        or len(ids) != (n + BLOCK - 1) // BLOCK
        or any(type(h) is not int or h < 0 for h in ids)
    ):
        raise ValueError(f"Invalid trace row {index}")
    return [index, int(t), n, k, ids]


def filter_reason(r):
    if r[2] + r[3] > 9216:
        return "over_context"
    if r[3] < 2:
        return "one_token"
    return None


def slices(source, trace, windows=WINDOWS):
    path = source / filename(trace)
    sha, size, total = FILES[trace]
    if path.stat().st_size != size or digest(path) != sha:
        raise ValueError("Not the pinned Git LFS content")
    result = {}
    active = None
    next_index = 0
    previous = -1
    planned = sorted(windows.items(), key=lambda r: total * r[1][0] // r[1][1])
    seen = set()
    with path.open(encoding="utf8") as f:
        for i, line in enumerate(f):
            row = extract(i + 1, json.loads(line, parse_float=Decimal))
            if row[1] < previous:
                raise ValueError("Arrival order changed")
            previous = row[1]
            if next_index < len(planned):
                name, (num, den, n) = planned[next_index]
                if i == total * num // den:
                    if active is not None:
                        raise ValueError("Overlapping windows")
                    active = dict(
                        schema=SCHEMA,
                        source=HOME,
                        trace=trace,
                        file=filename(trace),
                        upstream_sha256=sha,
                        window=name,
                        first_line=i + 1,
                        warm=WARM,
                        timed=n,
                        excluded=dict(one_token=0, over_context=0),
                        fields=list(FIELDS),
                        columns_note="Source line is one-based. Relative seconds converted to integer nanoseconds. No session or type fields.",
                        records=[],
                    )
                    result[name] = active
                    next_index += 1
            if active is None:
                continue
            reason = filter_reason(row)
            if reason:
                active["excluded"][reason] += 1
                continue
            if row[0] in seen:
                raise ValueError("Repeated source line")
            seen.add(row[0])
            active["records"].append(row)
            if len(active["records"]) == active["warm"] + active["timed"]:
                active["last_line"] = i + 1
                active = None
    if i + 1 != total or active or set(result) != set(windows):
        raise ValueError("Incomplete source")
    return result


def bind(path, content, write):
    if not path.exists() and write:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(content)
    if not path.exists() or path.read_bytes() != content:
        raise ValueError(f"Missing or different frozen file {path}")
    return digest(path)


def build(source, out, write=False, *, admission=False):
    license_text = (source / "qwen-LICENSE.txt").read_bytes()
    if hashlib.sha256(license_text).hexdigest() != LICENSE:
        raise ValueError("Different upstream license")
    bind(out / "LICENSE.txt", license_text, write)
    files = {}
    for trace in FILES:
        # Read both splits together to reject overlaps after exclusions. Previously
        # frozen windows are checked, never rewritten when adding the new split.
        planned = {**WINDOWS, **ADMISSION_WINDOWS} if admission else WINDOWS
        for name, data in slices(source, trace, planned).items():
            path = out / f"{trace}-{name}.json"
            raw = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
            if len(raw) > 2**23:
                raise ValueError("Window too large for a source archive")
            if admission and name in WINDOWS:
                bind(path, raw, False)
                continue
            files[path.name] = bind(path, raw, write)
            print(path.name, data["first_line"], data["last_line"], data["excluded"], len(raw))
    metadata = dict(
        schema=SCHEMA,
        commit=COMMIT,
        url=HOME,
        block_size=BLOCK,
        files=files,
        download={filename(k): BASE + filename(k) for k in FILES},
        license_url="https://raw.githubusercontent.com/" + REPO + "/" + COMMIT + "/LICENSE",
        license_sha256=LICENSE,
    )
    bind(
        out / ("admission-sources.json" if admission else "sources.json"),
        (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode(),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(".local"))
    p.add_argument("--out", type=Path, default=Path("configs/bailian"))
    p.add_argument("--freeze", action="store_true")
    p.add_argument(
        "--admission",
        action="store_true",
        help="Verify the second set against all original windows",
    )
    args = p.parse_args()
    build(args.input, args.out, args.freeze, admission=args.admission)
