"""Replay public prefix and arrival metadata with synthetic IDs, never the original content."""

import argparse
import hashlib
import os
import struct
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from benchmark.mixed import config, run_service
from benchmark.prompts import CHUNK, ids_digest
from benchmark.workload import Prepared
from ops.batch import digest, read, spec_id
from ops.prepare_bailian import (
    ADMISSION_WINDOWS,
    BLOCK,
    COMMIT,
    FIELDS,
    FILES,
    SCHEMA,
    WARM,
    WINDOWS,
    filename,
    filter_reason,
)
from profiling.evidence import request_id

TIMEOUT = 900
CAPACITY_K = 8
BUDGET = 512
GPU_BYTES = 4 << 30
L1 = 4
MAPPING = "injective-16-v1"
RANGE = 100_000


def load(cfg, trace, window):
    folder = cfg / "bailian"
    stem = f"{trace}-{window}.json"
    second = window in ADMISSION_WINDOWS
    meta = read(folder / ("admission-sources.json" if second else "sources.json"))
    if (
        meta["commit"] != COMMIT
        or meta["schema"] != SCHEMA
        or meta["block_size"] != BLOCK
        or digest(folder / stem) != meta["files"][stem]
    ):
        raise ValueError("Different public trace version")
    data = read(folder / stem)
    rows = data["records"]
    num, den, n = (ADMISSION_WINDOWS if second else WINDOWS)[window]
    if (
        data["schema"] != SCHEMA
        or data["trace"] != trace
        or data["file"] != filename(trace)
        or data["upstream_sha256"] != FILES[trace][0]
        or data["fields"] != list(FIELDS)
        or data["window"] != window
        or data["warm"] != WARM
        or data["timed"] != n
        or data["first_line"] != 1 + FILES[trace][2] * num // den
        or data["last_line"] != rows[-1][0]
        or len(rows) != WARM + n
        or data["last_line"] - data["first_line"] + 1 != len(rows) + sum(data["excluded"].values())
    ):
        raise ValueError("Trace window metadata mismatch")
    prev, clock = data["first_line"] - 1, 0
    for r in rows:
        i, ns, n, k, ids = r
        if (
            not all(type(z) is int for z in (i, ns, n, k))
            or n < 1
            or k < 2
            or i <= prev
            or ns < clock
            or filter_reason(r)
            or len(ids) != (n + BLOCK - 1) // BLOCK
        ):
            raise ValueError("Invalid public row")
        prev, clock = i, ns
    return data


def block(trace, h):
    """Every complete source block maps to a distinct non-special 16-token sequence.

    The first two tokens carry a bijective pair for the anonymous ID. The remaining
    tokens are deterministic filler. Prefix comparison always includes all ancestors.
    """
    if trace not in FILES or type(h) is not int or not 0 <= h < RANGE**2:
        raise ValueError("Unknown trace or out-of-range block ID")
    digits = divmod(h, RANGE)
    noise = hashlib.sha256(trace.encode("ascii") + struct.pack(">Q", h)).digest()[:28]
    return (1000 + digits[1], 1000 + digits[0], *(1000 + x for x in struct.unpack(">14H", noise)))


def schedule(times, rate):
    """Convert relative arrivals once, with exact rational scaling and ties kept in order."""
    if (
        len(times) < 2
        or times[-1] <= times[0]
        or any(t > s for t, s in zip(times, times[1:], strict=False))
    ):
        raise ValueError("Need nondecreasing, nonconstant source times")
    if rate is None:
        return [None] * len(times)
    r = Fraction(str(rate))
    if r <= 0:
        raise ValueError("Nonpositive offered load")
    scale = (len(times) - 1) * 10**9 / (r * (times[-1] - times[0]))
    return [round((x - times[0]) * scale) for x in times]


class PrefixHistory:
    """Idealized prior submitted input overlap, with no eviction, delay or decode reuse."""

    def __init__(self):
        self.root = {}
        self.prompts = set()

    def add(self, hashes, n):
        node = self.root
        matched = 0
        for h in hashes[: n // BLOCK]:
            if h in node:
                matched += 1
            else:
                node[h] = {}
            node = node[h]
        identity = n, tuple(hashes)
        repeated = identity in self.prompts
        self.prompts.add(identity)
        return matched * BLOCK, repeated


@dataclass(frozen=True)
class SourceQuery:
    index: int
    key: str
    doc: str
    kind: str
    phase: int
    output: int
    source_line: int
    source_ns: int
    source_output: int
    prior_prompt_tokens: int
    stored_blocks: int

    @property
    def rid(self):
        return request_id(SCHEMA, self.key)

    @property
    def shared(self):
        # Eligible complete blocks before the final prompt token. Not an observed cache hit.
        return self.stored_blocks * CHUNK


def prepare(data, rate):
    trace, window = data["trace"], data["window"]
    rows = data["records"]
    warm = data["warm"]
    times = schedule([r[1] for r in rows[warm:]], rate)
    history, blocks = PrefixHistory(), {}
    prepared = []
    for j, (number, ns, n, k, hashes) in enumerate(rows):
        tokens = []
        for h in hashes:
            if h not in blocks:
                blocks[h] = block(trace, h)
            tokens.extend(blocks[h])
        ids = tokens[:n]
        if len(ids) != n or len(hashes) != (n + BLOCK - 1) // BLOCK:
            raise ValueError("Block count inconsistent with input length")
        overlap, repeat = history.add(hashes, n)
        kind = "repeat" if repeat else ("prefix" if overlap >= CHUNK else "new")
        index = j - warm
        q = SourceQuery(
            index,
            f"bailian-{trace}-{window}-{number}",
            f"row-{trace}-{number}",
            "warm" if index < 0 else kind,
            -1 if index < 0 else int(index >= len(times) // 2),
            1 if index < 0 else k,
            number,
            ns,
            k,
            overlap,
            (n - 1) // CHUNK,
        )
        prepared.append(Prepared(q, ids, ids_digest(ids), None if index < 0 else times[index]))
    return prepared[:warm], prepared[warm:]


def provenance(cfg, data):
    return dict(
        trace=data["trace"],
        window=data["window"],
        commit=COMMIT,
        mapping=MAPPING,
        slice_sha256=digest(cfg / "bailian" / (data["trace"] + "-" + data["window"] + ".json")),
    )


def check(summary, trajectory, rows, warm_n, cfg):
    src = summary["source"]
    data = load(cfg, src["trace"], src["window"])
    warm, timed = prepare(data, summary["rate"])
    if (
        src != provenance(cfg, data)
        or summary["timeout_s"] != TIMEOUT
        or summary["seed"] != data["first_line"]
        or warm_n != len(warm)
        or len(rows) != len(timed)
        or trajectory != [p.spec() for p in warm + timed]
        or spec_id(trajectory) != summary["trajectory"]
    ):
        raise ValueError("Different prompts, source window or arrivals")
    # A repeated prompt is legal. Its occurrence is tied to a distinct public source line.
    for p, r in zip(timed, rows, strict=True):
        spec = p.spec()
        if (
            any(
                r[k] != spec[k]
                for k in (
                    "id",
                    "index",
                    "key",
                    "doc",
                    "kind",
                    "phase",
                    "offset_ns",
                    "prompt_n",
                    "prompt_sha256",
                )
            )
            or r["shared"] != p.query.shared
            or r["output_n"] != p.query.output
            or r["skip"]
            or not r["ok"]
            or r["id"] not in r["response_id"]
        ):
            raise ValueError("Changed public request identity, input or output length")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", choices=FILES, required=True)
    ap.add_argument("--window", choices=(*WINDOWS, *ADMISSION_WINDOWS), required=True)
    ap.add_argument("--active", choices=(8, 16), type=int)
    ap.add_argument("--poll-clock", action="store_true")
    ap.add_argument("--arm", choices=("C", "E", "T", "U", "V"), required=True)
    ap.add_argument("--rate", type=float)
    args = ap.parse_args()
    if (args.rate is None) != (args.window == "capacity"):
        ap.error("Only the capacity run is closed-loop")
    if args.poll_clock:
        if (
            args.trace != "A"
            or args.active is None
            or (args.window, args.arm)
            not in (("check", "C"), ("test3", "C"), ("test3", "T"), ("test4", "C"))
        ):
            ap.error("The observation is limited to its dedicated replay")
    elif (args.active is not None) != (args.window in ADMISSION_WINDOWS):
        ap.error("Use the sequence admission setting only on the second split")
    cfg = Path("configs")
    data = load(cfg, args.trace, args.window)
    args.model = Path(os.environ["MODEL_DIR"])
    args.out = Path(os.environ["KVLAB_ATTEMPT"])
    args.seed = data["first_line"]
    args.concurrency = CAPACITY_K if args.rate is None else None
    args.progress_mode = None if args.rate is None else "worker"
    args.profile = "bailian-" + args.trace
    args.delivery = "client"
    args.batch_tokens = BUDGET
    settings = config(args.arm, GPU_BYTES, L1, False, cfg, batch_tokens=BUDGET)
    if args.poll_clock:
        from benchmark.poll import PollConfig

        settings = PollConfig(**asdict(settings), active=args.active)
    elif args.active is not None:
        from benchmark.admission import prepare_config

        settings = prepare_config(settings, args.active)
    warm, timed = prepare(data, args.rate)
    run_service(args, settings, warm, timed, timeout=TIMEOUT, source=provenance(cfg, data))


if __name__ == "__main__":
    main()
