"""Isolate the byte budget for in-flight fs_native reads. No token selection changes in C."""

import argparse
import asyncio
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from importlib.metadata import distribution
from pathlib import Path

from benchmark.decode_probe import ProbeConfig
from benchmark.frontier import check_config, config, reconstruct_pairs, selector
from benchmark.gaps import Layout, replay
from benchmark.matrix import append_jsonl, measure
from benchmark.prompts import CHUNK, KV_BYTES, Corpus
from ops.batch import digest, dump, read
from ops.stack import Stack
from profiling.evidence import request_id

SMOKE, GRID, TAIL = "storage-smoke", "storage-grid", "storage-tail"
SEEDS = {
    SMOKE: (261011,),
    GRID: (263017, 265031, 267013, 269021),
    TAIL: (321017, 323027, 325033, 327041, 329053, 331061),
}
# 4-condition Williams order. C and D use the original fs_native defaults.
LIMITS = {"C": 0, "one": 1, "two": 2, "D": 0}
ORDERS = (
    ("C", "one", "D", "two"),
    ("one", "two", "C", "D"),
    ("two", "D", "one", "C"),
    ("D", "C", "two", "one"),
)
WARM = (2, 3, 4)
CELL = CHUNK * KV_BYTES
DEFAULT_BYTES = 1536 << 20
FS_VERSION = "0.5.9"
FS_MODULE = "lmcache/v1/distributed/l2_adapters/fs_native_l2_adapter.py"
FS_DIGEST = "1d7eb784f8d3d7624d34a170b7219d08b1fd8ea8f7238ec4f14dcd3d0c269871"
HEADER = re.compile(
    r"Created FS native L2 adapter: .*?\(workers=(\d+), odirect=(True|False), read_ahead=None, num_read_workers=(\d+), read_max_bytes_in_flight=(\d+)\)"
)


def deployments(stage):
    if stage == TAIL:
        for i, seed in enumerate(SEEDS[TAIL]):
            for arm in ("two", "C") if i % 2 else ("C", "two"):
                yield seed, arm
        return
    if stage == SMOKE:
        yield SEEDS[SMOKE][0], "one"
        return
    if stage != GRID:
        raise ValueError("Unknown byte-budget experiment")
    for seed, order in zip(SEEDS[GRID], ORDERS, strict=True):
        for arm in order:
            yield seed, arm


def cases(stage, seed):
    if seed not in SEEDS[stage]:
        raise ValueError("Unrecognized storage split")
    rng = random.Random(seed)
    for n in WARM:
        yield f"depth-{seed}-warm-{n}", Layout(n, 0, n)
    for rep in range({SMOKE: 1, GRID: 24, TAIL: 48}[stage]):
        lengths = [2, 3, 4] + ([1, 8, 16] if rep % 3 == 0 else [])
        rng.shuffle(lengths)
        for n in lengths:
            yield f"depth-{seed}-{rep}-{n}", Layout(n, 0, n)


@dataclass(frozen=True)
class Limited(ProbeConfig):
    cells: int = 0

    def server(self, storage):
        if self.cells not in (0, 1, 2) or self.tier != "tiered":
            raise ValueError("Unexpected read budget")
        argv = super().server(storage)
        if self.cells:
            k = argv.index("--l2-adapter") + 1
            item = json.loads(argv[k])
            item["read_max_bytes_in_flight"] = self.cells * CELL
            argv[k] = json.dumps(item, separators=(",", ":"))
        return argv


def route(arm):
    return "D" if arm == "D" else "C"


def setup(arm, cfg):
    return Limited(**asdict(config(route(arm), cfg)), cells=LIMITS[arm])


def adapter_proof(log):
    """Only retain an allow-listed projection of the effective adapter startup message."""
    (match,) = HEADER.findall(log)
    workers, direct, readers, limit = match
    return dict(
        workers=int(workers), direct=direct == "True", readers=int(readers), bytes=int(limit)
    )


def capture(out):
    pkg = distribution("lmcache")
    source = Path(pkg.locate_file(FS_MODULE))
    log = (out / "mp.log").read_text(encoding="utf8", errors="replace")
    dump(out / "depth.json", dict(version=pkg.version, source=digest(source), **adapter_proof(log)))


def check_adapter(stack, settings, proof):
    argv = stack["mp"]
    storage = json.loads(argv[argv.index("--l2-adapter") + 1])["base_path"]
    if (
        not storage
        or argv[1:] != settings.server(storage)[1:]
        or proof
        != dict(
            version=FS_VERSION,
            source=FS_DIGEST,
            workers=4,
            direct=True,
            readers=256,
            bytes=settings.cells * CELL or DEFAULT_BYTES,
        )
    ):
        raise ValueError("Different fs_native implementation, startup or effective read budget")


def device(path):
    # Same mount as the KV directory. Fields 1, 3, 4, 5, 7, 9, 10 and 11 of Linux device stat.
    dev = path.stat().st_dev
    file = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat")
    start = time.monotonic_ns()
    v = list(map(int, file.read_text().split()))
    return dict(
        start_ns=start,
        end_ns=time.monotonic_ns(),
        reads=v[0],
        read_bytes=v[2] * 512,
        read_ms=v[3],
        writes=v[4],
        write_bytes=v[6] * 512,
        pending=v[8],
        busy_ms=v[9],
        weighted_ms=v[10],
    )


async def watched(client, stack, *args):
    a = device(stack.out)
    row = await measure(client, stack, *args)
    row.update(device_before=a, device_after=device(stack.out))
    return row


def device_delta(row):
    a, b = row["device_before"], row["device_after"]
    if not a["start_ns"] <= a["end_ns"] <= row["sent_ns"] <= row["end_ns"] <= b["start_ns"] <= b[
        "end_ns"
    ] or any(type(v) is not int or v < 0 for r in [a, b] for v in r.values()):
        raise ValueError("Invalid device sample")
    values = {
        k: b[k] - a[k]
        for k in (
            "reads",
            "read_bytes",
            "read_ms",
            "writes",
            "write_bytes",
            "busy_ms",
            "weighted_ms",
        )
    }
    if any(v < 0 for v in values.values()) or any(
        values[k] < row["block"][k] for k in ("read_bytes", "reads", "writes", "write_bytes")
    ):
        raise ValueError("Inconsistent nested device samples")
    clean = (
        not a["pending"]
        and not b["pending"]
        and values["read_bytes"] == row["jobs"][0]["submitted_bytes"]
    )
    return dict(
        **values,
        matched_read_volume=clean,
        bracket_ms=(b["end_ns"] - a["start_ns"]) / 1e6,
        average_read_ms=values["read_ms"] / values["reads"] if values["reads"] else None,
    )


def reconstruct(out, cfg, stage, seed, arm):
    stack = read(out / "stack.json")
    expected = setup(arm, cfg)
    check_config(stack, route(arm), cfg, expected=expected)
    check_adapter(stack, expected, read(out / "depth.json"))
    rows = reconstruct_pairs(out, cases(stage, seed), selector(route(arm), cfg), route(arm), 1)
    for r in rows:
        device_delta(r)
        if r["engine"]["num_preemptions_total"]:
            raise ValueError("Unexpected isolated preemption")
    return rows[len(WARM) :]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=SEEDS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=LIMITS, required=True)
    a = p.parse_args()
    if (a.seed, a.arm) not in deployments(a.stage):
        p.error("Unplanned arm")
    out, model = (Path(os.environ[k]).resolve() for k in ("KVLAB_ATTEMPT", "MODEL_DIR"))
    cfg = Path("configs")
    plan = list(cases(a.stage, a.seed))
    dump(out / "capture.json", [request_id(doc, "prime") for doc, _ in plan])
    with Stack(setup(a.arm, cfg), out, model) as stack:
        stack.start()
        capture(out)
        asyncio.run(
            replay(
                stack,
                plan,
                Corpus.from_dir(model),
                1,
                record_positions=True,
                target_measure=watched,
            )
        )
        stack.check()
    rows = reconstruct(out, cfg, a.stage, a.seed, a.arm)
    with (out / "samples.jsonl").open("x") as f:
        for row in rows:
            append_jsonl(f, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(rows),
            artifacts=[
                "inputs.jsonl",
                "requests.jsonl",
                "stack.json",
                "mp.jsonl",
                "ready.json",
                "depth.json",
            ],
        ),
    )


if __name__ == "__main__":
    main()
