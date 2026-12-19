"""Repeat short-prefix layouts under the same 512-token service budget as the last trial."""

import argparse
import asyncio
import os
import random
from dataclasses import asdict
from pathlib import Path

from benchmark.decode_probe import ProbeConfig
from benchmark.gaps import Layout, replay, validate
from benchmark.matrix import append_jsonl
from benchmark.prompts import CHUNK, KV_BYTES, Corpus, Pair, ids_digest
from ops.batch import dump, read
from ops.stack import Stack
from policy.core import Features, Selector
from policy.exact import MARGIN, REPEATS, Exact
from profiling.evidence import read_jsonl, request_id, trace_by_request, transfers_by_request
from profiling.replay import check_clock

FIT = "gap-fit"
CHECK = "gap-check"
SPLITS = {FIT: (201037, 203053, 205019, 207029), CHECK: (211049, 213023, 215041, 217033)}
ORDER = {FIT: ("CD", "DC", "DC", "CD"), CHECK: ("CTUD", "TDCU", "DUTC", "UCDT")}
ROUNDS = {FIT: REPEATS, CHECK: 2}
OUTPUT = {FIT: 1, CHECK: 16}
MODES = {"C": "full", "D": "memory", "T": "threshold", "U": "exact"}
BUDGET = 512


class SplitHole(Layout):
    """Move the last missing cell to the tail. The first hole and all four counts stay fixed."""

    def positions(self):
        if not 1 < self.missing < self.blocks - self.retained:
            raise ValueError("Need two holes and at least one intervening L1 cell")
        return [*super().positions()[:-1], self.blocks - 1]


def layouts(stage):
    if stage not in SPLITS:
        raise ValueError("Not a frontier stage")
    shapes = [
        Layout(m + extra, m, disk)
        for m in (0, 1, 4)
        for extra in range(1, 5)
        for disk in range(1, extra + 1)
    ]
    # Long controls never enter the short policy. Test new retained lengths only on holdout.
    shapes.extend([Layout(5, 0, 5), Layout(6, 0, 6)])
    if stage == CHECK:
        shapes.extend(
            SplitHole(x.blocks, x.retained, x.missing)
            for x in list(shapes)
            if 1 < x.missing < x.blocks - x.retained
        )
        shapes.extend([Layout(4, 2, 2), Layout(6, 2, 1), Layout(6, 2, 4)])
    return shapes


def cases(stage, seed):
    if seed not in SPLITS[stage]:
        raise ValueError("Seed belongs to a different split")
    rng = random.Random(seed)
    entries = list(enumerate(layouts(stage)))
    warm = [Layout(4, 0, 4), Layout(5, 1, 2), Layout(8, 4, 4)]
    for k, x in enumerate(warm):
        yield f"f-warm-{seed}-{k}", x
    for rep in range(ROUNDS[stage]):
        rng.shuffle(entries)
        for k, x in entries:
            yield f"f-{seed}-{rep}-{k}", x


def config(arm, cfg):
    if arm not in MODES:
        raise ValueError("Unknown frontier policy")
    return ProbeConfig(
        tier="tiered",
        mode=MODES[arm],
        gpu_bytes=4 << 30,
        l1_gib=4,
        capture_keys=True,
        invariant=True,
        eager=False,
        threshold=5 if arm == "T" else 1,
        max_num_batched_tokens=BUDGET,
        table_path=str((cfg / "exact.json").resolve()) if arm == "U" else None,
        margin_ms=MARGIN,
    )


def selector(arm, cfg):
    return (
        Exact(table=read(cfg / "exact.json"))
        if arm == "U"
        else Selector(MODES[arm], threshold=5 if arm == "T" else 1)
    )


def check_config(stack, arm, cfg, *, expected=None):
    if expected is None:
        expected = config(arm, cfg)
    attrs = asdict(expected)
    path = stack["cfg"]["table_path"]
    if arm == "U":
        if not path or Path(path).name != "exact.json":
            raise ValueError("Wrong policy table")
        attrs["table_path"] = path
    argv = stack["vllm"]
    if (
        stack["cfg"] != attrs
        or Path(argv[0]).name != "vllm"
        or argv[1:] != expected.vllm(argv[2])[1:]
        or stack["policy"]
        != {k: attrs[k] for k in ("mode", "threshold", "table_path", "margin_ms", "allow_none")}
    ):
        raise ValueError("Wrong policy, service configuration or vLLM command")


def check_plans(job, policy):
    """Check every invocation, including the upstream final L1-only reconciliation."""
    plans = job["plans"]
    if len(plans) < 2:
        raise ValueError("Missing initial decision or final L1 plan")
    for p in plans:
        x = Features(*(p[k] for k in ("searched", "memory", "full", "disk")))
        if policy.choose(x) != (p["action"], p["reason"]):
            raise ValueError("Plan does not match the selected rule")
    final = plans[-1]
    if (
        final["disk"]
        or final["memory"] != job["cells"]
        or final["searched"] != plans[0]["searched"]
    ):
        raise ValueError("Final L1 reconciliation differs from completed result")


def reconstruct(out, stage, seed, arm, cfg):
    """Rebuild all measured responses, including excluded warmup, from raw MP and HTTP logs."""
    check_config(read(out / "stack.json"), arm, cfg)
    return reconstruct_pairs(out, cases(stage, seed), selector(arm, cfg), arm, OUTPUT[stage])


def reconstruct_pairs(out, expected_pairs, policy, arm, target_output):
    """One cold primer, then the same prompt prefix after a controlled eviction."""
    inputs = read_jsonl(out / "inputs.jsonl")
    raw = read_jsonl(out / "requests.jsonl")
    jobs = trace_by_request(out / "mp.jsonl")
    moves = transfers_by_request(out / "mp.jsonl")
    if len(raw) != len(inputs) * 2 or not (set(jobs) | set(moves)) <= {r["id"] for r in raw}:
        raise ValueError("Unexpected plan, transfer or client response")
    result, last = [], 0
    for i, ((doc, layout), item) in enumerate(zip(expected_pairs, inputs, strict=True)):
        n = layout.blocks * CHUNK
        if (item["doc"], item["layout"], item["positions"]) != (
            doc,
            vars(layout),
            layout.positions(),
        ):
            raise ValueError("Changed frontier case")
        pair = Pair(doc, item["a"], item["b"], n)
        prime, target = raw[2 * i : 2 * i + 2]
        for row, role, ids, output in [
            (prime, "prime", pair.a, 1),
            (target, "target", pair.b, target_output),
        ]:
            check_clock(dict(row, index=0, offset_ns=None), None, 0)
            if (
                row["id"] != request_id(doc, role)
                or row["sent_ns"] < last
                or row["role"] != role
                or row["doc"] != doc
                or row["prompt_sha256"] != ids_digest(ids)
                or row["prompt_n"] != len(ids)
                or len(ids) != n + 32
                or row["shared"] != n
                or row["tier"] != "tiered"
                or row["mode"] != MODES[arm]
                or row["output_n"] != output
                or row["skip"]
                or row["engine"]["local_cache_hit"]
                or row["engine"]["local_compute"] + row["engine"]["external_kv_transfer"]
                != len(ids)
            ):
                raise ValueError(f"Changed input or clock for {doc} {role}")
            last = row["end_ns"]
        receipt = target["eviction"]
        if (
            prime["engine"]["external_kv_transfer"]
            or target["layout"] != vars(layout)
            or receipt["ok"] is not True
            or receipt["skipped"]
            or receipt["deleted"] != layout.missing
        ):
            raise ValueError("Invalid cold prime or L1 eviction")
        rid = target["id"]
        validate(target, jobs[rid], moves.get(rid, []))
        job = jobs[rid][0]
        check_plans(job, policy)
        if (job["loaded_objects"] or 0) * KV_BYTES * CHUNK != job["submitted_bytes"]:
            raise ValueError(f"Plan or completed payload mismatch at {doc}")
        result.append(target)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=SPLITS)
    p.add_argument("--arm", required=True, choices=MODES)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    stage, seed, arm = args.stage, args.seed, args.arm
    if arm not in ORDER[stage][SPLITS[stage].index(seed)]:
        p.error("Arm not in this stage")
    plan = list(cases(stage, seed))
    out, model = (Path(os.environ[k]).resolve() for k in ("KVLAB_ATTEMPT", "MODEL_DIR"))
    cfg = Path("configs")
    dump(out / "capture.json", [request_id(k, "prime") for k, _ in plan])
    with Stack(config(arm, cfg), out, model) as stack:
        stack.start()
        asyncio.run(
            replay(stack, plan, Corpus.from_dir(model), OUTPUT[stage], record_positions=True)
        )
        stack.check()
    data = reconstruct(out, stage, seed, arm, cfg)
    timed = [r for r in data if not r["doc"].startswith("f-warm-")]
    with (out / "samples.jsonl").open("x") as f:
        for row in timed:
            append_jsonl(f, row)
    dump(
        out / "result.json",
        dict(
            ok=True,
            samples=len(timed),
            artifacts=["inputs.jsonl", "requests.jsonl", "stack.json", "mp.jsonl", "ready.json"],
        ),
    )


if __name__ == "__main__":
    main()
