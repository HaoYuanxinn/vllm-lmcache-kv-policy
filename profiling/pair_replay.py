"""Independently join controlled input pairs, client logs and MP events before re-fitting."""

import argparse
from pathlib import Path

from benchmark.gaps import Layout, validate
from benchmark.prompts import CHUNK, KV_BYTES, Pair, ids_digest
from ops.batch import digest, read
from profiling.evidence import (
    path_check,
    read_jsonl,
    request_id,
    trace_by_request,
    transfers_by_request,
)
from profiling.replay import check_clock
from profiling.stats import write_csv
from profiling.verify import compare, load_arms

EARLY_PROBE = "9edac7150015ae825321162d0f0986fcf6407648e8fa12dfb63e79a9d938d6e1"
BEFORE_DEVICE = {
    "2be32696ee5f9384581642e3ca15a7aee69863f5e73394fa3f1aafed9932bb45",
    "594b44ca253c28e21b831a738742ad4813b6c45fd8144701e4f565cc0e6c0105",
    "ba4c54bc4355f9d6a9156ea2ee71568b85e944bf5213174b6cd39e877c0ec08b",
    "144b6d37d1652e84f5a832ffe21b261e64af195e09cb45823d1b957f552a9bd4",
}
EARLY = (
    "connectivity/probe04",
    "greedy/greedy02",
    "paths/paths01",
    "holes/holes02",
    "training/train01",
    "validation/valid01",
    "holdout/holdout01",
)


def validate_input(pair, row, role, cfg):
    tokens = pair.a if role == "prime" else pair.b
    engine = row["engine"]
    if (
        row["id"] != request_id(pair.doc, role)
        or row["doc"] != pair.doc
        or row["role"] != role
        or row["skip"] != (role == "skip")
        or row["shared"] != pair.prefix
        or row["prompt_n"] != len(tokens)
        or len(tokens) != pair.prefix + 32
        or row["prompt_sha256"] != ids_digest(tokens)
        or row["tier"] != cfg["tier"]
        or row["mode"] != cfg["mode"]
        or engine["local_cache_hit"] + engine["external_kv_transfer"] + engine["local_compute"]
        != len(tokens)
    ):
        raise ValueError(f"Unexpected {role} input or token accounting on {pair.doc}")
    # The controlled client does not schedule arrivals. Reuse the same stream clock checks.
    check_clock(dict(row, index=0, offset_ns=None), None, row["sent_ns"])


def matrix(row, cfg, primary, control, gpu, jobs, moves):
    if (
        cfg["tier"] == "native"
        or cfg["mode"] == "none"
        or (cfg["mode"] == "memory" and cfg["tier"] == "disk")
    ):
        wanted = "compute"
    else:
        wanted = "disk" if cfg["tier"] == "disk" else "l1"
    for item, path in ((primary, "compute"), (gpu, "gpu"), (row, wanted), (control, "compute")):
        if item is None:
            continue
        item.update(jobs=jobs.get(item["id"], []), transfers=moves.get(item["id"], []))
        item["path"] = path_check(item, path)
        if item is not primary and item["output_ids"] != row["output_ids"]:
            raise ValueError(f"Within-stack output mismatch on {row['doc']}")
    row.update(
        prime_id=primary["id"],
        prime_ttft_ms=primary["ttft_ms"],
        prime_transfers=primary["transfers"],
        gpu_id=gpu["id"],
        gpu_ttft_ms=gpu["ttft_ms"],
        skip_ttft_ms=control["ttft_ms"] if control else None,
    )


def gap(row, primary, layout, jobs, moves):
    if row.get("layout") != vars(layout) or row["eviction"] != dict(
        ok=True, deleted=layout.missing, skipped=0
    ):
        raise ValueError("Incorrect eviction receipt or changed layout")
    path_check(primary, "compute")
    stores = [t for t in moves[primary["id"]] if t["direction"] == "store"]
    if sum(t["bytes"] for t in stores) != layout.blocks * CHUNK * KV_BYTES:
        raise ValueError(f"Wrong priming volume on {primary['doc']}")
    validate(row, jobs.get(row["id"], []), moves.get(row["id"], []))


def legacy(row, code):
    if code == EARLY_PROBE:
        del row["transfers"], row["prime_transfers"]
    elif code in BEFORE_DEVICE:
        for field in ("transfers", "prime_transfers"):
            for t in row.get(field, []):
                del t["device"], t["engine_id"]


def reconstruct(base, cfg, samples):
    spec, tag = read(base / "spec.json"), read(base / "complete.json")
    code = spec["code"]
    argv = spec["item"]["argv"]
    if argv[1] not in ("benchmark.gaps", "benchmark.matrix"):
        raise ValueError(f"Expected a controlled pair experiment: {base}")
    is_gap = argv[1] == "benchmark.gaps"
    trace = cfg["tier"] != "native"
    roles = ("prime", "target") if is_gap else ("prime", "gpu", "target")
    if trace and "--skip-control" in argv:
        roles += ("skip",)
    for filename in ["inputs.jsonl", "requests.jsonl"] + (["mp.jsonl"] if trace else []):
        if digest(base / filename) != tag["hashes"][filename]:
            raise ValueError(f"Bad {filename}, use --verbose during export")
    raw = read_jsonl(base / "requests.jsonl")
    inputs = read_jsonl(base / "inputs.jsonl")
    jobs = trace_by_request(base / "mp.jsonl") if trace else {}
    moves = transfers_by_request(base / "mp.jsonl") if trace else {}
    ids = {r["id"] for r in raw}
    if (
        len(ids) != len(raw)
        or len(raw) != len(inputs) * len(roles)
        or (set(jobs) | set(moves)) - ids
        or len({ids_digest(t["a"][:CHUNK]) for t in inputs}) != len(inputs)
    ):
        raise ValueError("Duplicate input, unclaimed event or missing response")
    engines = {m["engine_id"] for v in moves.values() for m in v}
    if trace and (
        len(engines) != 1
        or None in engines
        or any(m["device"] != "cuda:0" for v in moves.values() for m in v)
    ):
        raise ValueError("Ambiguous single-device transfer history")
    n = 0
    for i, entry in enumerate(inputs):
        layout = Layout(**entry["layout"]) if is_gap else None
        length = layout.blocks * CHUNK if layout else entry["shared"]
        pair = Pair(entry["doc"], entry["a"], entry["b"], length)
        idx = len(roles) * i
        responses = dict(zip(roles, raw[idx : idx + len(roles)], strict=True))
        for role, row in responses.items():
            validate_input(pair, row, role, cfg)
        a, b = responses["prime"], responses["target"]
        if is_gap:
            gap(b, a, layout, jobs, moves)
        else:
            matrix(b, cfg, a, responses.get("skip"), responses["gpu"], jobs, moves)
        warm = i == 0 if is_gap else entry["warm"]
        if warm:
            continue
        legacy(b, code)
        if b != samples[n]:
            changed = sorted(
                k for k in b.keys() | samples[n].keys() if b.get(k) != samples[n].get(k)
            )
            raise ValueError(f"Different reconstructed {base.name}/{pair.doc}: {changed}")
        n += 1
    if n != len(samples):
        raise ValueError("Wrong controlled sample count")
    return dict(
        job=base.parent.name,
        group=base.name,
        documents=n,
        warmups=len(inputs) - n,
        client_requests=len(raw),
        output_tokens=sum(r["output_n"] for r in samples),
        prefetch_jobs=sum(len(v) for v in jobs.values()),
        transfer_events_paired=sum(len(v) for v in moves.values()),
        evicted_l1_blocks=sum(r["layout"]["missing"] for r in samples) if is_gap else None,
    )


def render(folders, out):
    result = []
    for folder in folders:
        arms = load_arms(folder)
        compare(arms)
        for name, (cfg, samples) in arms.items():
            result.append(reconstruct(folder / name, cfg, samples))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="*", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = render(a.folders or [Path("results") / n for n in EARLY], a.out)
    print(
        len(rows),
        "deployments,",
        sum(r["documents"] for r in rows),
        "timed inputs,",
        sum(r["client_requests"] for r in rows),
        "total client requests",
    )
