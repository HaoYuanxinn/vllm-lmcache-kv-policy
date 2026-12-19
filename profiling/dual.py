"""Offline proof of cross-instance L1 sharing and namespace separation on a single host."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmark.dual import CONTENTION, LENGTHS, REPEATS, confirm
from benchmark.mixed import idle
from benchmark.prompts import CHUNK, KV_BYTES, Pair, ids_digest
from ops.batch import digest, dump, read
from profiling.evidence import read_jsonl, request_id, trace_by_request, transfers_by_request
from profiling.stats import write_csv


def check_request(r, doc, role, salt, n, external):
    engine = r["engine"]
    length = 1 if role == "writer" else 32
    if not (
        r["id"] == request_id(doc, role)
        and r["doc"] == doc
        and r["role"] == role
        and r["id"] in r["response_id"]
        and r["cohort"] == salt
        and r["ok"]
        and r["prompt_n"] == n + 32
        and r["output_n"] == len(r["output_ids"]) == length
        and engine["local_cache_hit"] == 0
        and engine["external_kv_transfer"] == external
        and engine["local_compute"] == n + 32 - external
        and r["sent_ns"] <= r["first_ns"] <= r["end_ns"]
        and abs(r["ttft_ms"] - (r["first_ns"] - r["sent_ns"]) / 1e6) < 1e-6
    ):
        raise ValueError(f"Unverified accounting {doc}/{role}")


def check_row(row, raw, jobs, moves):
    n, kind, doc = row["shared"], row["check"], row["doc"]
    shared = kind == "reuse"
    if not shared and kind != "contention":
        raise ValueError("Unexpected case")
    other = "isolated" if shared else "single"
    salt = "lab-A" if shared else "lab-C"
    writer = raw[row["writer"]]
    ref = raw[row[other]]
    target = raw[row["id"]]
    check_request(writer, doc, "writer", salt, n, 0)
    check_request(ref, doc, other, "lab-B" if shared else salt, n, 0 if shared else n)
    check_request(target, doc, "reader" if shared else "paired", salt, n, n)
    if any(row[k] != target[k] for k in target):
        raise ValueError(f"Joined request changed {doc}")
    if not (
        row["source"] in (0, 1)
        and row["dest"] == 1 - row["source"]
        and writer["end_ns"] <= min(target["sent_ns"], ref["sent_ns"])
        and ref["prompt_sha256"] == row["prompt_sha256"]
        and writer["prompt_sha256"] != row["prompt_sha256"]
        and ref["output_ids"] == row["output_ids"]
        and ref["ttft_ms"] == row[other + "_ms"]
    ):
        raise ValueError(f"Unpaired or inconsistent outputs for {doc}")
    verified = row.copy()
    confirm(verified, jobs, moves)
    if any(verified[k] != row[k] for k in ("write", "read", "jobs")):
        raise ValueError(f"Trace join changed for {doc}")
    for key in ("read", "write"):
        if (
            sum(t["tokens"] for t in row[key]) != n
            or sum(t["count"] for t in row[key]) * CHUNK != n
        ):
            raise ValueError(f"Wrong transfer length for {doc}")
    if any(q["l2"] or q["submitted_bytes"] for q in row["jobs"]):
        raise ValueError("Disk transfer in L1 experiment")
    if not shared:
        replay = dict(row, id=ref["id"])
        confirm(replay, jobs, moves)
        if replay["read"][0]["engine_id"] != row["read"][0]["engine_id"]:
            raise ValueError("Different serial-replay engine")
    return dict(
        doc=doc,
        check=kind,
        source=row["source"],
        dest=row["dest"],
        writer_id=writer["id"],
        reader_id=row["id"],
        reference_id=ref["id"],
        shared=n,
        l1_objects=n // CHUNK,
        logical_mib=n * KV_BYTES / (1 << 20),
        ref=other,
        ref_ms=ref["ttft_ms"],
        ttft_ms=row["ttft_ms"],
        delta_ms=row["ttft_ms"] - ref["ttft_ms"],
        retrieve_ms=sum(t["ms"] for t in row["read"]),
    )


def retrieve_windows(records):
    """Use MP event times on one host, independently of the client monotonic clock."""
    events = defaultdict(dict)
    for r in records:
        if r.get("event") not in ("MP_RETRIEVE_START", "MP_RETRIEVE_END"):
            continue
        key, phase = r["meta"]["transfer_key"], r["event"].split("_")[-1]
        if phase in events[key]:
            raise ValueError("Repeated MP transfer time")
        events[key][phase] = r["ts"]
    if any(set(v) != {"START", "END"} or v["START"] > v["END"] for v in events.values()):
        raise ValueError("Incomplete or reversed MP transfer time")
    return {k: (v["START"], v["END"]) for k, v in events.items()}


def transfer_overlap(pair, windows):
    # Count the union so overlapping transfers from one request are not double counted.
    def union(row):
        values = []
        for a, b in sorted(windows[t["key"]] for t in row["read"]):
            if not values or a > values[-1][1]:
                values.append((a, b))
            else:
                values[-1] = (values[-1][0], max(values[-1][1], b))
        return values

    left, right = map(union, pair)
    return 1000 * sum(max(0, min(b, d) - max(a, c)) for a, b in left for c, d in right)


def compare_episode(pair, windows=None):
    if len(pair) != 2 or {r["source"] for r in pair} != {0, 1} or pair[0]["rep"] != pair[1]["rep"]:
        raise ValueError("Need one overlapping request in each direction")
    overlap = min(r["first_ns"] for r in pair) - max(r["sent_ns"] for r in pair)
    if overlap <= 0:
        raise ValueError("No common TTFT interval")
    serial = sum(r["single_ms"] for r in pair) / 2
    together = sum(r["ttft_ms"] for r in pair) / 2
    return dict(
        rep=pair[0]["rep"],
        ttft_overlap_ms=overlap / 1e6,
        send_skew_ms=abs(pair[0]["sent_ns"] - pair[1]["sent_ns"]) / 1e6,
        mp_retrieve_overlap_ms=transfer_overlap(pair, windows) if windows is not None else None,
        serial_mean_ms=serial,
        concurrent_mean_ms=together,
        delta_ms=together - serial,
    )


def evaluate(folder, out=None):
    base = folder / "pair"
    receipt = read(base / "complete.json")
    for k in (
        "inputs.jsonl",
        "pair.json",
        "post.json",
        "requests.jsonl",
        "samples.jsonl",
        "mp.jsonl",
        "stack.json",
    ):
        if digest(base / k) != receipt["hashes"][k]:
            raise ValueError(f"Invalid dual evidence {k}. Export in verbose mode.")
    settings = read(base / "pair.json")
    if (
        settings["models"] != [[0], [1]]
        or settings["mp_devices"] != [0, 1]
        or len(set(settings["pids"].values())) != 3
        or settings["primary"] != read(base / "stack.json")["cfg"]
    ):
        raise ValueError("Invalid device assignment")
    for i, key in enumerate(("primary", "secondary")):
        cfg = settings[key]
        if not (
            cfg["gpu"] == i
            and cfg["http"] == 8000 + i
            and cfg["tier"] == "l1"
            and cfg["invariant"]
            and cfg["gpu_bytes"] == 4 << 30
            and cfg["l1_gib"] == 8
        ):
            raise ValueError("Unexpected device or cache settings")
    post = read(base / "post.json")
    if not {"read_locked_count", "write_locked_count", "staging_bytes", "temporary_count"}.issubset(
        post
    ) or not idle(post):
        raise ValueError("MP status is missing or still active")
    entries = read_jsonl(base / "requests.jsonl")
    input_rows = [Pair(**v) for v in read_jsonl(base / "inputs.jsonl")]
    prompts = {p.doc: p for p in input_rows}
    raw = {r["id"]: r for r in entries}
    rows = read_jsonl(base / "samples.jsonl")
    expected = {f"peer-{i}-{src}-{n}" for i in range(REPEATS) for n in LENGTHS for src in (0, 1)}
    expected.update(f"peer-contend-{i}-{s}" for i in range(CONTENTION) for s in (0, 1))
    if (
        len(expected) != len(rows)
        or len(input_rows) != len(prompts)
        or set(prompts) != expected
        or len({ids_digest(p.a[:CHUNK]) for p in input_rows}) != len(prompts)
        or set(r["doc"] for r in rows) != expected
        or len(raw) != len(entries)
        or len(raw) != 3 * len(rows)
    ):
        raise ValueError("Duplicates or incomplete cases")
    jobs = trace_by_request(base / "mp.jsonl")
    windows = retrieve_windows(read_jsonl(base / "mp.jsonl"))
    transfers = transfers_by_request(base / "mp.jsonl")
    stats, episodes, engines = defaultdict(list), defaultdict(list), defaultdict(set)
    results = []
    for r in rows:
        vals = check_row(r, raw, jobs, transfers)
        p = prompts[r["doc"]]
        if (
            p.prefix != r["shared"]
            or ids_digest(p.a) != raw[r["writer"]]["prompt_sha256"]
            or ids_digest(p.b) != r["prompt_sha256"]
        ):
            raise ValueError("Dual prompt digest or shared length mismatch")
        results.append(vals)
        engines[r["source"]].add(r["write"][0]["engine_id"])
        engines[r["dest"]].add(r["read"][0]["engine_id"])
        if r["check"] == "reuse":
            stats[r["source"], r["shared"]].append(vals)
        else:
            if r["shared"] != 4096 or r["doc"] != f"peer-contend-{r['rep']}-{r['source']}":
                raise ValueError("Changed contention pair")
            episodes[r["rep"]].append(r)
    if any(len(engines[i]) != 1 for i in (0, 1)) or engines[0] & engines[1]:
        raise ValueError("Ambiguous association of engine IDs to devices")
    if set(episodes) != set(range(CONTENTION)) or set(stats) != {
        (i, n) for i in (0, 1) for n in LENGTHS
    }:
        raise ValueError("Missing length or source direction")
    medians = []
    for (src, n), values in sorted(stats.items()):
        if len(values) != REPEATS:
            raise ValueError("Wrong number of repeats")
        medians.append(
            dict(
                source=src,
                dest=1 - src,
                shared=n,
                n=len(values),
                isolated_ms=median(v["ref_ms"] for v in values),
                reused_ms=median(v["ttft_ms"] for v in values),
                paired_delta_ms=median(v["delta_ms"] for v in values),
            )
        )
    paired = [compare_episode(pair, windows) for _, pair in sorted(episodes.items())]
    result = dict(
        device_mib=settings["devices"],
        engine_ids={str(k): next(iter(v)) for k, v in engines.items()},
        same_tokens=len(results) * 32,
        isolated_no_reuse=len(results) - 2 * len(paired),
        n_pairs=len(paired),
        mp_overlap_pairs=sum(p["mp_retrieve_overlap_ms"] > 0 for p in paired),
        median_mp_overlap_ms=median(p["mp_retrieve_overlap_ms"] for p in paired),
        same_model=True,
        mp_drained=True,
        transferred_logical_mib=sum(r["logical_mib"] for r in results),
        median_pair_delta_ms=median(p["delta_ms"] for p in paired),
        slower_pairs=sum(p["delta_ms"] > 0 for p in paired),
        reuse=medians,
    )
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        dump(out / "dual.json", result)
        write_csv(out / "reuse.csv", medians)
        write_csv(out / "trials.csv", results)
        write_csv(out / "contention.csv", paired)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(evaluate(a.folder, a.out))
