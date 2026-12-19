"""Offline audit of same-document concurrency, boundary accounting and cancellation evidence."""

import argparse
from pathlib import Path

from benchmark.edges import CASES, REPEATS, WIDTH, abort_evidence, expected
from benchmark.mixed import idle
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read
from profiling.evidence import TOKEN_SOURCES, read_jsonl, request_id
from profiling.stats import write_csv
from profiling.verify import compare, load_arms


def verify_drained(gauges, native):
    required = {"read_locked_count", "write_locked_count", "temporary_count", "staging_bytes"}
    if native and gauges:
        raise ValueError("Unexpected MP status in native arm")
    if not native and (not required.issubset(gauges) or not idle(gauges)):
        raise ValueError("Missing gauges or outstanding work after cancellation")


def verify_cancel(check, row, native):
    rid = check["id"]
    n = check["tokens_received"]
    events = abort_evidence("\n".join(check["server_events"]), rid)
    if not (
        row["doc"] == check["doc"]
        and rid == request_id(check["doc"], "cancel") == row["cancellation"]
        and events
        and 0 < n <= check["generated_delta"] < 256
        and n == len(check["prefix"])
        and check["prefix"] == row["output_ids"][:n]
        and len(row["output_ids"]) == 32
        and 0 <= check["abort_after"] - check["abort_before"] <= 1
    ):
        raise ValueError(f"Cancellation mismatch {rid}")
    verify_drained(check["post"], native)


def verify_parallel(rows, raw, counts):
    if (
        len(rows) != WIDTH
        or len({r["prompt_sha256"] for r in rows}) != WIDTH
        or len({r["reference"] for r in rows}) != WIDTH
        or sum(counts[k] for k in TOKEN_SOURCES) != sum(r["prompt_n"] for r in rows)
    ):
        raise ValueError("Wrong number of distinct concurrent prompts or source totals")
    overlap = min(r["end_ns"] for r in rows) - max(r["sent_ns"] for r in rows)
    if overlap <= 0:
        raise ValueError("No common interval in flight")
    for r in rows:
        ref = raw[r["reference"]]
        if (
            not r["serial_identical"]
            or ref["sent_ns"] < max(i["end_ns"] for i in rows)
            or r["prompt_sha256"] != ref["prompt_sha256"]
            or r["output_ids"] != ref["output_ids"]
        ):
            raise ValueError(f"Serial replay differs for {r['id']}")
    return overlap / 1e6


def verify_arm(folder, name, rows):
    native = name == "A"
    hashes = read(folder / "complete.json")["hashes"]
    for rel in ("checks.json", "requests.jsonl"):
        if digest(folder / rel) != hashes[rel]:
            raise ValueError(f"Unexpected file in {name}/{rel}")
    raw = read_jsonl(folder / "requests.jsonl")
    index = {r["id"]: r for r in raw}
    if len(index) != len(raw) or not all(r["ok"] for r in raw):
        raise ValueError(f"Duplicate id or incomplete request in {name}")
    for r in rows:
        if any(
            index[r["id"]][k] != r[k] for k in ("prompt_sha256", "output_ids", "sent_ns", "end_ns")
        ):
            raise ValueError(f"Different data for {r['id']}")
    checks = read(folder / "checks.json")
    verify_drained(checks["post"], native)
    parallel = [r for r in rows if r["check"] == "overlap"]
    overlap = verify_parallel(parallel, index, checks["concurrent"])
    trials = checks["cancellations"]
    retry = [r for r in rows if r["check"] == "cancel"]
    if len(trials) != REPEATS or len({t["id"] for t in trials}) != REPEATS:
        raise ValueError("Incomplete cancellation probes")
    for c, r in zip(trials, retry, strict=True):
        verify_cancel(c, r, native)
    boundaries = []
    for (n, hint), r in zip(CASES, (r for r in rows if r["check"] == "boundary"), strict=True):
        local, external, compute = expected(n, hint, native)
        sources = r["engine"]
        if (r["shared"], r["hint"], r["prompt_n"]) != (n, hint, n + 32) or (
            sources["local_cache_hit"],
            sources["external_kv_transfer"],
            sources["local_compute"],
        ) != (local, external, compute):
            raise ValueError(f"Unbalanced prefix {r['id']}")
        ret = [m for m in r["transfers"] if m["direction"] == "retrieve"]
        tokens = sum(m["tokens"] for m in ret)
        payload = sum(m["bytes"] for m in ret)
        expected_tokens = external + local % CHUNK if external else 0
        if tokens != expected_tokens or payload != tokens * KV_BYTES:
            raise ValueError(f"Unexpected transfer for {r['id']}")
        boundaries.append(
            dict(
                arm=name,
                id=r["id"],
                shared=n,
                apc=local,
                external=external,
                compute=compute,
                retrieve_tokens=tokens,
                retrieve_logical_bytes=payload,
            )
        )
    return dict(
        boundary_cases=len(boundaries),
        concurrent=len(parallel),
        common_client_interval_ms=overlap,
        concurrent_external=checks["concurrent"]["external_kv_transfer"],
        cancellations=len(trials),
        abort_counter_deltas=[t["abort_after"] - t["abort_before"] for t in trials],
        generated_before_close_observed=[t["generated_delta"] for t in trials],
        recovery_outputs_identical_to_other_arms=True,
        mp_drained=None if native else True,
    ), boundaries


def evaluate(folder, output=None):
    arms = load_arms(folder)
    if set(arms) != set("ACFG"):
        raise ValueError("Incomplete boundary validation")
    result = compare(arms)
    boundaries, proof = [], {}
    for arm, (_, rows) in arms.items():
        proof[arm], details = verify_arm(folder / arm, arm, rows)
        boundaries.extend(details)
    result.update(checks=proof)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "boundaries.csv", boundaries)
        dump(output / "correctness.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(evaluate(args.folder, args.out))
