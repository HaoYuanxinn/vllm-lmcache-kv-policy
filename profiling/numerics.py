"""Check the native APC diagnostic from saved prompt IDs, engine counters and top-k scores."""

import argparse
import math
from pathlib import Path

from benchmark.prompts import ids_digest, prefix_length
from ops.batch import digest, dump, read
from profiling.evidence import read_jsonl, request_id


def score_check(row, recorded):
    tokens = row["output_ids"]
    if not tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Missing generated token")
    if not recorded:
        if row.get("top"):
            raise ValueError("Unexpected scores in the control")
        return
    for token, candidates in zip(tokens, row["top"], strict=True):
        if len(candidates) != 5 or any(not math.isfinite(q) or q > 0 for q in candidates.values()):
            raise ValueError("Incomplete top five")
        if candidates.get(f"token_id:{token}") != max(candidates.values()):
            raise ValueError("Greedy output was not a top-scoring token")


def episode(hot, cold, repeat):
    """Stop at the first differing decision. Later positions may have different contexts."""
    a, b = hot["output_ids"], cold["output_ids"]
    if len(a) != len(b) or b != repeat["output_ids"]:
        raise ValueError("Cold control is unstable or length mismatch")
    j = prefix_length(a, b)
    result = dict(repeat=hot["repeat"], common=j, n=len(a), first_position=None)
    if j == len(a):
        return result
    result.update(first_position=j + 1, hot_token=a[j], cold_token=b[j])
    if hot.get("top"):
        for name, r in (("hot", hot), ("cold", cold), ("repeat_cold", repeat)):
            scores = r["top"][j]
            result[name + "_scores"] = {str(t): scores.get(f"token_id:{t}") for t in (a[j], b[j])}
    return result


def check(folder, out=None):
    results = {}
    reference = None
    for arm in ("native", "invariant"):
        d = folder / arm
        commit = read(d / "complete.json")
        for file in ("case.json", "stack.json", "samples.jsonl", "result.json"):
            if digest(d / file) != commit["hashes"][file]:
                raise ValueError(f"Changed diagnostic evidence: {file}")
        cfg = read(d / "stack.json")["cfg"]
        case = read(d / "case.json")
        n = len(case["b"])
        if (
            cfg["tier"] != "native"
            or prefix_length(case["a"], case["b"]) != case["prefix"]
            or not 0 < case["prefix"] < n
        ):
            raise ValueError("Incorrect prompt or unexpected external cache")
        if reference is not None and reference != (cfg, case):
            raise ValueError("Different input or service settings")
        reference = (cfg, case)
        digest_b = ids_digest(case["b"])
        rows = read_jsonl(d / "samples.jsonl")
        summary = read(d / "result.json")
        if (
            len(rows) < 6
            or len(rows) % 3
            or len(rows) != summary["samples"]
            or int(summary["invariant"]) != (arm == "invariant")
        ):
            raise ValueError("Missing diagnostic repetitions or wrong mode")
        probes = []
        for i in range(len(rows) // 3):
            triplet = rows[i * 3 : i * 3 + 3]
            for r, key in zip(triplet, ("gpu", "cold", "repeat_cold"), strict=True):
                hit = case["prefix"] if key == "gpu" else 0
                engine = r["engine"]
                if (
                    not r["ok"]
                    or r["prompt_n"] != n
                    or r["prompt_sha256"] != digest_b
                    or r["path"] != key
                    or r["repeat"] != i
                    or r["id"] != request_id(case["doc"], key, i)
                    or r["cached"] != hit
                    or engine["local_cache_hit"] != hit
                    or engine["local_compute"] != n - hit
                    or engine["external_kv_transfer"]
                ):
                    raise ValueError("Request or APC path mismatch")
                score_check(r, i > 0)
            probes.append(episode(*triplet))
        matched = all(r["output_ids"] == rows[0]["output_ids"] for r in rows)
        if summary["matched"] is not matched:
            raise ValueError("Output comparison differs from the saved receipt")
        results[arm] = dict(
            all_outputs_equal=matched,
            shared_tokens=case["prefix"],
            repeats=probes,
            top5_positions=sum(len(r.get("top", [])) for r in rows),
        )
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
        dump(out / "apc.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    for mode, data in check(a.folder, a.out).items():
        print(
            mode,
            "same outputs",
            data["all_outputs_equal"],
            "top-5 positions",
            data["top5_positions"],
        )
        print("First difference (1-based)", [r["first_position"] for r in data["repeats"]])
        print("Final repeat", data["repeats"][-1])
