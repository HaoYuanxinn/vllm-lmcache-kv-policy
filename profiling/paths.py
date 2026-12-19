"""Report first-token latency by the actual shared prefix. No substitution of hit count for x."""

import argparse
from pathlib import Path
from statistics import median

from ops.batch import digest, dump, read
from ops.bundle import group_data
from profiling.evidence import (
    path_check,
    read_jsonl,
    request_id,
    trace_by_request,
    transfers_by_request,
)
from profiling.figures import path_figure
from profiling.stats import describe, paired_median, write_csv
from profiling.verify import compare, load_arms


def controls(folder, by_group):
    """Use the recorded same-process skip controls. Never infer their values from cold vLLM."""
    early = {}
    for name in ("l1", "disk"):
        base = folder / name
        receipt = read(base / "complete.json")
        d = group_data(base, receipt)
        for f in ("requests.jsonl", "mp.jsonl"):
            if not (d / f).is_file() or digest(d / f) != receipt["hashes"][f]:
                raise ValueError(
                    f"Export the complete {name} path using --verbose (missing or changed {f})"
                )
        jobs = trace_by_request(d / "mp.jsonl")
        moves = transfers_by_request(d / "mp.jsonl")
        skips = [r for r in read_jsonl(d / "requests.jsonl") if r["role"] == "skip"]
        by_doc = {r["doc"]: r for r in skips}
        if len(by_doc) != len(skips):
            raise ValueError("Duplicate skip control")
        for r in by_group[name]:
            control = by_doc[r["doc"]]
            rid = control["id"]
            if (
                rid != request_id(r["doc"], "skip")
                or not control["skip"]
                or not control["ok"]
                or jobs.get(rid)
                or r["end_ns"] > control["sent_ns"]
                or control["ttft_ms"] != r["skip_ttft_ms"]
                or any(
                    control[k] != r[k]
                    for k in ("shared", "prompt_sha256", "prompt_n", "output_ids")
                )
                or abs((control["first_ns"] - control["sent_ns"]) / 1e6 - control["ttft_ms"]) > 1e-6
            ):
                raise ValueError(f"Unverified skip control for {r['doc']}")
            path_check(dict(control, transfers=moves.get(rid, [])), "compute")
        early[name] = by_doc
    return early


def render(folder, dest):
    arms = load_arms(folder)
    proof = compare(arms)
    by_group = {k: v for k, (_, v) in arms.items()}
    if set(by_group) != {"native", "l1", "disk", "disk-memory"}:
        raise ValueError("Expected four path groups")
    lengths = sorted({r["shared"] for r in by_group["native"]})
    stats, deltas, early_rows = [], [], []
    early = controls(folder, by_group)
    for length in lengths:
        groups = {k: [r for r in rows if r["shared"] == length] for k, rows in by_group.items()}
        for name in ("native", "gpu", "l1", "disk", "disk-memory"):
            rows = groups["native" if name == "gpu" else name]
            field = "gpu_ttft_ms" if name == "gpu" else "ttft_ms"
            times = describe([r[field] for r in rows])
            lookup = [sum(j["lookup_ms"] for j in r["jobs"]) for r in rows]
            retrieve = [
                sum(m["ms"] for m in r["transfers"] if m["direction"] == "retrieve") for r in rows
            ]
            submitted = [sum(j["submitted_bytes"] for j in r["jobs"]) for r in rows]
            device = [r["block"]["read_bytes"] for r in rows]
            stats.append(
                dict(
                    length=length,
                    path=name,
                    **times,
                    lookup_ms=median(lookup) if name in {"l1", "disk", "disk-memory"} else None,
                    retrieve_ms=median(retrieve) if name in {"l1", "disk"} else None,
                    submitted_bytes=median(submitted) if name != "gpu" else None,
                    device_read_bytes=median(device) if name != "gpu" else None,
                )
            )

        def paired(k, data=groups):
            return {r["doc"]: r["ttft_ms"] for r in data[k]}

        deltas.append(dict(length=length, **paired_median(paired("disk"), paired("disk-memory"))))
        for path in ("l1", "disk", "disk-memory"):
            one = paired(path)
            skip = early["l1" if path == "l1" else "disk"]
            other = {doc: skip[doc]["ttft_ms"] for doc in one}
            early_rows.append(
                dict(
                    length=length,
                    path=path,
                    skip_p50=median(other.values()),
                    **paired_median(one, other),
                )
            )
    dest.mkdir(exist_ok=True, parents=True)
    dump(dest / "agreement.json", proof)
    write_csv(dest / "paths.csv", stats)
    write_csv(dest / "paired.csv", deltas)
    write_csv(dest / "skip.csv", early_rows)
    path_figure(dest, stats, deltas)
    print(proof)
    for r in stats:
        print(r["length"], r["path"], round(r["p50"], 2), r["device_read_bytes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    render(a.folder, a.out)
