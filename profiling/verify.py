"""Cross-arm token, prompt and experimental-condition validation, both live and offline."""

import argparse
from pathlib import Path

from ops.batch import digest, read
from ops.bundle import verified_groups
from profiling.evidence import read_jsonl


def load_arms(folder):
    if (folder / "runner.exit").is_file():
        groups = ((item, work) for item, work, _ in verified_groups(folder))
    else:
        groups = ((item, folder / item["id"]) for item in read(folder / "manifest.json")["groups"])
    arms = {}
    for item, work in groups:
        receipt = read(
            work.parent / "complete.json"
            if work.name.startswith("attempt-")
            else work / "complete.json"
        )
        for filename in ("samples.jsonl", "stack.json", "result.json"):
            if digest(work / filename) != receipt["hashes"][filename]:
                raise ValueError(f"{work}: bad checksum for {filename}")
        rows = read_jsonl(work / "samples.jsonl")
        if len(rows) != item["samples"] or not all(r["ok"] for r in rows):
            raise ValueError(f"{work}: incomplete job")
        cfg = read(work / "stack.json")["cfg"]
        arms[item["id"]] = (cfg, rows)
    return arms


def compare(arms):
    baseline, by_doc, constant = None, {}, None
    for name, (cfg, rows) in arms.items():
        current = {k: cfg.get(k) for k in ("gpu", "gpu_bytes", "l1_gib", "eager", "invariant")}
        if constant is None:
            constant = current
        if current != constant:
            raise ValueError(f"Serving modes differ for {name}")
        results = {r["doc"]: (r["prompt_sha256"], r["prompt_n"], r["output_ids"]) for r in rows}
        if len(results) != len(rows) or any(len(r["output_ids"]) != r["output_n"] for r in rows):
            raise ValueError("Duplicate or incomplete sample")
        if baseline is None:
            baseline = name
            by_doc = results
        if results.keys() != by_doc.keys():
            raise ValueError("Unpaired document IDs")
        for doc, row in results.items():
            if row != by_doc[doc]:
                raise ValueError(f"Candidate {name} differs from {baseline} on {doc}")
    if len(arms) < 2 or not by_doc:
        raise ValueError("Need multiple nonempty arms")
    return dict(
        arms=list(arms),
        documents=len(by_doc),
        compared_tokens_per_arm=sum(len(tokens) for _, _, tokens in by_doc.values()),
        conditions=constant,
        same_prompts_and_tokens=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(compare(load_arms(args.folder.resolve())))


if __name__ == "__main__":
    main()
