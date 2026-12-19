"""Offline evidence audit with Python's standard library. Validate bytes before comparing results."""

import argparse
import re
from pathlib import Path

from ops.batch import digest, read, spec_id
from ops.provenance import verify_zip
from profiling.evidence import read_jsonl
from profiling.verify import compare, load_arms


def verify_bundle(folder):
    content = read(folder / "SHA256.json")
    actual = {}
    for rel, h in content.items():
        path = (folder / rel).resolve(strict=True)
        if not path.is_relative_to(folder.resolve()) or not re.fullmatch("[0-9a-f]{64}", h):
            raise ValueError(f"Invalid entry {rel}")
        if digest(path) != h:
            raise ValueError(f"Bad SHA256 in {folder.name}/{rel}")
        actual[rel] = h
    return actual


def job_check(d, files, *, require_raw=False):
    config = read(d / "manifest.json")
    if f"{d.name}/manifest.json" not in files:
        raise ValueError("Missing manifest digest")
    groups, count = {}, 0
    for item in config["groups"]:
        if item["id"] in groups or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", item["id"]):
            raise ValueError("Invalid group")
        g = d / item["id"]
        record = read(g / "spec.json")
        completion = read(g / "complete.json")
        prefix = f"{d.name}/{item['id']}/"
        if not all(
            prefix + k in files
            for k in ("spec.json", "complete.json", "result.json", "samples.jsonl")
        ):
            raise ValueError(f"Missing receipt digest in {g}")
        code = record["code"]
        signature = spec_id(dict(code=code, context=config["context"], item=item))
        if (
            record["context"] != config["context"]
            or record["item"] != item
            or signature != record["signature"]
            or signature != completion["signature"]
        ):
            raise ValueError(f"Manifest/spec mismatch {g}")
        result = read(g / "result.json")
        expected = set(result.get("artifacts", [])) | {"samples.jsonl", "result.json"}
        if (
            not result["ok"]
            or result["samples"] != item["samples"]
            or expected != set(completion["hashes"])
        ):
            raise ValueError(f"Invalid result {g}")
        for name, sha in completion["hashes"].items():
            if (
                not require_raw
                and prefix + name not in files
                and name
                in {
                    "inputs.jsonl",
                    "mp.jsonl",
                    "requests.jsonl",
                }
            ):
                continue  # optional verbose evidence, already retained in the server-side run
            if files.get(prefix + name) != sha:
                raise ValueError(f"Run digest mismatch {g}/{name}")
        rows = read_jsonl(g / "samples.jsonl")
        if (
            len(rows) != item["samples"]
            or len(set(r["id"] for r in rows)) != len(rows)
            or not all(r["ok"] for r in rows)
        ):
            raise ValueError(f"Invalid samples {g}")
        if (
            "trajectory.jsonl" in expected
            and spec_id(read_jsonl(g / "trajectory.jsonl")) != result["trajectory"]
        ):
            raise ValueError(f"Changed trajectory {g}")
        groups[item["id"]] = code
        count += len(rows)
    if all(g["argv"][:2] == ["-m", "benchmark.numerics"] for g in config["groups"]):
        from profiling.numerics import check

        check(d)
    elif all(g["argv"][:2] == ["-m", "benchmark.neighbor"] for g in config["groups"]):
        from profiling.neighbor import evaluate

        evaluate(d, Path(__file__).resolve().parents[1] / "configs")
    elif all(g["argv"][:2] == ["-m", "benchmark.dual"] for g in config["groups"]):
        from profiling.dual import evaluate

        evaluate(d)
    elif all(g["argv"][:2] == ["-m", "benchmark.edges"] for g in config["groups"]):
        from profiling.edgecheck import evaluate

        evaluate(d)
    elif all(
        "-m" in g["argv"] and g["argv"][1] in {"benchmark.gaps", "benchmark.matrix"}
        for g in config["groups"]
    ):
        compare(load_arms(d))
    return groups, count


def validate(root, require_sources=False, *, require_raw=False):
    bundles, n_files, n_samples = 0, 0, 0
    jobs, code_map = {}, {}
    for marker in sorted(root.glob("*/SHA256.json")):
        folder = marker.parent
        files = verify_bundle(folder)
        bundles += 1
        n_files += len(files)
        for manifest in sorted(folder.glob("*/manifest.json")):
            d = manifest.parent
            if d.name in jobs:
                raise ValueError("Duplicate job name")
            jobs[d.name], count = job_check(d, files, require_raw=require_raw)
            n_samples += count
        if "index.json" in files:
            for code, by_job in read(folder / "index.json").items():
                if not re.fullmatch("[0-9a-f]{64}", code) or code + ".zip" not in files:
                    raise ValueError("Missing source hash")
                verify_zip(folder / (code + ".zip"), code)
                for k, groups in by_job.items():
                    for group in groups:
                        code_map[k, group] = code
    if not jobs:
        raise ValueError("No verified data")
    if (root / "teardown").is_dir() or (root / "reconnect").is_dir():
        from ops.teardown import review_snapshots

        review_snapshots(root)
    required = {(k, g): c for k, groups in jobs.items() for g, c in groups.items()}
    if any(required.get(k) != c for k, c in code_map.items()):
        raise ValueError("Source archive differs from committed experiment")
    if require_sources and code_map != required:
        raise ValueError(f"No exact snapshot for {sorted(set(required) - set(code_map))}")
    return dict(
        bundles=bundles,
        files=n_files,
        jobs=len(jobs),
        groups=len(required),
        samples=n_samples,
        archived_groups=len(code_map),
        unique_code=len(set(required.values())),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--require-sources", action="store_true")
    ap.add_argument("--require-raw", action="store_true")
    a = ap.parse_args()
    print(validate(a.root, a.require_sources, require_raw=a.require_raw))
