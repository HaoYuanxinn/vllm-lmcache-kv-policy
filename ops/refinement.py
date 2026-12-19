"""Validate the new experiments separately from both published result inventories."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmark.frontier import CHECK, FIT, SPLITS
from ops.batch import digest, dump, read
from ops.stream_live import tree, verify
from ops.study_queue import FOLLOWUP, POLL, SUPPLEMENTS
from ops.teardown import difference, review
from policy.exact import Exact
from profiling.admission_plan import STAGES as ACTIVE
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.frontier import design
from profiling.public_plan import REPEATS, verify_rates

ROOT = Path("results/refinement/live")
CFG = Path("configs")


def release_scope(cfg):
    """The final release has a fixed roster. Never infer exclusions from missing data."""
    path = cfg / "final-scope.json"
    spec = read(path)
    deferred = {"repeat-chat", "repeat-api", "storage-tail"}
    required = [s for s in FOLLOWUP if s not in deferred and s not in SUPPLEMENTS]
    if (
        spec["schema"] != 1
        or spec["measured"] != required
        or set(spec["deferred"]) != deferred
        or not all(spec["deferred"].values())
        or spec["diagnostic"] != "transport-trial.json"
    ):
        raise ValueError("Different final study scope")
    return dict(sha256=digest(path), **spec)


def prompt_hashes(job):
    """One copy per seed. Within-seed equivalence of all arms is independently verified."""
    folder = job / "raw" / job.name
    hashes = []
    for seed in SPLITS[FIT]:
        hashes.extend(
            r["prompt_sha256"] for r in read_jsonl(folder / f"C-{seed}" / "requests.jsonl")
        )
    if len(set(hashes)) != len(hashes):
        raise ValueError("Repeated calibration prompt")
    return sorted(hashes)


def install(job, cfg):
    """Called only after rebuilding the fit in a fresh directory and verifying the receipt."""
    table = read(job / "report" / "exact.json")
    Exact(table=table)
    if not job.name.endswith("-" + FIT) or table["manifest"] != digest(cfg / (FIT + ".json")):
        raise ValueError("Unknown calibration inputs")
    frozen_write(cfg / "exact.json", table)
    frozen_write(cfg / "fit-prompts.json", prompt_hashes(job))
    frozen_write(cfg / (CHECK + ".json"), design(cfg, CHECK))


def verify_origin(root, cfg, stage, row, rows):
    """Both the GPU worker and the coordinator must be present in audited source archives."""
    original = REPEATS[stage]
    (parent,) = (r for r in rows if r["job"].endswith("-" + original))
    anchor = read(root / row["job"] / "receipt.json").get("origin", {})
    coordinator = anchor.get("coordinator")
    if (
        coordinator not in {r["code"] for r in rows}
        or row["code"] != parent["code"]
        or anchor
        != dict(
            parent=parent["job"],
            receipt=parent["receipt"],
            worker=parent["code"],
            coordinator=coordinator,
        )
    ):
        raise ValueError("Repeat does not match its original worker and receipt")
    with ZipFile(root / "sources" / (coordinator + ".zip")) as z:
        for name in (stage, original):
            if z.read(f"configs/{name}.json") != (cfg / f"{name}.json").read_bytes():
                raise ValueError("Different repeat coordinator configuration")


def verify_configs(root, cfg, rows):
    steps = {}
    for row in rows:
        job = row["job"]
        (step,) = (k for k in FOLLOWUP if job.endswith("-" + k))
        if step in steps:
            raise ValueError("A split may only occur once in the sealed evaluation")
        steps[step] = root / job
        if step in REPEATS:
            verify_origin(root, cfg, step, row, rows)
        # Validate that the recorded source shipped the same manifest, not just the same argv.
        with ZipFile(root / "sources" / (row["code"] + ".zip")) as z:
            expected = [
                REPEATS.get(step, step) + ".json",
                "model.lock.json",
                "requirements.lock.txt",
                "paths.json",
                "protocol.json",
                "confirm-protocol.json",
            ]
            if step in (FIT, CHECK) or step.startswith(("storage-", "quantum-", "link-")):
                expected.append("train.json")
            if step in (FIT, CHECK):
                expected.extend(["cost.json", "transfer-model.json", "selection.json"])
            if step.startswith(("storage-", "quantum-")):
                expected.append(FIT + ".json")
            if step == "storage-tail":
                expected.append("storage-grid.json")
            if step.startswith(("quantum-", "contention-")):
                expected.append("selection.json")
            if step.startswith("contention-"):
                expected.append("cost.json")
            if step.startswith("pulse-"):
                expected.append("delivery-cost.json")
            if step.startswith("logs-"):
                expected.append("pulse-grid.json")
            if step == CHECK:
                expected.extend(["exact.json", "fit-prompts.json", FIT + ".json"])
            if step in SUPPLEMENTS:
                expected.extend(read(cfg / (step + ".json"))["context"]["files"])
            if step == "resource-check":
                from hashlib import sha256

                context = read(cfg / "resource-check.json")["context"]
                expected.extend(["final-scope.json", "transport-trial.json"])
                expected.extend(context["files"])
                previous = z.read("benchmark/previous_mp.py").split(b"\n\n# Control only.")[0]
                if sha256(previous).hexdigest() != context["previous_mp_sha256"]:
                    raise ValueError("Historical planner does not match the control")
            if step.startswith("public-") or step in REPEATS or step in ACTIVE or step in POLL:
                expected.extend(read(cfg / (step + ".json"))["context"]["files"])
            for name in expected:
                if z.read("configs/" + name) != (cfg / name).read_bytes():
                    raise ValueError(f"Snapshot does not bind {job} to {name}")
    if CHECK in steps:
        if FIT not in steps:
            raise ValueError("Missing calibration for held-out runs")
        if read(cfg / "fit-prompts.json") != prompt_hashes(steps[FIT]) or digest(
            cfg / "exact.json"
        ) != digest(steps[FIT] / "report" / "exact.json"):
            raise ValueError("Frozen table or prompt split differs from the audited training set")
    if "storage-tail" in steps and "storage-grid" not in steps:
        raise ValueError("Missing exploratory read-depth study")
    if any(name.startswith("logs-") for name in steps) and "pulse-grid" not in steps:
        raise ValueError("Missing preceding loop observations")
    if set(steps).intersection(ACTIVE[1:]) and ACTIVE[0] not in steps:
        raise ValueError("Missing sequence-admission smoke study")
    if POLL[1] in steps:
        from profiling.poll_report import verify_parent

        if POLL[0] not in steps or "public-chat" not in steps:
            raise ValueError("Missing public input or publication observer smoke study")
        verify_parent(steps["public-chat"], steps[POLL[1]])
    verify_rates(cfg, root, steps)
    return steps


def incidents(folder):
    """Keep the failed run and the held-lookup reproducer out of successful batches."""
    from benchmark.cancel_probe import review as review_readers
    from profiling.evidence import transfers_by_request

    base = folder / "incidents"
    # A fresh reproduction need not reproduce or copy the historical failure.
    if not base.exists():
        return None
    probe = read(base / "probe.json")
    if probe["code"] != read(folder / "transport/receipt.json")["code"]:
        raise ValueError("The reproducer and timeout trial used different code")
    record = dict(files=tree(base), shared_readers=review_readers(probe))
    failed = base / "time02"
    if not failed.exists():
        return record
    info = read(failed / "failure.json")
    group = failed / info["group"]
    candidate = info["candidate"]
    rid = candidate["request_id"]
    rows = read_jsonl(group / "diagnostic.jsonl")
    (row,) = [r for r in rows if r["id"] == rid]
    path = group / "mp.jsonl"
    (found,) = [e for e in read_jsonl(path) if e.get("kind") == "result" and rid in e["req"]]
    if (
        read(failed / "status.json")["state"] != "failed"
        or info["completed_trial"]
        or not row["timeout"]
        or len(rows) != info["planned"]
        or sum(r.get("timeout", False) for r in rows) != info["timeouts"]
        or found["cells"] != candidate["hit_cells"]
        or found["job"] != candidate["job"]
        or (row["end_ns"] - found["ns"]) / 1e6 != candidate["result_to_timeout_ms"]
        or any(m["direction"] == "retrieve" for m in transfers_by_request(path).get(rid, []))
    ):
        raise ValueError("Cancellation evidence mismatch")
    return record


def inventory(root, cfg, rows, *, seal=False, final=False):
    steps = verify_configs(root, cfg, rows)
    path = root.parent / "index.json"
    record = dict(
        schema=1,
        jobs={r["job"]: digest(root / r["job"] / "verified.json") for r in rows},
        samples=sum(r["samples"] for r in rows),
        deployments=sum(r["groups"] for r in rows),
        reports=sum(len(r["reports"]) for r in rows),
    )
    # Timeout trials deliberately contain incomplete replies. Keep their denominators
    # and recovery checks separate from the regular successful batches.
    diagnostic = root.parent / "transport"
    if diagnostic.exists():
        from ops.transport import review as check_diagnostic

        record["diagnostic"] = check_diagnostic(diagnostic, cfg)
    if seal or path.exists():
        required = FOLLOWUP
        if final or (path.exists() and "scope" in read(path)):
            record["scope"] = release_scope(cfg)
            record["incidents"] = incidents(root.parent)
            # Keep the pre-registered roster and the later diagnostic separately identifiable.
            record["supplemental"] = {s: digest(cfg / (s + ".json")) for s in SUPPLEMENTS}
            required = [*record["scope"]["measured"], *record["supplemental"]]
            if "diagnostic" not in record:
                raise ValueError("Missing independent timeout diagnostic")
        if set(steps) != set(required):
            raise ValueError("Incomplete follow-up inventory")
        exit_file, reconnect_file = (root.parent / name for name in ("exit.json", "reconnect.json"))
        before, after = read(exit_file), read(reconnect_file)
        for entry in (before, after):
            status = review(root, entry, pattern="*/raw/*/manifest.json")
            if status["groups"] != record["deployments"]:
                raise ValueError("Different reviewed groups")
        record.update(
            exit=digest(exit_file),
            reconnect=digest(reconnect_file),
            comparison=difference(before, after),
            analysis=analysis(steps, root.parent, cfg, install=seal and not path.exists()),
        )
        if seal and not path.exists():
            dump(path, record)
        if read(path) != record:
            raise ValueError("Sealed inventory changed")
    return record


def analysis(steps, folder, cfg, *, install=False):
    from profiling.support import render

    target = folder / "analysis"
    with TemporaryDirectory(dir=folder) as scratch:
        out = Path(scratch)
        render(steps, cfg, folder.parent, out)
        files = tree(out)
        if install:
            for name in files:
                path = target / name
                if not path.exists():
                    path.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(out / name, path)
        if tree(target) != files:
            raise ValueError("Changed supplemental analysis")
        return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", type=Path, default=ROOT, help="Follow-up receipts and raw data")
    p.add_argument(
        "--freeze", action="store_true", help="Create missing validated reports and indexes"
    )
    p.add_argument(
        "--install", action="store_true", help="Freeze the measured fit before independent testing"
    )
    p.add_argument("--job", help="Check just one job without checking the entire inventory")
    seal = p.add_mutually_exclusive_group()
    seal.add_argument(
        "--seal", action="store_true", help="Require every study including optional repeats"
    )
    seal.add_argument(
        "--seal-final", action="store_true", help="Pin precisely the declared final release"
    )
    args = p.parse_args()
    if args.job and (args.seal or args.seal_final or args.install):
        p.error("Installing or sealing requires all jobs")
    rows = verify(args.live, CFG, Path("scratch"), freeze=args.freeze, only_job=args.job)
    if args.job:
        print(rows[0]["job"], rows[0]["groups"], rows[0]["samples"], len(rows[0]["reports"]))
        return
    record = inventory(
        args.live, CFG, rows, seal=args.seal or args.seal_final, final=args.seal_final
    )
    if args.install:
        fits = [args.live / r["job"] for r in rows if r["job"].endswith("-" + FIT)]
        if len(fits) != 1:
            raise ValueError("Install exactly one verified calibration")
        install(fits[0], CFG)
    print({k: v for k, v in record.items() if k not in {"jobs", "analysis"}})
    if "analysis" in record:
        print("Rebuilt", len(record["analysis"]), "supplemental files.")
    if not (args.live.parent / "index.json").exists():
        print("Unsealed partial verification.")


if __name__ == "__main__":
    main()
