"""Run a finite, frozen set of independent workloads inside a server-side terminal."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from ops.batch import build_id, digest, dump, now, read, spec_id
from ops.doctor import validate_workdir
from profiling.admission_plan import STAGES as ACTIVE
from profiling.poll_plan import STAGES as POLL
from profiling.public_plan import REPEATS
from profiling.study import inspect

STREAM = ("decode-smoke", "decode-grid", "inflight", "branches", "budget-trial", "shared-check")
SUPPLEMENTS = ("budget-sweep", "prefill-cap")
FOLLOWUP = (
    "gap-fit",
    "gap-check",
    "delivery-smoke",
    "delivery-cost",
    "quantum-smoke",
    "quantum-grid",
    "public-capacity",
    "public-pilot",
    "public-chat",
    "public-api",
    "link-smoke",
    "link-grid",
    "storage-smoke",
    "storage-grid",
    "storage-tail",
    "pulse-smoke",
    "pulse-grid",
    "contention-smoke",
    "contention-grid",
    "logs-smoke",
    "logs-grid",
    "logs-check",
    "resource-check",
    *REPEATS,
    *ACTIVE,
    *POLL,
    *SUPPLEMENTS,
)
REPLAY = (*STREAM, *FOLLOWUP)
VALID = ("main80", "main50", "main95", "extras", "auto80", "feedback", "dispatch", *REPLAY)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,26}")


def guard(name, steps):
    if not NAME.fullmatch(name) or not steps or len(set(steps)) != len(steps):
        raise ValueError("Choose a study name and distinct steps")
    if not set(steps).issubset(VALID):
        raise ValueError("Unknown step")
    for first, second in (
        ("decode-smoke", "decode-grid"),
        ("quantum-smoke", "quantum-grid"),
        ("link-smoke", "link-grid"),
        ("storage-smoke", "storage-grid"),
        ("pulse-smoke", "pulse-grid"),
        ("contention-smoke", "contention-grid"),
        ("logs-smoke", "logs-grid"),
        ("logs-smoke", "logs-check"),
        ("active-smoke", "active-chat"),
        ("active-smoke", "active-api"),
        ("poll-smoke", "poll-clock"),
        ("delivery-smoke", "delivery-cost"),
    ):
        if first in steps and second in steps and steps.index(first) > steps.index(second):
            raise ValueError("Run the smoke check before the full grid")


def extension(step):
    if step in ("resource-check", *SUPPLEMENTS):
        from profiling import resource_trial

        return resource_trial
    if step in POLL:
        from profiling import poll_report

        return poll_report
    if step in ACTIVE:
        from profiling import admission

        return admission
    if step in ("logs-smoke", "logs-grid", "logs-check"):
        from profiling import log_study

        return log_study
    if step in ("contention-smoke", "contention-grid"):
        from profiling import contention

        return contention
    if step in ("pulse-smoke", "pulse-grid"):
        from profiling import pulse_report

        return pulse_report
    if step in ("storage-smoke", "storage-grid", "storage-tail"):
        from profiling import depth

        return depth
    if step in ("link-smoke", "link-grid"):
        from profiling import link_report

        return link_report
    if step in ("public-capacity", "public-pilot", "public-chat", "public-api", *REPEATS):
        from profiling import public_trace

        return public_trace
    if step in ("quantum-smoke", "quantum-grid"):
        from profiling import quanta

        return quanta
    if step in ("gap-fit", "gap-check"):
        from profiling import frontier

        return frontier
    if step in ("delivery-smoke", "delivery-cost"):
        from profiling import emissions

        return emissions
    raise ValueError("Unknown follow-up")


def stream_plan(step, cfg):
    if step in FOLLOWUP:
        return extension(step).design(cfg, step)
    if step in ("decode-smoke", "decode-grid"):
        from profiling.probe_report import manifest

        return manifest(step.removeprefix("decode-"))
    if step == "inflight":
        from benchmark.inflight import design

        return design(2)
    if step == "branches":
        from profiling.branches import design

        return design(cfg)
    if step == "budget-trial":
        from profiling.budget_trial import design

        return design(cfg)
    if step == "shared-check":
        from profiling.shared_check import design

        return design(cfg)
    raise ValueError("Not a stream experiment")


def check_stream(step, directory, cfg, report):
    """Rebuild from committed raw artifacts before advancing the server-side queue."""
    from profiling.probe_report import verified_folders

    plan = stream_plan(step, cfg)
    if read(directory / "manifest.json") != plan:
        raise ValueError("Unexpected stream manifest")
    if read(cfg / (step + ".json")) != plan:
        raise ValueError("Different frozen configuration")
    samples = sum(g["samples"] for g in plan["groups"])
    if step in FOLLOWUP:
        extension(step).analyze(directory, cfg, report, step)
        proof = {p.name: digest(p) for p in sorted(report.iterdir()) if p.is_file()}
    elif step.startswith("decode-"):
        from profiling.probe_report import evaluate

        proof = evaluate(directory, cfg, report)
        if step == "decode-smoke" and proof["usable_pairs"] != proof["paired_trials"]:
            raise ValueError("Incomplete smoke windows. Review retained pairs before the grid.")
    elif step in ("branches", "budget-trial", "shared-check"):
        if step == "branches":
            from profiling.branches import analyze
        elif step == "shared-check":
            from profiling.shared_check import analyze
        else:
            from profiling.budget_trial import analyze

        analyze(directory, cfg, report)
        proof = {p.name: digest(p) for p in sorted(report.glob("*.csv"))}
    else:
        from benchmark.inflight import reconstruct, summary
        from profiling.evidence import read_jsonl
        from profiling.verify import compare, load_arms

        proof = dict(identity=compare(load_arms(directory)), timing={})
        for item, work, _ in verified_folders(directory, plan):
            arm = item["id"]
            raw = reconstruct(work, arm, plan["context"]["repeats"])
            if (
                raw != read_jsonl(work / "samples.jsonl")
                or summary(raw) != read(work / "result.json")["timing"]
            ):
                raise ValueError(f"Unverified cancellation evidence for {arm}")
            proof["timing"][arm] = summary(raw)
    return samples, proof


def original_worker(root, code, origin, stage, coordinator):
    """A post-hoc repeat uses a new manifest but executes the sealed primary worker."""
    if not NAME.fullmatch(origin):
        raise ValueError("Set KVLAB_REPEAT_OF to the original public series name")
    step = REPEATS[stage]
    job = f"{origin}-{step}"
    series = root / "series" / origin
    plan = read(series / "plan.json")
    version = plan["code"]
    if (
        not re.fullmatch("[0-9a-f]{64}", version)
        or plan["name"] != origin
        or step not in plan["steps"]
    ):
        raise ValueError("Different original public series")
    worker = code
    if version != coordinator:
        locations = (root / "src" / version, root / "src" / version[:12])
        (worker,) = (p for p in locations if p.is_dir() and not p.is_symlink())
    path = series / (step + ".json")
    receipt = read(path)
    batch = root / "runs" / job
    original = read(code / "configs" / (step + ".json"))
    if (
        build_id(worker) != version
        or receipt["job"] != job
        or read(batch / "manifest.json") != original
        or read(worker / "configs" / (step + ".json")) != original
        or read(batch / "status.json")["state"] != "complete"
    ):
        raise ValueError("Different original worker or unfinished public stage")
    stamps = {}
    for item in original["groups"]:
        file = batch / item["id"] / "complete.json"
        if read(file)["signature"] != spec_id(
            dict(code=version, context=original["context"], item=item)
        ):
            raise ValueError("Different original deployment signature")
        stamps[item["id"]] = digest(file)
    if spec_id(stamps) != receipt["receipts"]:
        raise ValueError("Original public deployment receipts changed")
    return worker, dict(parent=job, receipt=digest(path), worker=version, coordinator=coordinator)


def launch(root, name, steps):
    """No remote service manager. A tmux session owns exactly this finite invocation."""
    from ops.handoff import acquire

    guard(name, steps)
    validate_workdir(root, 65)
    code = Path(__file__).resolve().parents[1]
    cfg = code / "configs"
    model = Path(os.environ["MODEL_DIR"])
    if digest(model / "snapshot.lock.json") != digest(cfg / "model.lock.json"):
        raise ValueError("Model manifest mismatch")
    plan = read(cfg / "protocol.json")
    folder = root / "series" / name
    folder.mkdir(exist_ok=True, parents=True)
    marker = dict(
        name=name, steps=steps, code=build_id(code), protocol=digest(cfg / "protocol.json")
    )
    origin = os.getenv("KVLAB_REPEAT_OF", "")
    if any(step in REPEATS for step in steps):
        if not NAME.fullmatch(origin) or origin == name:
            raise ValueError("Set KVLAB_REPEAT_OF to a different original public series")
        marker["repeat_of"] = origin
    diagnostic = os.getenv("KVLAB_FINAL_DIAG", "")
    if diagnostic:
        if not NAME.fullmatch(diagnostic):
            raise ValueError("Invalid final diagnostic name")
        marker["diagnostic"] = diagnostic
    lockfile = root / "series" / "gpu0.lock"
    with lockfile.open("a") as lock:
        acquire(root, lock, marker, os.getenv("KVLAB_AFTER", ""), guard)
        try:
            validate_workdir(root, 65)
            if digest(model / "snapshot.lock.json") != digest(cfg / "model.lock.json"):
                raise ValueError("Model changed while waiting")
            if diagnostic and any(
                (root / "export" / (diagnostic + ext)).exists()
                for ext in (".json", ".tar.gz", ".pending")
            ):
                raise ValueError("Diagnostic name already in use")
            workers = {}
            for step in steps:
                if step in REPEATS:
                    workers[step], anchor = original_worker(
                        root, code, origin, step, marker["code"]
                    )
                    marker.setdefault("origins", {})[step] = anchor
            if (folder / "plan.json").exists() and read(folder / "plan.json") != marker:
                raise ValueError("Resume with the original snapshot and exact list of steps")
            dump(folder / "plan.json", marker)
        except BaseException as exc:
            if not (folder / "plan.json").exists():
                dump(folder / "status.json", dict(state="blocked", at=now(), error=repr(exc)))
            raise
        for step in steps:
            job = f"{name}-{step}"
            d = root / "runs" / job
            d.mkdir(parents=True, exist_ok=True)
            try:
                if build_id(code) != marker["code"]:
                    raise ValueError("Source snapshot changed during the series")
                manifest = cfg / (step + ".json")
                if step in REPLAY:
                    if read(manifest) != stream_plan(step, cfg):
                        raise ValueError("Manifest differs from the frozen stream design")
                elif read(manifest)["context"]["protocol"] != marker["protocol"]:
                    raise ValueError("Protocol digest differs from the frozen test")
                dump(folder / "status.json", dict(state="running", job=job, started=now()))
                print(now(), "running", job, flush=True)
                previous = d / "runner.exit"
                if previous.exists():
                    previous.replace(d / f"runner-{previous.stat().st_mtime_ns}.exit")
                worker = workers.get(step, code)
                extra = {}
                env = dict(os.environ, KVLAB_PAIR_GUARD="1")
                for key in ("KVLAB_REPEAT_OF", "KVLAB_AFTER", "KVLAB_FINAL_DIAG"):
                    env.pop(key, None)
                if step in workers:
                    env.pop("PYTHONPATH", None)
                    extra["origin"] = marker["origins"][step]
                    if build_id(worker) != extra["origin"]["worker"]:
                        raise ValueError("Original worker changed before the repeat")
                with (d / "runner.log").open("a", encoding="utf-8") as log:
                    ret = subprocess.run(
                        [sys.executable, "-u", "-m", "ops.batch", str(manifest), "--out", str(d)],
                        cwd=worker,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                (d / "runner.exit").write_text(str(ret.returncode) + "\n")
                ret.check_returncode()
                if step in workers and build_id(worker) != extra["origin"]["worker"]:
                    raise ValueError("Original worker changed during the repeat")
                if step in REPLAY:
                    load = None
                    samples, proof = check_stream(step, d, cfg, folder / "analysis" / step)
                elif step == "feedback":
                    from profiling.feedback import inspect as inspect_feedback

                    arms, proof = inspect_feedback(d, cfg)
                    load = 80
                elif step == "dispatch":
                    from profiling.dispatch import inspect as inspect_dispatch

                    arms, proof = inspect_dispatch(d, cfg)
                    load = 80
                else:
                    load, arms, proof = inspect(
                        d, plan, cfg, extra=step == "extras", automatic=step == "auto80"
                    )
                if step not in REPLAY:
                    samples = sum(len(o.rows) for records in arms.values() for o in records)
                    del arms
                if build_id(code) != marker["code"]:
                    raise ValueError("Source snapshot changed during the run")
                (root / "export").mkdir(exist_ok=True)
                path = root / "export" / ("kv-" + job + ".tar.gz")
                verified = folder / (step + ".json")
                stamp = spec_id(
                    {
                        item["id"]: digest(d / item["id"] / "complete.json")
                        for item in read(manifest)["groups"]
                    }
                )
                if not (
                    verified.exists()
                    and read(verified).get("receipts") == stamp
                    and path.is_file()
                    and digest(path) == read(verified)["sha256"]
                ):
                    tmp = path.with_name(f"{job}-{os.getpid()}.tmp")
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ops.bundle",
                            "--root",
                            str(root),
                            "--out",
                            str(tmp),
                            # All replay imports require every artifact in complete.json.
                            # New entry points must not silently inherit compact export.
                            *(["--verbose"] if step in REPLAY else []),
                            job,
                        ],
                        check=True,
                        cwd=code,
                    )
                    if path.exists():
                        path.replace(path.with_name(f"{job}-{path.stat().st_mtime_ns}.tar.gz"))
                    tmp.replace(path)
                dump(
                    verified,
                    dict(
                        job=job,
                        load=load,
                        samples=samples,
                        proof=proof,
                        receipts=stamp,
                        sha256=digest(path),
                        completed=now(),
                        **extra,
                    ),
                )
                print(now(), "verified", job, samples, flush=True)
            except BaseException as exc:
                dump(
                    folder / "status.json",
                    dict(state="failed", job=job, updated=now(), error=repr(exc)),
                )
                raise
        dump(folder / "status.json", dict(state="complete", steps=steps, completed=now()))
        print(now(), "finished", name, flush=True)
    if diagnostic:
        if build_id(code) != marker["code"]:
            raise ValueError("Source changed before final diagnostic")
        # The diagnostic deliberately uses its own lock, state and denominator.
        print(now(), "separate diagnostic", diagnostic, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "ops.transport", "run", diagnostic], cwd=code, check=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("steps", nargs="+", choices=VALID)
    a = p.parse_args()
    launch(Path(os.environ["KVLAB_ROOT"]).resolve(), a.name, a.steps)
