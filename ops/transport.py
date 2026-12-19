"""Run, receive and recheck the explicit timeout diagnostic, outside regular success batches."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ops.audit import verify_bundle
from ops.batch import build_id, digest, dump, now, read, stop_children
from ops.doctor import validate_workdir
from ops.provenance import verify_zip
from ops.receive import unpack
from ops.stream_live import tree
from ops.study_queue import NAME
from ops.teardown import idle_snapshot, log_evidence
from profiling.transport import FILES, analyze, design, inspect
from profiling.transport import NAME as PLAN

ROOT = Path("results/refinement/transport")
CFG = Path("configs")


def group_args(plan, g):
    return [
        "-m",
        "benchmark.stress",
        "--arm",
        g["arm"],
        "--seed",
        str(g["seed"]),
        "--count",
        str(plan["n"]),
        "--rate",
        str(plan["rate"]),
        "--timeout",
        str(g["timeout_s"]),
        "--profile",
        plan["profile"],
        "--batch-tokens",
        str(plan["batch_tokens"]),
        "--l1-gib",
        str(plan["l1_gib"]),
    ]


def expected(name, code, plan):
    if not NAME.fullmatch(name):
        raise ValueError("Choose a short diagnostic name")
    return dict(
        name=name, code=code, design=plan, groups=[{"id": g["name"]} for g in plan["groups"]]
    )


def verify_group(folder, group, code, plan):
    info = read(folder / "spec.json")
    if (
        info["code"] != code
        or info["args"] != group_args(plan, group)
        or info["files"] != {n: digest(folder / n) for n in FILES}
        or info["returncode"] != 0
        or read(folder / "ready.json")["pids"].keys() != {"mp", "vllm"}
    ):
        raise ValueError("Invalid diagnostic provenance")


def execute(base, code, plan, g):
    folder = base / g["name"]
    if not folder.exists():
        print(now(), g["name"], flush=True)
        args = group_args(plan, g)
        with (base / (g["name"] + ".log")).open("xb") as log:
            work = subprocess.Popen(
                [sys.executable, "-u", *args, "--out", str(folder)],
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            try:
                if work.wait(timeout=1500):
                    raise RuntimeError(f"Diagnostic worker failed in {folder}")
            finally:
                if work.poll() is None:
                    stop_children(work)
        dump(
            folder / "spec.json",
            dict(
                code=code,
                args=args,
                returncode=work.returncode,
                files={n: digest(folder / n) for n in FILES},
                end=now(),
                api_exit=log_evidence(folder / "vllm.log"),
            ),
        )
    verify_group(folder, g, code, plan)
    data = inspect(folder, g, CFG)
    print(g["name"], data["summary"]["failures"], "failed requests", flush=True)


def run(name):
    import fcntl

    root = Path(os.environ["KVLAB_ROOT"]).resolve()
    validate_workdir(root, 65)
    plan = design(CFG)
    code = build_id(Path.cwd())
    manifest = expected(name, code, plan)
    if read(CFG / PLAN) != plan or digest(
        Path(os.environ["MODEL_DIR"]) / "snapshot.lock.json"
    ) != digest(CFG / "model.lock.json"):
        raise ValueError("Expected the frozen study and pinned model")
    base = root / "diag" / name
    archive = root / "export" / (name + ".tar.gz")
    receipt = archive.with_name(name + ".json")
    (root / "series").mkdir(exist_ok=True)
    with (root / "series/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if archive.exists() or receipt.exists():
            raise ValueError("Use a new diagnostic name")
        if base.exists():
            if read(base / "manifest.json") != manifest:
                raise ValueError("Different diagnostic")
        else:
            base.mkdir(mode=0o700, parents=True)
            dump(base / "manifest.json", manifest)
        try:
            for g in plan["groups"]:
                if build_id(Path.cwd()) != code:
                    raise ValueError("Source changed")
                dump(base / "status.json", dict(state="running", group=g["name"], at=now()))
                execute(base, code, plan, g)
            rows = analyze(base, CFG, base / "report")
            names = [
                "manifest.json",
                *[g["name"] + "/" + n for g in plan["groups"] for n in (*FILES, "spec.json")],
            ]
            dump(base / "SHA256.json", {name + "/" + n: digest(base / n) for n in names})
            tmp = archive.with_name(name + ".pending")
            with tarfile.open(tmp, "x:gz") as out:
                out.add(base / "SHA256.json", arcname="SHA256.json")
                for n in names:
                    out.add(base / n, arcname=name + "/" + n, recursive=False)
            tmp.rename(archive)
            stamp = dict(
                job=name,
                code=code,
                diagnostic_only=True,
                sha256=digest(archive),
                evidence=digest(base / "SHA256.json"),
                proof=tree(base / "report"),
                system=idle_snapshot(),
            )
            dump(receipt, stamp)
            dump(base / "status.json", dict(state="complete", groups=len(rows), at=now()))
            print(now(), digest(archive), archive, flush=True)
        except BaseException as err:
            dump(base / "status.json", dict(state="failed", error=type(err).__name__, at=now()))
            raise


def review(folder=ROOT, cfg=CFG):
    stamp = read(folder / "receipt.json")
    name, code = stamp["job"], stamp["code"]
    plan = design(cfg)
    base = folder / "raw" / name
    spec = expected(name, code, plan)
    if (
        not stamp["diagnostic_only"]
        or read(base / "manifest.json") != spec
        or digest(folder / "raw/SHA256.json") != stamp["evidence"]
    ):
        raise ValueError("Diagnostic scope changed")
    source = folder / "snapshot.zip"
    verify_zip(source, code)
    with ZipFile(source) as z:
        for f in (PLAN, "model.lock.json", "confirm-protocol.json", "requirements.lock.txt"):
            if z.read("configs/" + f) != (cfg / f).read_bytes():
                raise ValueError("Diagnostic inputs differ from the deployed source")
    hashes = verify_bundle(folder / "raw")
    files = {f"{name}/{g['name']}/{n}" for g in plan["groups"] for n in (*FILES, "spec.json")}
    if set(hashes) != files | {name + "/manifest.json"} or tree(folder / "raw") != {
        **hashes,
        "SHA256.json": stamp["evidence"],
    }:
        raise ValueError("Unexpected diagnostic data")
    for g in plan["groups"]:
        verify_group(base / g["name"], g, code, plan)
    with TemporaryDirectory(dir=folder.parent) as temp:
        rows = analyze(base, cfg, Path(temp))
        if tree(Path(temp)) != stamp["proof"] or tree(folder / "report") != stamp["proof"]:
            raise ValueError("Different diagnostic report")
    return dict(
        groups=len(rows),
        planned=sum(x["planned"] for x in rows),
        errors=sum(x["failures"] for x in rows),
        timeouts=sum(x["timeouts"] for x in rows),
        evidence=stamp["evidence"],
        receipt=digest(folder / "receipt.json"),
        source=digest(source),
    )


def receive(archive, receipt, source, dest=ROOT):
    stamp = read(receipt)
    if digest(archive) != stamp["sha256"] or not NAME.fullmatch(stamp["job"]):
        raise ValueError("Diagnostic transfer mismatch")
    if dest.exists():
        prior = review(dest)
        if prior["receipt"] != digest(receipt) or prior["source"] != digest(source):
            raise ValueError("Keep existing diagnostic")
        return prior
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest.parent / "index.json").exists():
        raise ValueError("Sealed study")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        code = unpack(archive, folder / "raw", stamp["job"])
        if code != stamp["code"]:
            raise ValueError("Different diagnostic source")
        shutil.copyfile(source, folder / "snapshot.zip")
        shutil.copyfile(receipt, folder / "receipt.json")
        analyze(folder / "raw" / stamp["job"], CFG, folder / "report")
        result = review(folder)
        folder.rename(dest)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    submit = sub.add_parser("run")
    submit.add_argument("name")
    take = sub.add_parser("receive")
    for f in ("archive", "receipt", "source"):
        take.add_argument(f, type=Path)
    sub.add_parser("review")
    a = parser.parse_args()
    if a.operation == "run":
        run(a.name)
    elif a.operation == "receive":
        print(receive(a.archive, a.receipt, a.source))
    else:
        print(review())
