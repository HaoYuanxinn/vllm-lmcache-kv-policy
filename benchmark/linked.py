"""Run one private Nsight measurement and retain a minimal offline rejoinable projection."""

import argparse
import json
import os
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from benchmark.decode_probe import design
from ops.batch import dump, read
from profiling import batch_gpu, capture, diag_export
from profiling.step_trace import correlate

FLAGS = [
    "--scheduler-cls",
    "profiling.step_trace.DiagnosticScheduler",
    "--worker-cls",
    "profiling.marked_worker.Marked",
]
FILES = sorted(
    diag_export.CORE
    | diag_export.STEPS
    | diag_export.CLOCK
    | {diag_export.GPU, "batches.jsonl", "links.json", "observer.json", "ready.json"}
)


def project(source, out):
    """Leave database, service configuration, raw report and unrelated processes on the host."""
    clean = out / "portable"
    diag_export.stage(source, clean)
    for p in clean.iterdir():
        shutil.copyfile(p, out / p.name)
    for name in ("batches.jsonl", "ready.json", "vllm.log"):
        shutil.copyfile(source / name, out / name)
    plan = read(source / "plan.json")
    launch = read(source / "diagnostic_launch.json")["actual_vllm"]
    if (
        not plan.get("batches")
        or not plan["steps"]
        or not plan["nsys"]
        or launch != [*read(source / "stack.json")["vllm"], *FLAGS]
    ):
        raise ValueError("Expected both observer classes and Nsight")
    dump(out / "observer.json", dict(nsys=plan["nsys"], args=FLAGS))
    uri = (source / "trace.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        trace = batch_gpu.extract(db)
    with (out / "links.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(trace, f, separators=(",", ":"))
        f.write("\n")


def reconstruct(out):
    meta = read(out / "observer.json")
    if meta["args"] != FLAGS or not meta["nsys"]:
        raise ValueError("Wrong measurement setup")
    sample = capture.diagnostic_sample(out)
    if sample != read(out / "diagnostic.json"):
        raise ValueError("Request evidence changed")
    mapping = diag_export.gpu_alignment(out, sample)
    if correlate(out / "steps.jsonl", sample, mapping) != read(out / "step_alignment.json"):
        raise ValueError("Incorrect scheduler mapping")
    trace = read(out / "links.json")
    # Compare both independent SQLite projections on their common time window.
    begin, end = mapping["overlap_window_ns"]
    linked = Counter((a, b) for _, _, a, b, _, _ in trace["kernels"] if a < end and b > begin)
    visible = Counter(
        tuple(v) for v in read(out / diag_export.GPU)["kernels"]["CUPTI_ACTIVITY_KIND_KERNEL"]
    )
    if not linked or linked - visible:
        raise ValueError("Linked kernels missing from independent interval projection")
    result, steps = batch_gpu.analyze(out, sample, mapping, trace)
    return dict(id=sample["id"], ok=True, doc=sample["doc"], **result), steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("C", "D"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--blocks", choices=(4, 16), type=int, required=True)
    p.add_argument("--budget", choices=(512, 2048), type=int, required=True)
    args = p.parse_args()
    out = Path(os.environ["KVLAB_ATTEMPT"]).resolve(strict=True)
    root = Path(os.environ["KVLAB_ROOT"]).resolve(strict=True)
    if not out.is_relative_to(root / "runs") or not out.name.startswith("attempt-"):
        raise ValueError("Expected a private benchmark directory")
    out.chmod(0o700)
    source = out / "private"
    d = design(args.arm, args.seed, args.budget, [args.blocks], [1], 1, 0)
    capture.launch(source, d, 0, steps=True, batches=True)
    project(source, out)
    sample, _ = reconstruct(out)
    with (out / "samples.jsonl").open("x", encoding="utf8") as f:
        f.write(json.dumps(sample) + "\n")
    dump(out / "result.json", dict(ok=True, samples=1, artifacts=FILES))


if __name__ == "__main__":
    main()
