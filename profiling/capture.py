"""Optional, private Nsight Systems diagnostic for one controlled decode probe.

Print a plan by default. With --run, profile only the single replay (including KV
priming) on an idle Linux GPU. Keep the report, SQLite and raw traces private.
This is a clock alignment aid. It cannot label scheduler membership or causality.
"""

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import decode_probe
from benchmark.prompts import Corpus
from ops.batch import dump, read, stop_children
from ops.doctor import validate_workdir
from ops.stack import Stack
from profiling.evidence import read_jsonl, request_id
from profiling.step_trace import correlate

DOMAIN = "kvlab"
WINDOW = "single_replay"
SLACK_NS = 100_000  # allowance at each marker for clock conversion and rounding
OPTIONS = (
    "--trace=cuda,nvtx",
    "--sample=none",
    "--cpuctxsw=none",
    "--capture-range=nvtx",
    f"--nvtx-capture={WINDOW}@{DOMAIN}",
    "--capture-range-end=stop",
    "--kill=none",
    "--cuda-graph-trace=node",
    "--export=sqlite",
)


def command(nsys, out):
    driver = [nsys, "profile", *OPTIONS, f"--output={out / 'trace'}"] if nsys else []
    return [
        *driver,
        sys.executable,
        "-m",
        "profiling.capture",
        "--worker",
        "--run",
        "--out",
        str(out),
    ]


def check_tools(nsys, gpu):
    """Reject known incompatibilities before starting services. Never install tools."""

    def query(*args):
        return subprocess.run(
            args, check=True, capture_output=True, text=True, timeout=20
        ).stdout.strip()

    version = None
    if nsys:
        version = query(nsys, "--version")
        help_text = query(nsys, "profile", "--help")
        missing = [opt for opt in OPTIONS if opt.partition("=")[0] not in help_text]
        if missing:
            raise RuntimeError(f"Missing nsys profile options: {missing}")
        import nvtx

        if not all(callable(getattr(nvtx, f, None)) for f in ("mark", "annotate")):
            raise RuntimeError("Expected the Python nvtx bindings with mark and annotate")
    active = query("nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader")
    if active:
        raise RuntimeError("GPU busy or process visibility ambiguous; diagnostic not started")
    return version


async def record(nvtx, task):
    """Bracket NVTX calls in the replay process. No file I/O between marker clocks."""
    markers = []

    def mark():
        label = f"kvlab_clock_{len(markers):04d}"
        before = time.monotonic_ns()
        nvtx.mark(message=label, domain=DOMAIN)
        after = time.monotonic_ns()
        markers.append(dict(label=label, before_ns=before, after_ns=after))

    async def periodic():
        while True:
            await asyncio.sleep(0.5)
            mark()

    with nvtx.annotate(message=WINDOW, domain=DOMAIN):
        mark()
        async with asyncio.timeout(120), asyncio.TaskGroup() as group:
            ticks = group.create_task(periodic())
            await task()
            ticks.cancel()
        mark()
    return markers


class StepStack(Stack):
    """Only the private API worker loads this hook. Leave all ordinary launches unchanged."""

    def _launch(self, tag, args, env):
        if tag == "vllm":
            args = [*args, "--scheduler-cls", "profiling.step_trace.DiagnosticScheduler"]
            if read(self.out / "plan.json").get("batches"):
                args.extend(["--worker-cls", "profiling.marked_worker.Marked"])
            paths = [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]
            env = dict(env, PYTHONPATH=os.pathsep.join(p for p in paths if p))
            dump(self.out / "diagnostic_launch.json", dict(actual_vllm=args))
        return super()._launch(tag, args, env)


def diagnostic_sample(out):
    """Reconcile the sole competitor with the whole coupled engine counter."""
    [sample] = decode_probe.reconstruct(out)
    _, observer, target = read_jsonl(out / "requests.jsonl")
    if sample["observers"] != 1 or sample["id"] != target["id"]:
        raise ValueError("Expected a single paired observer")
    # A 128-token observer is shorter than one LMCache chunk. The reconstruction
    # checked zero local cache hits and the exact external load for the target.
    expected = target["engine"]["local_compute"] - observer["prompt_n"]
    if expected != target["prompt_n"] - target["engine"]["external_kv_transfer"]:
        raise ValueError("Target prompt accounting mismatch")
    return dict(sample, expected_local_tokens=expected)


def worker(out):
    # This process is launched under nsys. Do not submit it to the normal batch runner.
    if os.environ.get("KVLAB_PRIVATE_CAPTURE") != str(out) or out.stat().st_mode & 0o077:
        raise RuntimeError("Use the private capture launcher")
    cfg = read(out / "plan.json")
    model = Path(os.environ["MODEL_DIR"])
    d = cfg["design"]
    cases = decode_probe.trials(d)
    if len(cases) != 1 or cases[0]["observers"] != 1:
        raise ValueError("Require one diagnostic case with one observer")
    dump(out / "design.json", d)
    dump(out / "capture.json", [request_id(cases[0]["doc"], "prime")])
    corpus = Corpus.from_dir(model)
    stack_type = StepStack if cfg.get("steps") else Stack
    with stack_type(decode_probe.setup(d, cfg["gpu"]), out, model) as stack:
        stack.start()
        if cfg["nsys"]:
            import nvtx

            marks = asyncio.run(record(nvtx, lambda: decode_probe.replay(stack, corpus, cases)))
            dump(out / "anchors.json", marks)
        else:
            asyncio.run(decode_probe.replay(stack, corpus, cases))
        stack.check()
    dump(out / "diagnostic.json", diagnostic_sample(out))


def mark_times(db):
    """Handle inline and interned NVTX strings in known SQLite export schemas."""
    columns = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    if "start" not in columns or not columns.intersection(("text", "textId")):
        raise ValueError("Missing NVTX timestamps or unsupported Nsight SQLite schema")
    label = "n.text"
    join = ""
    if "textId" in columns and db.execute("PRAGMA table_info(StringIds)").fetchone():
        join = " LEFT JOIN StringIds s ON n.textId = s.id"
        label = "COALESCE(NULLIF(n.text, ''), s.value)" if "text" in columns else "s.value"
    elif "text" not in columns:
        raise ValueError("Missing StringIds table")
    found = {}
    for when, name in db.execute(f"SELECT n.start, {label} FROM NVTX_EVENTS n{join}"):
        if isinstance(name, str) and name.startswith("kvlab_clock_"):
            if name in found or type(when) is not int:
                raise ValueError("Repeated or invalid NVTX marker")
            found[name] = when
    return found


def align(db, marks, sample):
    """Intersect marker intervals under a constant clock offset model."""
    stamps = mark_times(db)
    if len(marks) < 3 or len(stamps) != len(marks):
        raise ValueError("Need start, interior and end markers, with no drops")
    bounds = []
    previous = None
    for i, m in enumerate(marks):
        label = f"kvlab_clock_{i:04d}"
        left, right = m["before_ns"], m["after_ns"]
        if m["label"] != label or label not in stamps or left > right:
            raise ValueError("Inconsistent NVTX marker sequence")
        stamp = stamps[label]
        if previous and (previous[0] >= left or previous[1] >= stamp):
            raise ValueError("Non-monotone NVTX anchors")
        bounds.append((stamp - right - SLACK_NS, stamp - left + SLACK_NS))
        previous = right, stamp
    low, high = max(x[0] for x in bounds), min(x[1] for x in bounds)
    if low > high or high - low > 1_000_000:
        raise ValueError("Unstable clock offset or overly wide marker uncertainty")

    [observer] = sample["probes"]
    times = {
        "trigger": sample["trigger_ns"],
        "target_sent": sample["sent_ns"],
        "first_plan": sample["first_plan"]["ns"],
        "target_first": sample["first_ns"],
    }
    if observer["status"] == "observed":
        times["post_peak_end"] = observer["peak_end_ns"]
        times["post_peak_start"] = observer["peak_end_ns"] - round(observer["post_peak_ms"] * 1e6)
    if not all(marks[0]["after_ns"] <= t <= marks[-1]["before_ns"] for t in times.values()):
        raise ValueError("Event outside calibrated capture bounds")
    start = times["trigger"] + low
    end = max(times.values()) + high
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kernels, peak = {}, {}
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"):
        if table in tables:
            kernels[table] = db.execute(
                f"SELECT COUNT(*) FROM {table} WHERE start < ? AND end > ?", (end, start)
            ).fetchone()[0]
            if "post_peak_start" in times:
                # Count possible vs certain temporal overlap under the entire
                # admissible clock offset range. Neither identifies a request.
                a, b = times["post_peak_start"], times["post_peak_end"]
                peak[table] = {
                    label: db.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE start < ? AND end > ?",
                        (b + right, a + left),
                    ).fetchone()[0]
                    for label, left, right in (("possible", low, high), ("certain", high, low))
                }
    return dict(
        scope="private diagnostic only, time coincidence does not identify a scheduler step",
        observer_status=observer["status"],
        usable=sample["usable"],
        marker_times_ns=stamps,
        clock_offset_ns=[low, high],
        per_marker_slack_ns=SLACK_NS,
        host_ns=times,
        sqlite_ns={k: [v + low, v + high] for k, v in times.items()},
        overlap_window_ns=[start, end],
        overlapping_kernel_rows=kernels,
        post_peak_kernel_rows=peak,
    )


@contextmanager
def private_runtime(out, *, parent="/tmp"):
    # vLLM and multiprocessing create Unix sockets under the temporary
    # directory. A full attempt name plus a UUID can exceed Linux's 107 bytes.
    # Keep persistent reports at out and give only this launch a short temp path.
    with TemporaryDirectory(dir=parent, prefix="kvlab-ipc-") as tmp:
        if len(os.fsencode(tmp)) + 1 + 36 > 107:
            raise ValueError("Temporary path too long for a vLLM IPC socket")
        yield dict(
            os.environ,
            NSYS_NVTX_PROFILER_REGISTER_ONLY="0",
            KVLAB_PRIVATE_CAPTURE=str(out),
            TMPDIR=tmp,
            VLLM_RPC_BASE_PATH=tmp,
        )


def launch(out, design, gpu, *, steps=False, host_only=False, batches=False):
    if sys.platform != "linux":
        raise RuntimeError("Capture requires Linux")
    if out.exists() or out.is_symlink() or "%" in str(out) or out.is_relative_to(Path.cwd()):
        raise ValueError("Use a fresh, private path outside the source tree without %")
    validate_workdir(out.parent, 24)
    if host_only and not steps:
        raise ValueError("Host mode needs scheduler assignments")
    if batches and (host_only or not steps):
        raise ValueError("Worker attribution requires the scheduler and Nsight together")
    nsys = None if host_only else shutil.which("nsys")
    if (not nsys and not host_only) or not os.getenv("MODEL_DIR"):
        raise RuntimeError("Source scripts/env.sh and check nsys availability first")
    version = check_tools(nsys, gpu)
    out.mkdir(mode=0o700)
    argv = command(nsys, out)
    plan = dict(design=design, gpu=gpu, nsys=version, command=argv, steps=steps)
    if batches:
        plan["batches"] = True
    dump(out / "plan.json", plan)
    with private_runtime(out) as env, (out / "collector.log").open("xb") as log:
        proc = subprocess.Popen(
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
            umask=0o077,
        )
        try:
            if proc.wait(timeout=1500):
                raise RuntimeError(f"Diagnostic failed; inspect {out / 'collector.log'}")
        finally:
            if proc.poll() is None:
                stop_children(proc)
    sample = diagnostic_sample(out)
    if sample != read(out / "diagnostic.json"):
        raise ValueError("Inconsistent diagnostic recording")
    if host_only:
        events = correlate(out / "steps.jsonl", sample)
        dump(out / "step_alignment.json", events)
        print(out / "step_alignment.json")
        return
    report = out / "trace.nsys-rep"
    if not report.is_file() or not report.stat().st_size:
        raise RuntimeError("Missing Nsight report; verify NVTX capture support")
    with closing(sqlite3.connect((out / "trace.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        mapping = align(db, read(out / "anchors.json"), read(out / "diagnostic.json"))
    dump(out / "alignment.json", mapping)
    if steps:
        events = correlate(out / "steps.jsonl", read(out / "diagnostic.json"), mapping)
        dump(out / "step_alignment.json", events)
    if not any(mapping["overlapping_kernel_rows"].values()):
        raise RuntimeError("Clock alignment only; no overlapping GPU kernel records verified")
    print(out / "alignment.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("C", "D"))
    ap.add_argument("--blocks", type=int, choices=(4, 16))
    ap.add_argument("--budget", type=int, choices=(512, 1024, 2048, 4096), default=2048)
    ap.add_argument("--seed", type=int, default=136303)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="store_true", help="Explicitly allow diagnostic execution")
    ap.add_argument("--steps", action="store_true", help="Also record host scheduler assignments")
    ap.add_argument(
        "--host-only",
        action="store_true",
        help="Record scheduler steps without Nsight or CUDA attribution",
    )
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.worker and args.run:
        worker(out)
        return
    if not args.arm or not args.blocks or args.gpu < 0 or args.worker:
        ap.error("Select --arm C or D and --blocks 4 or 16 with a nonnegative GPU index")
    d = decode_probe.design(args.arm, args.seed, args.budget, [args.blocks], [1], 1, 0)
    if not args.run:
        print(
            json.dumps(
                dict(
                    dry_run=True,
                    design=d,
                    gpu=args.gpu,
                    steps=args.steps or args.host_only,
                    host_only=args.host_only,
                    command=command(None if args.host_only else "nsys", out),
                )
            )
        )
        return
    if args.host_only:
        launch(out, d, args.gpu, steps=True, host_only=True)
    else:
        launch(out, d, args.gpu, steps=args.steps)


if __name__ == "__main__":
    main()
