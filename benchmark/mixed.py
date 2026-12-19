"""Replay a fixed arrival trace without resetting APC. One independent service per group."""

import argparse
import asyncio
import os
import re
import time
from collections import Counter
from pathlib import Path

from benchmark.matrix import append_jsonl, folder_bytes
from benchmark.progress import ProgressRecorder
from benchmark.prompts import CHUNK, KV_BYTES, Corpus
from benchmark.stream import Client
from benchmark.workload import PROFILES, prepare, unique_warm_tokens
from ops.batch import digest, dump, now, read, spec_id
from ops.stack import Stack, StackConfig
from policy.feedback import MODES as MONITORED
from policy.feedback import SHORT
from profiling.calibrate import selectors
from profiling.evidence import (
    block_io,
    delta,
    metrics,
    read_jsonl,
    trace_by_request,
    transfers_by_request,
    verify_sources,
)
from profiling.writeback import reconcile

BATCH_TOKENS = (256, 512, 1024, 2048)
ARMS = {
    **{arm: ("tiered", mode) for arm, mode in MONITORED.items()},
    "A": ("native", "full"),
    "B": ("l1", "full"),
    "C": ("tiered", "full"),
    "D": ("tiered", "memory"),
    "E": ("tiered", "threshold"),
    "F": ("tiered", "cost"),
    "G": ("tiered", "bridge"),
    "S": ("tiered", "short_cost"),
    "T": ("tiered", "threshold"),
    "U": ("tiered", "exact"),
    "V": ("tiered", "step512"),
    "stock": ("tiered", "full"),
    "prefetch": ("tiered", "full"),
    "untraced": ("tiered", "full"),
    "plain": ("tiered", "full"),
}


def config(arm, gpu_bytes, l1_gib, eager, config_dir, *, batch_tokens=None):
    tier, mode = ARMS[arm]
    kw = {}
    cls = StackConfig
    if batch_tokens is not None:
        if type(batch_tokens) is not int or batch_tokens not in BATCH_TOKENS:
            raise ValueError(f"Expected a mixed replay batch token budget in {BATCH_TOKENS}")
        if batch_tokens in (256, 1024) and arm not in ("C", "T"):
            raise ValueError("Additional budgets are restricted to the C/T sweep")
        # decode_probe imports replay, which imports this module. Only opt-in
        # runs use its subclass so historical stack records keep their field set.
        from benchmark.decode_probe import ProbeConfig

        cls = ProbeConfig
        kw["max_num_batched_tokens"] = batch_tokens
    if arm == "T":
        kw.update(threshold=SHORT + 1)
    if arm == "V" and batch_tokens != 512:
        raise ValueError("The step rule was designed for a 512-token budget")
    if arm == "U":
        from policy.exact import MARGIN, Exact

        if (gpu_bytes, l1_gib, eager, batch_tokens) != (4 << 30, 4, False, 512):
            raise ValueError("Exact calibration requires the matched 512-token service")
        path = config_dir / "exact.json"
        Exact(table=read(path))
        kw.update(margin_ms=MARGIN, table_path=str(path.resolve()))
    if arm in ("E", "F", "S") or arm in MONITORED:
        selection, table = read(config_dir / "selection.json"), read(config_dir / "cost.json")
        selectors(selection, table)
        if arm == "E":
            kw.update(threshold=selection["threshold"])
        else:
            kw.update(
                margin_ms=selection["margin_ms"],
                table_path=str((config_dir / "cost.json").resolve()),
            )
    return cls(
        tier=tier,
        gpu_bytes=gpu_bytes,
        l1_gib=l1_gib,
        eager=eager,
        mode=mode,
        eager_prefetch=arm == "prefetch",
        trace=arm not in {"untraced", "plain"},
        stock_policy=arm in {"stock", "plain"},
        reset=False,
        invariant=True,
        **kw,
    )


async def occupancy(client, admin):
    """Keep only the numeric working-set gauges, never the actual object keys."""
    async with client.session.get(f"http://127.0.0.1:{admin}/status") as resp:
        resp.raise_for_status()
        obj = await resp.json()
    sm = obj["storage_manager"]
    out = {"active_prefetch_jobs": obj["active_prefetch_jobs"]}
    wanted = {
        "l1_manager": (
            "total_object_count",
            "read_locked_count",
            "write_locked_count",
            "temporary_count",
            "staging_bytes",
            "memory_used_bytes",
            "memory_total_bytes",
        ),
        "store_controller": ("pending_keys_count", "queued_keys_count", "in_flight_task_count"),
        "prefetch_controller": ("submission_queue_size", "pending_queue_size"),
    }
    for k, keys in wanted.items():
        out.update({key: sm[k][key] for key in keys if k in sm and key in sm[k]})
    for name in ("read_locked_count", "write_locked_count", "temporary_count", "staging_bytes"):
        if name not in out:
            raise ValueError("Unsupported MP status format")
    return out


def idle(gauges):
    normal = {"total_object_count", "memory_used_bytes", "memory_total_bytes"}
    return not any(x for k, x in gauges.items() if k not in normal)


async def settle(stack, client, timeout=90):
    """Drain after the window. The wait is reported separately from client goodput."""
    if stack.cfg.tier == "native":
        await asyncio.sleep(0.5)
        return {}
    deadline = time.monotonic() + timeout
    quiet = 0
    while True:
        stack.check()
        g = await occupancy(client, stack.cfg.admin)
        quiet = quiet + 1 if idle(g) and block_io(stack.out)["pending"] == 0 else 0
        if quiet >= 4:
            return g
        if time.monotonic() >= deadline:
            raise TimeoutError(f"MP lock, queue or device did not drain: {g}")
        await asyncio.sleep(0.15)


class Execution:
    def __init__(self, stack, client, total, records, *, transport_errors=(), record_events=False):
        self.stack, self.client, self.records = stack, client, records
        self.total, self.finished, self.active, self.peak = total, 0, 0, 0
        self.recorder = None
        self.transport_errors = transport_errors
        self.options = {"record_events": True} if record_events else {}

    def progress(self, phase, finished):
        dump(
            self.stack.out / "progress.json",
            dict(phase=phase, finished=finished, total=self.total, updated=now()),
        )
        print(now(), phase, finished, "requests", flush=True)

    async def send(self, p, scheduled=None):
        self.active += 1
        self.peak = max(self.peak, self.active)
        q = p.query
        try:
            if self.active > 120:
                raise RuntimeError(
                    "Overloaded run: hit client admission bound before connection pooling"
                )
            try:
                row = await self.client.request(
                    q.rid, p.ids, q.output, scheduled_ns=scheduled, **self.options
                )
            except self.transport_errors as exc:
                # Only diagnostic open-loop requests may fail. Warmups and malformed
                # responses still invalidate a run, as does the client admission bound.
                if q.index < 0 or scheduled is None:
                    raise
                row = dict(
                    ok=False,
                    id=q.rid,
                    index=q.index,
                    key=q.key,
                    scheduled_ns=scheduled,
                    end_ns=time.monotonic_ns(),
                    timeout=isinstance(exc, TimeoutError),
                    error=type(exc).__name__,
                    status=getattr(exc, "status", None),
                )
                append_jsonl(self.records, row)
                return row
            if (
                row["prompt_sha256"] != p.digest
                or q.rid not in row["response_id"]
                or row["output_ids"] is None
            ):
                raise ValueError("Client/server request mismatch")
            row.update(
                index=q.index,
                key=q.key,
                doc=q.doc,
                shared=q.shared,
                kind=q.kind,
                phase=q.phase,
                output_n=q.output,
                offset_ns=p.offset_ns,
            )
            row["ok"] = True
            if q.index >= 0:
                self.finished += 1
                if self.finished % 25 == 0:
                    if self.recorder is None:
                        self.progress("timed", self.finished)
                    else:
                        self.recorder.submit(self.progress, self.finished)
            append_jsonl(self.records, row)
            return row
        except Exception as exc:
            append_jsonl(
                self.records,
                dict(
                    id=q.rid,
                    index=q.index,
                    ok=False,
                    at_ns=time.monotonic_ns(),
                    error=type(exc).__name__,
                    message=str(exc)[:300],
                ),
            )
            raise
        finally:
            self.active -= 1

    async def closed(self, plans, k):
        it, results = iter(plans), []

        async def consumer():
            for p in it:
                results.append(await self.send(p))

        async with asyncio.TaskGroup() as tasks:
            for _ in range(k):
                tasks.create_task(consumer())
        return results

    async def open_loop(self, plans, origin):
        tasks = []
        async with asyncio.TaskGroup() as group:
            for p in plans:
                target = origin + p.offset_ns
                remain = (target - time.monotonic_ns()) / 1e9
                if remain > 0:
                    await asyncio.sleep(remain)
                tasks.append(group.create_task(self.send(p, target)))
        return [t.result() for t in tasks]


async def replay(
    stack,
    warm,
    timed,
    concurrency,
    progress_mode=None,
    *,
    record_events=False,
    timeout=180,
    pulse=False,
):
    from contextlib import nullcontext

    cfg, out = stack.cfg, stack.out
    monitor = nullcontext()
    if pulse:
        from profiling.pulse import observe

        monitor = observe(stack)
    async with Client(cfg.http, timeout=timeout) as client:
        file = (
            stack.request_records()
            if hasattr(stack, "request_records")
            else (out / "requests.jsonl").open("x", encoding="utf-8")
        )
        with file as records, monitor:
            ex = Execution(stack, client, len(timed), records, record_events=record_events)
            w0 = time.monotonic_ns()
            warm_rows = []
            for i, p in enumerate(warm):
                warm_rows.append(await ex.send(p))
                if (i + 1) % 16 == 0:
                    ex.progress("warm", i + 1)
                # Fixed pause outside measurement so writes can progress on this cloud disk.
                await asyncio.sleep(0.16)
            before = await settle(stack, client)
            if cfg.tier == "tiered":
                size = folder_bytes(stack.storage)
                expected = unique_warm_tokens(warm) * KV_BYTES
                if size < expected:
                    raise ValueError(f"Insufficient L2 warm population {size} < {expected}")
            else:
                size = 0
            counters = await metrics(client)
            host = block_io(out)
            ex.peak = 0
            if progress_mode is not None:
                if concurrency:
                    raise ValueError("Timed progress sensitivity requires open-loop arrivals")
                with ProgressRecorder(progress_mode) as ex.recorder:
                    start = time.monotonic_ns()
                    rows = await ex.open_loop(timed, start)
                    finish = max(r["end_ns"] for r in rows)
                    device = block_io(out)
            else:
                start = time.monotonic_ns()
                if concurrency:
                    rows = await ex.closed(timed, concurrency)
                else:
                    rows = await ex.open_loop(timed, start)
                finish = max(r["end_ns"] for r in rows)
                device = block_io(out)
            engine = await verify_sources(
                client, counters, sum(r["prompt_n"] for r in rows), timeout=8
            )
            if all(r["cached"] is not None for r in rows):
                usage = sum(r["cached"] for r in rows)
                if usage != engine["local_cache_hit"] + engine["external_kv_transfer"]:
                    raise ValueError(f"Aggregate usage ({usage}) differs from engine {engine}")
            after = await settle(stack, client)
            drained = time.monotonic_ns()
            summary = dict(
                first_ns=start,
                last_ns=finish,
                drained_ns=drained,
                elapsed_s=(finish - start) / 1e9,
                drain_s=(drained - finish) / 1e9,
                warm_s=(start - w0) / 1e9,
                warm_n=len(warm_rows),
                warm_storage_bytes=size,
                peak_clients=ex.peak,
                host_window=delta(device, host),
                host_drained=delta(block_io(out), host),
                engine=engine,
                pre=before,
                post=after,
                errors=0,
                timeouts=0,
            )
            dump(out / "window.json", summary)
            if ex.recorder is not None:
                ex.recorder.save(out / "progress_spans.json", len(timed))
            ex.progress("complete", len(rows))
    return sorted(rows, key=lambda r: r["index"]), summary


def io_totals(path, first_ns, drained_ns):
    events = Counter()
    metrics = Counter()
    stores = []
    keys = {
        "L2_STORE_SUBMITTED": ("key_count", "total_bytes"),
        "L2_STORE_COMPLETED": ("succeeded_count", "failed_count", "bytes_transferred"),
        "L2_LOAD_TASK_SUBMITTED": ("key_count", "total_bytes"),
        "L2_PREFETCH_LOAD_COMPLETED": ("loaded_count", "failed_count"),
    }
    for r in read_jsonl(path):
        if r["kind"] != "event" or not first_ns <= r["ns"] <= drained_ns:
            continue
        kind = r["event"]
        events[kind] += 1
        if kind in ("L2_STORE_SUBMITTED", "L2_STORE_COMPLETED"):
            stores.append(r)
        if kind in keys:
            for field in keys[kind]:
                metrics[kind + "." + field] += r["meta"][field]
    return dict(events=dict(events), metrics=dict(metrics), writebacks=reconcile(stores))


def join(stack, rows, summary):
    path = stack.out / "mp.jsonl"
    if stack.cfg.tier == "native" or not stack.cfg.trace:
        return None
    jobs, movement = trace_by_request(path), transfers_by_request(path)
    sums = io_totals(path, summary["first_ns"], summary["drained_ns"])
    metrics = Counter(sums["metrics"])
    req_bytes, obj = 0, 0
    for r in rows:
        key = r["id"]
        r["jobs"] = jobs.get(key, [])
        r["transfers"] = movement.get(key, [])
        for j in r["jobs"]:
            if j["cells"] is None:
                raise ValueError(f"Unresolved prefetch job {j['job']}")
            if not stack.cfg.stock_policy and j["requested"] and not j["plans"]:
                raise ValueError(f"No policy decision for prefetch {j['job']}")
            req_bytes += j["submitted_bytes"]
            obj += j["loaded_objects"] or 0
    if req_bytes != metrics["L2_LOAD_TASK_SUBMITTED.total_bytes"]:
        raise ValueError("Prefetch and L2 adapter byte counts differ")
    if obj != metrics["L2_PREFETCH_LOAD_COMPLETED.loaded_count"]:
        raise ValueError("Prefetch load completion counts differ")
    if (
        metrics["L2_STORE_COMPLETED.failed_count"]
        or metrics["L2_PREFETCH_LOAD_COMPLETED.failed_count"]
        or req_bytes != obj * CHUNK * KV_BYTES
    ):
        raise ValueError("A read or write failed, inspect MP trace before comparing")
    if req_bytes > summary["host_drained"]["read_bytes"]:
        raise ValueError("Device reads below logical direct I/O volume")
    # fs_native credits only new keys. io_totals reconciles every task and key separately.
    if metrics["L2_STORE_SUBMITTED.key_count"] != metrics["L2_STORE_COMPLETED.succeeded_count"]:
        raise ValueError("Unreconciled L2 store key count")
    return sums


def gpu_budget(value):
    return None if value == "auto" else int(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    ap.add_argument("--out", type=Path, default=os.getenv("KVLAB_ATTEMPT"))
    ap.add_argument("--cfg", type=Path, default=Path("configs"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument(
        "--gpu-bytes",
        type=gpu_budget,
        default=4 << 30,
        help="KV cache bytes or 'auto' to measure the runtime's own sizing",
    )
    ap.add_argument("--l1-gib", type=int, default=8)
    ap.add_argument("--batch-tokens", type=int, choices=BATCH_TOKENS)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--progress-mode", choices=("inline", "worker"))
    ap.add_argument("--delivery", choices=("client", "dual"))
    ap.add_argument("--pulse", action="store_true", help="Private dual-observer event loop study")
    ap.add_argument("--previous-planner", action="store_true", help="Matched T512 control only")
    ap.add_argument(
        "--prefill-cap", type=int, choices=(512,), help="Per-request limit with a 2048-token batch"
    )
    ap.add_argument(
        "--log-placement",
        choices=("disk", "api", "client", "both", "isolated"),
        help="Stage selected run logs in a private tmpfs directory and copy after shutdown",
    )
    ap.add_argument("--profile", choices=PROFILES, default="original")
    kind = ap.add_mutually_exclusive_group(required=True)
    kind.add_argument("--concurrency", type=int, choices=[1, 2, 4, 8])
    kind.add_argument("--rate", type=float)
    args = ap.parse_args()
    if args.log_placement and (
        args.pulse or args.delivery != "client" or args.progress_mode != "worker"
    ):
        ap.error("Log placement comparison requires client events and asynchronous progress")
    if args.pulse and (
        args.delivery != "dual"
        or args.profile != "branches"
        or args.arm != "C"
        or not os.getenv("KVLAB_ATTEMPT")
    ):
        ap.error("Only the isolated C delivery study supports the timer")
    cfg = config(
        args.arm, args.gpu_bytes, args.l1_gib, args.eager, args.cfg, batch_tokens=args.batch_tokens
    )
    if args.previous_planner:
        from dataclasses import asdict

        from benchmark.decode_probe import PreviousPlannerConfig

        if (args.arm, args.batch_tokens, args.log_placement, args.profile) != (
            "T",
            512,
            "isolated",
            "branches",
        ):
            ap.error("The archived planner is reserved for the paired service control")
        cfg = PreviousPlannerConfig(**asdict(cfg))
    if args.prefill_cap:
        from dataclasses import asdict

        from benchmark.decode_probe import CappedPrefillConfig

        if (
            args.arm not in ("C", "T")
            or args.batch_tokens != 2048
            or args.delivery != "client"
            or args.log_placement != "isolated"
            or args.profile != "branches"
        ):
            ap.error("Per-request prefill control requires the matched C/T 2048 service")
        cfg = CappedPrefillConfig(**asdict(cfg))
    if args.delivery == "dual":
        from benchmark.delivery import observed_config

        cfg = observed_config(cfg, pulse=args.pulse)
    warm, timed = prepare(
        Corpus.from_dir(args.model), args.seed, args.count, args.rate, profile=args.profile
    )
    run_service(args, cfg, warm, timed)


def run_service(args, cfg, warm, timed, *, timeout=180, source=None, schedule_trace=False):
    """Launch one fresh service for a pre-tokenized trajectory. No APC resets in the window."""
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    specs = [p.spec() for p in warm + timed]
    with (out / "trajectory.jsonl").open("x", encoding="utf-8") as f:
        for obj in specs:
            append_jsonl(f, obj)
    stack_type = Stack
    if getattr(args, "pulse", False):
        from profiling.pulse import PulseStack

        stack_type = PulseStack
    if schedule_trace:
        from benchmark.quanta import DiagnosticStack

        if stack_type is not Stack or args.delivery != "client":
            raise ValueError("Use the isolated step observer with client-only capture")
        out.chmod(0o700)
        stack_type = DiagnosticStack
    options = {}
    if getattr(args, "active", None) is not None and not getattr(args, "poll_clock", False):
        from benchmark.admission import AdmissionStack

        if stack_type is not Stack or args.delivery != "client" or source is None:
            raise ValueError("Use the admission probe only on the dedicated public split")
        out.chmod(0o700)
        stack_type = AdmissionStack
    if getattr(args, "poll_clock", False):
        from benchmark.poll import PollStack

        if (
            stack_type is not Stack
            or args.delivery != "client"
            or source is None
            or not args.active
        ):
            raise ValueError("Use the polling observer on its dedicated public split")
        out.chmod(0o700)
        stack_type = PollStack
    if getattr(args, "log_placement", None):
        from benchmark.log_placement import LogStack

        if stack_type is not Stack:
            raise ValueError("Do not combine log placement and diagnostic hooks")
        options["placement"] = args.log_placement
        stack_type = LogStack
    with stack_type(cfg, out, args.model, **options) as stack:
        stack.start()
        rows, window = asyncio.run(
            replay(
                stack,
                warm,
                timed,
                args.concurrency,
                args.progress_mode,
                record_events=args.delivery is not None,
                timeout=timeout,
                pulse=getattr(args, "pulse", False),
            )
        )
        stack.check()
    totals = join(stack, rows, window)
    with (out / "samples.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            append_jsonl(f, row)
    startup = (out / "vllm.log").read_text(errors="replace")
    capacity = re.search(r"GPU KV cache size: ([\d,]+) tokens", startup)
    if not capacity:
        raise ValueError("Missing actual KV token capacity")
    summary = dict(
        ok=True,
        arm=args.arm,
        seed=args.seed,
        samples=len(rows),
        trajectory=spec_id(specs),
        concurrency=args.concurrency,
        rate=args.rate,
        events=totals,
        kv_tokens=int(capacity[1].replace(",", "")),
        table_sha256=digest(Path(cfg.table_path)) if cfg.table_path else None,
        artifacts=["stack.json", "ready.json", "requests.jsonl", "trajectory.jsonl", "window.json"]
        + (["progress_spans.json"] if args.progress_mode else [])
        + (["mp.jsonl"] if totals is not None else []),
    )
    if args.profile != "original":
        summary["profile"] = args.profile
    if source is not None:
        summary["source"] = source
        summary["timeout_s"] = timeout
    if args.batch_tokens is not None:
        summary["batch_tokens"] = cfg.max_num_batched_tokens
    if args.delivery:
        from benchmark.delivery import validate

        summary["delivery"] = args.delivery
        if args.delivery == "dual":
            summary["artifacts"].append("delivery.jsonl")
        summary["emissions"] = validate(out, args.delivery)[0]
    if getattr(args, "pulse", False):
        from profiling.pulse import FILES

        summary["artifacts"].extend(FILES)
    if schedule_trace:
        summary["artifacts"].extend(["steps.jsonl", "diagnostic_launch.json"])
    if getattr(args, "active", None) is not None:
        summary["active"] = args.active
        summary["artifacts"].extend(["admission.json", "admission.jsonl"])
    if getattr(args, "poll_clock", False):
        from benchmark.poll import EXTRA

        summary["poll_clock"] = True
        summary["artifacts"].extend(EXTRA)
    if getattr(stack, "placement", None):
        summary["log_placement"] = stack.placement
        summary["artifacts"].append("log-placement.json")
    dump(out / "result.json", summary)


if __name__ == "__main__":
    main()
