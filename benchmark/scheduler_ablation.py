"""Fixed Mooncake window and paired natural-stop requests on the same scheduler."""

import argparse
import asyncio
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from benchmark import hotpot
from benchmark.precision import PrecisionConfig
from benchmark.stream import Client, Stream
from ops.stack import Stack
from policy.scheduler import JointScheduler, StepBudget
from profiling.step_trace import StepClock


class TimedScheduler:
    """Keep timestamps in process memory until shutdown, including in-flight steps."""

    def __new__(cls, *, vllm_config, **kwargs):
        arm = os.environ["KVLAB_ARM"]
        path = Path(os.environ["KVLAB_STEP_SAMPLES"])
        static = arm == "static512"
        if static:
            if vllm_config.scheduler_config.async_scheduling:
                from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
            else:
                from vllm.v1.core.sched.scheduler import Scheduler as Base
            engine = Base(vllm_config=vllm_config, **kwargs)
            engine.clock = StepClock()
        else:
            engine = JointScheduler(vllm_config=vllm_config, **kwargs)
            engine.variant = arm

        schedule, update, shutdown = engine.schedule, engine.update_from_output, engine.shutdown
        clock = engine.clock
        completed = clock.completed
        pending, rows = {}, []

        def timed(*args, **kwargs):
            start = time.perf_counter_ns()
            output = schedule(*args, **kwargs)
            ns = time.perf_counter_ns() - start
            if output.total_num_scheduled_tokens:
                if static:
                    clock.issued(engine, output)
                budget, target = (512, 64) if static else engine.last_decision
                pending[id(output)] = (clock.pending[id(output)][0], ns, budget, target)
            return output

        def finish(output):
            sample = completed(output)
            if sample is not None:
                rows.append((*pending.pop(id(output)), clock.last_end, *sample))
            return sample

        def static_update(scheduler_output, model_runner_output):
            finish(scheduler_output)
            return update(scheduler_output, model_runner_output)

        def flush():
            try:
                with path.open("w", newline="") as fp:
                    writer = csv.writer(fp)
                    writer.writerow("issued_ns,cpu_ns,budget,target,end_ns,total,decode,context,ms,prefix".split(","))
                    writer.writerows(rows)
            finally:
                shutdown()

        engine.schedule = timed
        if static:
            engine.update_from_output = static_update
        else:
            clock.completed = finish
        engine.shutdown = flush
        return engine


@dataclass(frozen=True)
class Config(PrecisionConfig):
    def vllm(self, model):
        return super().vllm(model) + [
            "--scheduler-cls", "benchmark.scheduler_ablation.TimedScheduler",
            "--shutdown-timeout", "20",
        ]


async def natural(out, port, args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
    samples = hotpot.load(args.data/"phase1_hotpot.jsonl", tokenizer, 72)
    async with Client(port, max_model_len=16384) as api:
        async def submit(i):
            ids, _ = samples[i]
            payload = dict(model="qwen-kvlab", prompt=ids, request_id=f"natural-{i:02d}",
                           max_tokens=1024, ignore_eos=False, temperature=0., seed=17,
                           stream=True, stream_options={"include_usage": True},
                           add_special_tokens=False, return_token_ids=True)
            stream = Stream(ids, 1024)
            sent = time.monotonic_ns()
            async with api.session.post(api.root + "/v1/completions", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.content:
                    stream.feed(line.decode(), time.monotonic_ns())
            if stream.stop == "stop" and len(stream.tokens) <= 1024:
                stream.requested = len(stream.tokens)
            q = stream.finish(sent, time.monotonic_ns())
            stamps = [t for t, n in zip(stream.times, stream.counts, strict=True) for _ in range(n)]
            q.update(index=i, itl_ms=[(b-a)/1e6 for a, b in zip(stamps, stamps[1:], strict=False)])
            return q

        # Warm up on held-out prompts. Eight bursts with a fixed concurrency of eight.
        await asyncio.gather(*(submit(i) for i in range(64, 72)))
        with (out/"requests.jsonl").open("x") as fp:
            for start in range(0, 64, 8):
                rows = await asyncio.gather(*(submit(i) for i in range(start, start+8)))
                fp.writelines(json.dumps(r)+"\n" for r in rows)


def quantile(values, p):
    import math

    return sorted(values)[math.ceil(len(values)*p)-1]


def prediction_errors(steps, start):
    """Reconstruct issue-time EMA using only already completed steps, including warmup."""
    from collections import deque

    models = {name: StepBudget() for name in ("full", "no_prefix", "no_ema")}
    errors = {name: [] for name in models}
    pending = deque()
    for s in steps:
        while pending and pending[0].end_ns <= s.issued_ns:
            prev = pending.popleft()
            for name in ("full", "no_prefix"):
                models[name].update(prev.total, prev.decode, prev.context, prev.ms,
                                    prev.prefix if name == "full" else 0)
        pending.append(s)
        if s.issued_ns < start or s.total <= s.decode or not s.decode:
            continue
        for name, model in models.items():
            est = model.estimate(s.total, s.decode, s.context, s.prefix if name != "no_prefix" else 0)
            delta = abs(est * model.correction - s.ms)
            errors[name].append((delta, delta / s.ms))
    return {name: dict(mae_ms=fmean(d for d, _ in pairs),
                       p95_relative_pct=100*quantile([r for _, r in pairs], .95))
            for name, pairs in errors.items()}


def summarize(out, arm, eos, reference, count=512):
    with (out/"requests.jsonl").open() as fp:
        rows = [r for r in map(json.loads, fp) if eos or r["index"] >= 128]
    if len(rows) != (64 if eos else count):
        raise ValueError("Incomplete replay")
    start = min(r["sent_ns"] for r in rows)
    with (out/"steps.csv").open() as fp:
        steps = [SimpleNamespace(**{k: float(v) for k, v in row.items()}) for row in csv.DictReader(fp)]
    steps.sort(key=lambda s: s.issued_ns)
    active = [s for s in steps if s.issued_ns >= start]
    mixed = [s for s in active if s.total > s.decode > 0]
    cpu = [s.cpu_ns / 1000 for s in active]
    report = dict(arm=arm, workload="hotpot" if eos else "mooncake", n=len(rows),
                  ttft_p95_ms=quantile([q["ttft_ms"] for q in rows], .95),
                  itl_p99_ms=quantile([t for q in rows for t in q["itl_ms"]], .99),
                  tpot_misses=sum((q["tpot_ms"] or 0) > 45 for q in rows),
                  mixed_steps=len(mixed), target_lt64=sum(s.target < 64 for s in mixed),
                  budget_lt512=sum(s.budget < 512 for s in mixed), steps=len(active),
                  cpu_step_pct=sum(cpu)/(10*sum(s.ms for s in active)),
                  **{f"cpu_p{p}_us": quantile(cpu, p/100) for p in (50, 95, 99)})
    if eos:
        report["natural_stops"] = sum(q["finish_reason"] == "stop" for q in rows)
    else:
        ref = {r["index"]: r for r in map(json.loads, reference.read_text().splitlines())}
        def remaining(q):
            r = ref[q["index"]]
            if r["prompt_sha256"] != q["prompt_sha256"]:
                raise ValueError("Unexpected prompt")
            return r["prompt_n"] - r["cached"]

        report["passed"] = sum(q["ttft_ms"] <= max(1150, .14*remaining(q))
                               and (q["tpot_ms"] or 0) <= 45 for q in rows)
        for name, group in (("short", [q for q in rows if remaining(q) <= 512]),
                            ("long", [q for q in rows if remaining(q) >= 9300])):
            report[name+"_n"] = len(group)
            if group:
                report[name+"_p95_ms"] = quantile([q["ttft_ms"] for q in group], .95)
        if arm == "joint":
            report["predictions"] = prediction_errors(steps, start)
    return report


def main():
    from benchmark.precision_run import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("static512", "joint", "queue512", "budget", "fixed64", "slack"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--eos", action="store_true")
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.eos and args.arm not in ("joint", "slack"):
        parser.error("Only compare the two stream limits on natural text")
    out = args.out.resolve()
    out.mkdir(parents=True)
    os.environ.pop("KVLAB_BUDGET_LOG", None)
    os.environ.update(KVLAB_ARM=args.arm, KVLAB_RESCUE="0", KVLAB_STEP_SAMPLES=str(out/"steps.csv"))
    budget = 512 if args.arm in ("static512", "queue512") else 2048
    cfg = Config("tiered", gpu=args.gpu, http=8000+args.gpu, mp=5555+args.gpu,
                 admin=8080+args.gpu, gpu_bytes=4 << 30, l1_gib=4, eager=False, stock_policy=True,
                 precision="fp8", attention_backend="FLASHINFER", keep_first=True, budget=budget)
    args.model = Path(os.environ["MODEL_DIR"])
    args.reference = Path("configs/mooncake-reference.jsonl")
    # The two CPU references need only a common short slice, not two more full replays.
    args.count = 64 if args.arm in ("static512", "joint") else 512
    args.rate, args.capacity = 1.5, False
    args.budget, args.precision, args.dynamic, args.min_f1 = budget, "fp8", budget == 2048, 0.
    with Stack(cfg, out, args.model) as stack:
        stack.start()
        if args.eos:
            asyncio.run(natural(out, cfg.http, args))
        else:
            asyncio.run(run(stack, args))
    result = summarize(out, args.arm, args.eos, args.reference, args.count)
    (out/"ablation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
