"""Opt-in vLLM 0.33.0 step observer for private single-engine diagnostics.

The scheduling call runs on the host and may return ahead of GPU execution. A one-token
assignment is reported literally. It is insufficient to identify a decode kernel.
"""

import json
import os
from importlib.metadata import version
from pathlib import Path
from time import monotonic_ns

from profiling.evidence import RID


class StepClock:
    """Measure the engine's completion cadence only while work is outstanding."""

    def __init__(self):
        self.pending = {}
        self.last_end = 0

    def issued(self, engine, output):
        if not output.total_num_scheduled_tokens:
            return
        decode, context, prefix = 0, 0, 0
        for rid, n in output.num_scheduled_tokens.items():
            req = engine.requests.get(rid)
            if req is not None and n == 1 and req.num_computed_tokens > req.num_prompt_tokens:
                decode += 1
                context += req.num_computed_tokens
            elif req is not None:
                # vLLM has advanced the positions at this point.
                prefix += n * max(0, req.num_computed_tokens - n)
        total = output.total_num_scheduled_tokens
        self.pending[id(output)] = (monotonic_ns(), total, decode, context, prefix / max(1, total - decode))

    def completed(self, output):
        sample = self.pending.pop(id(output), None)
        if sample is None:
            return None
        now = monotonic_ns()
        issued, total, decode, context, prefix = sample
        # With async execution the previous batch may finish after this one
        # was scheduled. Neither its overlap nor an idle gap belongs to this step.
        elapsed = now - max(issued, self.last_end)
        self.last_end = now
        return total, decode, context, elapsed / 1e6, prefix


class TimingObserver:
    """No change to the native admission, queue order or token allocation."""

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        self.clock.issued(self, output)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        sample = self.clock.completed(scheduler_output)
        if sample is not None:
            self.samples.write("%d,%d,%d,%.4f\n" % sample[:4])
        return super().update_from_output(scheduler_output, model_runner_output)


class StaticTiming:
    def __new__(cls, *, vllm_config, **kwargs):
        if vllm_config.scheduler_config.async_scheduling:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
        else:
            from vllm.v1.core.sched.scheduler import Scheduler as Base

        class Timed(TimingObserver, Base):
            pass

        engine = Timed(vllm_config=vllm_config, **kwargs)
        engine.clock = StepClock()
        engine.samples = open(os.environ["KVLAB_STEP_SAMPLES"], "x", encoding="ascii")
        engine.samples.write("total,decode,context,ms\n")
        return engine


def assignment(output):
    tokens = {}
    for req, count in output.num_scheduled_tokens.items():
        # Never store prompt text or unknown IDs. A probe must run in isolation.
        keys = RID.findall(req)
        if len(keys) != 1 or keys[0] in tokens or type(count) is not int or count < 0:
            raise ValueError("Unexpected request or token assignment in private trace")
        tokens[keys[0]] = count
    if output.total_num_scheduled_tokens != sum(tokens.values()):
        raise ValueError("Scheduler token total changed")
    return tokens


class Observe:
    def schedule(self, *args, **kwargs):
        start = monotonic_ns()
        output = super().schedule(*args, **kwargs)
        end = monotonic_ns()
        if output.num_scheduled_tokens:
            event = dict(start_ns=start, end_ns=end, assigned=assignment(output))
            self._step_log.write(json.dumps(event, separators=(",", ":")) + "\n")
        return output


class DiagnosticScheduler:
    """Select the same base class as the pinned engine after it has resolved async mode."""

    def __new__(cls, *, vllm_config, **kwargs):
        if version("vllm") != "0.33.0" or "KVLAB_PRIVATE_CAPTURE" not in os.environ:
            raise RuntimeError("Unexpected scheduler environment")
        asynchronous = vllm_config.scheduler_config.async_scheduling
        if asynchronous is True:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
        elif asynchronous is False:
            from vllm.v1.core.sched.scheduler import Scheduler as Base
        else:
            raise RuntimeError("Unresolved async scheduling mode")

        class Traced(Observe, Base):
            pass

        folder = Path(os.environ["KVLAB_PRIVATE_CAPTURE"])
        if not folder.is_absolute() or folder.stat().st_mode & 0o077:
            raise RuntimeError("Expected a private capture directory")
        engine = Traced(vllm_config=vllm_config, **kwargs)
        engine._step_log = (folder / "steps.jsonl").open("x", encoding="utf8", buffering=1)
        engine._step_log.write(json.dumps(dict(base=Base.__name__, pid=os.getpid())) + "\n")
        return engine


def correlate(path, sample, mapping=None):
    """Check the single-token target against independent local prompt accounting.

    A host schedule is shared only when both requests receive positive assignments
    in that call. Without calibrated Nsight markers only host times are available.
    """
    with path.open(encoding="utf8") as file:
        header = json.loads(file.readline())
        steps = [json.loads(line) for line in file]
    if header["base"] not in ("Scheduler", "AsyncScheduler"):
        raise ValueError("Unexpected scheduler")
    [prime, observer, target] = [entry[0] for entry in sample["identity"]]
    if len({prime, observer, target}) != 3 or target != sample["id"]:
        raise ValueError("Expected exactly one identified observer and a paired target")
    expected = sample.get("expected_local_tokens")
    if type(expected) is not int or expected <= 0:
        raise ValueError("Expected a positive integer count of local target tokens")
    if mapping is not None:
        lo, hi = mapping["clock_offset_ns"]
        if type(lo) is not int or type(hi) is not int or lo > hi:
            raise ValueError("Invalid clock offset bounds")
    selected = []
    total = 0
    previous = -1
    observed = False
    for index, row in enumerate(steps):
        left, right = row["start_ns"], row["end_ns"]
        tokens = row["assigned"]
        if (
            not previous <= left <= right
            or set(tokens) - {prime, observer, target}
            or any(type(v) is not int or v < 0 for v in tokens.values())
            or sum(tokens.values()) > sample["budget"]
        ):
            raise ValueError("Unexpected host order, token budget or probe identity")
        previous = right
        observed |= bool(tokens.get(observer))
        if not tokens.get(target):
            continue
        if left < sample["sent_ns"] or right > sample["first_ns"]:
            raise ValueError("Target scheduling outside its single-token response")
        if tokens.get(prime):
            raise ValueError("Prime still scheduled with target")
        total += tokens[target]
        observer_tokens = tokens.get(observer, 0)
        step = dict(
            step=index,
            host_schedule_ns=[left, right],
            target_tokens=tokens[target],
            target_tokens_so_far=total,
            observer_tokens=observer_tokens,
            coassigned=observer_tokens > 0,
        )
        if mapping is not None:
            step["sqlite_schedule_ns"] = [left + lo, right + hi]
        selected.append(step)
    if not selected or not observed:
        raise ValueError("Missing target or observer schedule")
    if total != expected:
        raise ValueError(f"Target token total {total} differs from local compute {expected}")
    shared = sum(r["coassigned"] for r in selected)
    return dict(
        base=header["base"],
        expected_local_tokens=expected,
        target_tokens_total=total,
        target_steps=selected,
        coassigned=shared > 0,
        coassigned_steps=shared,
        interpretation="Host scheduling assignments only. Diagnostic logging changes timing.",
    )
