"""Private first-positive-allocation probe for one vLLM 0.33.0 engine.

Do not trace individual decode calls. The first positive assignment can be
later than admission, e.g. when a KV transfer has to complete first.
"""

import json
import os
from importlib.metadata import distribution
from pathlib import Path
from time import monotonic_ns

from ops.batch import digest
from profiling.evidence import RID

MODULES = (
    "vllm/engine/arg_utils.py",
    "vllm/config/scheduler.py",
    "vllm/v1/core/sched/scheduler.py",
)


class FirstAssignment:
    def add_request(self, request):
        key = request.request_id
        (rid,) = RID.findall(key)
        if key in self._pending_probe:
            raise ValueError("Duplicate pending request")
        value = super().add_request(request)
        self._pending_probe[key] = rid, monotonic_ns()
        return value

    def schedule(self, *args, **kwargs):
        if not self._pending_probe:
            return super().schedule(*args, **kwargs)
        start = monotonic_ns()
        output = super().schedule(*args, **kwargs)
        end = monotonic_ns()
        allocations = output.num_scheduled_tokens
        for key, n in allocations.items():
            if n > 0 and key in self._pending_probe:
                rid, added = self._pending_probe.pop(key)
                event = dict(
                    id=rid,
                    added_ns=added,
                    start_ns=start,
                    end_ns=end,
                    running=len(self.running),
                    tokens=n,
                    step_tokens=output.total_num_scheduled_tokens,
                    assigned=sum(count > 0 for count in allocations.values()),
                )
                self._probe_file.write(json.dumps(event, separators=(",", ":")) + "\n")
        return output


class AdmissionScheduler:
    def __new__(cls, *, vllm_config, **kwargs):
        package = distribution("vllm")
        folder = Path(os.environ["KVLAB_ADMISSION_LOG"])
        if package.version != "0.33.0" or not folder.is_absolute() or folder.stat().st_mode & 0o077:
            raise RuntimeError("Expected pinned private scheduler capture")
        async_mode = vllm_config.scheduler_config.async_scheduling
        if async_mode is True:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
        elif async_mode is False:
            from vllm.v1.core.sched.scheduler import Scheduler as Base
        else:
            raise RuntimeError("Unresolved scheduling mode")

        class Observer(FirstAssignment, Base):
            pass

        engine = Observer(vllm_config=vllm_config, **kwargs)
        engine._pending_probe = {}
        engine._probe_file = (folder / "admission.jsonl").open("x", encoding="utf8", buffering=1)
        engine._probe_file.write(
            json.dumps(
                dict(
                    base=Base.__name__,
                    version=package.version,
                    files={name: digest(Path(package.locate_file(name))) for name in MODULES},
                    runner=engine.max_num_running_reqs,
                    active=engine.max_num_active_reqs,
                    budget=engine.max_num_scheduled_tokens,
                )
            )
            + "\n"
        )
        return engine
