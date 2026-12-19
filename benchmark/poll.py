"""Measure publication and query under two limits with identical runner capacity."""

from dataclasses import dataclass

from benchmark.admission import ActiveConfig, AdmissionStack
from benchmark.log_placement import mount, save_file
from ops.batch import dump
from profiling.poll_trace import MP, SCHED

OBSERVER = "profiling.poll_trace.PollScheduler"
EXTRA = ["poll-capture.json", MP, SCHED]


@dataclass(frozen=True)
class PollConfig(ActiveConfig):
    def vllm(self, model):
        args = super().vllm(model)
        args[args.index("--scheduler-cls") + 1] = OBSERVER
        return args


class PollStack(AdmissionStack):
    def _launch(self, tag, args, env):
        env = dict(env, KVLAB_POLL_CLOCK=str(self.capture))
        return super()._launch(tag, args, env)

    def collect(self):
        super().collect()
        copied = {}
        for name in (MP, SCHED):
            path = self.capture / name
            if path.is_file():
                copied[name] = save_file(path, self.out / name)
        dump(self.out / "poll-capture.json", dict(source=mount(self.capture), files=copied))
