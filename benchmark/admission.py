"""Hold runner size and graph capacity fixed. Change only scheduler admission."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.decode_probe import ProbeConfig
from benchmark.log_placement import ISOLATED, LogStack, mount, save_file
from ops.batch import dump

RUNNER = 16
LIMITS = (8, 16)
OBSERVER = "profiling.admission_trace.AdmissionScheduler"


@dataclass(frozen=True)
class AdmissionConfig(ProbeConfig):
    """Use the installed scheduler with the same runner and admission settings as the trials."""

    active: int = 8

    def vllm(self, model):
        if (
            type(self.active) is not int
            or self.active not in LIMITS
            or self.max_num_batched_tokens != 512
        ):
            raise ValueError("Unexpected admission design")
        args = super().vllm(model)
        args[args.index("--max-num-seqs") + 1] = str(RUNNER)
        return [*args, "--max-num-active-seqs", str(self.active)]


class ActiveConfig(AdmissionConfig):
    """Measurement only. The normal service does not install the assignment observer."""

    def vllm(self, model):
        return [*super().vllm(model), "--scheduler-cls", OBSERVER]


def prepare_config(settings, active):
    return ActiveConfig(**asdict(settings), active=active)


class AdmissionStack(LogStack):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, placement=ISOLATED, **kwargs)

    def start(self):
        self.capture = Path(
            self.enter_context(TemporaryDirectory(dir="/dev/shm", prefix="kvlab-admit-"))
        )
        if self.capture.stat().st_mode & 0o077 or mount(self.capture)["kind"] != "tmpfs":
            raise ValueError("Use private transient observation storage")
        # Stack registers service shutdown later, so both servers stop before this copy.
        self.callback(self.collect)
        return super().start()

    def _launch(self, tag, args, env):
        if tag == "vllm":
            paths = [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]
            env = dict(
                env,
                KVLAB_ADMISSION_LOG=str(self.capture),
                PYTHONPATH=os.pathsep.join(p for p in paths if p),
            )
        return super()._launch(tag, args, env)

    def collect(self):
        log = self.capture / "admission.jsonl"
        if log.is_file():
            proof = save_file(log, self.out / log.name)
            dump(self.out / "admission.json", dict(source=mount(self.capture), copy=proof))
