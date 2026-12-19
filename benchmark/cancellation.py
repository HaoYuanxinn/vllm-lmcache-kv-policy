"""Opt in to the cancellation hook without changing historical benchmark configs."""

import os
from dataclasses import asdict
from pathlib import Path

from benchmark.admission import AdmissionConfig
from benchmark.decode_probe import ProbeConfig
from benchmark.log_placement import TRANSPORT, LogStack, save_file

TRACE = "cancel.jsonl"


class Guard:
    def transfer(self):
        return dict(
            super().transfer(),
            kv_connector="CancelAwareMPConnector",
            kv_connector_module_path="policy.cancel_connector",
        )


class GuardedProbe(Guard, ProbeConfig):
    pass


class GuardedAdmission(Guard, AdmissionConfig):
    pass


def protect(cfg):
    cls = {ProbeConfig: GuardedProbe, AdmissionConfig: GuardedAdmission}[type(cfg)]
    return cls(**asdict(cfg))


class CancellationStack(LogStack):
    def _launch(self, tag, args, env):
        if tag == "vllm":
            paths = [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]
            env = dict(env, PYTHONPATH=os.pathsep.join(p for p in paths if p))
            env.pop("KVLAB_CANCEL_TRACE", None)
            if self.placement == TRANSPORT:
                # Log only exceptional releases. The normal service has no observer.
                trace = self.tmp / TRACE
                with trace.open("x", encoding="utf8") as log:
                    log.write('{"schema":1}\n')
                env["KVLAB_CANCEL_TRACE"] = str(trace)
        return super()._launch(tag, args, env)

    def collect_logs(self):
        trace = self.tmp / TRACE
        if trace.is_file():
            save_file(trace, self.out / TRACE)
            trace.unlink()
        super().collect_logs()
