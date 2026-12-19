import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class StandIn:
    def execute_model(self, data):
        return data

    def compile_or_warm_up_model(self, data, fail=False):
        result = self.execute_model(data)
        if fail:
            raise RuntimeError("simulated warmup error")
        return result


class MarkedWarmupTest(unittest.TestCase):
    def test_warmup_ids_only_allowed_inside_runner_initialization(self):
        modules = {
            "nvtx": SimpleNamespace(),
            "vllm.v1.worker": SimpleNamespace(gpu_worker=SimpleNamespace(Worker=StandIn)),
        }
        with patch.dict(sys.modules, modules):
            cls = runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "profiling/marked_worker.py")
            )["Marked"]
        obj = object.__new__(cls)
        obj._warming = False
        data = SimpleNamespace(total_num_scheduled_tokens=13, num_scheduled_tokens={"dummy": 13})
        self.assertIs(obj.compile_or_warm_up_model(data), data)
        self.assertFalse(obj._warming)
        with self.assertRaises(RuntimeError):
            obj.compile_or_warm_up_model(data, fail=True)
        self.assertFalse(obj._warming)
        with self.assertRaisesRegex(ValueError, "Unexpected request"):
            obj.execute_model(data)
