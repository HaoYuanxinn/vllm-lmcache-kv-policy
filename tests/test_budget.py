import unittest
from dataclasses import asdict
from pathlib import Path

from benchmark.mixed import config, gpu_budget
from benchmark.prompts import Corpus
from benchmark.workload import prepare
from ops.batch import read, spec_id
from ops.stack import StackConfig
from profiling.budget import check_commands
from profiling.protocol import GPU_BYTES, automatic_budget, check_trajectory
from profiling.study import check_service


def setup(budget):
    service = StackConfig("tiered", gpu_bytes=budget)
    return dict(vllm=service.vllm("/model"), cfg=asdict(service))


class SizingTests(unittest.TestCase):
    def test_command_does_not_override(self):
        a, b = setup(GPU_BYTES), setup(gpu_budget("auto"))
        self.assertIsNone(b["cfg"]["gpu_bytes"])
        self.assertEqual(check_commands(a, False), check_commands(b, True))
        with self.assertRaises(ValueError):
            check_commands(a, True)
        with self.assertRaises(ValueError):
            setup(gpu_budget("0"))
        b["vllm"].extend(["--gpu-memory-utilization", "0.9"])
        with self.assertRaises(ValueError):
            check_commands(b, True)

    def test_frozen_and_identically_ordered(self):
        cfg = Path("configs")
        study = read(cfg / "main80.json")
        trial = automatic_budget(cfg)
        self.assertEqual(trial, read(cfg / "auto80.json"))
        self.assertIsNone(trial["context"]["kv_bytes"])
        self.assertEqual(len(trial["groups"]), 21)
        for fixed, auto in zip(study["groups"], trial["groups"], strict=True):
            argv = auto["argv"]
            i = argv.index("--gpu-bytes") + 1
            self.assertEqual(argv[i], "auto")
            argv[i] = str(4 << 30)
            self.assertEqual(auto, fixed)

    def test_arm_settings_do_not_drift(self):
        cfg = Path("configs")
        for name in ["F", "C", "plain", "untraced", "prefetch", "stock", "A"]:
            obj = asdict(config(name, GPU_BYTES, 8, False, cfg))
            if name == "F":
                obj["table_path"] = "/data/study/configs/cost.json"
            check_service(name, obj, cfg, GPU_BYTES)
            with self.assertRaises(ValueError):
                check_service(name, dict(obj, trace=not obj["trace"]), cfg, GPU_BYTES)
            with self.assertRaises(ValueError):
                check_service(name, obj, cfg, None)


class ReplayTests(unittest.TestCase):
    def test_recreate_warm_and_timed(self):
        warm, data = prepare(Corpus(lambda s: list(map(ord, s))), 7921, 4, 1.1)
        trace = [t.spec() for t in warm + data]
        rows = [
            dict(
                **t.spec(),
                ok=True,
                response_id="cmpl-" + t.query.rid,
                shared=t.query.shared,
                skip=False,
                output_n=t.query.output,
            )
            for t in data
        ]

        def check():
            summary = dict(trajectory=spec_id(trace), seed=7921, rate=1.1)
            check_trajectory(summary, trace, rows, len(warm))

        check()
        rows[-1]["prompt_sha256"] = "mismatched"
        with self.assertRaises(ValueError):
            check()
        rows[-1]["prompt_sha256"] = trace[-1]["prompt_sha256"]
        trace[-1]["offset_ns"] += 1
        rows[-1]["offset_ns"] += 1
        with self.assertRaises(ValueError):
            check()
        trace[-1]["offset_ns"] -= 1
        rows[-1]["offset_ns"] -= 1
        trace[0]["variant"] += 1
        with self.assertRaises(ValueError):
            check()
