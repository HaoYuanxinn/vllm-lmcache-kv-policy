import io
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from profiling.evidence import request_id
from profiling.step_trace import DiagnosticScheduler, Observe, assignment, correlate


class StepTests(unittest.TestCase):
    def test_preserves_schedule_and_compacts_identifiers(self):
        rid = request_id("r")
        result = SimpleNamespace(
            num_scheduled_tokens={f"cmpl-{rid}-0": 16}, total_num_scheduled_tokens=16
        )

        class Schedule:
            def schedule(self, throttle_prefills=False):
                self.throttle = throttle_prefills
                return result

        class Traced(Observe, Schedule):
            pass

        t = Traced()
        t._step_log = io.StringIO()
        self.assertIs(t.schedule(throttle_prefills=True), result)
        self.assertTrue(t.throttle)
        self.assertEqual(json.loads(t._step_log.getvalue())["assigned"], {rid: 16})
        result.total_num_scheduled_tokens = 15
        with self.assertRaises(ValueError):
            assignment(result)
        result.num_scheduled_tokens = {"unknown-id": 15}
        with self.assertRaises(ValueError):
            assignment(result)

    def test_preserve_engine_mode(self):
        class Scheduler:
            def __init__(self, vllm_config):
                self.cfg = vllm_config

        class AsyncScheduler(Scheduler):
            pass

        modules = {
            "vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=Scheduler),
            "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=AsyncScheduler),
        }
        for flag, base in ((True, AsyncScheduler), (False, Scheduler)):
            with (
                TemporaryDirectory() as root,
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, KVLAB_PRIVATE_CAPTURE=root),
                patch("profiling.step_trace.version", return_value="0.33.0"),
                patch("pathlib.Path.stat", return_value=SimpleNamespace(st_mode=0o700)),
            ):
                cfg = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=flag))
                engine = DiagnosticScheduler(vllm_config=cfg)
                engine._step_log.close()
                self.assertIsInstance(engine, base)
                self.assertIs(engine.cfg, cfg)
                self.assertEqual(
                    json.loads((Path(root) / "steps.jsonl").read_text())["base"], base.__name__
                )

    def test_step_boundaries(self):
        sample = dict(
            identity=[["prime"], ["obs"], ["target"]],
            id="target",
            budget=512,
            sent_ns=5,
            first_ns=20,
            expected_local_tokens=512,
        )
        log = [
            dict(base="AsyncScheduler"),
            dict(start_ns=1, end_ns=2, assigned={"obs": 1}),
            dict(start_ns=7, end_ns=9, assigned={"target": 511, "obs": 1}),
            dict(start_ns=12, end_ns=17, assigned={"target": 1}),
        ]
        with TemporaryDirectory() as root:
            p = Path(root) / "steps.jsonl"

            def analyze():
                p.write_text("".join(json.dumps(r) + "\n" for r in log))
                return correlate(p, sample, dict(clock_offset_ns=[20, 21]))

            out = analyze()
            self.assertIs(out["coassigned"], True)
            self.assertEqual(out["coassigned_steps"], 1)
            self.assertEqual(out["expected_local_tokens"], out["target_tokens_total"])
            self.assertEqual(out["target_tokens_total"], 512)
            self.assertEqual([r["target_tokens_so_far"] for r in out["target_steps"]], [511, 512])
            self.assertEqual([r["coassigned"] for r in out["target_steps"]], [True, False])
            self.assertEqual([r["observer_tokens"] for r in out["target_steps"]], [1, 0])
            self.assertEqual(out["target_steps"][0]["sqlite_schedule_ns"], [27, 30])
            with self.assertRaisesRegex(ValueError, "clock offset"):
                correlate(p, sample, dict(clock_offset_ns=[21, 20]))
            log[-1]["start_ns"] = 8
            with self.assertRaises(ValueError):
                analyze()
            log[-1].update(start_ns=12, assigned={"target": 512, "obs": 1})
            with self.assertRaises(ValueError):
                analyze()
            log[-1].update(assigned={"outsider": 1})
            with self.assertRaises(ValueError):
                analyze()

    def test_host_only_distinguishes_separate_assignments_from_a_shared_step(self):
        sample = dict(
            identity=[["prime"], ["obs"], ["target"]],
            id="target",
            budget=512,
            sent_ns=5,
            first_ns=20,
            expected_local_tokens=32,
        )
        log = [
            dict(base="Scheduler"),
            dict(start_ns=6, end_ns=7, assigned={"obs": 1}),
            dict(start_ns=8, end_ns=9, assigned={"obs": 0, "target": 32}),
            dict(start_ns=10, end_ns=11, assigned={"obs": 1}),
        ]
        with TemporaryDirectory() as root:
            p = Path(root) / "steps.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in log))
            out = correlate(p, sample, mapping=None)
            self.assertIs(out["coassigned"], False)
            self.assertEqual(out["coassigned_steps"], 0)
            [step] = out["target_steps"]
            self.assertEqual(step["host_schedule_ns"], [8, 9])
            self.assertNotIn("sqlite_schedule_ns", step)
            self.assertIs(step["coassigned"], False)
            self.assertEqual(step["observer_tokens"], 0)
            self.assertEqual(step["target_tokens"], 32)
            self.assertEqual(step["target_tokens_so_far"], 32)

    def test_local_token_accounting_rejects_missing_extra_and_invalid_counts(self):
        sample = dict(
            identity=[["prime"], ["obs"], ["target"]],
            id="target",
            budget=512,
            sent_ns=5,
            first_ns=20,
        )
        log = [
            dict(base="Scheduler"),
            dict(start_ns=6, end_ns=7, assigned={"obs": 1, "target": 511}),
            dict(start_ns=8, end_ns=9, assigned={"target": 1}),
        ]
        with TemporaryDirectory() as root:
            p = Path(root) / "steps.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in log))
            with self.assertRaisesRegex(ValueError, "positive integer"):
                correlate(p, sample)
            for expected in (True, 512.0, 0, -1):
                with (
                    self.subTest(expected=expected),
                    self.assertRaisesRegex(ValueError, "positive integer"),
                ):
                    correlate(p, dict(sample, expected_local_tokens=expected))
            for expected in (511, 513):
                with (
                    self.subTest(expected=expected),
                    self.assertRaisesRegex(ValueError, "token total 512"),
                ):
                    correlate(p, dict(sample, expected_local_tokens=expected))
            log[-1]["assigned"]["prime"] = 1
            p.write_text("".join(json.dumps(r) + "\n" for r in log))
            with self.assertRaisesRegex(ValueError, "Prime still scheduled"):
                correlate(p, dict(sample, expected_local_tokens=512))
