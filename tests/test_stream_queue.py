import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ops.batch import read, validate
from ops.study_queue import STREAM, check_stream, guard, stream_plan
from tests.test_probe_report import fake_run


class StreamQueueTests(unittest.TestCase):
    def test_frozen_designs(self):
        cfg = Path("configs")
        guard("newStudy01", list(STREAM))
        for stage in STREAM:
            plan = stream_plan(stage, cfg)
            self.assertEqual(plan, read(cfg / f"{stage}.json"))
            for item in plan["groups"]:
                validate(item)
        with self.assertRaises(ValueError):
            guard("invalid", ["decode-grid", "decode-smoke"])
        with self.assertRaises(ValueError):
            stream_plan("other", cfg)

    def test_verify_before_continuing(self):
        with TemporaryDirectory(dir=Path.cwd()) as td:
            folder = Path(td) / "run"
            reports = Path(td) / "analysis" / "smoke"
            fake_run(folder)
            count, proof = check_stream("decode-smoke", folder, Path("configs"), reports)
            self.assertEqual(count, 12)
            self.assertEqual(proof["usable_pairs"], 6)
            self.assertEqual(proof, read(reports / "summary.json"))
            with patch(
                "profiling.probe_report.evaluate",
                return_value=dict(usable_pairs=4, paired_trials=6),
            ):
                with self.assertRaisesRegex(ValueError, "Incomplete smoke"):
                    check_stream("decode-smoke", folder, Path("configs"), reports)
            with self.assertRaisesRegex(ValueError, "manifest"):
                check_stream("decode-grid", folder, Path("configs"), reports)
