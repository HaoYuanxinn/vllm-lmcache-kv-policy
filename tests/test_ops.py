import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ops import batch, doctor


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.item = {
            "id": "drill",
            "argv": ["-m", "ops.drill", "--samples", "3", "--fail-first", "--delay", "0.02"],
            "timeout_s": 8,
            "stall_s": 3,
            "samples": 3,
            "retries": 1,
        }

    def test_no_writes_to_system_disk(self):
        with self.assertRaises(RuntimeError):
            doctor.validate_workdir(Path(self.root.anchor))

    def test_validation(self):
        for key, val in [
            ("id", "../bad"),
            ("id", ".."),
            ("retries", 10),
            ("samples", 0),
            ("stall_s", 0),
            ("argv", "shell"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                batch.validate(dict(self.item, **{key: val}))

    def test_receipts(self):
        a = self.root / "attempt-1"
        a.mkdir()
        batch.dump(a / "result.json", {"ok": True, "samples": 1})
        (a / "samples.jsonl").write_text(json.dumps({"id": "one", "ok": True}) + "\n")
        hashes = batch.check_artifacts(a, 1)
        batch.dump(
            self.root / "complete.json", {"signature": "abc", "attempt": a.name, "hashes": hashes}
        )
        self.assertTrue(batch.complete(self.root, "abc", 1))
        self.assertFalse(batch.complete(self.root, "changed", 1))
        self.assertFalse(batch.complete(self.root, "abc", 2))
        (a / "samples.jsonl").write_text(json.dumps({"id": "changed", "ok": True}) + "\n")
        self.assertFalse(batch.complete(self.root, "abc", 1))
        (a / "samples.jsonl").write_text("{")
        self.assertFalse(batch.complete(self.root, "abc", 1))

    def test_bad_results_and_paths(self):
        for records in [[], [{"id": "a", "ok": False}], [{"id": "a", "ok": True}] * 2]:
            batch.dump(self.root / "result.json", {"ok": True, "samples": max(1, len(records))})
            (self.root / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            with self.assertRaises(ValueError):
                batch.check_artifacts(self.root, max(1, len(records)))
        batch.dump(
            self.root / "result.json",
            {"ok": True, "samples": 1, "artifacts": [str(Path(__file__).resolve())]},
        )
        with self.assertRaises(ValueError):
            batch.check_artifacts(self.root, 1)

    @unittest.skipUnless(os.name == "posix", "requires Linux process groups")
    @patch("ops.batch.validate_workdir")
    def test_retry_and_resume(self, _):
        src = Path(__file__).resolve().parents[1]
        plan = {"groups": [self.item]}

        def submit():
            batch.run(plan, self.root, src, poll_s=0.04)

        submit()
        job = self.root / "drill"
        self.assertEqual(len(list(job.glob("*/failed.json"))), 1)
        saved = batch.read(job / "complete.json")
        submit()
        self.assertEqual(saved, batch.read(job / "complete.json"))
        (job / saved["attempt"] / "samples.jsonl").write_text("{}\n")
        submit()
        self.assertNotEqual(saved, batch.read(job / "complete.json"))
        plan["context"] = {"change": 1}
        submit()
        self.assertEqual(len(list(job.glob("attempt-*"))), 4)

    @unittest.skipUnless(os.name == "posix", "requires Linux process groups")
    @patch("ops.batch.validate_workdir")
    def test_stalled(self, _):
        job = dict(self.item, argv=["-c", "import time;time.sleep(15)"], stall_s=1, retries=0)
        with self.assertRaises(TimeoutError):
            batch.run({"groups": [job]}, self.root, self.root, poll_s=0.05)
        self.assertFalse((self.root / "drill" / "complete.json").exists())
        self.assertEqual(batch.read(self.root / "status.json")["state"], "failed")


if __name__ == "__main__":
    unittest.main()
