import tempfile
import unittest
from pathlib import Path

from ops.batch import build_id
from ops.stage import stage


class StageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.source = self.root / "project"
        for name in (
            "configs/model.lock.json",
            "scripts/env.sh",
            "scripts/run.sh",
            "ops/batch.py",
            "tests/test_runs.py",
            "configs/requirements.in",
            "benchmark/run.py",
            "scratch/answers.py",
            "models/model.json",
            "scripts/tmp.log",
            ".local/tmp.py",
            "results/run/requests.jsonl",
        ):
            p = self.source / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(b"snapshot\n")

    def test_snapshot_preserves_bytes_skips_unrelated_files_and_never_overwrites(self):
        dest, code = stage(self.source, self.root, "demo01")
        self.assertEqual(dest, self.root / "src/demo01")
        self.assertEqual(code, build_id(self.source))
        self.assertEqual(code, build_id(dest))
        self.assertTrue((dest / "tests/test_runs.py").is_file())
        self.assertTrue((dest / "configs/requirements.in").is_file())
        self.assertTrue((dest / "benchmark/run.py").is_file())
        for name in ("scripts/tmp.log", "scratch", "models", ".local", "results"):
            self.assertFalse((dest / name).exists())
        (self.source / "ops/batch.py").write_bytes(b"new\n")
        with self.assertRaises(FileExistsError):
            stage(self.source, self.root, "demo01")
        self.assertEqual((dest / "ops/batch.py").read_bytes(), b"snapshot\n")

    def test_reject_incomplete_or_unbounded_paths_before_copying(self):
        for name in ("", "../project", "a/b", ".", "..", r"a\b"):
            with self.assertRaises(ValueError):
                stage(self.source, self.root, name)
        with self.assertRaises(ValueError):
            stage(self.root, self.root, "bad")
        self.assertFalse((self.root / "src").exists())
