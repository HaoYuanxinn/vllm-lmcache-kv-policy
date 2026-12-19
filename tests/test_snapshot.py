import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ops.batch import build_id
from ops.provenance import verify_zip
from ops.snapshot import DERIVED, new_trial, write


class SnapshotTests(unittest.TestCase):
    def test_mixed_case_linux_path_order_is_portable(self):
        # Windows Path comparisons fold case. A slash-separated sort also
        # disagrees with Linux Path for the directory "b" and file "b.json".
        names = [
            "configs/b/A-test1.json",
            "configs/b/B-test1.json",
            "configs/b/NOTICE.txt",
            "configs/b/admission-sources.json",
            "configs/b.json",
        ]
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            (root / "configs/b").mkdir(parents=True)
            for name in reversed(names):
                (root / name).write_bytes(name.encode())
            h = hashlib.sha256()
            for name in names:
                h.update(name.encode() + b"\0" + hashlib.sha256(name.encode()).hexdigest().encode())
            self.assertEqual(h.hexdigest(), build_id(root))
            snap = write(root, root / "snap")
            with ZipFile(snap) as z:
                self.assertEqual(z.namelist(), names)
            dest = root / "copy"
            with ZipFile(snap) as z:
                z.extractall(dest)
            self.assertEqual(build_id(dest), h.hexdigest())

    def test_fork_and_canonical_execution_export(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp) / "original"
            for f in [
                "ops/run.py",
                "configs/gap-fit.json",
                "configs/requirements.in",
                "configs/bailian/LICENSE.txt",
                "tests/test_one.py",
                ".local/src.py",
                "results/data.json",
                "scripts/dev.pem",
                *["configs/" + n for n in DERIVED],
            ]:
                p = root / f
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(b"test")
            target = Path(tmp) / "clean"
            trial = new_trial(root, target)
            self.assertEqual(trial, target.resolve())
            with self.assertRaises(FileExistsError):
                new_trial(root, target)
            with self.assertRaises(ValueError):
                new_trial(root, root / "configs" / "other")
            self.assertTrue((root / "configs/exact.json").exists())
            self.assertNotEqual(build_id(root), build_id(trial))
            snap = write(trial, Path(tmp) / "archives")
            verify_zip(snap, build_id(trial))
            with self.assertRaises(FileExistsError):
                write(trial, Path(tmp) / "archives")
            with ZipFile(snap) as z:
                self.assertEqual(
                    set(z.namelist()),
                    {
                        "ops/run.py",
                        "configs/gap-fit.json",
                        "configs/requirements.in",
                        "configs/bailian/LICENSE.txt",
                        "tests/test_one.py",
                    },
                )
            a = write(trial, Path(tmp) / "duplicate")
            self.assertEqual(a.read_bytes(), snap.read_bytes())
