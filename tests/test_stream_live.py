import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ops.batch import digest, dump, read, spec_id
from ops.bundle import collect
from ops.stream_live import inventory, tree, verify
from ops.study_queue import check_stream
from tests.test_probe_report import CFG, fake_run


class LiveExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        job = "unit-decode-smoke"
        live = root / "live"
        fake_run(live)
        self.folder = root / "evidence" / job
        raw = self.folder / "raw"
        raw.mkdir(parents=True)
        collect(live, raw / job)
        files = tree(raw)
        dump(raw / "SHA256.json", files)
        count, proof = check_stream("decode-smoke", live, CFG, root / "server")
        stamp = {p.parent.name: digest(p) for p in live.glob("*/complete.json")}
        dump(
            self.folder / "receipt.json",
            dict(job=job, samples=count, proof=proof, receipts=spec_id(stamp)),
        )
        archive = self.folder.parent / "sources" / ("a" * 64 + ".zip")
        archive.parent.mkdir()
        archive.write_bytes(b"stand-in for fake_run")
        self.archive = archive

    def audit(self, freeze=False):
        with patch("ops.stream_live.verify_zip") as verify_source:
            rows = verify(self.folder.parent, CFG, self.root / "tmp", freeze=freeze)
            verify_source.assert_called_once_with(self.archive, "a" * 64)
            return rows

    def test_freeze_once_rechecks_and_does_not_overwrite(self):
        self.assertEqual(self.audit(True), self.audit())
        self.assertEqual(tree(self.root / "server"), tree(self.folder / "report"))
        table = self.folder / "report/grid.csv"
        table.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.audit(True)
        self.assertEqual(table.read_bytes(), b"changed")

    def test_foreign_receipt_or_unlisted_trace(self):
        receipt = self.folder / "receipt.json"
        dump(receipt, dict(read(receipt), receipts="b" * 64))
        with self.assertRaisesRegex(ValueError, "receipts"):
            self.audit(True)
        (self.folder / "raw" / "unexpected").touch()
        with self.assertRaisesRegex(ValueError, "Unlisted"):
            self.audit(True)

    def test_partial_batch_cannot_become_a_full_release(self):
        rows = self.audit(True)
        diag = self.root / "diagnostics"
        diag.mkdir()
        dump(diag / "index.json", {})
        with patch("ops.stream_live.diagnostics", return_value=0):
            with self.assertRaisesRegex(ValueError, "partial"):
                inventory(self.folder.parent, rows, seal=True)
            with patch("ops.stream_live.STREAM", ("decode-smoke",)):
                result = inventory(self.folder.parent, rows, seal=True)
                self.assertEqual(result["groups"], 2)
                with self.assertRaisesRegex(ValueError, "inventory"):
                    inventory(self.folder.parent, [])
