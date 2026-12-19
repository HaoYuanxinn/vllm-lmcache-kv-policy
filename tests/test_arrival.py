import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.stream_review import fingerprints, verify
from profiling.arrival import AtSend, label, ticks


class ArrivalTests(unittest.TestCase):
    def test_snapshots_use_only_earlier_events(self):
        index = AtSend(
            [
                dict(sent_ns=11, first_ns=15, end_ns=30),
                dict(sent_ns=14, first_ns=19, end_ns=25),
                dict(sent_ns=18, first_ns=20, end_ns=26),
            ]
        )
        self.assertEqual(label(index.before(11)), "alone")
        self.assertEqual(label(index.before(15)), "waiting")
        self.assertEqual(index.before(16), dict(streaming=1, pending=1))
        self.assertEqual(index.before(20), dict(streaming=2, pending=1))
        self.assertEqual(index.before(25), dict(streaming=3, pending=0))
        self.assertEqual(index.before(26), dict(streaming=2, pending=0))
        self.assertEqual(label(index.before(30)), "streaming")
        self.assertEqual(label(index.before(31)), "alone")
        with self.assertRaises(ValueError):
            AtSend([dict(sent_ns=1, first_ns=5, end_ns=4)])

    def test_drawing_preserves_ns_without_imputation(self):
        row = dict(
            merged=False, output_n=3, first_ns=10, last_ns=123456788, itl_ms=[100.000001, 23.456777]
        )
        self.assertEqual(ticks(row), [10, 100000011, 123456788])
        with self.assertRaises(ValueError):
            ticks(dict(row, merged=True, itl_ms=None))

    def test_inventory_rejects_changed_or_added_files(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root / "arrival/timeline.svg"
            f.parent.mkdir()
            f.write_bytes(b"data")
            checks = fingerprints(root)
            verify(root, checks)
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(root, checks)
            f.write_bytes(b"data")
            f.with_suffix(".csv").write_bytes(b"extra")
            with self.assertRaises(ValueError):
                verify(root, checks)
