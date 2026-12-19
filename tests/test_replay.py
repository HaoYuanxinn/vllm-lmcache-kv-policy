import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import dump
from ops.bundle import group_data
from profiling.replay import check_clock, inspect_groups


class PreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.base = self.job / "C-1"
        self.work = self.base / "attempt-50"
        self.work.mkdir(parents=True)
        self.receipt = dict(attempt=self.work.name)
        dump(self.job / "manifest.json", dict(groups=[dict(id=self.base.name)]))

    def test_preview_does_not_require_or_create_a_batch_exit_marker(self):
        self.assertEqual(group_data(self.base, self.receipt, preview=True), self.work)
        marker = self.job / "runner.exit"
        self.assertFalse(marker.exists())
        for failure in (None, "1"):
            if failure:
                marker.write_text(failure)
            with self.assertRaisesRegex(ValueError, "not succeeded"):
                group_data(self.base, self.receipt)
        marker.write_text("0")
        self.assertEqual(group_data(self.base, self.receipt), self.work)

    def test_flat_export_and_attempt_cannot_be_mixed(self):
        dump(self.base / "spec.json", {})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            group_data(self.base, self.receipt, preview=True)
        self.work.rmdir()
        self.assertEqual(group_data(self.base, self.receipt), self.base)
        with self.assertRaisesRegex(ValueError, "Invalid attempt"):
            group_data(self.base, dict(attempt="../attempt-1"))

    def test_preview_fails_on_uncommitted_or_out_of_range_groups(self):
        with self.assertRaisesRegex(ValueError, "committed receipt"):
            inspect_groups([self.job], preview=1)
        for limit in (-1, 0, 2):
            with self.assertRaisesRegex(ValueError, "prefix"):
                inspect_groups([self.job], preview=limit)
        with self.assertRaisesRegex(ValueError, "one batch"):
            inspect_groups([self.job, self.job], preview=1)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.r = dict(
            index=1,
            id="case",
            response_id="cmpl-case",
            ok=True,
            output_ids=[1, 3, 2],
            output_n=3,
            offset_ns=10**6,
            sent_ns=3 * 10**6,
            first_ns=8 * 10**6,
            last_ns=12 * 10**6,
            end_ns=14 * 10**6,
            scheduled_ns=2 * 10**6,
            late_ms=1.0,
            ttft_ms=5.0,
            tpot_ms=2.0,
            itl_ms=[1.5, 2.5],
            merged=False,
            finish_reason="length",
        )

    def test_timing(self):
        check_clock(self.r, 10**6, 10**6)
        for edit in (
            dict(merged=True),
            dict(itl_ms=[1.0, 2.0]),
            dict(late_ms=2.0),
            dict(scheduled_ns=2),
            dict(tpot_ms=0),
            dict(ttft_ms=6.0),
            dict(output_n=4),
            dict(end_ns=1),
        ):
            with self.assertRaises(ValueError):
                check_clock(dict(self.r, **edit), 10**6, 10**6)

    def test_merged_and_warm(self):
        check_clock(dict(self.r, merged=True, itl_ms=None), 10**6, 10**6)
        warm = dict(
            self.r,
            index=-1,
            output_n=1,
            output_ids=[2],
            itl_ms=[],
            tpot_ms=None,
            last_ns=8 * 10**6,
            scheduled_ns=None,
            offset_ns=None,
            late_ms=None,
        )
        check_clock(warm, None, 15 * 10**6)
        with self.assertRaises(ValueError):
            check_clock(warm, None, 10**6)
