"""Verify aggregation, interval endpoints and portable SVG output without a GPU."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from profiling.budget_plot import difference, draw, measurements
from profiling.budget_trial import RATE, SEEDS, N
from profiling.stats import write_csv
from profiling.stream_service import pool, read_table


def fixture(report):
    service, bounds = [], []
    for budget, arm, known in [
        (2048, "C", 150),
        (2048, "T", 120),
        (512, "C", 170),
        (512, "T", 180),
    ]:
        for seed, seconds in zip(SEEDS, (120, 130), strict=True):
            row = dict(
                profile="boundary",
                seed=seed,
                arm=arm,
                batch_tokens=budget,
                n=N,
                elapsed_s=seconds,
                good=200,
                merged=5,
            )
            service.append(dict(**row, load=RATE, loaded_gib=11.25))
            bounds.append(
                dict(
                    **row,
                    limit_ms=100,
                    ttft_limit_ms=1150,
                    tpot_limit_ms=45,
                    good_lo=known,
                    good_hi=known + 4,
                    unknown=4,
                )
            )
    write_csv(report / "service.csv", service)
    write_csv(report / "bounds.csv", bounds)
    write_csv(report / "pooled.csv", pool(service, bounds))


class BudgetPlotTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(td.cleanup)
        self.report = Path(td.name)
        fixture(self.report)

    def test_difference_uses_opposite_endpoints_and_full_elapsed_time(self):
        rows, _ = measurements(self.report)
        for budget, (lo, hi) in [(2048, (-68, -52)), (512, (12, 28))]:
            c, t = (rows[budget, a] for a in "CT")
            self.assertEqual(c["unknown"], 8)
            left, right = difference(c, t)
            self.assertAlmostEqual(left, lo / 250)
            self.assertAlmostEqual(right, hi / 250)

    def test_svg_and_bytes(self):
        data = draw(self.report).read_bytes()
        self.assertEqual(data, (self.report / "budget_effect.svg").read_bytes())
        self.assertNotIn(b"\r", data)
        self.assertEqual(data, draw(self.report).read_bytes())
        root = ET.fromstring(data)
        labels = [e.text for e in root.findall("{*}text")]
        for label in ("−0.272 ～ −0.208", "+0.048 ～ +0.112", "78.12%", "1.600", "22.50"):
            self.assertIn(label, labels)
        self.assertTrue(any("合帧" in s for s in labels))

    def test_reject_stale_pooled_and_invalid_missing_counts(self):
        path = self.report / "pooled.csv"
        rows = read_table(path)
        rows[0]["loaded_gib"] = "0"
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "disagree"):
            draw(self.report)
        fixture(self.report)
        path = self.report / "bounds.csv"
        rows = read_table(path)
        rows[0]["unknown"] = "5"
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "unobservable"):
            draw(self.report)
        self.assertFalse((self.report / "budget_effect.svg").exists())
