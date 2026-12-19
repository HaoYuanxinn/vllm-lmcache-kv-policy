"""Check branch report reproducibility with and without NumPy installed."""

import random
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

from profiling.branches import RATE, linear_quantiles
from profiling.study import Observation, summary_row


def observation():
    return Observation(
        seed=1,
        arm="C",
        seconds=1.0,
        rows=[(2.6, 4.2, 0.3), (0.01, 3.7, 0.1)],
        counts=Counter(prompt=100, good=1),
        decisions=Counter(),
        native_us=[3.0],
        extra_us=[0.9, 1.6, 1.4],
        extra_disk_us=[],
        itl=[1.5, 2.5, 3.5, 3.5],
        trace=True,
        capacity=100,
    )


class BranchSummaryTests(unittest.TestCase):
    def test_no_numpy_preserves_rounding_and_missing_percentiles(self):
        with patch.dict(sys.modules, {"numpy": None}):
            row = summary_row([observation()], RATE, 1, quantiles=linear_quantiles)
        # Forward interpolation from 0.01 instead yields 1.3050000000000002.
        self.assertEqual(row["ttft_ms_p50"], 1.305)
        self.assertEqual(row["ttft_ms_p95"], 2.4705)
        self.assertEqual(row["ttft_ms_p99"], 2.5741)
        self.assertEqual(row["native_us_p99"], 3.0)
        self.assertIsNone(row["extra_disk_us_p50"])

    def test_refuse_invalid_timing_or_probability(self):
        for values in ([], [float("nan")], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                linear_quantiles(values, [0.5])
        for p in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                linear_quantiles([1], [p])

    @unittest.skipUnless(find_spec("numpy"), "optional NumPy parity check")
    def test_matches_original_numpy_summary_exactly(self):
        import numpy as np

        obs = observation()
        a = summary_row([obs], RATE, 1)
        b = summary_row([obs], RATE, 1, quantiles=linear_quantiles)
        self.assertEqual(list(a.items()), list(b.items()))
        rng = random.Random(161869)
        ps = [0, 0.1, 0.5, 0.95, 0.99, 1]
        for n in (1, 2, 3, 20, 64, 255, 256, 1000, 16384):
            values = [rng.randrange(10**10) / 1e6 for _ in range(n)]
            self.assertEqual(linear_quantiles(values, ps), np.quantile(values, ps).tolist())
