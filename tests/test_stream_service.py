import unittest

from profiling.stream_service import pool


class PoolTests(unittest.TestCase):
    def test_weighted_time_and_unknowns(self):
        rows = [
            dict(
                profile="boundary",
                arm="C",
                seed="1",
                elapsed_s="2",
                good="6",
                n="10",
                loaded_gib="1",
            ),
            dict(
                profile="boundary",
                arm="C",
                seed="2",
                elapsed_s="6",
                good="4",
                n="10",
                loaded_gib="0.5",
            ),
        ]
        limits = [dict(r, limit_ms="100", good_lo="2", good_hi="3") for r in rows]
        [summary] = pool(rows, limits)
        self.assertEqual(summary["goodput"], 10 / 8)
        self.assertEqual(summary["goodput_100_lo"], 4 / 8)
        self.assertEqual(summary["goodput_100_hi"], 6 / 8)
        self.assertEqual(summary["loaded_gib"], 1.5)
        for wrong in [
            limits[1:],
            limits * 2,
            limits + [dict(limits[1], batch_tokens="512")],
            [limits[0], dict(limits[1], elapsed_s="4")],
            [dict(limits[0], good_hi="11"), limits[1]],
        ]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                pool(rows, wrong)
