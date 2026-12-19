import unittest

from profiling.step_effects import matched, summarize


def observation(doc, budget, gain, extra):
    return dict(
        seed="7",
        doc=doc,
        budget=str(budget),
        blocks="1",
        suffix="257",
        read_bytes="14680064",
        gain_ms=str(gain),
        observed=str(extra),
        predicted=str(extra),
    )


class MatchedTests(unittest.TestCase):
    def test_difference_before_pooling_and_direction(self):
        raw = []
        for name, a, b in (("p", -4, 3), ("q", 8, 9), ("r", -2, 8)):
            raw.extend((observation(name, 512, a, 1), observation(name, 768, b, 0)))
        raw[-1]["observed"] = "1"
        rows = list(matched(reversed(raw)))
        summary = list(summarize(rows))
        self.assertEqual(len(summary), 2)
        for s in summary:
            self.assertEqual(s["median_relative_gain_ms"], 7)
            self.assertEqual(s["errors"], 1)
            self.assertEqual((s["C_to_D"], s["D_to_C"]), (2, 0))
            self.assertEqual(s["n"], 3)
            self.assertEqual(s["D_relative_improved"], 3)

    def test_opposite_shift_and_tie(self):
        raw = [
            observation("p", 512, 4, 0),
            observation("p", 768, -4, 1),
            observation("q", 512, 0, 0),
            observation("q", 768, 1, 1),
        ]
        s = next(summarize(matched(raw)))
        self.assertEqual(s["predicted_reduction"], -1)
        self.assertEqual((s["C_to_D"], s["D_to_C"]), (0, 1))

    def test_incomplete_duplicate_or_different_reads(self):
        a, b = observation("p", 512, 1, 0), observation("p", 768, 2, 1)
        for rows in (
            [a],
            [a, a],
            [a, b | dict(read_bytes="0")],
            [a, b | dict(seed="8")],
            [a, b | dict(budget="1024")],
        ):
            with self.assertRaises(ValueError):
                list(matched(rows))
