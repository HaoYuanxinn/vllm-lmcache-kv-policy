import unittest

from policy.core import Features, Selector
from profiling.calibrate import Unit, disjoint, score, selectors, tune


def units(prefix):
    rows = []
    for i in range(20):
        costly = i % 2
        name = f"{prefix}-{i}"
        x = Features(16, 0, 16, 16 if costly else 1)
        rows.append(Unit(name, "hash-" + name, x, 730 if costly else 110, 455))
    return rows


class CalibrationTests(unittest.TestCase):
    def test_tune(self):
        t, sel = tune(units("train"), units("valid"))
        self.assertEqual(len(t["buckets"]), 2)
        self.assertEqual(sel["threshold"], 1)
        self.assertEqual(sel["margin_ms"], 5.0)
        policies = selectors(sel, t)
        self.assertEqual(score(units("test"), policies["F"])["mean_regret_ms"], 0)
        self.assertEqual(score(units("test"), policies["E"])["disagreements"], 10)
        self.assertEqual(sel["best_original"], "C")
        self.assertEqual(sel["best_simple"], "G")
        t["min_pairs"] = 90
        with self.assertRaises(ValueError):
            selectors(sel, t)

    def test_disjoint(self):
        with self.assertRaises(ValueError):
            tune(units("a"), units("a"))
        a = units("a")[0]
        with self.assertRaises(ValueError):
            disjoint([a], [Unit("b", a.prompt, a.x, 20, 7)])
        with self.assertRaises(ValueError):
            disjoint([], units("b"))

    def test_low_support(self):
        t, sel = tune(units("a")[:2], units("v"))
        f = selectors(sel, t)["F"]
        self.assertEqual(score(units("test"), f), score(units("test"), Selector()))
