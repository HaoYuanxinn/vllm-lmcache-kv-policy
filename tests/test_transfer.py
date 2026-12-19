import unittest
from importlib.util import find_spec

from benchmark.gaps import MAIN, PROBE, Layout, cases
from benchmark.transfer import grid
from policy.core import Features, Selector, fit
from policy.extension import Extension, design, make
from profiling.calibrate import Unit
from profiling.transfer import fit_layout
from profiling.transfer_report import interval, paired_data


def sample_table():
    x = Features(8, 0, 8, 8)
    return dict(
        schema="transfer-1",
        coefficients=[0, -28, -25, 44],
        layout_median_abs_error_ms=8,
        base=fit((str(i), x, dict(full=10, memory=80)) for i in range(10)),
        margin_ms=5,
    )


class TransferTests(unittest.TestCase):
    def test_frozen_unknown_behavior(self):
        model = sample_table()
        h = make(mode="hybrid", table=model, margin_ms=5)
        r = Extension("ratio", model)
        original = Selector("cost", table=model["base"], margin_ms=5)
        known = Features(8, 0, 8, 8)
        self.assertGreater(h.predict(known), 100)
        self.assertEqual(h.choose(known), original.choose(known))
        self.assertEqual(h.choose(known)[0], "full")
        self.assertEqual(r.choose(known)[0], "memory")
        self.assertEqual(h.choose(Features(12, 0, 12, 11)), ("memory", "estimate"))
        self.assertEqual(h.choose(Features(12, 0, 12, 1)), ("full", "estimate"))
        self.assertEqual(h.choose(Features(32, 13, 17, 3)), ("full", "outside"))
        self.assertEqual(h.choose(Features(4, 4, 4, 0)), ("full", "no_disk"))
        self.assertEqual(h.choose(Features(4, 3, 4, 1)), ("full", "estimate"))
        self.assertEqual(r.choose(Features(4, 3, 4, 1)), ("memory", "ratio"))
        for changed in (
            dict(coefficients=[0, 1, 2, 3]),
            dict(layout_median_abs_error_ms=-1),
            dict(schema=4),
        ):
            with self.assertRaises(ValueError):
                Extension("ratio", dict(model, **changed))
        self.assertIsInstance(make(mode="full"), Selector)

    def test_unseen_layouts(self):
        self.assertEqual(len(set(grid())), 22)
        self.assertFalse(set(grid()) & set(MAIN + PROBE))
        rows = list(cases(64513, 4, transfer=True))
        self.assertEqual(len(set(k for k, _ in rows)), 88)
        self.assertEqual(rows, list(cases(64513, 4, transfer=True)))
        with self.assertRaises(ValueError):
            list(cases(1, 1, True, True))

    @unittest.skipUnless(find_spec("numpy"), "offline resampling")
    def test_paired_layout_interval(self):
        settings = dict(seed=81, draws=600)
        cube = [[[23] * 4 for _ in range(22)] for _ in range(3)]
        result = interval(cube, settings)
        self.assertEqual(result["low_ms"], 23)
        self.assertEqual(result["high_ms"], 23)
        cube[0][0][0] = -20
        other = interval(cube, settings)
        self.assertLess(other["low_ms"], other["high_ms"])
        self.assertAlmostEqual(other["reference_minus_H_ms"], 23 - 43 / (3 * 22 * 4))
        self.assertEqual(other, interval(cube, settings))
        with self.assertRaises(ValueError):
            interval(cube[:1], settings)
        with self.assertRaises(ValueError):
            paired_data([], "F")

    @unittest.skipUnless(find_spec("numpy"), "offline calibration")
    def test_known_slope_and_singleton_layout_rejection(self):
        beta = (2, -6, -10, 22)
        items = []
        for level in MAIN:
            x = Layout(*level).features()
            diff = sum(a * b for a, b in zip(design(x), beta, strict=True))
            for _ in range(8):
                label = str(len(items))
                items.append(Unit(label, label, x, 1000 + diff, 1000))
        fitted = fit_layout(items)
        self.assertEqual(fitted["coefficients"], list(beta))
        self.assertAlmostEqual(fitted["layout_median_abs_error_ms"], 0)
        with self.assertRaises(ValueError):
            fit_layout(items[:-1])
        with self.assertRaises(ValueError):
            fit_layout(items + items[:1])
