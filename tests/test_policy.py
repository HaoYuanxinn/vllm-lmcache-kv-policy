import unittest
from itertools import product

from policy.core import Features, Selector, fit, reference


class PolicyTests(unittest.TestCase):
    def test_unseen_layout_is_not_necessarily_an_unseen_bucket(self):
        from policy.feedback import ShortCost

        known = Features(4, 0, 4, 4)
        unseen = Features(3, 0, 3, 3)
        self.assertEqual(known.key, "2/-1/2/all")
        self.assertEqual(unseen.key, known.key)
        table = fit([(str(i), known, {"full": 20, "memory": 10}) for i in range(8)])
        short = ShortCost(table=table, margin_ms=5)
        self.assertEqual(short.choose(unseen), ("memory", "short"))
        self.assertEqual(short.choose(Features(4, 2, 4, 2)), ("full", "unknown"))
        simple = Selector("threshold", threshold=5)
        self.assertEqual(simple.choose(Features(8, 4, 8, 1))[0], "memory")
        self.assertEqual(simple.choose(Features(8, 3, 8, 1))[0], "full")

    def test_bridge(self):
        g = Selector("bridge")
        self.assertEqual(g.choose(Features(16, 4, 16, 12)), ("memory", "bridge"))
        self.assertEqual(g.choose(Features(16, 4, 16, 11)), ("full", "bridge"))
        self.assertEqual(g.choose(Features(16, 4, 4, 0)), ("full", "no_disk"))

    def test_one_disk_cell_closes_gap(self):
        x = reference([1, 0, 1, 0], [0, 1, 1, 0])
        self.assertEqual(x, Features(4, 1, 3, 1))
        self.assertEqual(x.extra, 2)
        self.assertEqual(Selector("threshold", threshold=2).choose(x)[0], "full")
        self.assertEqual(Selector("threshold", threshold=3).choose(x)[0], "memory")
        self.assertEqual(reference([1, 0, 0, 0], [0, 1, 0, 1]), Features(4, 1, 2, 1))

    def test_masks(self):
        for n in range(6):
            for bits in product([False, True], repeat=2 * n):
                a, b = bits[:n], bits[n:]
                x = reference(a, b)
                self.assertTrue(all(a[: x.memory]))
                self.assertTrue(all(i or j for i, j in zip(a[: x.full], b, strict=False)))
                self.assertTrue(x.full == n or (not a[x.full] and not b[x.full]))
                self.assertTrue(x.memory == n or not a[x.memory])
                self.assertEqual(x.disk, sum(b[i] and not a[i] for i in range(x.full)))

    def test_calibration_and_fallback(self):
        x = Features(16, 0, 16, 16)
        samples = [
            (str(i), x, {"full": 970 + i, "memory": 520 + i, "none": 100}) for i in range(10)
        ]
        table = fit(samples, draws=160)
        self.assertNotIn("none", table["buckets"][x.key])
        self.assertEqual(table["buckets"][x.key]["memory"]["gain_ms"], 450)
        s = Selector("cost", table=table)
        self.assertEqual(s.choose(x), ("memory", "gain"))
        self.assertEqual(s.choose(Features(16, 0, 16, 1)), ("full", "unknown"))
        self.assertEqual(Selector("cost", table=fit(samples[:2])).choose(x)[0], "full")
        self.assertEqual(Selector("cost", table=table, margin_ms=450).choose(x)[0], "full")
        self.assertEqual(s.choose(Features(8, 8, 8, 0)), ("full", "no_disk"))
        with self.assertRaises(ValueError):
            fit(samples + samples)

    def test_allow_none(self):
        x = Features(8, 5, 7, 2)
        table = fit([(str(i), x, {"full": 20, "memory": 18, "none": 13}) for i in range(10)])
        self.assertEqual(Selector("cost", table=table, allow_none=True).choose(x)[0], "none")
        self.assertEqual(Selector("cost", table=table).choose(x)[0], "memory")

    def test_no_invalid_layouts(self):
        for args in [(1, -1, 1, 1), (2, 1, 1, 1), (8, 2, 4, 3), (1, 0, 1, 0)]:
            with self.assertRaises(ValueError):
                Features(*args)
        with self.assertRaises(ValueError):
            Selector("cost")
        with self.assertRaises(ValueError):
            Selector("threshold", threshold=0)
