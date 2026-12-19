import unittest

from profiling.stats import paired_median, quantile


class StatTests(unittest.TestCase):
    def test_quantile(self):
        self.assertEqual(quantile([4, 1, 0, 2], 0.5), 1.5)
        self.assertEqual(quantile([9], 0.95), 9)
        with self.assertRaises(ValueError):
            quantile([], 0.5)

    def test_pair_by_id(self):
        data = paired_median({"q0": 4, "q1": 11}, {"q1": 9, "q0": 2})
        self.assertEqual(data["median"], 2)
        self.assertEqual(data["low"], 2)
        self.assertEqual(data["high"], 2)
        self.assertEqual(data["b_wins"], 2)
        with self.assertRaises(ValueError):
            paired_median({"a": 1, "b": 4}, {"a": 4, "c": 3})
