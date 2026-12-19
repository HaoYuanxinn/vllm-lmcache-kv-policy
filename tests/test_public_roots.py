from unittest import TestCase

from profiling.public_roots import classify, outcomes, peak, root


def example(line, size, first=1):
    return [line, line * 10, size, 7, [first] + [3] * ((size - 1) // 16)]


class RootTests(TestCase):
    def data(self):
        # 255 does not establish a full root; 256 establishes one for the
        # future but is too short for the current request to restore in full.
        rows = [
            example(1, 255),
            example(2, 256, 2),
            example(3, 257),
            example(4, 257, 2),
            example(5, 256),
            example(6, 300),
            example(7, 300, 4),
        ]
        return list(classify(rows, 2, {root(rows[1])}, {root(rows[3])}))

    def test_ancestry_warmup_and_selected_arrival_distance(self):
        a, b, c, d, e = self.data()
        self.assertFalse(a["prior_in_window"])
        self.assertEqual(a["root_scope"], "new_root")
        self.assertTrue(b["prior_in_warm"])
        self.assertTrue(b["earlier_test"])
        self.assertEqual(b["distance"], 2)
        self.assertEqual(b["root_scope"], "previously_seen")
        self.assertEqual(c["root_scope"], "too_short")
        self.assertEqual(d["distance"], 1)
        self.assertFalse(e["prior_in_window"])
        self.assertEqual(peak([1, 5, 5, 11], 10), 3)
        self.assertEqual(peak([1, 11], 10), 1)
        with self.assertRaises(ValueError):
            peak([11, 10], 10)

    def test_good_completions_on_different_roots_are_never_pooled_across_time_denominators(self):
        labels = self.data()
        rows = [
            dict(
                trace="A",
                window="w1",
                arm=a,
                line=r["line"],
                input_tokens=r["input_tokens"],
                output_tokens=7,
                prior_prompt_tokens=256 if r["prior_in_window"] else 0,
                good=str(a == "T"),
                planned_good="False",
                declined=0,
                complete_loads=int(a == "C"),
                T_cells=1,
            )
            for r in labels
            for a in "CT"
        ]

        def compute(data):
            return list(outcomes(data, "A", dict(w1=labels), "CT"))

        result = compute(rows)
        self.assertEqual(len(result), 12)
        tgt = next(
            r
            for r in result
            if r["window"] == "all" and r["root_scope"] == "new_root" and r["arm"] == "T"
        )
        self.assertEqual(tgt["saved_cells"], 3)
        self.assertEqual(tgt["gained"], 3)
        for bad in (
            rows[:-1],
            [*rows, rows[1]],
            [*rows[:-1], dict(rows[-1], prior_prompt_tokens=256)],
        ):
            with self.assertRaises(ValueError):
                compute(bad)
