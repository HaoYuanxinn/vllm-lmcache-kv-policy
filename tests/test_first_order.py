import random
import unittest

from profiling.first_order import changes, describe, inversions, measure, order


def point(i, s, f, good=True):
    return dict(
        id=i,
        line=i,
        sent_ns=s,
        first_ns=f,
        loaded=0,
        plan_ns=i,
        good=int(good),
        added_ns=None,
        step_ns=None,
        overlap_ns=0,
        unclosed=0,
    )


class FirstOrderTest(unittest.TestCase):
    def test_simultaneous_sends_and_first_tokens_are_never_ordered(self):
        rng = random.Random(613)
        for _ in range(32):
            rows = {i: point(i, rng.randrange(12), rng.randrange(15, 29)) for i in range(30)}
            for r in rows.values():
                r["first_ns"] -= rng.randint(0, 4)
            expected = {
                (i, j)
                for i, x in rows.items()
                for j, y in rows.items()
                if x["sent_ns"] < y["sent_ns"] and x["first_ns"] > y["first_ns"]
            }
            result = inversions(rows)
            self.assertEqual(result, inversions(rows))
            self.assertEqual({(q["earlier"], q["later"]) for q in result}, expected)
            for i, r in rows.items():
                self.assertEqual(
                    r["open_before"],
                    sum(x["sent_ns"] < r["sent_ns"] < x["first_ns"] for x in rows.values()),
                )
                self.assertEqual(r["ahead"], sum(j == i for _, j in expected))
                self.assertEqual(r["behind"], sum(k == i for k, _ in expected))

    def test_clock_order_at_different_observation_points(self):
        x = dict(point(1, 5, 30), added_ns=9, step_ns=20, loaded=1)
        y = dict(point(2, 7, 25), added_ns=8, step_ns=20)
        z = dict(point(3, 16, 30), added_ns=17, step_ns=21)
        data = {q["id"]: q for q in [x, y, z]}
        pairs = inversions(data)
        self.assertEqual(len(pairs), 1)
        summary = describe(data, pairs, True)
        self.assertEqual(summary["on_entry_reversed"], 1)
        self.assertEqual(summary["on_step_same"], 1)
        self.assertEqual(summary["earlier_loaded"], 1)
        self.assertEqual(summary["involved"], 2)
        with self.assertRaises(ValueError):
            order(5, None)

    def test_same_send_order_is_required_even_for_identical_plans(self):
        a = {1: point(1, 0, 10), 2: point(2, 0, 12), 3: point(3, 1, 13), 4: point(4, 2, 14)}
        b = {1: point(1, 0, 14), 2: point(2, 2, 13), 3: point(3, 1, 12), 4: point(4, 3, 14, False)}
        result = changes(a, b)
        self.assertEqual(
            (result["possible"], result["send_tie"], result["send_changed"]), (6, 1, 1)
        )
        self.assertEqual((result["first_tie"], result["reversed"], result["involved"]), (1, 1, 2))
        self.assertEqual((result["flips"], result["flips_involved"]), (1, 0))
        b[1]["plan_ns"] = 7
        with self.assertRaises(ValueError):
            changes(a, b)

    def test_first_gap_reconciliation_and_clip_prefetch(self):
        def job(k, d):
            return dict(job=k, lookup_ms=d / 1e6, loaded_objects=1)

        r = dict(
            id="r",
            key="line-12",
            sent_ns=100,
            scheduled_ns=99,
            first_ns=130,
            event_ns=[130, 150],
            last_ns=150,
            output_n=2,
            ok=True,
            jobs=[job(0, 5), job(1, 12)],
        )
        loads = {0: ("r", 120, 125), 1: ("r", 122, 134)}
        q = measure([r], 95, loads)["r"]
        self.assertEqual(
            (q["sent_ns"], q["first_ns"], q["overlap_ns"], q["loaded"]), (5, 35, 10, 2)
        )
        with self.assertRaises(ValueError):
            measure([r, r], 95, loads)
        with self.assertRaises(ValueError):
            measure([r], 99, loads, {"r": dict(added_ns=110, start_ns=111, end_ns=132)})
