"""A long gap can affect many users simultaneously."""

import random
import unittest
from pathlib import Path

from profiling.quiet_windows import MS, analyze, partition, pool, row


def stream(name, *times):
    return dict(
        id=name,
        first_ns=times[0] * MS,
        last_ns=times[-1] * MS,
        event_ns=[v * MS for v in times],
        event_counts=[1] * len(times),
        output_n=len(times),
        ok=True,
    )


class SilenceTest(unittest.TestCase):
    def test_exact_threshold_adjacent_and_merged(self):
        r = [
            stream(0, 0, 150, 250, 400),
            stream(1, 35, 175),
            stream(2, 50, 200),
            dict(stream(3, 50), output_n=45, event_counts=[45]),
        ]
        # Excess intervals [100,150), [350,400), [135,175), [150,200).
        data, h = partition(r, 0, 500 * MS)
        self.assertEqual(h, {0: 350 * MS, 1: 110 * MS, 2: 40 * MS})
        self.assertEqual((data["n"], data["gaps"], data["over"], data["missing"]), (4, 4, 3, 1))
        self.assertEqual((data["excess_ns"], data["union_ns"]), (190 * MS, 150 * MS))
        self.assertEqual(data["shared_ns"], 40 * MS)
        pooled = row(pool([data, data]))
        self.assertEqual(pooled["excess_ms"], 380)
        self.assertEqual(pooled["union_ms"], 300)
        self.assertEqual(pooled["max_excess_ms"], 50)
        self.assertEqual(pooled["peak"], 2)
        self.assertEqual(pooled["concurrent_when_silent"], 190 / 150)
        self.assertEqual(pooled["wall_fraction"], 0.30)

    def test_zero_duration_excluded_and_failure_paths(self):
        a = stream("a", 0, 100, 200, 200)
        m, _ = partition([a], 0, 200 * MS)
        self.assertIsNone(row(m)["concurrent_when_silent"])
        self.assertEqual(row(m)["union_ms"], 0)
        for invalid in (
            [],
            [a, a],
            [dict(a, ok=False)],
            [dict(a, output_n=3)],
            [stream(0, 0, 201)],
            [stream(0, 0, 140, 130, 150)],
        ):
            with self.assertRaises(ValueError):
                partition(invalid, 0, 200 * MS)

    def test_compare_to_discrete_server_clock(self):
        rng = random.Random(372)
        for _ in range(50):
            sample = [
                stream(i, *sorted(rng.sample(range(501), rng.randint(2, 8)))) for i in range(6)
            ]
            data, h = partition(sample, 0, 500 * MS)
            stamps = [0] * 500
            for r in sample:
                events = [t // MS for t in r["event_ns"]]
                for a, b in zip(events, events[1:], strict=False):
                    for i in range(a + 100, b):
                        stamps[i] += 1
            self.assertEqual(h, {j: stamps.count(j) * MS for j in set(stamps)})
            self.assertEqual(data["excess_ns"] // MS, sum(stamps))
            self.assertEqual(data["shared_ns"] // MS, sum(j >= 2 for j in stamps))

    def test_smoke_on_public_pilot_when_present(self):
        jobs = list(Path("results/refinement/live").glob("*-public-pilot"))
        if not jobs:
            self.skipTest("Only a complete offline project contains the pilot")
        (job,) = jobs
        rows, hist = analyze("public-pilot", job)
        self.assertEqual(len(rows), 4)
        for item in rows:
            self.assertEqual(item["n"], 192)
            self.assertGreaterEqual(item["excess_ms"], item["union_ms"])
        self.assertTrue(hist)
