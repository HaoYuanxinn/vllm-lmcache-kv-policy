import math
import random
import unittest
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

from profiling.objectives import joint_sweep, sensitivity, sweep


class DeadlineTests(unittest.TestCase):
    def test_joint_search_against_all_threshold_pairs(self):
        rng = random.Random(754)
        for _ in range(90):
            n = rng.randrange(1, 10)
            times = {k: [(rng.randrange(5), rng.randrange(6)) for _ in range(n)] for k in "CFG"}
            windows = {k: rng.randrange(1, 9) * 10**9 for k in times}
            # Exhaust all arms' coordinates with direct counting and rational rates.
            first = {a for arm in times.values() for a, _ in arm}
            step = {b for arm in times.values() for _, b in arm}
            winners = {"C": [], "C+G": []}
            for a, b in product(first, step):
                c, f, g = [sum(x <= a and y <= b for x, y in times[k]) for k in "CFG"]
                rc, rf, rg = [
                    Fraction(v * 10**9, windows[k]) for v, k in zip((c, f, g), "CFG", strict=True)
                ]
                for ref, baseline in (("C", rc), ("C+G", max(rc, rg))):
                    if rf > baseline:
                        winners[ref].append((f, rf - baseline, -a, -b, c, g))
            for r in joint_sweep(times, windows):
                triples = winners[r["against"]]
                self.assertEqual(r["F_ahead"], bool(triples))
                if not triples:
                    self.assertEqual(r["gain_per_s"], 0)
                    self.assertIsNone(r["F_pass"])
                    continue
                key = (
                    (lambda x: x[:4])
                    if r["objective"] == "most_passes"
                    else (lambda x: (x[1], x[0], *x[2:4]))
                )
                f, gap, a, b, c, g = max(triples, key=key)
                self.assertEqual((r["ttft_ms"], r["tpot_ms"]), (-a, -b))
                self.assertEqual((r["C_pass"], r["F_pass"], r["G_pass"]), (c, f, g))
                self.assertEqual(r["gain_per_s"], float(gap))

    def test_joint_equality_and_nanosecond_difference(self):
        times = {k: [(1, 2), (1, 2)] for k in "CFG"}
        t = 10**17
        records = joint_sweep(times, {"C": t + 1, "F": t, "G": t})
        self.assertTrue(records[0]["F_ahead"])
        self.assertGreater(records[0]["gain_per_s"], 0)
        self.assertFalse(records[2]["F_ahead"])
        times["F"] = [(1, 2), (math.nan, 1)]
        with self.assertRaises(ValueError):
            joint_sweep(times, dict.fromkeys("CFG", 1))
        with self.assertRaises(ValueError):
            joint_sweep(times, dict.fromkeys("CFG", 0))
        with self.assertRaises(ValueError):
            joint_sweep({"C": [], "F": [], "G": []}, dict.fromkeys("CFG", 1))

    def test_exact_steps_include_all_ties(self):
        # Processing F first at 45 would invent a momentary lead on the shared threshold.
        self.assertEqual(
            list(sweep({"C": [45, 45], "F": [45, 46]}, 1, 1)),
            [(45, 2, 1, -1), (46, 2, 2, 0)],
        )
        self.assertEqual(list(sweep({"C": [], "F": []}, 2, 4)), [])
        self.assertEqual(list(sweep({"C": [], "F": [1]}, 2, 4)), [(1, 0, 1, 0.25)])

    def test_exact_sweep_against_brute_force(self):
        rng = random.Random(901)
        for _ in range(100):
            times = {
                arm: [rng.randrange(4, 18) / 2 for _ in range(rng.randrange(20))] for arm in "CF"
            }
            got = list(sweep(times, 9, 23))
            brute = []
            for v in sorted(set(times["C"] + times["F"])):
                c, f = [sum(x <= v for x in times[k]) for k in "CF"]
                brute.append((v, c, f, f / 23 - c / 9))
            self.assertEqual(got, brute)

    def test_invalid_measurements(self):
        for bad in [math.nan, math.inf, -1]:
            with self.assertRaises(ValueError):
                list(sweep({"C": [1], "F": [bad]}, 1, 1))
            with self.assertRaises(ValueError):
                list(sweep({"C": [1], "F": [1]}, bad, 1))

    def test_paired_filter_uses_both_streams_and_preserves_denominators(self):
        rows, arms = {}, {}
        for k, seconds in zip("CFG", [2, 4, 2], strict=True):
            rows[k] = [
                dict(seed=7, index=0, ttft_ms=1150, tpot_ms=45),
                dict(seed=7, index=1, ttft_ms=1151 if k == "C" else 1100, tpot_ms=46),
                dict(seed=7, index=2, ttft_ms=10, tpot_ms=44 if k == "C" else 55),
            ]
            arms[k] = [
                SimpleNamespace(seed=7, seconds=seconds, counts=dict(good=2 if k == "C" else 1))
            ]
        slo = dict(ttft_ms=1150, tpot_ms=45)
        shown, proof = sensitivity(80, rows, arms, {(7, 0)}, slo)
        point = next(r for r in shown if r["tpot_ms"] == 45)
        self.assertEqual([point[k] for k in ("both", "only_C", "only_F", "neither")], [1, 1, 0, 1])
        self.assertEqual(point["delta_per_s"], -0.75)
        self.assertEqual(shown[-1]["F_pass"], 3)
        self.assertEqual(proof[-1]["C_seconds"], 2)
        self.assertEqual(proof[-1]["F_seconds"], 4)
        self.assertEqual(proof[-1]["n"], 2)
        self.assertEqual(proof[-1]["eligible_C"], 1)
        self.assertEqual(proof[-1]["eligible_F"], 2)
        self.assertFalse(proof[0]["F_higher_goodput"])
        self.assertTrue(proof[0]["F_more_passes"])
        rows["F"].reverse()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            sensitivity(80, rows, arms, set(), slo)
