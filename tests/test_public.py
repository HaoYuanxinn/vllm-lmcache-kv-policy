import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as Box

from benchmark.bailian import (
    TIMEOUT,
    PrefixHistory,
    block,
    check,
    load,
    prepare,
    provenance,
    schedule,
)
from ops.batch import read, spec_id
from ops.prepare_bailian import FILES, WARM, WINDOWS, extract, filter_reason
from ops.study_queue import stream_plan
from profiling.public_plan import CAP, METRICS, TESTS, arms_for, capacity_rate, orders, pilot_rate
from profiling.public_stats import paired, point, verdict

CFG = Path(__file__).resolve().parents[1] / "configs"


class TestPublicReplay(unittest.TestCase):
    def test_source_indices_and_ineligible_records(self):
        valid = dict(input_length=17, output_length=2, timestamp=0.25, hash_ids=[1, 8])
        self.assertEqual(extract(3, valid), [3, 250_000_000, 17, 2, [1, 8]])
        with self.assertRaises(ValueError):
            extract(3, dict(valid, hash_ids=[1]))
        with self.assertRaises(ValueError):
            extract(3, dict(valid, timestamp=-1))
        self.assertEqual(filter_reason(extract(3, dict(valid, output_length=1))), "one_token")
        self.assertIsNone(filter_reason(extract(3, dict(valid, output_length=9199))))
        self.assertEqual(filter_reason(extract(3, dict(valid, output_length=9200))), "over_context")

    def test_no_spurious_block_or_island_hits(self):
        ids = [block("A", h) for h in (0, 1, 10, 100_000, 100_001, 3_800_000)]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(all(len(x) == 16 and min(x) > 0 and max(x) < 151643 for x in ids))
        self.assertNotEqual(block("B", 0), block("A", 0))
        with self.assertRaises(ValueError):
            block("B", -1)
        p = PrefixHistory()
        self.assertEqual(p.add([1, 2, 3], 40), (0, False))
        self.assertEqual(p.add([1, 2, 3], 40), (32, True))
        self.assertEqual(p.add([1, 2, 3], 48), (32, False))
        self.assertEqual(p.add([7, 2, 3], 48), (0, False))
        self.assertEqual(p.add([1, 9, 3], 48), (16, False))

    def test_tied_arrivals_and_exact_span(self):
        self.assertEqual(schedule([22, 23, 23, 24], 1.5), [0, 10**9, 10**9, 2 * 10**9])
        self.assertEqual(schedule([1, 2, 3], None), [None] * 3)
        for times in ([1], [2, 2], [1, 3, 2]):
            with self.assertRaises(ValueError):
                schedule(times, 1.0)

    def test_frozen_disjoint_windows(self):
        # A fresh trial has no derived table or capacity manifest before calibration.
        if (CFG / (CAP + ".json")).exists():
            self.assertEqual(stream_plan(CAP, CFG), read(CFG / (CAP + ".json")))
        for trace in FILES:
            prev = 0
            for name in WINDOWS:
                data = load(CFG, trace, name)
                self.assertGreater(data["first_line"], prev)
                self.assertEqual(len(data["records"]), WARM + WINDOWS[name][-1])
                prev = data["last_line"]

    def test_repeat_identity_and_reconstruction(self):
        data = load(CFG, "A", "capacity")
        warm, timed = prepare(data, None)
        self.assertLess(len({p.digest for p in timed}), len(timed))
        self.assertEqual(len({p.query.rid for p in timed}), len(timed))
        self.assertTrue(all(len(p.ids) + p.query.output <= 9216 for p in timed))
        traj = [p.spec() for p in warm + timed]
        rows = [
            dict(
                p.spec(),
                output_n=p.query.output,
                shared=p.query.shared,
                response_id="cmpl-" + p.query.rid,
                ok=True,
                skip=False,
            )
            for p in timed
        ]
        s = dict(
            seed=data["first_line"],
            rate=None,
            timeout_s=TIMEOUT,
            trajectory=spec_id(traj),
            source=provenance(CFG, data),
        )
        check(s, traj, rows, len(warm), CFG)
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaises(ValueError):
            check(s, traj, rows, len(warm), CFG)
        changed = deepcopy(traj)
        changed[0]["prompt_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            check(dict(s, trajectory=spec_id(changed)), changed, rows, len(warm), CFG)

    def test_rate_and_exposure_gates(self):
        self.assertEqual(capacity_rate(256, 512), 0.375)
        self.assertEqual(pilot_rate(0.91, 31, 15, 0, 10), 0.91)
        for peak, last, p in [(32, 10, 0), (22, 16, 0), (10, 8, 1)]:
            self.assertEqual(pilot_rate(0.91, peak, last, p, 10), 0.728)
        with self.assertRaises(ValueError):
            pilot_rate(0.91, 10, 5, 0, 50.01)
        counts = dict(V_diff_E=1, V_declines=3, U_diff_E=1, U_declines=2)
        self.assertEqual(arms_for(counts, dict(followup=True)), "CTEV")
        self.assertEqual(arms_for(counts, dict(followup=False)), "CTEU")
        self.assertEqual(
            arms_for(dict(counts, U_declines=0, V_diff_E=0), dict(followup=True)), "CTE"
        )
        order = orders("CTEV")
        self.assertEqual(len({(a, b) for q in order for a, b in zip(q, q[1:], strict=False)}), 12)

    def test_window_resampling_and_strict_stream_guard(self):
        limits = read(CFG / "confirm-protocol.json")["guard"]

        def group(i, arm):
            return Box(
                seed=i,
                counts=Counter(loaded=(1 << 30) * (5 if arm == "C" else 4)),
                seconds=i + 1,
                rows=[(100.0 + i, 25.0, 0, True), (120.0 + i, 22.0, 0, True)],
            )

        arms = {arm: [group(i, arm) for i in range(4)] for arm in "CT"}
        service = {arm: point(g) for arm, g in arms.items()}
        data = list(paired(arms, service, limits))
        self.assertEqual({r["metric"] for r in data}, set(METRICS))
        self.assertTrue(all(r["draws"] == 256 for r in data))
        self.assertEqual(next(r for r in data if r["metric"] == "loaded_gib")["low"], 0.8)
        bounds = [
            dict(window=w, arm=a, limit_ms=100, goodput_lo=1.0, goodput_hi=1.0)
            for w in TESTS
            for a in arms
        ]
        report = verdict(service, bounds, limits)
        self.assertTrue(report["T"]["passed"])
        self.assertFalse(report["T"]["joint_pass"])
        with self.assertRaises(ValueError):
            verdict(service, bounds[:-1], limits)
        with self.assertRaises(ValueError):
            list(paired(dict(arms, T=arms["T"][::-1]), service, limits))

        # A zero-read window yields one undefined draw out of 4**4, not an
        # artificial 0% saving or a missing run. Keep the other measures.
        arms["C"][0].counts["loaded"] = 0
        service["C"] = point(arms["C"])
        by = {r["metric"]: r for r in paired(arms, service, limits)}
        self.assertEqual(by["loaded_gib"]["defined"], 255)
        self.assertEqual(by["goodput"]["defined"], 256)
        for item in arms["C"]:
            item.counts["loaded"] = 0
        service["C"] = point(arms["C"])
        sparse = verdict(service, bounds, limits)["T"]
        self.assertIsNone(sparse["ratios"]["loaded_gib"])
        self.assertFalse(sparse["passed"])
        self.assertFalse(sparse["checks"]["loaded_gib"])
        row = next(r for r in paired(arms, service, limits) if r["metric"] == "loaded_gib")
        self.assertEqual(row["defined"], 0)
        self.assertIsNone(row["high"])
        from profiling.confirm_report import guard

        with self.assertRaises(ValueError):
            guard(service["T"], service["C"], limits)
        with self.assertRaises(ValueError):
            guard(
                service["T"],
                dict(service["C"], loaded_gib=float("nan")),
                limits,
                allow_undefined=True,
            )
