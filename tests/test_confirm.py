from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from benchmark.mixed import config
from ops.batch import read
from policy.core import Features
from policy.extension import make
from policy.feedback import Monitored, Snapshot
from profiling.confirm import ARMS, design, workload
from profiling.confirm_report import compare_plans, guard, pool, seed_comparisons
from profiling.protocol import GPU_BYTES
from profiling.study import check_service

CFG = Path("configs")


class ConfirmationTests(TestCase):
    def test_comparisons_retain_unequal_measurement_windows(self):
        def exposure(seed, arm):
            idx = ARMS.index(arm)
            return SimpleNamespace(
                seed=seed,
                seconds=seed + idx,
                rows=[(float(seed), seed + 1)] * 2,
                counts=Counter(good=1, loaded=2**30 * (idx + 1), merged=int(arm == "WS")),
            )

        arms = {k: [exposure(i, k) for i in [1, 2, 3, 4]] for k in ARMS}
        summary = pool(arms["C"])
        self.assertEqual(summary["goodput"], 4 / 10)
        self.assertEqual(summary["ttft_ms_p95"], 4)
        limits = design(CFG)["guard"]
        intervals, seeds = seed_comparisons(arms, limits)
        self.assertEqual(len(intervals), 20)
        self.assertEqual(len(seeds), 16)
        self.assertEqual({row["draws"] for row in intervals}, {256})
        self.assertEqual(intervals[-1]["estimate"], 50)
        self.assertEqual(seeds[0]["goodput"], 0.5)
        self.assertAlmostEqual(
            next(
                r["estimate"]
                for r in intervals
                if r["arm"] == "S" and r["reference"] == "C" and r["metric"] == "goodput"
            ),
            10 / 14,
        )
        arms["S"].reverse()
        with self.assertRaises(ValueError):
            seed_comparisons(arms, limits)

    def test_frozen_limits_and_no_error_requirement(self):
        limits = design(CFG)["guard"]
        c = dict(ttft_ms_p95=10, tpot_ms_p95=10, loaded_gib=10, goodput=20, errors=0)
        s = dict(ttft_ms_p95=11, tpot_ms_p95=11, loaded_gib=9, goodput=19, errors=0)
        self.assertTrue(guard(s, c, limits)["passed"])
        for key in s:
            changed = {**s, key: s[key] + (-1 if key == "goodput" else 1)}
            self.assertFalse(guard(changed, c, limits)["passed"])

    def test_equal_state_action_comparison(self):
        short = make(mode="short_cost", table=read(CFG / "cost.json"), margin_ms=5)
        pure = make(mode="threshold", threshold=5)
        a = dict(searched=4, memory=0, full=4, disk=4)
        b = dict(searched=13, memory=12, full=13, disk=1)
        rows = [dict(jobs=[dict(plans=[a, b]), dict(plans=[b]), dict(plans=[])])]
        counts = compare_plans(rows, short, pure)
        self.assertEqual(counts["offered"], 2)
        self.assertEqual(counts["different"], 1)
        self.assertEqual(counts["unknown_among_different"], 1)
        self.assertEqual(counts["S_declines"], 1)
        self.assertEqual(counts["T_declines"], 2)
        rows[0].update(key="first", id="foo")
        for i, job in enumerate(rows[0]["jobs"]):
            job.update(job=i, loaded_objects=0)
        a["action"] = b["action"] = "full"
        details = []
        totals = compare_plans(rows, short, pure, group="C-1", details=details)
        self.assertEqual(totals, counts)
        self.assertEqual([d["job"] for d in details], [0, 1])
        self.assertEqual([d["different"] for d in details], [0, 1])
        self.assertEqual(details[1]["observed_action"], "full")
        self.assertEqual(details[1]["observed_loaded_objects"], 0)
        self.assertEqual(details[1]["S_vote"], "full")
        self.assertEqual(details[1]["T_vote"], "memory")

    def test_independent_balanced_manifests(self):
        plan = design(CFG)
        self.assertEqual(plan, read(CFG / "confirm-protocol.json"))
        study = workload(CFG, plan)
        self.assertEqual(study, read(CFG / "confirm.json"))
        self.assertEqual(len(study["groups"]), 16)
        for g in study["groups"]:
            self.assertEqual(g["samples"], 1000)
            self.assertEqual(g["argv"][-2:], ["--progress-mode", "worker"])
        for arm in ARMS:
            spec = config(arm, GPU_BYTES, 8, False, CFG)
            self.assertEqual(spec.mode, plan["arms"][arm])
            self.assertEqual(bool(spec.table_path), arm in {"WS", "S"})
            self.assertEqual(spec.threshold, 5 if arm == "T" else 1)
            check_service(arm, asdict(spec), CFG, GPU_BYTES)

    def test_short_policy_matches_observed_rule(self):
        options = dict(
            table=read(CFG / "cost.json"), margin_ms=read(CFG / "selection.json")["margin_ms"]
        )
        direct = make(mode="short_cost", **options)
        threshold = make(mode="threshold", threshold=5)
        probe = SimpleNamespace(latest=Snapshot(3, 0, 0, 7, 1, False))
        monitored = Monitored(probe, mode="observe_short", **options)
        for n in (0, 1, 4, 5, 8, 12, 16, 32):
            for m in range(n + 1):
                for f in range(m, n + 1):
                    for d in range(int(f > m), f - m + 1):
                        x = Features(n, m, f, d)
                        got = direct.choose(x)
                        self.assertEqual(got, monitored.vote(x)[0])
                        if got[0] == "memory":
                            self.assertLessEqual(x.extra, 4)
                            self.assertTrue(d)
                        self.assertEqual(
                            threshold.choose(x)[0] == "memory", bool(d and x.extra <= 4)
                        )
        self.assertEqual(direct.choose(Features(4, 0, 4, 4)), ("memory", "short"))
        self.assertEqual(direct.choose(Features(16, 0, 16, 16)), ("full", "long"))
        with self.assertRaises(ValueError):
            make(mode="short_cost", threshold=2, **options)
