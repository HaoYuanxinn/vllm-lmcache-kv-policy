import unittest
from pathlib import Path

from profiling import branches, budget_trial, shared_check


class SharedCheckTests(unittest.TestCase):
    def test_held_out_and_counterbalanced(self):
        plan = shared_check.design(Path("configs"))
        self.assertTrue(set(shared_check.SEEDS).isdisjoint(branches.SEEDS + budget_trial.SEEDS))
        self.assertEqual(sum(j["samples"] for j in plan["groups"]), 2048)
        self.assertEqual("".join(a for _, a, _ in shared_check.deployments()), "CTTCTCCT")
        for job in plan["groups"]:
            self.assertEqual(
                job["argv"][-6:],
                ["--profile", "branches", "--progress-mode", "worker", "--batch-tokens", "512"],
            )

    def test_all_seed_and_service_limits(self):
        limits = shared_check.design(Path("configs"))["context"]["guard"]
        c = dict(loaded_gib=10, ttft_ms_p95=80, tpot_ms_p95=40, goodput=1, errors=0)
        t = dict(c, loaded_gib=9)
        sample = [
            dict(arm=arm, limit_ms=100, seed=seed, goodput_lo=1, goodput_hi=0.95)
            for seed, arm, _ in shared_check.deployments()
        ]
        for s in sample:
            if s["arm"] == "C":
                s["goodput_lo"] = 0.9
            else:
                s["goodput_hi"] = 1.1

        def check():
            return shared_check.verdict(dict(C=c, T=t), sample, limits)

        self.assertTrue(check()["passed"])
        t["loaded_gib"] = 9.1
        self.assertFalse(check()["service_pass"])
        sample[1]["goodput_lo"] = 0.95
        self.assertFalse(check()["gap_pass"])
        sample.pop()
        with self.assertRaises(ValueError):
            check()
