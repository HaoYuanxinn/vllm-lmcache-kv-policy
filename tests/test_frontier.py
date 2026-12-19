import unittest
from copy import deepcopy
from pathlib import Path

from benchmark.frontier import CHECK, FIT, ORDER, SPLITS, SplitHole, cases, check_plans, layouts
from ops.batch import read
from ops.study_queue import guard, stream_plan
from policy.core import Features, Selector
from policy.exact import Exact, state
from policy.extension import make
from profiling.frontier import alternatives, assess, score, summary, train

CFG = Path(__file__).resolve().parents[1] / "configs"


def example():
    return [
        dict(
            seed=seed,
            doc=doc,
            prompt_sha256=doc,
            C_action="full",
            D_action="memory",
            portion="short" if x.features().extra <= 4 else "long",
            state=state(x.features()),
            C_ms=100 + x.missing * 15,
            D_ms=100 + x.features().extra * 10,
            gain_ms=x.missing * 15 - x.features().extra * 10,
        )
        for seed in SPLITS[FIT]
        for doc, x in cases(FIT, seed)
        if not doc.startswith("f-warm-")
    ]


class TestFrontier(unittest.TestCase):
    def test_direct_and_counterfactual_are_separate(self):
        table = train(example(), CFG)
        cases = [
            dict(
                seed=s,
                portion="short",
                state="2/0/2/2",
                C_action="full",
                D_action="memory",
                T_action="memory",
                U_action="memory",
                C_ms=100,
                D_ms=50,
                T_ms=49,
                U_ms=48,
                C_read=28,
                D_read=0,
                T_read=0,
                U_read=0,
            )
            for s in SPLITS[CHECK]
        ]
        data = list(score(cases, CFG, table))
        decision = assess(data)
        self.assertEqual(set(decision["direct_T_minus_U_ms"].values()), {1})
        self.assertEqual(decision["replay_reference_minus_U_ms"]["T"], 0)
        self.assertFalse(decision["isolated_incremental_value"])
        cases[0]["U_read"] = 28
        with self.assertRaises(ValueError):
            list(score(cases, CFG, table))

    def test_reconcile_instead_of_counting_one_call(self):
        for policy, cells in [(Selector(), 4), (Selector("memory"), 1)]:

            def invocation(x, policy=policy):
                action, reason = policy.choose(x)
                return dict(**vars(x), action=action, reason=reason)

            plans = [invocation(Features(4, 1, 4, 2)), invocation(Features(4, cells, cells, 0))]
            check_plans(dict(plans=plans, cells=cells), policy)
            with self.assertRaises(ValueError):
                check_plans(dict(plans=plans[:1], cells=cells), policy)
            with self.assertRaises(ValueError):
                check_plans(dict(plans=plans, cells=cells - 1), policy)
            plans[-1]["reason"] = "invalid"
            with self.assertRaises(ValueError):
                check_plans(dict(plans=plans, cells=cells), policy)

    def test_frozen_design(self):
        guard("test01", [FIT])
        plan = stream_plan(FIT, CFG)
        self.assertEqual(plan, read(CFG / "gap-fit.json"))
        self.assertEqual([j["samples"] for j in plan["groups"]], [128] * 8)
        self.assertTrue(set(SPLITS[FIT]).isdisjoint(SPLITS[CHECK]))
        preceding = [(a, b) for s in ORDER[CHECK] for a, b in zip(s, s[1:], strict=False)]
        self.assertEqual(len(set(preceding)), 12)
        for col in zip(*ORDER[CHECK], strict=True):
            self.assertEqual(set(col), set("CTUD"))

    def test_split_hole(self):
        moved = [x for x in layouts(CHECK) if isinstance(x, SplitHole)]
        self.assertEqual(len(moved), 9)
        for x in moved:
            p = x.positions()
            self.assertEqual(len(set(p)), x.missing)
            self.assertEqual((min(p), max(p)), (x.retained, x.blocks - 1))
            self.assertIn(x.features(), [y.features() for y in layouts(FIT)])
            self.assertNotEqual(p, list(range(x.retained, x.retained + x.missing)))
        with self.assertRaises(ValueError):
            SplitHole(4, 1, 3).positions()

    def test_fit_exact_votes_and_support(self):
        rows = example()
        table = train(rows, CFG)
        self.assertEqual(len(table["rows"]), 30)
        self.assertEqual(len(list(summary(rows, CFG, table))), 32)
        policy = make(mode="exact", table=table, margin_ms=5)
        self.assertEqual(policy.choose(Features(2, 0, 2, 2)), ("memory", "supported"))
        self.assertEqual(policy.choose(Features(2, 0, 2, 1)), ("full", "insufficient"))
        self.assertEqual(policy.choose(Features(1, 0, 1, 1)), ("full", "insufficient"))
        self.assertEqual(policy.choose(Features(3, 0, 2, 2)), ("full", "unseen"))
        self.assertEqual(policy.choose(Features(5, 0, 5, 5)), ("full", "long"))
        self.assertEqual(policy.choose(Features(4, 2, 4, 2)), ("full", "unseen"))
        self.assertEqual(policy.choose(Features(2, 2, 2, 0)), ("full", "no_disk"))
        self.assertEqual(policy.choose(Features(2, 0, 0, 0)), ("full", "miss"))
        choices = alternatives(CFG, table)(Features(2, 0, 2, 2))
        self.assertEqual([choices[k] for k in ("S", "T", "U")], ["full", "memory", "memory"])

    def test_no_leak_or_underpowered_cell(self):
        rows = example()
        for bad in [
            rows[:-1],
            rows[1:] + rows[1:2],
            [dict(rows[0], seed=SPLITS[CHECK][0]), *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                train(bad, CFG)
        table = train(rows, CFG)
        for key, bad in [("pairs_per_seed", 3), ("seed_medians_ms", 5.0)]:
            t = deepcopy(table)
            t["rows"]["2/0/2/2"][key][-1] = bad
            self.assertEqual(Exact(table=t).choose(Features(2, 0, 2, 2))[0], "full")
        for invalid in [float("nan"), float("inf"), True]:
            table["rows"]["2/0/2/2"]["seed_medians_ms"][0] = invalid
            with self.assertRaises(ValueError):
                Exact(table=table)
