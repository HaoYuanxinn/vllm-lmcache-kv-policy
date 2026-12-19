import unittest
from collections import Counter
from pathlib import Path

from benchmark.depth import GRID, SEEDS, TAIL, WARM, cases, deployments
from ops.batch import read
from ops.study_queue import stream_plan
from profiling.read_tail import pairs, summarize, verdict


def sample(ttft, arm, doc="a"):
    return dict(arm=arm, doc=doc, seed=1, blocks=2, read_cells=2, ttft_ms=ttft, task_ms=ttft / 2)


class TailTests(unittest.TestCase):
    def test_new_seeds_keep_first_manifest_and_balance_order(self):
        cfg = Path("configs")
        for stage in (GRID, TAIL):
            self.assertEqual(stream_plan(stage, cfg), read(cfg / (stage + ".json")))
        self.assertFalse(set(SEEDS[GRID]) & set(SEEDS[TAIL]))
        launches = list(deployments(TAIL))
        self.assertEqual(Counter(a for _, a in launches[::2]), {"two": 3, "C": 3})
        self.assertEqual(Counter(a for _, a in launches[1::2]), {"two": 3, "C": 3})
        for seed in SEEDS[TAIL]:
            plan = list(cases(TAIL, seed))[len(WARM) :]
            self.assertEqual(
                Counter(layout.blocks for _, layout in plan),
                {1: 16, 2: 48, 3: 48, 4: 48, 8: 16, 16: 16},
            )

    def test_exact_threshold_zero_denominator_and_reversals(self):
        data = [sample(200, "C"), sample(201, "two")]
        s = summarize(list(pairs(data)))
        self.assertEqual((s["C_over"], s["two_over"], s["added"]), (0, 1, 1))
        self.assertIsNone(s["count_ratio"])
        data.extend([sample(244, "C", "b"), sample(191, "two", "b")])
        s = summarize(list(pairs(data)))
        self.assertEqual((s["both"], s["neither"], s["avoided"], s["added"]), (0, 0, 1, 1))
        for q in (data[:-1], data + [data[-1]], data[:-1] + [dict(data[-1], read_cells=1)]):
            with self.assertRaises(ValueError):
                list(pairs(q))

    def test_tail_test_does_not_revise_the_p95_gate(self):
        d = [dict(seed=s, blocks="2-4", C_over=4, two_over=2) for s in SEEDS[TAIL]]
        d.append(dict(seed="all", blocks="2-4", count_ratio=0.5, mean_ratio=1, p95_ratio=0.96))
        table = [
            dict(seed=s, blocks=b, arm=a, p95_ms=96 if a == "two" else 100)
            for s in (*SEEDS[TAIL], "all")
            for b in ("2-4", "8", "16")
            for a in ("two", "C")
        ]
        v = verdict(d, table)
        self.assertTrue(v["replicated"])
        self.assertFalse(v["p95_le_090"] or v["changes_default"] or v["supersedes_grid"])
        d[-1]["count_ratio"] = None
        self.assertFalse(verdict(d, table)["replicated"])
        d[-1]["count_ratio"] = 0.5
        d[0]["two_over"] = d[1]["two_over"] = 4
        self.assertFalse(verdict(d, table)["replicated"])
