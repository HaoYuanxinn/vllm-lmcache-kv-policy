"""Freeze the contrasts independently of future timings."""

import unittest
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

from ops.batch import read
from ops.refinement import release_scope
from ops.study_queue import stream_plan
from profiling.resource_trial import CELLS, OLD, SEEDS, STAGE, curve, decide, deployments, interval

ROOT = Path(__file__).resolve().parents[1]


class ResourceTests(unittest.TestCase):
    def test_service_controls_match_candidates_and_merge_overlapping_waits(self):
        from profiling.service_controls import overlap, paired_calls

        def sample(disk, us):
            plan = dict(
                searched=4,
                full=4,
                disk=disk,
                memory=4 - disk,
                action="memory",
                elapsed_ns=us * 1000,
            )
            return dict(prompt_sha256="p", output_ids=[3], jobs=[dict(plans=[plan])])

        left = {1: sample(2, 120), 2: sample(1, 90)}
        right = {2: sample(2, 33), 1: sample(2, 65)}
        self.assertEqual(list(paired_calls(left, right)), [(120, 65)])
        request = dict(sent_ns=100, first_ns=300)
        tasks = [
            dict(publish_end=x, query_start=y) for x, y in ((230, 340), (150, 250), (120, 115))
        ]
        self.assertEqual(overlap(request, tasks), 150 / 1e6)
        self.assertEqual(overlap(request, []), 0)

    def test_release_does_not_infer_scope_from_available_runs(self):
        from tempfile import TemporaryDirectory

        from ops.batch import dump

        cfg = ROOT / "configs"
        scope = release_scope(cfg)
        self.assertIn(STAGE, scope["measured"])
        self.assertIn("poll-clock", scope["measured"])
        self.assertNotIn("repeat-chat", scope["measured"])
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            data = read(cfg / "final-scope.json")
            data["measured"].remove("active-chat")
            data["deferred"]["active-chat"] = "lost"
            dump(Path(directory) / "final-scope.json", data)
            with self.assertRaises(ValueError):
                release_scope(Path(directory))

    def test_control_and_seed_order(self):
        cfg = ROOT / "configs"
        plan = stream_plan(STAGE, cfg)
        self.assertEqual(plan, read(cfg / (STAGE + ".json")))
        self.assertEqual(len(plan["groups"]), 36)
        old = (ROOT / "benchmark/previous_mp.py").read_bytes().split(b"\n\n# Control only.")[0]
        self.assertEqual(sha256(old).hexdigest(), plan["context"]["previous_mp_sha256"])
        orders = []
        previous = []
        for seed in SEEDS:
            order = [cell for s, cell, _, _ in deployments() if s == seed]
            if OLD in order:
                previous.append(order.index(OLD) - order.index("T512"))
                order.remove(OLD)
            self.assertCountEqual(order, CELLS)
            orders.append(order)
        self.assertEqual(Counter(previous), {-1: 2, 1: 2})
        for k in zip(*orders, strict=True):
            self.assertEqual(set(Counter(k).values()), {2})
        self.assertEqual(set(Counter(p for order in orders for p in pairwise(order)).values()), {2})

    def test_budget_sweep_cannot_replace_the_eight_seed_test(self):
        from benchmark.mixed import config
        from profiling.resource_trial import EXTRA_SEEDS, SWEEP

        cfg = ROOT / "configs"
        plan = stream_plan(SWEEP, cfg)
        self.assertEqual(plan, read(cfg / (SWEEP + ".json")))
        self.assertNotIn(SWEEP, release_scope(cfg)["measured"])
        self.assertFalse(set(EXTRA_SEEDS) & set(SEEDS))
        cells = list(deployments(SWEEP))
        self.assertEqual(len(cells), 16)
        self.assertEqual([x[1] for x in cells[:8]], [x[1] for x in cells[::-1][:8]])
        for seed, cell, arm, budget in cells:
            self.assertIn(seed, EXTRA_SEEDS)
            self.assertEqual(cell, f"{arm}{budget}")
            cmd = config(arm, 4 << 30, 4, False, cfg, batch_tokens=budget).vllm("m")
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], str(budget))

    def test_per_request_cap_only_changes_the_long_prefill_argument(self):
        from dataclasses import asdict

        from benchmark.decode_probe import CappedPrefillConfig
        from benchmark.mixed import config
        from profiling.emissions import launch
        from profiling.resource_trial import CAP

        cfg = ROOT / "configs"
        self.assertEqual(stream_plan(CAP, cfg), read(cfg / (CAP + ".json")))
        self.assertNotIn(CAP, release_scope(cfg)["measured"])
        self.assertEqual([a for _, _, a, _ in deployments(CAP)], list("TCCT"))
        for arm in "CT":
            base = config(arm, 4 << 30, 4, False, cfg, batch_tokens=2048)
            experiment = CappedPrefillConfig(**asdict(base))
            argv = experiment.vllm("model")
            self.assertEqual(argv, [*base.vllm("model"), "--long-prefill-token-threshold", "512"])
            stack = dict(cfg=asdict(experiment), vllm=argv)
            self.assertEqual(launch(stack, cfg, arm, "client", 2048, 4, prefill_cap=True), "model")
            with self.assertRaises(ValueError):
                launch(stack, cfg, arm, "client", 2048, 4)

    def test_bounds_do_not_treat_coalescence_as_a_pass(self):
        events = [
            dict(good=ok, gap_ms=gap, sse_ms=50)
            for ok, gap in ((True, 100), (True, None), (False, None), (True, 101))
        ]
        point = next(p for p in curve(events, 2, {}) if p["limit_ms"] == 100)
        self.assertEqual(
            (point["over"], point["merged"], point["good_lo"], point["good_hi"]), (1, 2, 1, 2)
        )
        self.assertEqual((point["goodput_lo"], point["goodput_hi"]), (0.5, 1.0))

    def test_wide_or_missing_pairs_fail_even_with_a_good_pooled_ratio(self):
        row = dict(
            loaded_gib=10,
            ttft_ms_p95=10,
            tpot_ms_p95=10,
            goodput=1,
            lower_100=1,
            upper_100=1,
            errors=0,
            preemptions=0,
        )
        metrics = {
            (cell, s): dict(row, loaded_gib=8 if cell == "T512" else 10)
            for s in (*SEEDS, "all")
            for cell in ("C512", "T512")
        }
        self.assertTrue(decide(metrics)["passed"])
        metrics["T512", SEEDS[0]]["lower_100"] = 0.8
        self.assertFalse(decide(metrics)["checks"]["continuous_100"]["passed"])
        metrics["C512", SEEDS[-1]]["loaded_gib"] = 0
        self.assertIsNone(decide(metrics)["checks"]["loaded_gib"]["bound"])
        self.assertFalse(decide(metrics)["passed"])
        with self.assertRaises(ValueError):
            interval([1] * 7, "lower")
        self.assertAlmostEqual(interval([1.04] * 8, "upper")[1], 1.04)
