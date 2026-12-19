import unittest
from collections import Counter
from pathlib import Path

from benchmark.mixed import config
from benchmark.prompts import Corpus
from benchmark.quanta import GRID, SMOKE, cases, grid, prompts, schedules
from ops.batch import read
from ops.study_queue import stream_plan
from policy.core import Features
from policy.extension import make
from policy.steps import predicted_extra_steps, vote
from profiling.quanta import deployments, score

CFG = Path(__file__).resolve().parents[1] / "configs"


class TestQuantum(unittest.TestCase):
    def test_derive_the_extra_step_only_from_whole_counts(self):
        for budget in (512, 768):
            for gap in range(8):
                for retained in (0, 1, 3):
                    for extra in range(1, 6):
                        f = retained + extra
                        x = Features(f + gap, retained, f, extra)
                        for remainder in (1, 32, 255):
                            suffix = gap * 256 + remainder
                            extra_calls = (suffix + extra * 256 - 1) // budget - (
                                suffix - 1
                            ) // budget
                            self.assertEqual(predicted_extra_steps(x, budget), extra_calls)
                            self.assertEqual(
                                vote(x, budget)[0], "full" if extra_calls else "memory"
                            )
        with self.assertRaises(ValueError):
            predicted_extra_steps(Features(1, 0, 1, 1), 511)
        self.assertEqual(vote(Features(2, 0, 2, 1), 768), ("full", "guard"))

    def test_only_512_for_real_planner(self):
        selector = make(mode="step512")
        self.assertEqual(selector.choose(Features(1, 0, 1, 1))[0], "memory")
        self.assertEqual(selector.choose(Features(2, 0, 1, 1))[0], "full")
        self.assertEqual(selector.choose(Features(3, 0, 1, 1))[0], "memory")
        with self.assertRaises(ValueError):
            config("V", 4 << 30, 4, False, CFG, batch_tokens=2048)
        self.assertEqual(config("V", 4 << 30, 4, False, CFG, batch_tokens=512).mode, "step512")

    def test_matched_layouts_and_adjacent_remainders(self):
        for s in (SMOKE, GRID):
            self.assertEqual(stream_plan(s, CFG), read(CFG / (s + ".json")))
        order = list(deployments(GRID))
        self.assertEqual(len(order), 16)
        self.assertEqual(len(set(order)), 16)
        seq = [list((k[1], k[2]) for k in order[i : i + 4]) for i in range(0, 16, 4)]
        pairs = Counter((a, b) for q in seq for a, b in zip(q, q[1:], strict=False))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(len(grid(GRID)), 40)
        corpus = Corpus(lambda s: list(map(ord, s)))
        for doc, n, suffix in cases(SMOKE, 235031):
            pair = prompts(corpus, doc, n, suffix)
            self.assertEqual(len(pair.b), n * 256 + suffix)
            self.assertNotEqual(pair.a[n * 256], pair.b[n * 256])
        self.assertEqual(len(prompts(corpus, "one", 1, 1).b), 257)

    def test_reconcile_schedule_by_id_and_clock(self):
        raw = [dict(id="a", sent_ns=10, first_ns=22, engine=dict(local_compute=513))]
        steps = [
            dict(base="AsyncScheduler", pid=1),
            dict(start_ns=11, end_ns=13, assigned={"a": 512}),
            dict(start_ns=14, end_ns=19, assigned={"a": 1}),
        ]
        self.assertEqual(schedules(steps, raw, 512)["a"], [512, 1])
        for tail in [
            dict(steps[2], assigned={"other": 1}),
            dict(steps[2], start_ns=12),
            dict(steps[2], end_ns=24),
            dict(steps[2], assigned={"a": 0}),
            dict(steps[2], assigned={"a": 1, "b": 1}),
        ]:
            with self.assertRaises(ValueError):
                schedules([*steps[:2], tail], raw, 512)

    def test_score_uses_measured_pairs_only(self):
        row = dict(
            predicted=1,
            observed=1,
            C_ms=70,
            D_ms=82,
            read_bytes=14,
            E="memory",
            V="full",
            T="memory",
        )
        result = score([row, dict(row, predicted=0, observed=1, V="memory")])
        self.assertEqual(result["prediction_errors"], 1)
        self.assertEqual(result["E_minus_V_ms"], 6)
        self.assertEqual(result["V_read_bytes"], 14)
