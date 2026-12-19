import io
import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as Box

from benchmark.delivery import align, observed_config
from benchmark.mixed import config
from ops.batch import read
from ops.study_queue import stream_plan
from profiling.delivery import HEADER, Recorder, install
from profiling.emissions import (
    COST,
    SEEDS,
    SMOKE,
    delivery_rows,
    delivery_summary,
    deployments,
    perturbation,
)
from profiling.evidence import request_id

CFG = Path(__file__).resolve().parents[1] / "configs"


def merged():
    row = dict(
        id=request_id("m"),
        key="q1",
        sent_ns=8,
        first_ns=25,
        last_ns=150_000_036,
        end_ns=150_000_041,
        output_n=3,
        output_ids=[1, 2, 3],
        merged=True,
        itl_ms=None,
        event_ns=[25, 150_000_036],
        event_counts=[1, 2],
        scheduled_ns=0,
        ttft_ms=0.000017,
        tpot_ms=75,
    )
    puts = [[500, 20, 0, [1]], [65_000_500, 90_000_025, 0, [2]], [140_000_500, 149_000_036, 1, [3]]]
    return row, puts


class TestDelivery(unittest.TestCase):
    def test_sse_is_not_engine_time(self):
        row, puts = merged()
        data = align(row, puts)
        self.assertEqual(data["sse_ms"], 150.000011)
        self.assertEqual(data["core_ms"], 75)
        self.assertEqual(data["api_ms"], 90.000005)
        self.assertEqual(data["max_wait_ms"], 60.000011)
        self.assertEqual(data["max_flush_ms"], 1.0)
        self.assertIsNone(align(row)["core_ms"])
        self.assertIsNone(row["itl_ms"])
        metrics = list(
            delivery_rows({}, [row], {row["id"]: data}, {"ttft_ms": 1150, "tpot_ms": 80})
        )
        summary = delivery_summary(metrics, 2)
        self.assertEqual(summary["sse_only_vs_core"], 1)
        self.assertEqual(summary["sse_guarded"], 0)
        self.assertEqual(summary["core_guarded"], 0.5)
        self.assertIsNone(align(dict(row, event_ns=[25], event_counts=[3], last_ns=25))["sse_ms"])

    def test_reject_silent_order_count_mutations(self):
        row, puts = merged()
        for i, j, val in (
            (1, 0, 0),
            (2, 1, row["end_ns"]),
            (2, 2, 0),
            (1, 2, 1),
            (2, 3, [2]),
            (1, 3, [1, 2]),
            (0, 1, 7),
            (0, 1, 26),
        ):
            changed = deepcopy(puts)
            changed[i][j] = val
            with self.subTest(i=i, j=j, val=val), self.assertRaises(ValueError):
                align(row, changed)
        for bad in [
            dict(row, merged=False),
            dict(row, itl_ms=[0.2]),
            dict(row, event_counts=[1, 0]),
            dict(row, event_counts=[2, 1]),
            dict(row, event_ns=[24, 150_000_036]),
        ]:
            with self.assertRaises(ValueError):
                align(bad, puts)

    def test_single_emission_and_schedule(self):
        row, puts = merged()
        pre = dict(
            row,
            output_n=1,
            output_ids=[1],
            event_ns=[25],
            event_counts=[1],
            last_ns=25,
            merged=False,
            itl_ms=[],
        )
        self.assertIsNone(align(pre, puts[:1])["core_ms"])
        r = dict(row, scheduled_ns=0, first_ns=1_151_000_000, ttft_ms=1149, tpot_ms=18)
        data = list(
            delivery_rows({}, [r], {row["id"]: align(row, puts)}, {"ttft_ms": 1150, "tpot_ms": 45})
        )[0]
        self.assertTrue(data["good"])
        self.assertFalse(data["planned_good"])

    def test_no_mutation_by_installed_observer(self):
        class Collector:
            aggregate = True
            output = None

            def put(self, out):
                if self.output is None:
                    self.output = out
                else:
                    self.output.outputs[0].token_ids.extend(out.outputs[0].token_ids)
                return 42

        class Processor:
            def process_outputs(self, items, stamp, iteration_stats=None, weight_version=None):
                return [queue.put(out) for out in items]

        queue, proc = Collector(), Processor()
        capture = io.StringIO()
        install(Processor, Collector, Recorder(capture))
        rid = "cmpl-" + request_id("m") + "-0"
        for i in (5, 6, 7):
            output = Box(request_id=rid, outputs=[Box(token_ids=[i])], finished=i == 7)
            self.assertEqual(proc.process_outputs([output], i, weight_version=None), [42])
        header, row = map(json.loads, capture.getvalue().splitlines())
        self.assertEqual(header, HEADER)
        self.assertEqual(row["id"], request_id("m"))
        self.assertEqual([x[2:] for x in row["puts"]], [[0, [5]], [1, [6]], [2, [7]]])
        self.assertEqual(queue.output.outputs[0].token_ids, [5, 6, 7])
        self.assertEqual([x[0] for x in row["puts"]], [5_000_000_000, 6_000_000_000, 7_000_000_000])
        with self.assertRaises(ValueError):
            queue.put(output)

    def test_pinned_environment_and_balance(self):
        original = config("C", 4 << 30, 4, False, CFG, batch_tokens=512)
        observed = observed_config(original)
        self.assertEqual(observed.vllm("model")[3:], original.vllm("model")[1:])
        self.assertEqual(observed.vllm("model")[1:3], ["-m", "profiling.delivery"])
        for stage in (SMOKE, COST):
            self.assertEqual(stream_plan(stage, CFG), read(CFG / (stage + ".json")))
        orders = [[g[1:3] for g in deployments(COST) if g[0] == s] for s in SEEDS]
        for pos in zip(*orders, strict=True):
            self.assertEqual(len(set(pos)), 6)
        pairs = Counter((a, b) for seq in orders for a, b in zip(seq, seq[1:], strict=False))
        self.assertEqual(len(pairs), 30)
        self.assertEqual(set(pairs.values()), {1})

    def test_flag_interference_even_if_speed_improves(self):
        ref = dict(arm="C", n=100, ttft_ms_p95=100, tpot_ms_p95=10, goodput=1, merged=2)
        self.assertFalse(perturbation(ref, dict(ref, ttft_ms_p95=105, merged=4))["flag"])
        self.assertTrue(perturbation(ref, dict(ref, goodput=1.06))["flag"])
        self.assertTrue(perturbation(ref, dict(ref, merged=5))["flag"])
        self.assertTrue(perturbation(dict(ref, goodput=0), ref)["flag"])
