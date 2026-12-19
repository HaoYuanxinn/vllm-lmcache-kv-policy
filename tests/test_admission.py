"""Check the factorial design and the limits of per-request observations."""

import io
import json
import unittest
from collections import Counter
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace as Box

from benchmark.admission import prepare_config
from benchmark.bailian import BUDGET, GPU_BYTES, L1
from benchmark.mixed import config
from ops.batch import read
from ops.study_queue import guard, stream_plan
from profiling.admission import comparison, judge
from profiling.admission_events import check_launch, reconcile
from profiling.admission_plan import CHAT, STAGES, TESTS, deployments, validate
from profiling.admission_trace import FirstAssignment
from profiling.public_pressure import fold, integrate, statistics

CFG = Path(__file__).resolve().parents[1] / "configs"


class AdmissionTests(unittest.TestCase):
    def test_native_service_reuses_only_runtime_settings(self):
        from ops.serve import settings

        for arm in ("C", "T"):
            for cap in (8, 16):
                deployed = settings(arm, cap)
                observed = prepare_config(
                    config(arm, GPU_BYTES, L1, False, CFG, batch_tokens=BUDGET), cap
                )
                actual, reference = deployed.vllm("model"), observed.vllm("model")[:-2]
                for args, cfg in ((actual, deployed), (reference, observed)):
                    self.assertEqual(
                        json.loads(args.pop(args.index("--kv-transfer-config") + 1)), cfg.transfer()
                    )
                self.assertEqual(actual, reference)
                self.assertEqual(
                    deployed.transfer(),
                    dict(
                        observed.transfer(),
                        kv_connector="CancelAwareMPConnector",
                        kv_connector_module_path="policy.cancel_connector",
                    ),
                )
                self.assertNotIn("--scheduler-cls", deployed.vllm("model"))
                self.assertEqual(asdict(deployed), {**asdict(observed), "trace": False})
                self.assertEqual(deployed.server("disk"), observed.server("disk"))
                self.assertFalse(deployed.reset)
            for budget in (256, 512, 1024, 2048):
                argv = settings(arm, budget=budget).vllm("model")
                self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "8")
                self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], str(budget))
            with self.assertRaises(ValueError):
                settings(arm, active=16, budget=256)

    def test_complete_counterbalanced_orders(self):
        for t in "AB":
            validate(CFG, t)
        if not (CFG / (CHAT + ".json")).is_file():
            self.skipTest("Post-pilot calibration not yet frozen")
        for stage in STAGES:
            self.assertEqual(stream_plan(stage, CFG), read(CFG / (stage + ".json")))
        for stage in STAGES[1:]:
            entries = list(deployments(CFG, stage))
            orders = [[(a, cap) for _, w, a, cap, _ in entries if w == name] for name in TESTS]
            self.assertEqual(len(entries), 16)
            for column in zip(*orders, strict=True):
                self.assertEqual(len(set(column)), 4)
            self.assertEqual(len(set(p for row in orders for p in pairwise(row))), 12)
            with self.assertRaisesRegex(ValueError, "smoke"):
                guard("trial", [stage, STAGES[0]])

    def test_admission_only_with_constant_runner(self):
        for arm in "CT":
            base = config(arm, GPU_BYTES, L1, False, CFG, batch_tokens=BUDGET)
            args = []
            for cap in (8, 16):
                obj = prepare_config(base, cap)
                argv = obj.vllm("m")
                self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "16")
                self.assertEqual(argv[argv.index("--max-num-active-seqs") + 1], str(cap))
                stack = dict(
                    cfg=asdict(obj),
                    vllm=argv,
                    mp=obj.server("scratch"),
                    policy={
                        k: getattr(obj, k)
                        for k in ("mode", "threshold", "allow_none", "table_path", "margin_ms")
                    },
                )
                self.assertEqual(check_launch(stack, CFG, arm, cap), "m")
                args.append(argv.copy())
                argv[argv.index("--max-num-seqs") + 1] = "8"
                with self.assertRaisesRegex(ValueError, "service"):
                    check_launch(stack, CFG, arm, cap)
            self.assertEqual([(x, y) for x, y in zip(*args, strict=True) if x != y], [("8", "16")])
            with self.assertRaisesRegex(ValueError, "design"):
                prepare_config(base, 10).vllm("m")

    def test_first_positive_is_not_first_zero(self):
        class Original:
            def add_request(self, request):
                self.running.append(request)
                return "unchanged"

            def schedule(self, amount):
                return Box(
                    num_scheduled_tokens={r.request_id: amount for r in self.running},
                    total_num_scheduled_tokens=amount * len(self.running),
                )

        class Observed(FirstAssignment, Original):
            pass

        engine = Observed()
        engine.running = []
        engine._probe_file = io.StringIO()
        engine._pending_probe = {}
        keys = ["kv" + str(i) * 24 for i in (1, 2)]
        for k in keys:
            self.assertEqual(engine.add_request(Box(request_id="cmpl-" + k + "-0")), "unchanged")
        engine.schedule(0)
        self.assertEqual(engine._probe_file.getvalue(), "")
        for j in (5, 1, 1):
            self.assertEqual(engine.schedule(j).total_num_scheduled_tokens, 2 * j)
        entries = [json.loads(line) for line in engine._probe_file.getvalue().splitlines()]
        self.assertEqual([x["tokens"] for x in entries], [5, 5])
        n = entries[-1]["end_ns"]
        requests = [dict(id=k, sent_ns=0, first_ns=n + 17) for k in keys]
        data = reconcile(entries, requests, 8)
        self.assertEqual(data[keys[-1]]["step_to_first_ms"], 17 / 1e6)
        with self.assertRaisesRegex(ValueError, "Inconsistent shared"):
            reconcile([dict(e, step_tokens=8) for e in entries], requests, 8)
        with self.assertRaisesRegex(ValueError, "Unobserved"):
            reconcile(entries[:-1], requests, 8)
        with self.assertRaisesRegex(ValueError, "positive step"):
            reconcile(entries, requests, 1)

    def test_service_gains_require_both_deadlines(self):
        slo = dict(ttft_ms=1150, tpot_ms=45)

        def row(i, t, d):
            return dict(
                id=i,
                line=i,
                input_tokens=20,
                output_tokens=40,
                window="slot1",
                ttft_ms=t,
                tpot_ms=d,
                good=t <= 1150 and d <= 45,
            )

        before = [row(1, 1170, 40), row(2, 1150, 45), row(3, 1180, 43)]
        after = [row(2, 250, 46), row(1, 220, 46), row(3, 250, 45)]
        c = comparison(before, after, slo)
        self.assertEqual((c["ttft_gained"], c["tpot_lost"], c["net"]), (2, 2, 0))
        with self.assertRaisesRegex(ValueError, "paired"):
            comparison(before[:-1], after, slo)

    def test_require_exposure_and_no_preemptions(self):
        base = dict(
            ttft_ms_p95=100, tpot_ms_p95=40, loaded_gib=2, goodput=1, preemptions=0, errors=0
        )
        full = dict(C8=base, C16=dict(base, ttft_ms_p95=80, goodput=1.1, running_over_8=1))
        ctx = dict(
            admission_guard=dict(
                max_ttft_p95_ratio=0.9,
                max_read_ratio=1.1,
                max_errors=0,
                min_goodput_ratio=1.05,
                max_tpot_p95_ratio=1.1,
            )
        )
        bounds = {(w, a): dict(goodput_hi=1.0, goodput_lo=1.1) for w in TESTS for a in full}

        def passed():
            return judge("C8", "C16", full, bounds, ctx)["joint_pass"]

        self.assertTrue(passed())
        full["C16"].update(preemptions=1)
        self.assertFalse(passed())
        full["C16"].update(preemptions=0, running_over_8=0)
        self.assertFalse(passed())
        full["C16"].update(running_over_8=1)
        bounds[TESTS[-1], "C8"]["goodput_hi"] = 1.1
        self.assertFalse(passed())


class ClientPressure(unittest.TestCase):
    def test_area_includes_idle_and_drained_tail(self):
        def r(s, f, e):
            return dict(sent_ns=s, first_ns=f, end_ns=e)

        rows = [r(2, 5, 7), r(3, 7, 8), r(7, 8, 9)]
        stats = integrate(rows, 0, 10, 1)
        self.assertEqual((stats["peak"], stats["above"], stats["empty"]), (2, 5, 3))
        self.assertEqual((stats["wait"], stats["reply"], stats["waiting"]), (8, 4, 6))
        with self.assertRaisesRegex(ValueError, "outside"):
            integrate(rows, 0, 8, 1)

    def test_weighted_area_and_failure_partition(self):
        a, b = (
            [dict(first_late=True, follow_late=True, ttft_ms=1)],
            [dict(first_late=False, follow_late=True, ttft_ms=2)],
        )
        self.assertEqual(statistics(a + b)["both"], 1)
        group = fold(
            [(a, Counter(duration=2, wait=2, peak=1)), (b, Counter(duration=8, wait=1, peak=1))]
        )
        self.assertEqual(group["mean_waiting"], 0.3)
        self.assertEqual((group["only_tpot"], group["both"], group["good"]), (1, 1, 0))
