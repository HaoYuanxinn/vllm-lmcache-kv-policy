from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from benchmark.mixed import config
from ops.batch import read
from policy.core import Features
from policy.feedback import MODES, Monitored, Observer, advance, decide, parse_gauges
from profiling.feedback import (
    assessment,
    design,
    history,
    monitor_stats,
    validate_plan,
    witness,
    workload,
)
from profiling.study import check_service

GAUGES = """# a 1
vllm:num_requests_waiting_by_reason{reason="deferred"} 27
vllm:num_requests_waiting{engine="0"} 0
vllm:num_requests_running{engine="0"} 2.0
"""


class FeedbackTests(TestCase):
    def test_scheduler_identity_and_timestamp(self):
        lines = (
            'vllm:num_requests_running{engine="0",model_name="a, b"} 3.0 123456\n'
            'vllm:num_requests_waiting{model_name="a, b",engine="0"} 0 123456'
        )
        self.assertEqual(parse_gauges(lines), (3, 0))
        self.assertEqual(
            parse_gauges("vllm:num_requests_running 1\nvllm:num_requests_waiting 0"), (1, 0)
        )
        for raw in (
            lines.replace('engine="0"', 'engine="1"', 1),
            lines.replace("a, b", "other", 1),
            lines.replace("123456", "234567", 1),
            lines.replace(" 123456", "", 1),
            lines.replace("123456", "bad", 1),
            lines.replace('engine="0"', 'engine="0",engine="0"', 1),
            lines.replace('engine="0"', "engine=0", 1),
            lines.replace('engine="0",', "", 1),
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_gauges(raw)

    def test_scheduler(self):
        self.assertEqual(parse_gauges(GAUGES), (2, 0))
        for raw in [
            "",
            GAUGES + GAUGES,
            GAUGES.replace("2.0", "-1"),
            GAUGES.replace("2.0", "nan"),
            GAUGES.replace("2.0", "1.2"),
        ]:
            with self.assertRaises(ValueError):
                parse_gauges(raw)

    def test_hysteresis(self):
        state = None
        for i, (run, wait, expected) in enumerate(
            [
                (3, 0, False),
                (2, 0, True),
                (3, 0, True),
                (4, 0, False),
                (3, 0, False),
                (1, 0, True),
                (0, 1, False),
                (None, None, False),
            ]
        ):
            state = advance(state, 2 * i, 2 * i + 1, run, wait)
            self.assertEqual(state.calm, expected)
        idle = advance(None, 10, 20, 1, 0)
        self.assertFalse(advance(idle, 400_000_000, 401_000_000, 3, 0).calm)
        self.assertFalse(advance(None, 0, 400_000_000, 1, 0).fresh(400_000_010))
        self.assertFalse(idle.fresh(19))
        with self.assertRaises(ValueError):
            advance(idle, 19, 25, 0, 0)

    def test_stale_and_busy_fallback(self):
        idle = advance(None, 10, 20, 0, 0)
        busy = advance(None, 10, 20, 3, 1)
        long = Features(32, 0, 32, 32)
        switch = ("memory", "gain")
        for arm, snap, now, expected in [
            ("WQ", idle, 21, ("memory", "calm")),
            ("WQ", busy, 21, ("full", "busy")),
            ("WQ", idle, 300_000_011, ("full", "stale")),
            ("WQ", None, 21, ("full", "stale")),
            ("WS", idle, 21, ("full", "long")),
            ("WF", busy, 21, switch),
            ("WC", idle, 21, ("full", "baseline")),
        ]:
            self.assertEqual(decide(arm, switch, long, snap, now), expected)
        self.assertEqual(decide("WS", switch, Features(4, 0, 4, 4), busy, 21)[0], "memory")
        self.assertEqual(decide("WQ", ("full", "unknown"), long, idle, 21), ("full", "unknown"))

    def test_no_network_in_planning_and_no_future_sample(self):
        table = read(Path("configs/cost.json"))
        snap = advance(None, 10, 20, 2, 0)
        observer = SimpleNamespace(latest=snap)
        selector = Monitored(observer, mode=MODES["WQ"], table=table, margin_ms=5)
        f = Features(16, 0, 16, 16)
        with (
            patch("policy.feedback.monotonic_ns", return_value=25),
            patch("http.client.HTTPConnection") as conn,
        ):
            (action, reason), meta = selector.vote(f)
            conn.assert_not_called()
        self.assertEqual((action, reason), ("memory", "calm"))
        p = dict(job=3, action=action, reason=reason, ns=27, **meta, **asdict(f))
        records = [dict(kind="scheduler", ns=23, **asdict(snap))]
        evidence = history(records)
        self.assertEqual(validate_plan("WQ", selector.selector, p, evidence)[2], snap)
        with self.assertRaisesRegex(ValueError, "Future"):
            validate_plan("WQ", selector.selector, dict(p, checked_ns=11), evidence)
        with self.assertRaises(ValueError):
            history([dict(records[0], calm=False)])
        with self.assertRaises(ValueError):
            validate_plan("WQ", selector.selector, dict(p, action="full"), evidence)

    def test_poll_loop_on_error_and_success(self):
        for body, status, expected in [(GAUGES, 200, True), ("", 200, False), (GAUGES, 403, False)]:
            events = []
            sensor = Observer(8000, None)

            def emit(kind, records=events, stop=sensor.stop, **kw):
                records.append((kind, kw))
                stop.set()

            sensor.emit = emit
            with patch("http.client.HTTPConnection") as connect:
                c = connect.return_value
                c.getresponse.return_value.status = status
                c.getresponse.return_value.read.return_value = body.encode("utf8")
                sensor.poll()
                self.assertEqual(sensor.latest.calm, expected)
                self.assertEqual(events[0][0], "scheduler")
                connect.assert_called_once_with("127.0.0.1", 8000, timeout=0.1)
                self.assertTrue(c.close.called)

    def test_witness_and_first_example(self):
        import json
        from tempfile import TemporaryDirectory

        from ops.batch import digest, dump
        from profiling.explain import add_observations

        table = read(Path("configs/cost.json"))
        rule = Monitored(None, mode=MODES["WQ"], table=table, margin_ms=5).selector
        first = advance(None, 1, 2, 1, 0)
        second = advance(first, 30, 31, 5, 0)
        stream = [dict(kind="scheduler", ns=s.end_ns + 1, **asdict(s)) for s in (first, second)]
        rows = []
        for i, reason in enumerate(("calm", "calm", "busy")):
            p = dict(
                **asdict(Features(16, 0, 16, 16)),
                ns=(i + 2) * 10,
                checked_ns=(i + 2) * 10 - 1,
                observation=2 if i == 2 else 1,
                action="full" if i == 2 else "memory",
                reason=reason,
                job=i,
            )
            rows.append(dict(key=f"k{i}", id=f"r{i}", jobs=[dict(job=i, plans=[p])]))
        examples = []
        window = dict(first_ns=0, last_ns=100, elapsed_s=1e-7)
        stats = monitor_stats("WQ-1", "WQ", rows, stream, window, rule, examples)
        self.assertEqual([a["key"] for a in examples], ["k0", "k2"])
        self.assertEqual((stats["declined"], stats["offered"]), (2, 3))
        self.assertEqual(examples[-1]["observation"]["running"], 5)
        with self.assertRaises(ValueError):
            witness(p, first)
        self.assertFalse(witness(dict(observation=0), None)["fresh"])
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            log = base / "mp.jsonl"
            log.write_text("".join(json.dumps(s) + "\n" for s in stream))
            dump(base / "complete.json", dict(hashes={"mp.jsonl": digest(log)}))
            add_observations(base, rows[-1])
            self.assertEqual(p["sensor"], examples[-1]["observation"])
            log.write_text("invalid")
            with self.assertRaises(ValueError):
                add_observations(base, rows[-1])

    def test_study_and_criteria(self):
        cfg = Path("configs")
        plan = design(cfg)
        self.assertEqual(plan, read(cfg / "feedback-protocol.json"))
        self.assertEqual(workload(cfg, plan), read(cfg / "feedback.json"))
        for arm, mode in MODES.items():
            c = config(arm, 4 << 30, 8, False, cfg)
            check_service(arm, asdict(c), cfg, 4 << 30)
            self.assertEqual(mode, c.mode)
        baseline = dict(
            arm="WC", loaded_gib=150, ttft_ms_p95=1000, tpot_ms_p95=50, goodput=1, errors=0
        )
        q = dict(baseline, arm="WQ", loaded_gib=115)
        for coverage, row, passed in [
            (1, q, True),
            (0.91, q, False),
            (1, dict(q, goodput=0.9), False),
            (1, dict(q, ttft_ms_p95=1101), False),
            (1, dict(q, loaded_gib=140), False),
        ]:
            result = assessment([baseline, row], plan, [dict(coverage=coverage)])
            self.assertEqual(result["against_WC"]["WQ"]["passed"], passed)
