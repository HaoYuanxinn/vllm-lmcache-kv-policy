"""Allocation invariants independent of a running model."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from policy.scheduler import Candidate, JointPolicy, StepBudget, split_prefill
from profiling.step_trace import StepClock


def request(name, length, arrival=0):
    return SimpleNamespace(request_id=name, num_tokens=length, num_computed_tokens=0,
                           arrival_time=arrival)


class JointTest(unittest.TestCase):
    def test_stream_policy_does_not_need_output_cap(self):
        policy = JointPolicy()
        policy.budget = StepBudget()
        policy.slack = {}
        policy.variant = "slack"
        req = SimpleNamespace(request_id="r")
        self.assertEqual(policy._step_target([req]), 60)
        policy.slack["r"] = -30
        self.assertEqual(policy._step_target([req]), 36)
        policy.slack["r"] = 10
        self.assertEqual(policy._step_target([req]), 64)
        policy.slack["r"] = -15
        policy.variant = "fixed64"
        self.assertEqual(policy._step_target([req]), 64)
        req.num_output_tokens, req.num_output_placeholders, req.max_tokens = 2, 1, 1024
        policy.variant = "joint"
        self.assertEqual(policy._step_target([req]), 64)
        req.max_tokens = 4
        self.assertEqual(policy._step_target([req]), 36)

    def test_rescue_only_spends_credit_on_reachable_deadlines(self):
        model = StepBudget()
        floor = model.required_budget([(0.145, 1400)], now=0)
        self.assertEqual(floor, 512)

        def extra(ms, slack=120, ahead=0):
            return model.rescue(floor, 2048, 4, 30000, 2000, slack, 1400, 508, ahead, ms)

        self.assertGreater(extra(145), 0)
        self.assertLessEqual(model.estimate(floor + extra(145), 4, 30000, 2000), 88)
        self.assertEqual(extra(-1), 0)
        self.assertEqual(extra(110), 0)
        self.assertEqual(extra(145, ahead=1200), 0)
        self.assertEqual(extra(145, slack=18), 0)
        self.assertEqual(extra(500), 0)

    def test_protect_decode_and_admit_short(self):
        long = request("long", 12000)
        protected = request("old", 9000)
        short = Candidate(request("cached", 12256), 224, True, False)
        caps, reserve = split_prefill(512 - 6, [long, protected], [protected], short)
        self.assertEqual(reserve, 224)
        self.assertGreaterEqual(caps["old"], 128)
        self.assertEqual(sum(caps.values()) + 6 + reserve, 512)
        self.assertLess(caps["long"], 512 - 6)

    def test_protected_work_and_pending_load(self):
        old = [request(str(i), 3000) for i in range(14)]
        pending = Candidate(request("pending", 9000), 20, False, False)
        caps, reserve = split_prefill(126, old, old, pending)
        self.assertEqual(reserve, 1)
        self.assertGreater(min(caps.values()), 0)
        self.assertEqual(sum(caps.values()) + reserve, 126)
        aged = Candidate(old[0], 3000, True, True)
        self.assertLess(aged.rank(), Candidate(old[1], 20, True, False).rank())

    def test_remote_match_requires_transfer(self):
        req = request("a", 8200)
        engine = JointPolicy()
        engine.bypassed = Counter()
        engine.kv_cache_manager = SimpleNamespace(prefix_cache_lookup_enabled=lambda _: False)
        lookups = {}
        engine.connector = SimpleNamespace(scheduler_adapter=SimpleNamespace(_lookups=lookups))
        self.assertFalse(engine._candidate(req, 0).ready)
        lookups["a"] = SimpleNamespace(get_result=lambda: 8192)
        self.assertFalse(engine._candidate(req, 0).ready)
        req.num_computed_tokens = 8192
        ready = engine._candidate(req, 0)
        self.assertTrue(ready.ready)
        self.assertEqual(ready.remaining, 8)
        old = [request(str(i), 4096) for i in range(4)]
        caps, reserve = split_prefill(128, old, old, ready)
        self.assertEqual(reserve, 8)
        self.assertEqual(min(caps.values()), 30)

    def test_budget_and_engine_idle(self):
        model = StepBudget()
        self.assertEqual(model.stream_limit(-16, 2), 44)
        self.assertEqual(model.stream_limit(-16, 30), 64)
        self.assertEqual(model.stream_limit(-16, 0), 36)
        floor = model.required_budget([(1.1, 3200), (1.2, 5200)], now=0)
        self.assertEqual(floor, 512)
        self.assertEqual(model.choose(2048, 10, 100000, 13000, floor=floor), 512)
        self.assertLess(model.choose(2048, 10, 100000, 13000, 36, floor), 512)
        self.assertEqual(model.choose(2048, 0, 0), 2048)
        self.assertLess(model.choose(2048, 10, 100000), 1024)
        self.assertGreater(model.choose(2048, 5, 40000), model.choose(2048, 5, 40000, 12000))
        clock = StepClock()
        batch = SimpleNamespace(total_num_scheduled_tokens=512, num_scheduled_tokens={"r":512})
        with patch("profiling.step_trace.monotonic_ns",
                   side_effect=[1000000, 51000000, 6000000000, 6050000000]):
            for _ in range(2):
                clock.issued(SimpleNamespace(requests={}), batch)
                self.assertEqual(clock.completed(batch)[3], 50)
