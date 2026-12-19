"""Exercise timing envelopes, pairing and passive hooks with no GPU traffic."""

import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from ops.batch import read
from ops.study_queue import guard, stream_plan
from profiling.poll_events import SchedulerLog, bounds, summary
from profiling.poll_plan import CLOCK, SMOKE
from profiling.poll_trace import attach_host, attach_scheduler, check_package


def publish(start, end):
    return dict(kind="publish", start=start, end=end)


def query(start, end, ok=True):
    return dict(kind="query", start=start, end=end, consumed=ok)


def recorder(rows):
    def put(kind, **fields):
        rows.append(dict(kind=kind, **fields))

    return put


class PollChecks(unittest.TestCase):
    def test_consumer_can_win_the_race_against_method_return(self):
        r = bounds([query(19, 21), publish(20, 28)], 2, 24)
        self.assertEqual(r["low_ms"], 0)
        self.assertEqual(r["high_ms"], 0.000001)
        self.assertFalse(r["long"])

    def test_long_lower_bound_and_non_returning_queries(self):
        p = publish(10, 20)
        q = query(1_000_000_020, 1_000_000_030)
        r = bounds([q, query(1, 3, False), p], 1, q["end"])
        self.assertEqual((r["queries"], r["low_ms"], r["long"]), (2, 1000, 1))
        for events in [[p], [p, p, q], [p, q, q], [p, query(1, 3)], [p, q, query(99, 100, False)]]:
            with self.assertRaises(ValueError):
                bounds(events, 1, q["end"])
        with self.assertRaises(ValueError):
            bounds([q, p], 1, None)
        self.assertIsNone(summary([])["lower_p95_ms"])

    def test_preserve_empty_pop_and_original_return(self):
        saved = []

        class Fake:
            def _publish_result(self, request, result):
                saved.append((request.request_id, result))

            def query_prefetch_result(self, request_id):
                return saved.pop()[1] if saved else None

        rows = []
        attach_host(Fake, recorder(rows))
        instance = Fake()
        self.assertIsNone(instance.query_prefetch_result(11))
        instance._publish_result(SimpleNamespace(request_id=11), 0)
        self.assertEqual(instance.query_prefetch_result(11), 0)
        self.assertEqual(len(rows), 3)
        self.assertEqual(saved, [])
        self.assertEqual(bounds(rows, 1, rows[-1]["end"])["queries"], 2)

    def test_containment_counts_only_complete_calls_and_detects_gaps(self):
        def call(k, a, n=8):
            return dict(step=k, kind="schedule", start=a, end=a + 10, before=8, after=n)

        def match(k, a):
            return dict(step=k, kind="poll", start=a, end=a + 3, running=7, matched=None, id="r")

        items = [match(1, 15), call(1, 10), call(2, 22), call(4, 39, 6), match(5, 51), call(5, 50)]
        c = {"r": dict(sent_ns=1, end_ns=100)}
        s = SchedulerLog(items, c)
        r = s.interval("r", 17, 52)
        self.assertEqual((r["steps"], r["full_steps"], r["skipped_serials"]), (2, 1, 1))
        self.assertEqual((r["polls"], r["inside"], r["overlapping"]), (2, 0, 2))
        self.assertEqual(s.interval("r", 29, 22)["steps"], 0)
        self.assertEqual(s.interval("r", 22, 32)["steps"], 1)
        with self.assertRaises(ValueError):
            SchedulerLog([call(1, 11), call(2, 19)], c)
        with self.assertRaises(ValueError):
            SchedulerLog([call(1, 10), match(1, 19)], c)

    def test_connector_probe_is_passive(self):
        client = "kv" + "a" * 24
        req = SimpleNamespace(request_id="cmpl-" + client + "-0-other")
        result = (None, True)
        calls = []

        def handle(request, computed):
            calls.append((request, computed))
            return result

        connector = SimpleNamespace(get_num_new_matched_tokens=handle)
        engine = SimpleNamespace(running=[1], _pending_probe={client: True}, connector=connector)
        engine.schedule = lambda: connector.get_num_new_matched_tokens(req, 42)
        rows = []
        attach_scheduler(engine, recorder(rows))
        self.assertIs(engine.schedule(), result)
        self.assertEqual(calls, [(req, 42)])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["id"], client)
        self.assertIsNone(rows[0]["matched"])
        sample = SchedulerLog(rows, {client: dict(sent_ns=1, end_ns=rows[1]["end"])})
        self.assertEqual(sample.interval(client, 1, rows[1]["end"])["polls"], 1)

    def test_plan_workload_and_sequence(self):
        guard("setClock", [SMOKE, CLOCK])
        with self.assertRaises(ValueError):
            guard("setClock", [CLOCK, SMOKE])
        cfg = Path(__file__).resolve().parents[1] / "configs"
        if (cfg / (CLOCK + ".json")).is_file():
            original = read(cfg / "public-chat.json")
            main = stream_plan(CLOCK, cfg)
            self.assertEqual(main, read(cfg / (CLOCK + ".json")))
            expected = {g["id"]: g["argv"] for g in original["groups"]}
            self.assertEqual(
                [g["id"] for g in main["groups"]],
                [
                    "A-test3-C8",
                    "A-test3-C16",
                    "A-test3-T16",
                    "A-test3-T8",
                    "A-test4-C16",
                    "A-test4-C8",
                ],
            )
            for item in main["groups"]:
                name = item["id"]
                limit = "16" if name.endswith("16") else "8"
                ref = expected[name.removesuffix(limit)]
                self.assertEqual(item["argv"], [*ref, "--active", limit, "--poll-clock"])

    def test_identical_runner_and_limit_aware_count(self):
        from dataclasses import asdict

        from benchmark.mixed import config
        from benchmark.poll import OBSERVER, PollConfig

        cfg = Path(__file__).resolve().parents[1] / "configs"
        for limit in (8, 16):
            settings = config("C", 4 << 30, 4, False, cfg, batch_tokens=512)
            argv = PollConfig(**asdict(settings), active=limit).vllm("model")
            self.assertEqual(argv[argv.index("--max-num-active-seqs") + 1], str(limit))
            self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "16")
            self.assertEqual(argv.count("--scheduler-cls"), 1)
            self.assertIn(OBSERVER, argv)
            ev = dict(step=1, kind="schedule", start=1, end=5, before=8, after=8)
            self.assertEqual(SchedulerLog([ev], {}, limit).full[-1], int(limit == 8))

    @unittest.skipUnless(find_spec("lmcache") and find_spec("vllm"), "pinned server packages only")
    def test_real_publication_with_stub_request_and_no_storage(self):
        from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
            PrefetchController,
        )

        for package in ("lmcache", "vllm"):
            check_package(package)

        class Local(PrefetchController):
            pass

        rows = []
        attach_host(Local, recorder(rows))
        obj = Local.__new__(Local)
        obj._completed_results = {}
        obj._prefetch_results_lock = threading.Lock()
        obj._prefetch_results_cv = threading.Condition(obj._prefetch_results_lock)
        obj._requests_awaiting_result = {17}
        req = SimpleNamespace(request_id=17)
        result = object()
        self.assertIsNone(obj.query_prefetch_result(17))
        obj._publish_result(req, result)
        self.assertIs(obj.query_prefetch_result(17), result)
        self.assertFalse(obj._completed_results)
        self.assertEqual(bounds(rows, 1, rows[-1]["end"])["queries"], 2)
