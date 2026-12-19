import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

from ops.batch import read
from policy.cancellation import retire_lookup
from profiling.evidence import request_id
from profiling.timeout_work import CELL, boundaries, request_work
from profiling.transport import (
    NAME,
    SEEDS,
    TIGHT,
    WIDE,
    check_drained,
    check_releases,
    design,
    progress,
)


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.rid = request_id("cancel")
        self.tracker = SimpleNamespace(state="prefetch", pending_free_ranges=[(256, 512)])
        self.key = SimpleNamespace(request_id=self.rid, start=512, end=1536)
        self.calls = Mock()
        lookup = self.calls.lookup
        lookup._key = self.key
        lookup.get_result.return_value = 1024
        lookup.drain.return_value = None
        table = {self.rid: lookup}
        self.adapter = SimpleNamespace(
            _lookups=table,
            tp_size=1,
            req_clients={"mp": self.calls.client},
            lmcache_tokens_per_chunk=256,
            is_healthy=True,
            _mq_timeout=3,
            cleanup_lookup_result=table.pop,
            _mark_lookup_timed_out=self.calls.timeout,
        )

    def run_hook(self):
        return retire_lookup(self.adapter, self.rid, self.tracker, "prefetch")

    def test_free_once_after_drain_on_original_lookup_key(self):
        event = self.run_hook()
        self.assertEqual(event["status"], "ack")
        self.assertIsNone(self.run_hook())
        self.assertEqual(
            self.calls.mock_calls,
            [
                call.lookup.get_result(),
                call.lookup.drain(),
                call.client.free_lookup_locks(self.key, 1, ((256, 512),)),
                call.client.free_lookup_locks().result(timeout=3),
            ],
        )
        info = dict(id=self.rid, client_outcome="before_token", retrieve_bytes=0)
        events = [{"schema": 1}, event]
        counters = check_releases(events, [info], 0, event["end_ns"])
        self.assertEqual(counters["cancel_known_hit"], 1)
        for bad, req in (
            (events + [event], info),
            (events, dict(info, retrieve_bytes=1)),
            (events, dict(info, client_outcome="complete")),
        ):
            with self.assertRaises(ValueError):
                check_releases(bad, [req], 0, event["end_ns"])

    def test_allocated_or_missing_lookup_is_not_ours(self):
        self.tracker.state = "loading"
        self.assertIsNone(self.run_hook())
        self.tracker = None
        self.assertIsNone(self.run_hook())
        self.assertFalse(self.calls.mock_calls)

    def test_ambiguous_release_never_retried(self):
        self.calls.lookup.get_result.return_value = None
        self.calls.client.free_lookup_locks.return_value.result.side_effect = TimeoutError
        with self.assertLogs("policy.cancellation"):
            self.assertEqual(self.run_hook()["status"], "TimeoutError")
        self.assertIsNone(self.run_hook())
        self.calls.client.free_lookup_locks.assert_called_once()

    def test_no_free_if_lookup_timed_out_or_belongs_to_another_request(self):
        self.calls.lookup.drain.return_value = "mp"
        with self.assertLogs("policy.cancellation"):
            self.assertEqual(self.run_hook()["status"], "TimeoutError")
        self.calls.timeout.assert_called_once_with("mp")
        self.adapter._lookups[self.rid] = self.calls.lookup
        self.key.request_id = "other"
        with self.assertLogs("policy.cancellation"):
            self.assertEqual(self.run_hook()["status"], "ValueError")
        self.calls.client.free_lookup_locks.assert_not_called()


class DiagnosticChecks(unittest.TestCase):
    def test_a_late_callback_is_not_an_abort_timestamp(self):
        r = dict(id="q", key="k", index=9, end_ns=190, ok=False, timeout=True)
        p = dict(sent_ns=100, requested=4, output_ids=[1, 2])
        job = dict(job=5, cells=None, submitted_bytes=2 * CELL, loaded_objects=2, failed_objects=0)
        tasks = {5: [dict(n=2, start_ns=120, end_ns=211)]}
        got = request_work(r, p, [job], [dict(direction="store", bytes=CELL)], tasks)
        self.assertEqual(got["client_outcome"], "partway")
        self.assertEqual(got["completed_cells"], 2)
        self.assertEqual(got["no_polled_result"], 1)
        self.assertEqual(got["callbacks_after_end"], 1)
        self.assertEqual(got["store_bytes"], CELL)
        self.assertEqual(got["retrieve_bytes"], 0)
        missing = request_work(r, p, [dict(job, loaded_objects=None)], [], tasks)
        self.assertEqual(missing["unconfirmed_cells"], 2)
        self.assertEqual(missing["completed_cells"], 0)
        with self.assertRaises(ValueError):
            request_work(r, p, [dict(job, loaded_objects=3)], [], tasks)
        with self.assertRaises(ValueError):
            request_work(r, p, [job], [], {})
        for delivered, status in [([], "before_token"), ([1, 2, 3, 4], "after_tokens")]:
            totals = request_work(r, dict(p, output_ids=delivered), [], [], {})
            self.assertTrue(totals["timeout"])
            self.assertEqual(totals["client_outcome"], status)
            self.assertEqual(totals["completed_cells"], 0)

    def test_boundary_excludes_the_retry_and_checks_reset(self):
        a = dict(
            before_ns=1,
            after_ns=3,
            aborts=1,
            generated=50,
            device=dict(read_bytes=512, write_bytes=0),
        )
        b = dict(
            a,
            before_ns=56,
            after_ns=58,
            aborts=1,
            generated=91,
            device=dict(read_bytes=512 + CELL, write_bytes=8),
        )
        result = boundaries(4, 55, 59, a, b)
        self.assertEqual(result, dict(read_bytes=CELL, write_bytes=8, aborts=0, generated=41))
        for bad in (dict(before_ns=41), dict(after_ns=61), dict(generated=0), dict(aborts=-1)):
            with self.assertRaises(ValueError):
                boundaries(4, 55, 59, a, dict(b, **bad))

    def test_recovery_is_outside_measured_window(self):
        ok = dict(
            samples=[[100, 1, 0], [101, 0, 0], [102, 0, 0], [103, 0, 0]],
            mp={"active_prefetch_jobs": 0},
        )
        self.assertEqual(check_drained(ok, 99, 104), 103)
        for a, b in [(105, None), (60, 100)]:
            with self.assertRaises(ValueError):
                check_drained(ok, a, b)
        with self.assertRaises(ValueError):
            check_drained(dict(ok, mp={"active_prefetch_jobs": 1}), 20)
        with self.assertRaises(ValueError):
            check_drained(dict(ok, samples=ok["samples"][:-1]), 20)

    def test_partial_tokens_do_not_imply_a_complete_response(self):
        plan = dict(id="qa", index=5, key="q", output=2, offset_ns=10, prompt_sha256="hash")
        partial = dict(
            sent_ns=150,
            event_ns=[160],
            event_counts=[2],
            output_ids=[0, 2],
            requested=2,
            prompt_sha256="hash",
            response_id="cmpl-qa",
        )
        row = dict(
            id="qa",
            index=5,
            key="q",
            scheduled_ns=110,
            end_ns=180,
            ok=False,
            error="TimeoutError",
            timeout=True,
            status=None,
        )
        self.assertEqual(progress(partial, row, plan, 100), [0, 2])
        self.assertFalse(row["ok"])
        empty = dict(partial, event_ns=[], event_counts=[], output_ids=[], response_id=None)
        self.assertEqual(progress(empty, row, plan, 100), [])
        for change in [
            dict(sent_ns=109),
            dict(event_ns=[200]),
            dict(event_counts=[1]),
            dict(response_id="wrong"),
            dict(output_ids=[0, -2]),
        ]:
            with self.assertRaises(ValueError):
                progress(dict(partial, **change), row, plan, 100)

    def test_separate_diagnostic_design(self):
        cfg = Path("configs")
        spec = design(cfg)
        self.assertEqual(read(cfg / NAME), spec)
        self.assertTrue(spec["diagnostic_only"])
        self.assertEqual(
            {(r["seed"], r["arm"], r["timeout_s"]) for r in spec["groups"]},
            {(s, a, t) for s in SEEDS for a in "CT" for t in (TIGHT, WIDE)},
        )
