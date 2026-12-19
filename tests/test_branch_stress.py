import json
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.mixed import Execution
from benchmark.prompts import CHUNK, Corpus, ids_digest, prefix_length
from benchmark.stream import HTTPStatusError
from benchmark.stress import DiagnosticClient, drained, summarize
from benchmark.workload import BOUNDARY, STEM, prepare, unique_warm_tokens
from ops.batch import read
from profiling.branches import design


def prepared(profile):
    return prepare(Corpus(lambda s: list(map(ord, s))), 72, 18, 2.0, profile=profile)


class WorkloadTests(unittest.TestCase):
    def test_stem_and_denominator(self):
        warm, timed = prepared("branches")
        flat, matched = prepared("boundary")
        old, _ = prepared("original")
        by_slot = {int(p.query.doc.split("-")[-1]): p for p in warm}
        self.assertEqual(len(set(ids_digest(p.ids[:CHUNK]) for p in warm)), 8)
        self.assertEqual(len(set(ids_digest(p.ids[:CHUNK]) for p in flat)), 64)
        self.assertGreaterEqual(prefix_length(by_slot[0].ids, by_slot[1].ids), STEM)
        self.assertLess(prefix_length(by_slot[0].ids, by_slot[1].ids), 2 * CHUNK)
        self.assertEqual({p.query.blocks for p in warm}, set(BOUNDARY))
        for left, right in zip(warm + timed, flat + matched, strict=True):
            self.assertEqual(left.query, right.query)
            self.assertEqual(left.offset_ns, right.offset_ns)
            self.assertEqual(left.ids[STEM:], right.ids[STEM:])
            self.assertNotEqual(left.digest, right.digest)
        self.assertEqual(unique_warm_tokens(warm), (8 * sum(BOUNDARY) - 56) * CHUNK)
        self.assertEqual(unique_warm_tokens(flat), 8 * sum(BOUNDARY) * CHUNK)
        self.assertEqual(unique_warm_tokens(old), sum(p.query.shared for p in old))

    def test_protocol(self):
        cfg = Path("configs")
        plan = design(cfg)
        self.assertEqual(plan, read(cfg / "branches.json"))
        self.assertEqual(len({r["id"] for r in plan["groups"]}), 18)
        self.assertEqual(plan["context"]["l1_gib"], 4)
        with self.assertRaises(ValueError):
            prepared("typo")


class Transport:
    def __init__(self, faults):
        self.faults = iter(faults)

    async def request(self, rid, ids, n, scheduled_ns=None):
        fault = next(self.faults)
        if fault:
            raise fault
        return dict(
            id=rid,
            prompt_sha256=ids_digest(ids),
            response_id="cmpl-" + rid,
            output_ids=[1] * n,
            scheduled_ns=scheduled_ns,
            end_ns=scheduled_ns + 10,
        )


class DiagnosticTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_prefix_keeps_real_events_even_without_done(self):
        class Response:
            status = 200

            async def __aenter__(self):
                self.content = self.stream()
                return self

            async def __aexit__(self, *args):
                pass

            async def stream(self):
                yield b'data: {"id":"cmpl-a123","choices":[{"token_ids":[18,19]}]}'
                raise TimeoutError

        client = DiagnosticClient(8000, timeout=1)
        client.session = SimpleNamespace(post=lambda *a, **kw: Response())
        with self.assertRaises(TimeoutError):
            await client.request("a123", [42, 94], 3)
        partial = client.partial["a123"]
        self.assertEqual(partial["output_ids"], [18, 19])
        self.assertEqual(partial["event_counts"], [2])
        self.assertEqual(partial["response_id"], "cmpl-a123")
        self.assertGreaterEqual(partial["event_ns"][0], partial["sent_ns"])
        with self.assertRaises(ValueError):
            await client.request("a123", [42, 94], 3)
        with self.assertRaisesRegex(ValueError, "identifier"):
            await client.request("different", [42, 94], 3)

    async def test_recovery_requires_idle_observations_in_a_row(self):
        series = iter([0, 0, 1, 0, 0, 0])

        class Metrics:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def raise_for_status(self):
                pass

            async def text(self):
                return "vllm:num_requests_running 0\nvllm:num_requests_waiting " + str(next(series))

        client = SimpleNamespace(root="loopback", session=SimpleNamespace(get=lambda *a: Metrics()))
        with patch("benchmark.stress.settle", return_value={"active_prefetch_jobs": 0}):
            info = await drained(None, client)
        self.assertEqual([s[-1] for s in info["samples"]], [0, 0, 1, 0, 0, 0])

    async def test_continues_preserving_the_denominator(self):
        _, plans = prepared("boundary")
        plans = plans[:3]
        records = StringIO()
        ex = Execution(
            SimpleNamespace(),
            Transport([TimeoutError(), HTTPStatusError(503, "busy"), None]),
            3,
            records,
            transport_errors=(TimeoutError, HTTPStatusError),
        )
        rows = await ex.open_loop(plans, 1)
        self.assertEqual(len([json.loads(line) for line in records.getvalue().splitlines()]), 3)
        self.assertEqual(ex.active, 0)
        info = summarize(plans, rows, 1)
        self.assertEqual((info["planned"], info["succeeded"], info["timeouts"]), (3, 1, 1))
        self.assertEqual(info["failure_fraction"], 2 / 3)
        self.assertEqual(info["http_status"], {"503": 1})
        with self.assertRaises(ValueError):
            summarize(plans, rows[:2], 1)

    async def test_only_timed_transport_errors_may_be_tolerated(self):
        warm, timed = prepared("branches")
        for request, exc, allowed in [
            (timed[0], TimeoutError(), ()),
            (warm[0], TimeoutError(), (TimeoutError,)),
            (timed[0], ValueError("corruption"), (TimeoutError,)),
        ]:
            ex = Execution(None, Transport([exc]), 1, StringIO(), transport_errors=allowed)
            with self.assertRaises(type(exc)):
                await ex.send(request, scheduled=1)
            self.assertEqual(ex.active, 0)
