import asyncio
import json
import time
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmark.mixed import Execution, config, idle, io_totals
from benchmark.prompts import Corpus, ids_digest
from benchmark.workload import prepare
from profiling.protocol import item, separated


class MixedConfigTests(unittest.TestCase):
    def test_arms(self):
        def cfg(a):
            return config(a, 4 << 30, 8, False, Path("configs"))

        self.assertFalse(cfg("A").reset)
        self.assertTrue(cfg("C").trace)
        self.assertTrue(cfg("stock").stock_policy)
        self.assertEqual(cfg("C").vllm("model"), cfg("D").vllm("model"))
        self.assertEqual(cfg("C").server("/data"), cfg("D").server("/data"))
        self.assertFalse(cfg("untraced").trace)
        self.assertFalse(cfg("plain").trace)
        self.assertTrue(cfg("plain").stock_policy)
        self.assertTrue(cfg("prefetch").eager_prefetch)
        self.assertNotIn("--enforce-eager", cfg("C").vllm("model"))

    def test_accounting(self):
        self.assertTrue(idle(dict(memory_used_bytes=98, pending_keys_count=0)))
        for key in [
            "active_prefetch_jobs",
            "temporary_count",
            "staging_bytes",
            "write_locked_count",
        ]:
            self.assertFalse(idle({key: 1}))
        rows = [
            dict(
                ns=ns,
                kind="event",
                event="L2_LOAD_TASK_SUBMITTED",
                meta=dict(total_bytes=1024, key_count=1),
            )
            for ns in range(10)
        ]
        with TemporaryDirectory() as d:
            p = Path(d) / "mp.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            obj = io_totals(p, 3, 6)
            self.assertEqual(obj["metrics"]["L2_LOAD_TASK_SUBMITTED.total_bytes"], 4096)
            self.assertEqual(obj["events"]["L2_LOAD_TASK_SUBMITTED"], 4)

    def test_seeds(self):
        with self.assertRaises(ValueError):
            separated([5, 5])
        with self.assertRaises(ValueError):
            item("D", 738, 12, k=1, rate=3.0)


class FakeClient:
    async def request(self, rid, ids, n, scheduled_ns=None):
        await asyncio.sleep(0.003)
        return dict(
            response_id="cmpl-" + rid,
            prompt_sha256=ids_digest(ids),
            output_ids=[42] * n,
            id=rid,
            scheduled_ns=scheduled_ns,
        )


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_execution(self):
        _, prepared = prepare(Corpus(lambda s: list(map(ord, s))), 76, 10, 3000)
        f = StringIO()
        ex = Execution(SimpleNamespace(), FakeClient(), 10, f)
        rows = await ex.closed(prepared, 4)
        self.assertEqual(ex.peak, 4)
        self.assertEqual(len({r["id"] for r in rows}), 10)
        self.assertEqual(ex.active, 0)
        t = time.monotonic_ns()
        ex2 = Execution(SimpleNamespace(), FakeClient(), 10, StringIO())
        replayed = await ex2.open_loop(prepared, t)
        self.assertEqual({r["id"] for r in replayed}, {r["id"] for r in rows})
        self.assertEqual([r["scheduled_ns"] for r in replayed], [t + p.offset_ns for p in prepared])
        self.assertEqual(ex2.active, 0)
