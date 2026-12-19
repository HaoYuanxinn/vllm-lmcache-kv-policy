import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from benchmark import inflight
from ops.batch import dump, read
from profiling.evidence import request_id


class AbortReceiptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        out = Path(self.enterContext(TemporaryDirectory(dir=".")))
        self.stack = SimpleNamespace(out=out, storage="private", cfg=SimpleNamespace(http=8000))
        self.receipt = out / "latest_abort.json"
        self.api = out / "vllm.log"
        self.api.touch()
        (out / "mp.jsonl").touch()
        self.rid = request_id("case", "cancel")
        reader, self.writer = MagicMock(), MagicMock()
        reader.at_eof.return_value = self.writer.is_closing.return_value = False
        self.writer.drain = AsyncMock()
        self.writer.wait_closed = AsyncMock()
        self.enterContext(patch("asyncio.open_connection", return_value=(reader, self.writer)))
        self.enterContext(patch.object(inflight, "abort_metric", return_value=(0, 0)))
        self.enterContext(patch.object(inflight, "block_io", return_value={"read_bytes": 0}))
        self.load = self.enterContext(patch.object(inflight, "watch_load"))
        self.settle = self.enterContext(patch.object(inflight, "settle", return_value={}))

    async def probe(self):
        return await inflight.interrupt(self.stack, None, "case", "C", 4, [2, 3])

    def checkpoint(self, stage):
        row = read(self.receipt)
        self.assertIs(row["ok"], False)
        self.assertEqual((row["id"], row["stage"]), (self.rid, stage))
        self.assertLessEqual(row["sent_ns"], row["close_start_ns"])
        with self.assertRaisesRegex(ValueError, "Unverified"):
            inflight.verify_probe({}, row, {}, "case", 4)
        for name in ("result.json", "samples.jsonl", "complete.json"):
            self.assertFalse((self.stack.out / name).exists())
        return row

    async def test_abort_timeout_preserves_close_without_waiting_for_fsync_to_watch(self):
        watching = Event()

        def slow_dump(path, row):
            if not watching.wait(timeout=2):
                raise AssertionError("Receipt write blocked API observation")
            dump(path, row)

        async def timeout(*args):
            watching.set()
            raise TimeoutError("No API acknowledgement")

        with (
            patch.object(inflight, "dump", side_effect=slow_dump),
            patch.object(inflight, "watch_abort", side_effect=timeout),
            self.assertRaisesRegex(TimeoutError, "No API"),
        ):
            await self.probe()
        row = self.checkpoint("client_closed")
        self.assertLessEqual(row["close_start_ns"], row["closed_ns"])
        self.assertNotIn("abort_seen_ns", row)
        self.settle.assert_not_awaited()

    async def test_recovery_failure_keeps_observed_api_event(self):
        event = f"Request cmpl-{self.rid}-0 aborted."
        self.writer.close.side_effect = lambda: self.api.write_text(event + "\n", encoding="utf8")
        self.settle.side_effect = TimeoutError("Queue did not drain")
        with self.assertRaisesRegex(TimeoutError, "Queue"):
            await asyncio.wait_for(self.probe(), timeout=2)
        row = self.checkpoint("api_abort_observed")
        self.assertEqual(row["server_event"], event)
        self.assertLessEqual(row["closed_ns"], row["abort_seen_ns"])
        self.assertNotIn("drained", row)

    async def test_replay_interrupted_while_waiting_never_commits_partial_sample(self):
        self.rid = request_id("inflight-0-4", "cancel")
        corpus = MagicMock()
        corpus.pair.return_value.b = [2, 3]
        prime = {"id": request_id("inflight-0-4", "prime")}

        async def interrupted(*args):
            async with asyncio.timeout(2):
                while not self.receipt.exists():
                    await asyncio.sleep(0.005)
            self.checkpoint("client_closed")
            raise asyncio.CancelledError()

        with (
            patch.object(inflight, "Client", return_value=AsyncMock()),
            patch.object(inflight, "folder_bytes", return_value=0),
            patch.object(inflight, "measure", return_value=prime) as measure,
            patch.object(inflight, "wait_store"),
            patch.object(inflight, "evict_known_keys"),
            patch.object(inflight, "watch_abort", side_effect=interrupted),
            self.assertRaises(asyncio.CancelledError),
        ):
            await inflight.replay(self.stack, corpus, "C", 1)
        measure.assert_awaited_once()
        self.assertEqual(inflight.read_jsonl(self.stack.out / "requests.jsonl"), [prime])
        with self.assertRaisesRegex(ValueError, "Expected one cold prime"):
            inflight.reconstruct(self.stack.out, "C", 1)

    async def test_failed_close_does_not_claim_a_disconnect(self):
        self.writer.wait_closed.side_effect = ConnectionResetError()
        with self.assertRaises(ConnectionResetError):
            await self.probe()
        self.assertNotIn("closed_ns", self.checkpoint("close_unconfirmed"))
        self.settle.assert_not_awaited()

    async def test_cancelled_before_load_is_not_an_inflight_abort(self):
        self.load.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.probe()
        self.writer.wait_closed.assert_awaited_once()
        self.assertNotIn("abort_seen_ns", self.checkpoint("trigger_unconfirmed"))
        self.settle.assert_not_awaited()
