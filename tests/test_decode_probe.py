import json
import unittest
from dataclasses import asdict
from itertools import accumulate
from pathlib import Path
from unittest.mock import MagicMock, patch

from benchmark.decode_probe import (
    TOKENS,
    TRIGGER,
    WIDTH,
    coupled,
    design,
    reconstruct,
    setup,
    trials,
    windows,
)
from benchmark.prompts import CHUNK, KV_BYTES, ids_digest
from benchmark.stream import Client
from ops.stack import StackConfig
from profiling.evidence import request_id

MS = 1_000_000


def event_row():
    gaps = [35] * (TOKENS - 1)
    gaps[TRIGGER - 2 : TRIGGER + 3] = [99, 100, 120, 150, 151]
    gaps[TRIGGER + WIDTH - 1] = 300
    times = [t * MS for t in accumulate(gaps, initial=100)]
    return dict(
        id="observer",
        first_ns=times[0],
        last_ns=times[-1],
        tpot_ms=sum(gaps) / len(gaps),
        event_ns=times,
        token_ns=times,
        event_counts=[1] * TOKENS,
        merged=False,
        itl_ms=gaps,
    )


class WindowTests(unittest.TestCase):
    def test_peak_index_and_strict_thresholds(self):
        row = event_row()
        target = dict(sent_ns=row["token_ns"][TRIGGER - 1], first_ns=row["token_ns"][TRIGGER + 3])
        result = windows(row, target)
        self.assertEqual(result["pre_peak_ms"], 99)
        self.assertEqual(result["post_peak_ms"], 151)
        self.assertEqual(result["max_itl_ms"], 300)
        self.assertEqual(result["peak_gap"], TRIGGER + 3)
        self.assertEqual(result["peak_end_ns"], target["first_ns"])
        self.assertEqual(result["post_over_100ms"], 3)
        self.assertEqual(result["post_over_120ms"], 2)
        self.assertEqual(result["post_over_150ms"], 1)
        self.assertTrue(result["inside_window"])
        with self.assertRaisesRegex(ValueError, "before observer"):
            windows(row, dict(target, sent_ns=target["sent_ns"] - 1))
        # The earlier observer progressed another token while waiting for the last one.
        shifted = windows(row, dict(target, sent_ns=row["token_ns"][TRIGGER] + 1))
        self.assertEqual(shifted["at_dispatch"], TRIGGER + 1)
        self.assertEqual(shifted["post_peak_ms"], 300)

    def test_late_target_stays_visible(self):
        row = event_row()
        target = dict(sent_ns=row["token_ns"][TRIGGER - 1], first_ns=row["last_ns"] + 500)
        r = windows(row, target)
        self.assertFalse(r["overlap"])
        self.assertFalse(r["inside_window"])
        self.assertEqual(r["status"], "observed")
        late = windows(row, dict(target, sent_ns=row["last_ns"] + 50))
        self.assertEqual(late["status"], "short_window")
        self.assertIsNone(late["post_over_100ms"])
        self.assertFalse(late["active_when_sent"])

    def test_no_imputed_gap_or_trigger_for_merged_stream(self):
        row = event_row()
        row.update(merged=True, itl_ms=None, event_ns=list(row["event_ns"]))
        del row["event_ns"][TRIGGER - 1]
        row["event_counts"][TRIGGER - 1 : TRIGGER + 1] = [2]
        target = dict(sent_ns=row["event_ns"][TRIGGER - 1], first_ns=row["last_ns"])
        r = windows(row, target)
        self.assertEqual(r["status"], "merged")
        self.assertEqual(r["trigger_position"], TRIGGER + 1)
        self.assertIsNone(r["post_peak_ms"])
        with self.assertRaisesRegex(ValueError, "merged"):
            windows(dict(row, itl_ms=[0] * 95), target)
        with self.assertRaisesRegex(ValueError, "events"):
            windows(dict(row, event_counts=[1] * 95), target)


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_crossing_logged_without_relaxing_default(self):
        async def events():
            for tokens in ([7], [8, 9]):
                item = dict(id="r", choices=[dict(token_ids=tokens)])
                if len(tokens) == 2:
                    item["usage"] = dict(prompt_tokens=2, completion_tokens=3)
                    item["choices"][0]["finish_reason"] = "length"
                yield b"data: " + json.dumps(item).encode()
            yield b"data: [DONE]"

        client = Client()
        client.session = MagicMock()
        resp = client.session.post.return_value.__aenter__.return_value
        resp.status = 200
        resp.content = events()
        crossings = []
        r = await client.request(
            "r", [1, 2], 3, after_token=(2, crossings.append), record_events=True
        )
        self.assertEqual(r["event_counts"], [1, 2])
        self.assertEqual(crossings, [r["last_ns"]])
        self.assertIsNone(r["itl_ms"])
        self.assertNotIn("token_ns", r)
        resp.content = events()
        with self.assertRaisesRegex(ValueError, "Merged stream"):
            await client.request("r", [1, 2], 3, after_token=(2, crossings.append))

    async def test_all_observers_cross_before_one_launch(self):
        calls = []

        class Stub:
            async def request(self, rid, prompt, count=1, **kw):
                calls.append(prompt)
                if count > 1:
                    if prompt == [0]:
                        raise TimeoutError("Observer dropped before the barrier")
                    position, launch = kw["after_token"]
                    self.assert_trigger(position)
                    launch(prompt[0])
                return rid

            @staticmethod
            def assert_trigger(n):
                if n != TRIGGER:
                    raise AssertionError(n)

        obs, target, trigger = await coupled(Stub(), "doc", [[8], [17], [12]], [44])
        self.assertEqual(len(obs), 3)
        self.assertEqual(target, request_id("doc", "target"))
        self.assertEqual(calls, [[8], [17], [12], [44]])
        self.assertEqual(trigger, 17)
        idle, _, no_trigger = await coupled(Stub(), "idle", [], [99])
        self.assertFalse(idle)
        self.assertIsNone(no_trigger)
        self.assertEqual(calls.count([99]), 1)
        evidence = {}
        with self.assertRaises(ExceptionGroup):
            await coupled(Stub(), "drop", [[8], [0]], [100], evidence=evidence)
        self.assertEqual(evidence, dict(crossings_ns=[8], target_scheduled=False))
        self.assertNotIn([100], calls)


class DesignTests(unittest.TestCase):
    def test_pairing_grid_and_warmup(self):
        d = design("C", 21, 2048, [3, 4, 5], [0, 1, 7], 2, 1)
        cases = trials(d)
        self.assertEqual(cases, trials(dict(d, arm="D", budget=512)))
        self.assertEqual(len(set(c["doc"] for c in cases)), 19)
        self.assertEqual(cases[0]["rep"], -1)
        for invalid in ([], [8], [1, 1], [-1]):
            with self.assertRaises(ValueError):
                design("C", 21, 2048, [3], invalid, 1, 0)
        with self.assertRaises(ValueError):
            design("C", 21, 2048, [0], [0], 1, 0)

    def test_legacy_stack_unchanged(self):
        old = StackConfig("tiered")
        self.assertNotIn("max_num_batched_tokens", asdict(old))
        self.assertEqual(old.vllm("m"), old.vllm("m", max_num_batched_tokens=2048))
        for budget in (512, 1024, 2048, 4096):
            cmd = setup(dict(arm="C", budget=budget), 0).vllm("m")
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], str(budget))
        for bad in (0, -1, 1.0, True, 65536):
            with self.assertRaises(ValueError):
                old.vllm("m", max_num_batched_tokens=bad)

    def test_reconstruct_cold_control_and_true_read(self):
        for arm in ("C", "D"):
            d = design(arm, 99, 1024, [4], [0], 1, 0)
            cfg = setup(d, 0)
            stack = dict(cfg=asdict(cfg), vllm=cfg.vllm("m"))
            doc = trials(d)[0]["doc"]
            n = 4 * CHUNK
            item = dict(doc=doc, prefix=n, a=[1] * n + [2] * 32, b=[1] * n + [3] * 32, probes=[])

            def row(role, prompt, sent, doc=doc):
                rid = request_id(doc, role)
                return dict(
                    id=rid,
                    ok=True,
                    response_id="cmpl-" + rid,
                    skip=False,
                    prompt_n=len(prompt),
                    prompt_sha256=ids_digest(prompt),
                    output_ids=[6],
                    sent_ns=sent,
                    first_ns=sent + MS,
                    last_ns=sent + MS,
                    end_ns=sent + MS + 1,
                    finish_reason="length",
                    merged=False,
                    itl_ms=[],
                    ttft_ms=1.0,
                    tpot_ms=None,
                    scheduled_ns=None,
                    late_ms=None,
                )

            prime = row("prime", item["a"], 0)
            prime["engine"] = dict(local_compute=n + 32)
            target = row("target", item["b"], 2 * MS)
            rid = target["id"]
            wanted = 4 if arm == "C" else 0
            payload = wanted * CHUNK * KV_BYTES
            target.update(
                trigger_ns=None,
                eviction=dict(ok=True, skipped=0, deleted=4),
                block=dict(read_bytes=payload),
                engine=dict(
                    local_compute=n + 32 - wanted * CHUNK,
                    external_kv_transfer=wanted * CHUNK,
                    local_cache_hit=0,
                ),
            )
            job = dict(
                requested=4,
                plans=[dict(searched=4, full=4, memory=0, disk=4, action=cfg.mode)],
                l1=0,
                l2=wanted,
                cells=wanted,
                submitted_bytes=payload,
                loaded_objects=wanted or None,
                failed_objects=None,
            )
            moves = {rid: [dict(direction="retrieve", bytes=payload)]} if payload else {}
            data = {
                "design.json": d,
                "stack.json": stack,
                "requests.jsonl": [prime, target],
                "inputs.jsonl": [item],
            }

            def readback(path, data=data):
                return data[path.name]

            with (
                patch("benchmark.decode_probe.read", side_effect=readback),
                patch("benchmark.decode_probe.read_jsonl", side_effect=readback),
                patch("benchmark.decode_probe.trace_by_request", return_value={rid: [job]}),
                patch("benchmark.decode_probe.transfers_by_request", return_value=moves),
            ):
                [r] = reconstruct(Path("."))
                self.assertEqual(r["read_bytes"], payload)
                self.assertEqual(r["first_plan"]["disk"], 4)
                self.assertTrue(r["usable"])
                self.assertEqual(r["active_observers"], 0)
                job["loaded_objects"] = 1
                with self.assertRaises(ValueError):
                    reconstruct(Path("."))
                job["loaded_objects"] = wanted
                stack["cfg"]["max_num_batched_tokens"] = 512
                with self.assertRaisesRegex(ValueError, "deployment"):
                    reconstruct(Path("."))
