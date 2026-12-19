import asyncio
import io
import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from benchmark.inflight import (
    GUARD_NS,
    REQUIRED,
    cases,
    design,
    interrupt,
    reconstruct,
    submission,
    summary,
    timing,
    verify_probe,
)
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import read, validate
from profiling.evidence import request_id
from profiling.verify import compare

MS = 1_000_000


def fixture(doc, blocks, arm, job=7):
    disk = not (arm in ("S", "T") and blocks == 4)
    volume = blocks * CHUNK * KV_BYTES if disk else 0
    rid = request_id(doc, "cancel")
    plan = dict(
        kind="plan",
        job=job,
        ns=5 * MS,
        searched=blocks,
        memory=0,
        full=blocks,
        disk=blocks,
        action="full" if disk else "memory",
    )
    events = [
        dict(kind="submit", job=job, req=f"cmpl-{rid}-0-2934", start_ns=4 * MS, objects=blocks),
        plan,
        dict(
            kind="load",
            job=job,
            ns=7 * MS,
            start_ns=6 * MS,
            tasks=int(disk),
            submitted_bytes=volume,
        ),
    ]
    if disk:
        meta = dict(adapter_index=0, task_id=246, request_id=job, l2_name="fs_native")
        events += [
            dict(
                kind="event",
                ns=9 * MS,
                ts=100.0065,
                event="L2_LOAD_TASK_SUBMITTED",
                meta=dict(meta, total_bytes=volume, key_count=blocks),
            ),
            dict(plan, ns=75 * MS, disk=0, memory=blocks),
            dict(
                kind="event",
                ns=110 * MS,
                ts=100.076,
                event="L2_LOAD_TASK_COMPLETED",
                meta=meta,
            ),
            dict(
                kind="event",
                ns=112 * MS,
                ts=100.077,
                event="L2_PREFETCH_LOAD_COMPLETED",
                meta=dict(request_id=job, loaded_count=blocks, failed_count=0),
            ),
        ]
    q = dict(
        id=rid,
        prompt_sha256="same",
        doc=doc,
        eviction=dict(ok=True, deleted=blocks, skipped=0),
        sent_ns=2 * MS,
        close_start_ns=10 * MS,
        closed_ns=11 * MS,
        abort_seen_ns=15 * MS,
        drained_ns=160 * MS,
        server_event=f"Request cmpl-{rid}-0 aborted.",
        abort_delta=0,
        generated_delta=0,
        drained=dict.fromkeys(REQUIRED, 0),
        device=dict(read_bytes=volume),
        **dict.fromkeys(("offset_start", "offset_close", "offset_abort", "offset_end"), int(1e11)),
    )
    prompt_length = blocks * CHUNK + 32
    prime = dict(
        ok=True,
        skip=False,
        doc=doc,
        id=request_id(doc, "prime"),
        prompt_sha256="same",
        prompt_n=prompt_length,
        output_ids=list(range(32)),
        end_ns=MS,
        engine=dict(local_cache_hit=0, local_compute=prompt_length),
    )
    prime["response_id"] = "cmpl-" + prime["id"]
    retry = dict(
        deepcopy(prime), id=request_id(doc, "retry"), sent_ns=170 * MS, drained=q["drained"].copy()
    )
    retry["response_id"] = "cmpl-" + retry["id"]
    return events, [prime, q, retry]


class InflightTests(unittest.TestCase):
    def test_manifest_and_offline_reconstruction(self):
        root = Path(__file__).resolve().parents[1]
        spec = read(root / "configs/inflight.json")
        self.assertEqual(design(2), spec)
        arms = {}
        for item in spec["groups"]:
            validate(item)
            arm = item["id"]
            events, requests = [], []
            for i, (doc, n) in enumerate(cases(2)):
                ev, req = fixture(doc, n, arm, i)
                events.extend(ev)
                requests.extend(req)
            with patch("benchmark.inflight.read_jsonl", side_effect=[events, requests]):
                samples = reconstruct(Path("."), arm, 2)
            self.assertEqual(len(samples), item["samples"])
            arms[arm] = ({}, samples)
            self.assertEqual(
                summary(samples),
                {"api_abort_inflight": 4}
                if arm == "C"
                else {"api_abort_inflight": 2, "refusal": 2},
            )
            with patch("benchmark.inflight.read_jsonl", return_value=[dict(kind="dropped")]):
                with self.assertRaisesRegex(ValueError, "Incomplete MP"):
                    reconstruct(Path("."), arm, 2)
        self.assertEqual(compare(arms)["documents"], 4)

    def test_match_request_and_first_plan_before_interrupt(self):
        ev, (_, q, _) = fixture("case", 4, "C")
        for rows in (ev[:2], ev[1:], [dict(ev[0], req=q["id"] + "9"), *ev[1:]]):
            self.assertIsNone(submission(rows, q["id"], "C", 4))
        # The caller's submit hook can be delayed behind the actual worker.
        job, plans, load = submission([*ev[1:], ev[0]], q["id"], "C", 4)
        self.assertEqual((job, plans[0]["disk"], load["tasks"]), (7, 4, 1))
        for rows in (ev + [ev[2]], [ev[0], ev[4], ev[2]], [*ev[:2], dict(ev[2], tasks=0)]):
            with self.assertRaises(ValueError):
                submission(rows, q["id"], "C", 4)

    def test_late_api_or_late_client_is_not_a_confirmed_inflight_abort(self):
        ev, (_, q, _) = fixture("case", 16, "S")
        for closed, seen, result in (
            (11, 15, "api_abort_inflight"),
            (11, 74, "client_only_inflight"),
            (11, 86, "client_only_inflight"),
            (82, 89, "window_missed"),  # callback at 110 ms is too late as a clock
        ):
            sample = timing(ev, dict(q, closed_ns=closed * MS, abort_seen_ns=seen * MS), "S", 16)
            self.assertEqual(sample["timing"], result)
        q["offset_end"] += GUARD_NS + 1
        self.assertEqual(timing(ev, q, "S", 16)["timing"], "clock_uncertain")

    def test_reject_wrong_task_telemetry(self):
        ev, (_, q, _) = fixture("case", 16, "T")
        for index, change in (
            (3, dict(total_bytes=1)),
            (5, dict(task_id=2)),
            (6, dict(failed_count=1)),
        ):
            bad = deepcopy(ev)
            bad[index]["meta"].update(change)
            with self.assertRaises(ValueError):
                timing(bad, q, "T", 16)
        with self.assertRaises(ValueError):
            timing(ev[:-1], q, "T", 16)
        with self.assertRaises(ValueError):
            timing(ev, dict(q, device=dict(read_bytes=0)), "T", 16)
        refused, (_, short, _) = fixture("short", 4, "T")
        with self.assertRaisesRegex(ValueError, "Unexpected L2"):
            timing(refused + [ev[3]], short, "T", 4)

    def test_resource_and_retry_evidence_is_mandatory(self):
        _, (prime, q, retry) = fixture("case", 4, "S")
        verify_probe(prime, q, retry, "case", 4)
        for change in (
            dict(server_event="Request cmpl-other-0 aborted."),
            dict(abort_delta=2),
            dict(generated_delta=256),
            dict(prompt_sha256="other"),
            dict(drained={}),
            dict(drained=dict(q["drained"], active_prefetch_jobs=1)),
            dict(abort_seen_ns=9 * MS),
        ):
            with self.assertRaises(ValueError):
                verify_probe(prime, dict(q, **change), retry, "case", 4)
        for change in (
            dict(output_ids=list(reversed(range(32)))),
            dict(drained=dict(q["drained"], write_locked_count=1)),
            dict(sent_ns=q["drained_ns"]),
        ):
            with self.assertRaises(ValueError):
                verify_probe(prime, q, dict(retry, **change), "case", 4)


class DisconnectTests(unittest.IsolatedAsyncioTestCase):
    async def test_socket_closed_only_after_load_and_api_ack_observed_independently(self):
        ev, (_, q, _) = fixture("case", 4, "C")
        trace, api = io.BytesIO(), io.BytesIO()
        paths = {"mp.jsonl": trace, "vllm.log": api}

        def path(name):
            result = MagicMock()
            if name in paths:
                result.open.return_value = paths[name]
                result.stat.return_value.st_size = 0
            return result

        out = MagicMock()
        out.__truediv__.side_effect = path
        stack = SimpleNamespace(out=out, storage="private", cfg=SimpleNamespace(http=8000))
        reader, writer = MagicMock(), MagicMock()
        reader.at_eof.return_value = writer.is_closing.return_value = False
        writer.wait_closed = AsyncMock()
        messages = []

        def append(stream, payload):
            offset = stream.tell()
            stream.seek(0, 2)
            stream.write(payload)
            stream.seek(offset)

        async def drain():
            append(trace, b"".join((json.dumps(row) + "\n").encode() for row in ev[:2]))
            messages.append("plan")

            def submit():
                append(trace, (json.dumps(ev[2]) + "\n").encode())
                messages.append("load")

            asyncio.get_running_loop().call_soon(submit)

        def close():
            messages.append("close")
            append(api, b"Request cmpl-other-0 aborted.\n" + (q["server_event"] + "\n").encode())

        writer.drain = AsyncMock(side_effect=drain)
        writer.close.side_effect = close
        with (
            patch("asyncio.open_connection", return_value=(reader, writer)),
            patch("benchmark.inflight.abort_metric", return_value=(0, 0)),
            patch("benchmark.inflight.block_io", return_value=dict(read_bytes=0)),
            patch("benchmark.inflight.dump"),
            patch("benchmark.inflight.settle", return_value=q["drained"]),
        ):
            result = await asyncio.wait_for(interrupt(stack, None, "case", "C", 4, [2, 3]), 2)
        self.assertEqual(messages, ["plan", "load", "close"])
        self.assertEqual(result["server_event"], q["server_event"])
        self.assertGreaterEqual(result["abort_seen_ns"], result["closed_ns"])
        packet = writer.write.call_args.args[0].split(b"\r\n\r\n")[1]
        self.assertEqual(json.loads(packet)["request_id"], q["id"])
