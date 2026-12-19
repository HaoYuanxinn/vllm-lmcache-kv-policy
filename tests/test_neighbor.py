import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

from benchmark.neighbor import (
    LAYOUT,
    ORDERS,
    PREFIX,
    SEEDS,
    TOKENS,
    TRIGGER,
    WARM,
    N,
    documents,
    reconstruct,
    windows,
)
from benchmark.prompts import KV_BYTES, ids_digest
from benchmark.stream import Client
from ops.batch import read
from profiling.evidence import request_id
from profiling.neighbor import FIELDS, compare, design, pauses


class TriggerTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def client(groups):
        async def events():
            for i, tokens in enumerate(groups):
                event = dict(id="r", choices=[dict(token_ids=tokens)])
                if i == len(groups) - 1:
                    event["choices"][0]["finish_reason"] = "length"
                    event["usage"] = dict(prompt_tokens=2, completion_tokens=3)
                yield b"data: " + json.dumps(event).encode()
                yield b": heartbeat"
            yield b"data: [DONE]"

        client = Client()
        client.session = MagicMock()
        response = client.session.post.return_value.__aenter__.return_value
        response.status = 200
        response.content = events()
        return client

    async def test_exactly_one_trigger_on_real_token(self):
        calls = []
        client = self.client([[], [4], [5], [], [6]])
        row = await client.request("r", [1, 2], 3, after_token=(2, calls.append))
        self.assertEqual(calls, [row["token_ns"][1]])
        self.assertEqual(row["output_ids"], [4, 5, 6])

    async def test_event_crossing_trigger_fails(self):
        calls = []
        client = self.client([[4], [5, 6]])
        with self.assertRaisesRegex(ValueError, "Merged stream"):
            await client.request("r", [1, 2], 3, after_token=(2, calls.append))
        self.assertEqual(calls, [])


class NeighborTests(unittest.TestCase):
    def test_replay_links_the_load_to_the_other_request(self):
        # Small in-memory clients and counters only. No model or deployment files required.
        seed = SEEDS[0]
        events, moves, raw, docs = {}, {}, [], []
        for i, doc in enumerate(documents(seed)):
            a, b, short = [i] * PREFIX + [1] * 32, [i] * PREFIX + [2] * 32, [i] * 128
            docs.append(dict(doc=doc, a=a, b=b, probe=short, prefix=PREFIX))
            start = 1000 * i

            def stream(role, inp, sent, count, doc=doc):
                key = request_id(doc, role)
                return dict(
                    ok=True,
                    id=key,
                    response_id="cmpl-" + key,
                    skip=False,
                    prompt_sha256=ids_digest(inp),
                    prompt_n=len(inp),
                    finish_reason="length",
                    output_ids=[2] * count,
                    sent_ns=sent,
                    first_ns=sent + 1,
                    last_ns=sent + count,
                    end_ns=sent + count + 1,
                    ttft_ms=1e-6,
                    tpot_ms=1e-6 if count > 1 else None,
                    merged=False,
                    itl_ms=[1e-6] * (count - 1),
                    scheduled_ns=None,
                    late_ms=None,
                )

            prime = stream("prime", a, start, 1)
            probe = stream("probe", short, start + 10, TOKENS)
            other = stream("other", b, start + 10 + TRIGGER, 1)
            prime["engine"] = dict(local_compute=len(a))
            probe.update(
                token_ns=list(range(start + 11, start + 11 + TOKENS)),
                combined=dict(local_cache_hit=0, local_compute=160, external_kv_transfer=PREFIX),
                eviction=dict(ok=True, skipped=0, deleted=LAYOUT.missing),
                device=dict(read_bytes=PREFIX * KV_BYTES),
            )
            raw.extend([prime, probe, other])
            events[other["id"]] = [
                dict(
                    plans=[dict(**vars(LAYOUT.features()), action="full")],
                    cells=16,
                    l2=16,
                    l1=0,
                    submitted_bytes=PREFIX * KV_BYTES,
                    failed_objects=0,
                    loaded_objects=16,
                )
            ]
            moves[other["id"]] = [dict(direction="retrieve", bytes=PREFIX * KV_BYTES)]
        with (
            patch("benchmark.neighbor.trace_by_request", return_value=events),
            patch("benchmark.neighbor.transfers_by_request", return_value=moves),
            patch(
                "benchmark.neighbor.read_jsonl",
                side_effect=lambda f: raw if f.name == "requests.jsonl" else docs,
            ),
        ):
            samples, identity = reconstruct(Path("."), "C", seed)
            self.assertEqual(len(samples), N)
            self.assertEqual(len(identity), 3 * (N + WARM))
            observer_id = samples[0]["id"]
            moves[observer_id] = deepcopy(moves[samples[0]["other"]])
            with self.assertRaisesRegex(ValueError, "probe reuse"):
                reconstruct(Path("."), "C", seed)

    def test_index_on_both_sides_of_trigger(self):
        # Token 47 -> 48 takes 8 ms. Token 48 -> 49 takes 40 ms.
        dt = [1] * (TOKENS - 1)
        dt[TRIGGER - 2 : TRIGGER] = [8, 40]
        dt[TRIGGER - 1 + 40] = 120  # outside the post window
        t = [0]
        for gap in dt:
            t.append(t[-1] + gap * 10**6)
        obs = dict(token_ns=t, first_ns=0, last_ns=t[-1], itl_ms=dt, tpot_ms=2, merged=False)
        peer = dict(sent_ns=t[TRIGGER - 1], first_ns=t[-1], ttft_ms=2)
        stats = windows(obs, peer)
        self.assertEqual(stats["peak_change_ms"], 32)
        self.assertEqual(stats["total_change_ms"], 32)
        self.assertTrue(stats["sent_in_first_gap"])
        self.assertFalse(stats["other_inside_window"])
        with self.assertRaises(ValueError):
            windows(obs, dict(peer, sent_ns=peer["sent_ns"] - 1))
        with self.assertRaises(ValueError):
            windows(dict(obs, merged=True), peer)

    def test_seed_units_and_order(self):
        cfg = Path(__file__).resolve().parents[1] / "configs"
        self.assertEqual(design(cfg), read(cfg / "neighbor.json"))
        self.assertEqual(ORDERS.count("CF"), ORDERS.count("FC"))
        inputs = [
            dict(seed=seed, doc=doc, **dict.fromkeys(FIELDS, i + 1))
            for i, seed in enumerate(SEEDS)
            for doc in documents(seed)[-N:]
        ]
        with self.assertRaises(ValueError):
            compare(inputs[:-1])
        _, effects = compare(inputs)
        self.assertEqual(effects[FIELDS[0]]["estimate"], 3.5)
        self.assertEqual(effects[FIELDS[0]]["positive_seeds"], 6)

    def test_pause_numbers_follow_preceding_token(self):
        v = [1] * 39 + [103, 100, 101, 101] + [1] * 37
        before, after, *_ = pauses({"test": {"C": v, "F": v}})
        self.assertEqual(before["gaps_over_100ms"], "47")
        self.assertEqual(after["over_100ms"], 2)
        self.assertEqual(after["max_gap"], 49)
        self.assertEqual(after["second_gap"], 50)
        self.assertEqual(after["gaps_over_100ms"], "49 50")
        with self.assertRaises(ValueError):
            pauses({"test": {"C": v[:-1], "F": v}})
