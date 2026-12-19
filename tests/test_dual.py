import unittest

from benchmark.dual import confirm
from benchmark.prompts import KV_BYTES
from profiling.dual import check_request, compare_episode, retrieve_windows, transfer_overlap
from profiling.evidence import request_id


class ShareTests(unittest.TestCase):
    def test_distinguish_client_and_server_overlap(self):
        pair = [dict(read=[dict(key="a"), dict(key="b")]), dict(read=[dict(key="c")])]
        self.assertEqual(transfer_overlap(pair, {"a": (0, 2), "b": (1, 3), "c": (1, 4)}), 2000)
        self.assertEqual(transfer_overlap(pair, {"a": (0, 2), "b": (1, 3), "c": (3, 4)}), 0)
        start = dict(event="MP_RETRIEVE_START", meta=dict(transfer_key="a"), ts=2)
        end = dict(start, event="MP_RETRIEVE_END", ts=4)
        self.assertEqual(retrieve_windows([start, end]), {"a": (2, 4)})
        for bad in [[end], [end, start, end], [start, dict(end, ts=1)]]:
            with self.assertRaises(ValueError):
                retrieve_windows(bad)

    def test_require_shared_ttft_interval(self):
        a = dict(source=0, rep=0, sent_ns=1, first_ns=15, ttft_ms=14e-6, single_ms=10e-6)
        b = dict(a, source=1, sent_ns=9, first_ns=23)
        s = compare_episode([a, b])
        self.assertAlmostEqual(s["ttft_overlap_ms"], 6e-6)
        self.assertAlmostEqual(s["delta_ms"], 4e-6)
        with self.assertRaises(ValueError):
            compare_episode([a, dict(b, sent_ns=15)])
        with self.assertRaises(ValueError):
            compare_episode([a, a])

    def test_different_namespace_requires_no_reuse(self):
        rid = request_id("case", "isolated")
        r = dict(
            id=rid,
            doc="case",
            role="isolated",
            response_id="cmpl-" + rid,
            cohort="lab-B",
            prompt_n=1056,
            output_n=32,
            output_ids=[2] * 32,
            ok=True,
            sent_ns=0,
            first_ns=10**6,
            end_ns=10**8,
            ttft_ms=1,
            engine=dict(local_cache_hit=0, external_kv_transfer=0, local_compute=1056),
        )
        check_request(r, "case", "isolated", "lab-B", 1024, 0)
        with self.assertRaises(ValueError):
            check_request(r, "case", "isolated", "lab-A", 1024, 0)
        r["engine"].update(external_kv_transfer=1024, local_compute=32)
        with self.assertRaises(ValueError):
            check_request(r, "case", "isolated", "lab-B", 1024, 0)

    def test_device_and_engine_proof(self):
        row = dict(
            writer="a",
            id="b",
            shared=256,
            source=0,
            dest=1,
            doc="example",
            check="reuse",
            isolated="c",
        )
        jobs = {"b": [{"l1": 1}]}
        transfers = {
            "a": [dict(direction="store", device="cuda:0", engine_id=1, bytes=256 * KV_BYTES)],
            "b": [dict(direction="retrieve", device="cuda:1", engine_id=2, bytes=256 * KV_BYTES)],
        }
        confirm(row, jobs, transfers)
        with self.assertRaises(ValueError):
            confirm(row, jobs, dict(transfers, c=transfers["b"]))
        transfers["b"][0]["engine_id"] = 1
        with self.assertRaises(ValueError):
            confirm(row, jobs, transfers)
        transfers["b"][0].update(engine_id=2, device="cuda:0")
        with self.assertRaises(ValueError):
            confirm(row, jobs, transfers)
