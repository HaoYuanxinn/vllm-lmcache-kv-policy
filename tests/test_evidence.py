import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.prompts import KV_BYTES
from profiling.evidence import parse_metrics, path_check, request_id, trace_by_request


class EvidenceTests(unittest.TestCase):
    def test_counter_parsing(self):
        block = """
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 3.2e1
vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 0.0
vllm:prompt_tokens_by_source_total{engine="0",source="external_kv_transfer"} 256
vllm:request_prefill_time_seconds_sum{engine="0"} 0.58
"""
        parsed = parse_metrics(block)
        self.assertEqual(parsed["external_kv_transfer"], 256)
        self.assertEqual(parsed["local_compute"], 32)
        self.assertEqual(parsed["request_prefill_time_seconds_sum"], 0.58)
        with self.assertRaises(ValueError):
            parse_metrics("vllm:prefix_cache_hits_total 10")

    def test_join_out_of_order(self):
        rid = request_id("d", "target")
        ext = "cmpl-" + rid + "-0-z01"
        rows = [
            {"kind": "plan", "job": 7, "action": "full", "ns": 5},
            {"kind": "load", "job": 7, "start_ns": 7, "submitted_bytes": KV_BYTES * 256},
            {"kind": "submit", "job": 7, "req": ext, "objects": 3, "start_ns": 3},
            {
                "kind": "result",
                "job": 7,
                "req": ext,
                "ns": 13,
                "cells": 3,
                "l1_cells": 2,
                "l2_cells": 1,
            },
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mp.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            data = trace_by_request(path)
            self.assertEqual(data[rid][0]["l2"], 1)
            self.assertEqual(data[rid][0]["submitted_bytes"], KV_BYTES * 256)
            path.write_text(json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                trace_by_request(path)

    def test_disk_requires_both_sources(self):
        row = {
            "id": "a",
            "cached": 256,
            "shared": 256,
            "prompt_n": 288,
            "engine": {"local_compute": 32, "local_cache_hit": 0, "external_kv_transfer": 256},
            "jobs": [{"l2": 1, "failed_objects": 0, "submitted_bytes": KV_BYTES * 256}],
            "block": {"read_bytes": KV_BYTES * 256},
        }
        self.assertEqual(path_check(row, "disk"), "disk")
        for changed in [
            dict(row, jobs=[]),
            dict(row, block={"read_bytes": 0}),
            dict(row, cached=0),
        ]:
            with self.assertRaises(ValueError):
                path_check(changed, "disk")

    def test_empty_handles_do_not_join_unrelated_requests(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            rows = [
                dict(kind="result", job=-1, req=request_id(i), cells=0, l1_cells=0, l2_cells=0)
                for i in range(3)
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(trace_by_request(path), {})
            path.write_text(json.dumps(dict(rows[0], cells=1)))
            with self.assertRaises(ValueError):
                trace_by_request(path)
