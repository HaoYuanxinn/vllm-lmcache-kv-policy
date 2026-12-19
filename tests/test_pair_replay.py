import unittest

from benchmark.gaps import Layout
from benchmark.prompts import KV_BYTES, Pair, ids_digest
from profiling.evidence import request_id
from profiling.pair_replay import gap, validate_input


class PairedInputTests(unittest.TestCase):
    def setUp(self):
        p = Pair("sample", [1] * 256 + [2] * 32, [1] * 256 + [3] * 32, 256)
        self.p = p
        self.cfg = dict(tier="tiered", mode="full")
        self.a = dict(
            doc=p.doc,
            role="prime",
            id=request_id(p.doc, "prime"),
            response_id="cmpl-" + request_id(p.doc, "prime"),
            skip=False,
            shared=256,
            prompt_n=len(p.a),
            prompt_sha256=ids_digest(p.a),
            output_n=1,
            output_ids=[10],
            ok=True,
            sent_ns=1,
            end_ns=10,
            first_ns=9,
            last_ns=9,
            itl_ms=[],
            merged=False,
            finish_reason="length",
            ttft_ms=8e-6,
            tpot_ms=None,
            scheduled_ns=None,
            late_ms=None,
            engine=dict(local_cache_hit=0, external_kv_transfer=0, local_compute=288),
            **self.cfg,
        )

    def test_client_input_hash_role_clock(self):
        validate_input(self.p, self.a, "prime", self.cfg)
        for edit in (
            dict(prompt_sha256=ids_digest(self.p.b)),
            dict(sent_ns=0),
            dict(shared=240),
            dict(skip=True),
            dict(role="target"),
            dict(output_ids=[]),
        ):
            with self.assertRaises(ValueError):
                validate_input(self.p, {**self.a, **edit}, "prime", self.cfg)

    def test_missing_store_or_wrong_eviction(self):
        layout = Layout(1, 0, 1)
        row = dict(layout=vars(layout), eviction=dict(ok=True, deleted=0, skipped=0))
        with self.assertRaisesRegex(ValueError, "eviction"):
            gap(row, self.a, layout, {}, {})
        row["eviction"]["deleted"] = 1
        with self.assertRaisesRegex(ValueError, "priming"):
            gap(row, self.a, layout, {}, {self.a["id"]: [dict(direction="store", bytes=KV_BYTES)]})
