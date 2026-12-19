import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import digest, dump
from profiling.explain import describe, find_request


class ExplainTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        groups = [dict(id=name) for name in ["disk", "disk-memory", "F-18791", "A-18791"]]
        dump(self.base / "manifest.json", dict(groups=groups))
        self.row = dict(
            id="r",
            key="qa-18791-3",
            doc="doc",
            prompt_sha256="hash",
            output_ids=[1],
            prompt_n=1056,
            output_n=1,
            ttft_ms=1,
            tpot_ms=None,
            ok=True,
            first_ns=10**6,
            sent_ns=0,
            engine=dict(local_cache_hit=272, external_kv_transfer=752, local_compute=32),
        )
        for g in groups:
            d = self.base / g["id"]
            d.mkdir()
            file = d / "samples.jsonl"
            file.write_text(json.dumps(self.row) + "\n")
            dump(d / "complete.json", dict(hashes={file.name: digest(file)}))

    def test_label_matching(self):
        self.assertEqual(list(find_request(self.base, "doc", ["disk"])), ["disk"])
        self.assertEqual(list(find_request(self.base, "qa-18791-3", ["F"])), ["F-18791"])
        with self.assertRaises(ValueError):
            find_request(self.base, "qa-18791")
        v = find_request(self.base, "r")
        self.assertIn("APC 272 + 外部新增 752", describe(v))
        v["A-18791"]["output_ids"] = [2]
        with self.assertRaises(ValueError):
            describe(v)

    def test_bad_timing_or_count(self):
        with self.assertRaises(ValueError):
            describe(dict(sample=dict(self.row, prompt_n=2)))
        with self.assertRaises(ValueError):
            describe(dict(sample=dict(self.row, first_ns=0)))

    def test_digest_mismatch(self):
        (self.base / "disk" / "samples.jsonl").write_text("changed")
        with self.assertRaises(ValueError):
            find_request(self.base, "r")
