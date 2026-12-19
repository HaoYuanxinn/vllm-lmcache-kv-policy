import unittest

from benchmark.edges import (
    abort_count,
    abort_evidence,
    cancellation_stats,
    concurrent_prompts,
    expected,
)
from benchmark.prompts import Corpus, prefix_length
from profiling.edgecheck import verify_cancel, verify_parallel
from profiling.evidence import request_id


class EdgesTests(unittest.TestCase):
    def test_unique_question_prefixes(self):
        corpus = Corpus(lambda s: list(map(ord, s)))
        first, others = concurrent_prompts(corpus, "group", 4096)
        inputs = [first, *others]
        self.assertEqual(len(inputs), 5)
        for i, prompt in enumerate(inputs):
            for earlier in inputs[:i]:
                self.assertEqual(prefix_length(earlier, prompt), 4096)
        with self.assertRaises(ValueError):
            corpus.pair("group", 4096, 4)

    def test_apc(self):
        self.assertEqual(expected(255, 0, False), (0, 0, 287))
        self.assertEqual(expected(257, 0, False), (0, 256, 33))
        self.assertEqual(expected(1024, 272, False), (272, 752, 32))
        self.assertEqual(expected(1024, 272, True), (272, 0, 784))
        with self.assertRaises(ValueError):
            expected(128, 256, True)

    def test_abort(self):
        text = (
            'vllm:request_success_total{engine="0",finished_reason="abort",model_name="q"} 2.0\n'
            'vllm:request_success_total{engine="0",finished_reason="length",model_name="q"} 7.0\n'
        )
        self.assertEqual(abort_count(text), 2)
        self.assertEqual(
            cancellation_stats(text + 'vllm:generation_tokens_total{engine="0"} 23.0\n'), (2, 23)
        )
        with self.assertRaises(ValueError):
            cancellation_stats(text)
        with self.assertRaises(ValueError):
            abort_count("")

    def test_cancel_id_and_event(self):
        text = "Request cmpl-kv123-0 started.\nAborted request(s) cmpl-kv1234-0.\n"
        self.assertEqual(abort_evidence(text, "kv123"), [])
        entry = "INFO Aborted request(s) cmpl-kv123-0-7a08."
        self.assertEqual(abort_evidence(text + entry, "kv123"), [entry])
        entry = "INFO Request cmpl-kv123-0 aborted."
        self.assertEqual(abort_evidence(text + entry, "kv123"), [entry])

    def test_cancellation_requires_recovery_and_drain(self):
        rid = request_id("a", "cancel")
        record = dict(
            id=rid,
            doc="a",
            tokens_received=1,
            prefix=[0],
            generated_delta=2,
            server_events=[f"Request cmpl-{rid}-0 aborted."],
            abort_before=0,
            abort_after=0,
            post=dict(
                read_locked_count=0, write_locked_count=0, temporary_count=0, staging_bytes=0
            ),
        )
        retry = dict(doc="a", cancellation=rid, output_ids=list(range(32)))
        verify_cancel(record, retry, False)
        for change in (
            dict(post={}),
            dict(post=dict(record["post"], temporary_count=1)),
            dict(generated_delta=256),
            dict(prefix=[1]),
            dict(server_events=[]),
        ):
            with self.assertRaises(ValueError):
                verify_cancel({**record, **change}, retry, False)

    def test_shared_prompts_need_overlap_and_serial_agreement(self):
        rows = [
            dict(
                id=str(i),
                prompt_sha256=str(i),
                prompt_n=16,
                sent_ns=i,
                end_ns=10,
                serial_identical=True,
                reference="r" + str(i),
                output_ids=[i],
            )
            for i in range(4)
        ]
        serial = {r["reference"]: dict(r, sent_ns=20) for r in rows}
        counters = dict(local_compute=16, external_kv_transfer=48, local_cache_hit=0)
        self.assertEqual(verify_parallel(rows, serial, counters), 7 / 1e6)
        rows[0]["end_ns"] = 3
        with self.assertRaises(ValueError):
            verify_parallel(rows, serial, counters)
        rows[0]["end_ns"] = 10
        serial["r1"]["output_ids"] = [2]
        with self.assertRaises(ValueError):
            verify_parallel(rows, serial, counters)
