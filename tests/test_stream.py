import json
import unittest

from benchmark.prompts import CHUNK, KV_BYTES, Corpus, paired_cases, prefix_length
from benchmark.stream import Stream


class PromptTests(unittest.TestCase):
    def test_exact_boundaries(self):
        corpus = Corpus(lambda text: list(map(ord, text)))
        for n in (CHUNK - 1, CHUNK, CHUNK + 1, 4096, 8192):
            pair = corpus.pair("trial", n)
            self.assertEqual((len(pair.a), len(pair.b)), (n + 32, n + 32))
            self.assertEqual(prefix_length(pair.a, pair.b), n)
        self.assertEqual(KV_BYTES * CHUNK, 14 * 1024**2)
        self.assertEqual(prefix_length([5, 4], [5, 4, 3]), 2)
        self.assertEqual(prefix_length([2, 4], [5, 4]), 0)

    def test_paired(self):
        cases = paired_cases(3)
        self.assertEqual(cases, paired_cases(3))
        self.assertNotEqual(cases, paired_cases(4))
        self.assertEqual(len({k for k, n in cases}), 40)
        for n in (256, 1024, 4096, 8192):
            self.assertEqual(sum(length == n for _, length in cases), 10)


class StreamingTests(unittest.TestCase):
    def feed(self, s, ns, ids, **extra):
        chunk = {"id": "e", "choices": [dict(token_ids=ids, **extra)]}
        s.feed("data: " + json.dumps(chunk), ns)

    def close(self, s, n):
        chunk = {
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": n,
                "prompt_tokens_details": {"cached_tokens": 1},
            },
            "choices": [],
        }
        s.feed("data: " + json.dumps(chunk), 9_000_000)
        s.feed("data: [DONE]", 9_500_000)
        return s.finish(1_000_000, 10_000_000)

    def test_ignore_empty(self):
        s = Stream([1, 2], 1)
        s.feed(": heartbeat", 1_100_000)
        self.feed(s, 1_200_000, [], prompt_token_ids=[1, 2])
        self.feed(s, 4_500_000, [0], finish_reason="length")
        out = self.close(s, 1)
        self.assertEqual(out["ttft_ms"], 3.5)
        self.assertIsNone(out["tpot_ms"])
        self.assertEqual(out["cached"], 1)
        self.assertEqual(out["output_ids"], [0])

    def test_intervals(self):
        s = Stream([1, 2], 3)
        self.feed(s, 2_000_000, [4])
        self.feed(s, 4_000_000, [5])
        self.feed(s, 8_000_000, [6], finish_reason="length")
        out = self.close(s, 3)
        self.assertEqual(out["tpot_ms"], 3)
        self.assertEqual(out["itl_ms"], [2, 4])
        s = Stream([1, 2], 3)
        self.feed(s, 2_000_000, [4])
        self.feed(s, 8_000_000, [5, 6], finish_reason="length")
        self.assertIsNone(self.close(s, 3)["itl_ms"])

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            Stream([1], 1).finish(0, 10)
        with self.assertRaises(RuntimeError):
            Stream([1], 1).feed('data: {"error":"timeout"}', 4)
        with self.assertRaises(ValueError):
            self.feed(Stream([1], 1), 2, [7], prompt_token_ids=[2])
        with self.assertRaises(ValueError):
            s = Stream([1, 2], 2)
            self.feed(s, 2_000_000, [5], finish_reason="stop")
            self.close(s, 1)
        with self.assertRaises(ValueError):
            s = Stream([1, 2], 1)
            self.feed(s, 2_000_000, [5])
            self.close(s, 1)
