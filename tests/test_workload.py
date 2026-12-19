import unittest

from benchmark.prompts import Corpus, prefix_length
from benchmark.workload import POOL, offsets, prepare, workload


class WorkloadTests(unittest.TestCase):
    def test_distributions_and_shift(self):
        warm, timed = workload(6227, 1000)
        self.assertEqual(len(warm), POOL)
        self.assertEqual(sum(q.blocks for q in warm), 864)
        self.assertEqual(len(set(q.rid for q in warm + timed)), POOL + 1000)
        hot = [{q.doc for q in timed if q.kind == "hot" and q.phase == p} for p in range(2)]
        self.assertEqual([len(h) for h in hot], [8, 8])
        self.assertFalse(hot[0] & hot[1])
        self.assertTrue(all(q.doc not in hot[q.phase] for q in timed if q.kind == "tail"))
        new = [q.doc for q in timed if q.kind == "new"]
        self.assertEqual(len(new), len(set(new)))
        self.assertFalse(set(new) & {q.doc for q in warm})
        self.assertEqual(set(q.output for q in timed), {32, 128})
        self.assertEqual(workload(6227, 1000), (warm, timed))

    def test_arrivals(self):
        ns = offsets(197, 1000, 2.0)
        self.assertEqual(ns[0], 0)
        self.assertEqual(ns[-1], 499_500_000_000)
        self.assertTrue(all(x < y for x, y in zip(ns, ns[1:], strict=False)))
        self.assertEqual(ns, offsets(197, 1000, 2.0))
        self.assertNotEqual(ns, offsets(198, 1000, 2.0))
        with self.assertRaises(ValueError):
            offsets(197, 1000, 0.0)

    def test_tokens_fixed(self):
        a, b = prepare(Corpus(lambda s: list(map(ord, s))), 4155, 32, 2.0)
        ref = {w.query.doc: w.ids for w in a}
        for p in b:
            self.assertIsNotNone(p.offset_ns)
            if p.query.kind == "new":
                continue
            shared = prefix_length(p.ids, ref[p.query.doc])
            self.assertTrue(p.query.shared <= shared < p.query.shared + 16)
            self.assertEqual(p.spec()["id"], p.query.rid)
