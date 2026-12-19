import unittest

from profiling.prefetch import MIB, counts, overlaps, reads


def trial(key, doc, start, first, disk, *, transferred=False):
    return dict(
        key=key,
        id=key,
        doc=doc,
        sent_ns=start,
        first_ns=first,
        cached=4096,
        ttft_ms=(first - start) / 1e6,
        jobs=[
            dict(
                job=i,
                loaded_objects=d,
                submitted_bytes=14 * MIB * d,
                failed_objects=0,
                plans=[dict(searched=n, memory=0, full=n, disk=d)],
            )
            for i, (n, d) in enumerate(disk)
        ],
        transfers=[dict(direction="retrieve")] if transferred else [dict(direction="store")],
    )


class PrefetchTests(unittest.TestCase):
    def test_task_position_is_distinct_from_request_read(self):
        a = trial("a", "shared", 0, 7000, [(15, 15), (16, 1)], transferred=True)
        b = trial("b", "shared", 200, 6500, [(16, 2)])
        a["transfers"][0]["bytes"] = 224 * MIB
        for r in [a, b]:
            for job in r["jobs"]:
                job["plans"][0]["action"] = "full"
        bridges = []
        stats, _, _ = counts([a, b], 80, "C", "example", bridges=bridges)
        self.assertEqual(stats["bridge_jobs"], 2)
        self.assertEqual([r["order"] for r in bridges], [2, 1])
        self.assertEqual(bridges[0]["job_read_mib"], 14)
        self.assertEqual(bridges[0]["earlier_jobs_mib"], 210)
        self.assertEqual(bridges[0]["request_read_mib"], 224)
        self.assertEqual(bridges[0]["own_retrieve_mib"], 224)
        self.assertEqual(bridges[1]["own_retrieve_mib"], 0)
        self.assertEqual(bridges[1]["same_doc_ttft_overlap"], "a")

    def test_read_twice_and_distinguish_from_retrieve(self):
        a = trial("a", "same", 0, 6000, [(12, 12), (16, 4)])
        b = trial("b", "same", 1300, 5800, [(16, 16)], transferred=True)
        stats, details, examples = counts([a, b], 95, "C", "test")
        self.assertEqual(stats["offer_jobs"], 3)
        self.assertEqual(stats["read_requests"], 2)
        self.assertEqual(stats["bridge_jobs"], 1)
        self.assertEqual(stats["no_retrieve"], 1)
        self.assertEqual(stats["other_retrieve"], 1)
        self.assertEqual(stats["unmatched"], 224 * MIB)
        self.assertEqual(details[0]["peers_with_retrieve"], "b")
        self.assertEqual(examples, [[a, b]])

    def test_no_pairing_by_time_alone(self):
        one = trial("one", "shared", 0, 10, [(4, 4)])
        other = trial("other", "different", 0, 10, [], transferred=True)
        late = trial("late", "shared", 10, 18, [], transferred=True)
        self.assertFalse(overlaps(one, one))
        self.assertFalse(overlaps(one, other))
        self.assertFalse(overlaps(one, late))
        stats, details, _ = counts([one, other, late], 80, "C", "test")
        self.assertEqual(stats["paired"], 0)
        self.assertEqual(details[0]["peers_with_retrieve"], "")
        one["jobs"][0]["loaded_objects"] = 3
        with self.assertRaises(ValueError):
            reads(one)
