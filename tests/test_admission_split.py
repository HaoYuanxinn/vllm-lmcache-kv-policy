import unittest
from pathlib import Path

from profiling.evidence import raw
from profiling.admission_split import MS, covered, jobs, pool, split


class TestAdmissionSplit(unittest.TestCase):
    def setUp(self):
        self.key = "kv" + "a" * 24
        self.sample = dict(id=self.key, sent_ns=0, first_ns=161 * MS, jobs=[])
        self.first = dict(id=self.key, added_ns=10 * MS, start_ns=110 * MS, end_ns=111 * MS)
        self.events = []
        for k, a, b in [(1, 60, 104), (2, 72, 130), (3, 88, None)]:
            self.sample["jobs"].append(
                dict(job=k, lookup_ms=b - a if b else None, loaded_objects=1 if k == 1 else None)
            )
            self.events.append(
                dict(kind="submit", req=self.key, job=k, ns=a * MS + 10, start_ns=a * MS)
            )
            if b:
                self.events.append(dict(kind="result", req=self.key, job=k, ns=b * MS))

    def test_merged_job_window_and_no_submit(self):
        self.assertEqual(covered(1, 10, [(1, 2), (7, 9), (5, 8), (6, 7), (-2, 0)]), 5)
        m = split(self.sample, self.first, jobs(self.events))
        self.assertEqual((m["before_submit"], m["prefetch"], m["remaining"]), (50 * MS, 50 * MS, 0))
        self.assertEqual(m["unclosed"], 1)
        z = split(dict(self.sample, jobs=[]), self.first, {})
        self.assertEqual(z["without_job"], 100 * MS)
        result = pool([m, z])
        self.assertEqual(result["ttft_mean_ms"], 161)
        self.assertEqual(result["early_fraction"], 0.75)
        self.assertEqual(result["before_submit_loaded_ms"], 50)
        self.assertEqual(result["submitted"], 1)
        self.assertEqual(result["with_load"], 1)

    def test_join_guard(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            jobs(self.events + self.events[:1])
        with self.assertRaisesRegex(ValueError, "without a submit"):
            jobs(self.events[1:])
        a = jobs(self.events)
        a[2] = ("different", 12, 20)
        with self.assertRaisesRegex(ValueError, "Different MP"):
            split(self.sample, self.first, a)

    def test_job_clocks_in_real_public_pilot_if_available(self):
        paths = list(Path("results/refinement/live").glob("*-public-pilot/raw/*/*-pilot-C"))
        if not paths:
            self.skipTest("Raw public pilot not installed")
        for folder in paths:
            tasks = jobs(raw(folder, "mp.jsonl"))
            for s in raw(folder, "samples.jsonl"):
                # Check only the MP join using the entire possible envelope.
                # No first-schedule timestamp was collected in the pilot.
                envelope = dict(
                    id=s["id"], added_ns=s["sent_ns"], start_ns=s["first_ns"], end_ns=s["first_ns"]
                )
                row = split(s, envelope, tasks)
                self.assertLessEqual(row["prefetch"], row["ttft"])
                self.assertEqual(row["loaded"], sum(r["loaded_objects"] or 0 for r in s["jobs"]))
