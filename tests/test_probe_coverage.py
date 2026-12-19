"""Validate coverage, paired target estimates and equal weighting of observer slots."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.decode_probe import reconstruct
from ops.batch import dump, read
from profiling.evidence import read_jsonl
from profiling.probe_report import aggregate, evaluate, paired
from tests.test_probe_report import CFG, MS, commit, fake_run, write_rows


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ProbeCoverageTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(td.cleanup)
        self.job = Path(td.name) / "smoke"
        self.out = Path(td.name) / "report"
        fake_run(self.job)
        self.c, self.d = [next(self.job.glob(f"{arm}-*/attempt-1")) for arm in "CD"]

    def arms(self, observers):
        return [
            next(r for r in read_jsonl(p / "samples.jsonl") if r["observers"] == observers)
            for p in (self.c, self.d)
        ]

    def test_late_target_survives_in_all_pair_ttft_and_stream_detail(self):
        target = self.arms(4)[0]
        raw = read_jsonl(self.c / "requests.jsonl")
        late = next(r for r in raw if r["id"] == target["id"])
        first = late["sent_ns"] + 2500 * MS
        late.update(ttft_ms=2500.0, first_ns=first, last_ns=first, end_ns=first + 1)
        write_rows(self.c / "requests.jsonl", raw)
        samples = reconstruct(self.c)
        write_rows(self.c / "samples.jsonl", samples)
        result = read(self.c / "result.json")
        result["usable"] = sum(r["usable"] for r in samples)
        dump(self.c / "result.json", result)
        commit(self.c, read(self.c / "spec.json")["signature"])

        summary = evaluate(self.job, CFG, self.out)
        self.assertEqual(summary["paired_trials"], 6)
        self.assertEqual(summary["excluded_pairs"], 1)
        self.assertEqual(summary["exclusion_rate"], 1 / 6)
        self.assertEqual(summary["observer_trials"], 4)
        self.assertEqual(summary["excluded_observer_trials"], 1)
        self.assertEqual(summary["observer_exclusion_rate"], 1 / 4)
        self.assertEqual(summary["paired_streams"], 10)
        pairs = table(self.out / "paired.csv")
        self.assertEqual(len(pairs), 6)
        streams = table(self.out / "paired_observers.csv")
        self.assertEqual(len(streams), 10)
        self.assertFalse(any("ttft" in k for k in streams[0]))
        dropped = [r for r in streams if r["pair_usable"] == "False"]
        self.assertEqual([r["observer"] for r in dropped], ["0", "1", "2", "3"])
        for row in dropped:
            self.assertEqual(row["doc"], target["doc"])
            self.assertEqual(row["C_inside_window"], "False")
            self.assertEqual(row["D_inside_window"], "True")
            self.assertEqual(row["D_minus_C_peak_change_ms"], "")

        for filename in ("per_seed.csv", "grid.csv"):
            rows = table(self.out / filename)
            [bad] = [r for r in rows if int(r["excluded"])]
            self.assertEqual(float(bad["exclusion_rate"]), 1)
            self.assertEqual(float(bad["C_all_ttft_ms"]), 2500)
            self.assertEqual(float(bad["D_all_ttft_ms"]), 120)
            self.assertEqual(float(bad["D_minus_C_all_ttft_ms"]), -2380)
            self.assertEqual(bad["D_minus_C_ttft_ms"], "")
            self.assertEqual(bad["D_minus_C_per_stream_peak_change_ms"], "")
            for r in rows:
                if not int(r["observers"]):
                    self.assertEqual(r["C_per_stream_post_peak_ms"], "")
                    self.assertEqual(float(r["D_minus_C_all_ttft_ms"]), -180)
                elif not int(r["excluded"]):
                    self.assertEqual(float(r["D_minus_C_per_stream_post_over_100ms"]), 1)
                    self.assertEqual(float(r["D_minus_C_post_over_100ms"]), int(r["observers"]))

    def test_stream_differences_pair_same_slot_before_trial_mean(self):
        c, d = self.arms(4)
        c["probes"][0]["peak_change_ms"] = 100
        slots = []
        row = paired(c, d, observer_pairs=slots)
        self.assertEqual([r["D_minus_C_peak_change_ms"] for r in slots], [-20, 81, 82, 83])
        self.assertEqual(row["D_minus_C_peak_change_ms"], -17)
        self.assertEqual(row["D_minus_C_per_stream_peak_change_ms"], 56.5)
        self.assertEqual(row["D_minus_C_per_stream_total_change_ms"], 81.5)
        d["probes"].reverse()
        with self.assertRaisesRegex(ValueError, "Observer IDs"):
            paired(c, d)

    def test_pair_deltas_then_seed_medians_even_when_one_seed_loses_all_windows(self):
        c, d = self.arms(1)
        pairs = []
        for i, (a, b) in enumerate(((100, 200), (200, 1000), (500, 505), (900, 100))):
            meta = dict(seed=int(i == 3), rep=i, doc=f"doc-{i}")
            pairs.append(
                paired(dict(c, **meta, ttft_ms=a, usable=i != 3), dict(d, **meta, ttft_ms=b))
            )
        seeds, [cell] = aggregate(pairs)
        self.assertEqual([s["D_minus_C_all_ttft_ms"] for s in seeds], [100, -800])
        self.assertEqual(cell["C_all_ttft_ms"], 550)
        self.assertEqual(cell["D_all_ttft_ms"], 302.5)
        self.assertEqual(cell["D_minus_C_all_ttft_ms"], -350)
        self.assertIsNone(cell["D_minus_C_ttft_ms"])
        self.assertIsNone(cell["D_minus_C_per_stream_peak_change_ms"])
        self.assertEqual(cell["excluded"], 1)
        self.assertEqual(cell["exclusion_rate"], 0.25)
