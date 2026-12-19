import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import digest, dump, read, spec_id
from profiling.timeline import all_receipts, receipts, summarize, timepoint


def sample(group, start, stop, n):
    return dict(
        job="smoke",
        group=group,
        start=timepoint(start),
        stop=timepoint(stop),
        n=n,
        attempt="a",
        source="v1",
        path=f"smoke/{group}",
    )


class TimelineTests(unittest.TestCase):
    def test_only_new_complete_receipts_extend_original_history(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            data = Path(temp)
            folder = data / "refinement/live/new-chat"
            raw = folder / "raw"
            job = raw / "new-chat"
            group = job / "test1"
            group.mkdir(parents=True)
            item = dict(id="test1", samples=11)
            start = group / "spec.json"
            end = group / "complete.json"
            dump(job / "manifest.json", dict(groups=[item]))
            dump(
                start, dict(code="build", item=item, signature="x", started="2026-12-17T22:35:01Z")
            )
            dump(end, dict(attempt="attempt-10", signature="x", completed="2026-12-17T22:45:11Z"))
            dump(
                raw / "SHA256.json",
                {p.relative_to(raw).as_posix(): digest(p) for p in job.rglob("*.json")},
            )
            dump(
                folder / "receipt.json",
                dict(job=job.name, samples=11, receipts=spec_id({"test1": digest(end)})),
            )
            self.assertFalse(list(all_receipts(data)))
            stamp = folder / "verified.json"
            dump(
                stamp,
                dict(
                    job=job.name,
                    samples=11,
                    groups=1,
                    code="build",
                    receipt=digest(folder / "receipt.json"),
                    evidence=digest(raw / "SHA256.json"),
                ),
            )
            self.assertFalse(list(receipts(data)))
            rows, jobs = summarize(all_receipts(data))
            self.assertEqual(rows[0]["path"], group.relative_to(data).as_posix())
            self.assertEqual(jobs[0]["deployment_s"], 610)
            dump(stamp, dict(read(stamp), samples=22))
            with self.assertRaisesRegex(ValueError, "totals"):
                list(all_receipts(data))
            dump(end, dict(read(end), completed="2026-12-17T22:45:12Z"))
            with self.assertRaisesRegex(ValueError, "evidence"):
                list(all_receipts(data))

    def test_midnight_and_unobserved_gaps(self):
        first = sample("B", "2026-12-13T15:58:00Z", "2026-12-13T16:03:01Z", 3)
        last = sample("A", "2026-12-14T00:08:01+08:00", "2026-12-14T00:09:00+08:00", 7)
        rows, jobs = summarize([last, first])
        self.assertIsNone(rows[0]["gap_before_s"])
        self.assertEqual(rows[0]["stop_cst"], "2026-12-14T00:03:01+08:00")
        self.assertEqual(rows[1]["gap_before_s"], 300)
        self.assertEqual(rows[1]["cumulative"], 10)
        self.assertEqual(jobs[0]["deployment_s"], 360)

    def test_overlapping_deployments_or_unknown_timezone(self):
        a = sample("A", "2026-12-13T12:00Z", "2026-12-13T12:03Z", 5)
        b = sample("B", "2026-12-13T12:02Z", "2026-12-13T12:07Z", 3)
        with self.assertRaises(ValueError):
            summarize([a, b])
        with self.assertRaises(ValueError):
            timepoint("2026-12-13T12:03")
