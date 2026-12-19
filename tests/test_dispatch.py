import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident

from benchmark.progress import ProgressRecorder
from ops.batch import read
from profiling.dispatch import cadence, check_spans, design, workload


class DispatchTests(unittest.TestCase):
    def test_progress_is_ordered_and_drained(self):
        caller = get_ident()
        for mode in ("inline", "worker"):
            checks = []
            began, release = Event(), Event()

            def write(phase, done, wait=release, started=began, audit=checks, kind=mode):
                started.set()
                if kind == "worker" and not wait.wait(3):
                    raise ValueError("Cannot release writer")
                audit.append((get_ident(), phase, done))

            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "spans.json"
                with ProgressRecorder(mode) as recorder:
                    recorder.submit(write, 25)
                    self.assertTrue(began.wait(2))
                    if mode == "worker":
                        self.assertEqual(checks, [])
                    recorder.submit(write, 50)
                    release.set()
                    with self.assertRaises(ValueError):
                        recorder.save(path, 50)
                self.assertEqual([r[1:] for r in checks], [("timed", 25), ("timed", 50)])
                self.assertEqual(len({s[0] for s in checks}), 1)
                self.assertEqual(checks[0][0] == caller, mode == "inline")
                recorder.save(path, 50)
                self.assertEqual([r["completed"] for r in read(path)["spans"]], [25, 50])
                with self.assertRaises(RuntimeError):
                    recorder.submit(write, 75)

    def test_progress_exception_propagates(self):
        def failure(*_):
            raise OSError("write error")

        for mode in ("inline", "worker"):
            with self.assertRaisesRegex(OSError, "write error"), ProgressRecorder(mode) as trace:
                trace.submit(failure, 25)
        with self.assertRaises(ValueError):
            ProgressRecorder("lost")

    def test_checkpoints_use_completion_rank(self):
        rows = [
            dict(sent_ns=10 * i + 1, end_ns=10 * i + 5, scheduled_ns=10 * i, late_ms=0)
            for i in range(26)
        ]
        rows[-1].update(late_ms=260, scheduled_ns=248)
        summary = cadence(list(reversed(rows)))
        self.assertEqual(summary["lag_over_50_ms_after_multiple"], 1)
        timing = dict(
            mode="worker", spans=[dict(completed=25, submitted_ns=246, start_ns=247, end_ns=254)]
        )
        window = dict(first_ns=0, drained_ns=260)
        points, checks = check_spans(rows, window, timing, "worker")
        self.assertEqual(points[0]["due"], 1)
        self.assertEqual(checks["sends_during_updates"], 1)
        self.assertEqual(checks["lag_over_50_ms_due_within"], 1)
        timing["mode"] = "inline"
        with self.assertRaisesRegex(ValueError, "inside"):
            check_spans(rows, window, timing, "inline")
        timing["spans"][0]["end_ns"] = 250
        self.assertEqual(check_spans(rows, window, timing, "inline")[1]["sends_during_updates"], 0)
        timing["spans"][0]["submitted_ns"] = 240
        with self.assertRaisesRegex(ValueError, "Impossible"):
            check_spans(rows, window, timing, "inline")
        timing["spans"][0]["completed"] = 24
        with self.assertRaisesRegex(ValueError, "25 completions"):
            check_spans(rows, window, timing, "inline")

    def test_only_writer_configuration_changes(self):
        cfg = Path("configs")
        d = design(cfg)
        self.assertEqual(d, read(cfg / "dispatch-protocol.json"))
        run = workload(cfg, d)
        self.assertEqual(run, read(cfg / "dispatch.json"))
        old = read(cfg / "main80.json")
        self.assertEqual(run["groups"][0]["id"], "inline-C-18791")
        followup = run["groups"][1:]
        self.assertEqual(len(followup), 9)
        selected = [s for s in old["groups"] if s["id"][0] in "CFG"]
        for a, b in zip(followup, selected, strict=True):
            self.assertEqual(a["argv"][-2:], ["--progress-mode", "worker"])
            self.assertEqual(dict(a, argv=a["argv"][:-2]), b)
