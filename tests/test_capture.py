import asyncio
import io
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from profiling.capture import (
    OPTIONS,
    align,
    check_tools,
    diagnostic_sample,
    main,
    mark_times,
    record,
)


class LaunchTests(unittest.TestCase):
    def test_host_capture_requires_idle_gpu_but_no_profiler(self):
        argv = ["capture", "--out", "run", "--arm", "D", "--blocks", "4", "--host-only"]
        with patch.object(sys, "argv", argv), patch("sys.stdout", new_callable=io.StringIO) as f:
            main()
            plan = json.loads(f.getvalue())
            self.assertTrue(plan["steps"] and plan["host_only"])
            self.assertNotIn("profile", plan["command"])
            self.assertEqual(plan["command"][0], sys.executable)
        with patch("subprocess.run", return_value=SimpleNamespace(stdout="123")) as query:
            with self.assertRaisesRegex(RuntimeError, "GPU busy"):
                check_tools(None, 0)
            self.assertEqual(query.call_count, 1)

    def test_reconcile_competitor_against_measured_engine_sources(self):
        sample = dict(id="target", observers=1)
        target = dict(
            id="target", prompt_n=1056, engine=dict(local_compute=160, external_kv_transfer=1024)
        )
        with (
            patch("profiling.capture.decode_probe.reconstruct", return_value=[sample]),
            patch("profiling.capture.read_jsonl", return_value=[{}, dict(prompt_n=128), target]),
        ):
            self.assertEqual(diagnostic_sample(Path("."))["expected_local_tokens"], 32)
            target["engine"].update(local_compute=1184, external_kv_transfer=0)
            self.assertEqual(diagnostic_sample(Path("."))["expected_local_tokens"], 1056)
            target["engine"]["local_compute"] += 1
            with self.assertRaisesRegex(ValueError, "accounting"):
                diagnostic_sample(Path("."))

    def test_default_is_single_case_dry_run(self):
        argv = [
            "capture",
            "--arm",
            "D",
            "--blocks",
            "4",
            "--out",
            "private diagnostic",
            "--gpu",
            "1",
            "--budget",
            "512",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch("profiling.capture.launch") as run,
            patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            main()
            run.assert_not_called()
            plan = json.loads(output.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["design"]["blocks"], [4])
            self.assertEqual(plan["design"]["observers"], [1])
            self.assertEqual(plan["design"]["budget"], 512)
            self.assertEqual(plan["command"][-1], str(Path("private diagnostic").resolve()))
            self.assertIn("--capture-range=nvtx", plan["command"])
            argv.append("--run")
            main()
            run.assert_called_once_with(
                Path("private diagnostic").resolve(), plan["design"], 1, steps=False
            )

    def test_missing_tool_flag_and_gpu_conflict_fail_closed(self):
        options = " ".join(OPTIONS)
        for flags, active, expected in (
            ("", "", "Missing nsys"),
            (options, "4581", "GPU busy"),
            (options, "", None),
        ):
            with (
                patch.dict(sys.modules, nvtx=MagicMock()),
                patch(
                    "subprocess.run",
                    side_effect=[
                        SimpleNamespace(stdout=value) for value in ["example", flags, active]
                    ],
                ),
            ):
                if expected:
                    with self.assertRaisesRegex(RuntimeError, expected):
                        check_tools("nsys", 1)
                else:
                    self.assertEqual(check_tools("nsys", 1), "example")


class MarkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_task_anchors_and_capture_scope(self):
        nvtx = MagicMock()
        signaled = asyncio.Event()

        def mark(*, message, domain):
            self.assertEqual(domain, "kvlab")
            if message == "kvlab_clock_0001":
                signaled.set()

        nvtx.mark.side_effect = mark
        markers = await asyncio.wait_for(record(nvtx, signaled.wait), timeout=3)
        self.assertGreaterEqual(len(markers), 3)
        self.assertTrue(all(m["before_ns"] <= m["after_ns"] for m in markers))
        nvtx.annotate.return_value.__exit__.assert_called_once()


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE NVTX_EVENTS (start INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10000000,11000000), (80000000,82000000);
        """)
        self.marks = []
        for i in range(3):
            label = f"kvlab_clock_{i:04d}"
            stamp = 1_000_000 + i * 10_000_000
            t = 900_000_000_000 + stamp
            self.marks.append(dict(label=label, before_ns=t - 100, after_ns=t + 100))
            db.execute("INSERT INTO StringIds VALUES (?,?)", (i, label))
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?,?,?)",
                (stamp, label if i == 0 else None, i if i else None),
            )
        self.sample = dict(
            first_plan=dict(ns=900_007_000_000),
            sent_ns=900_006_000_000,
            trigger_ns=900_005_000_000,
            first_ns=900_016_000_000,
            usable=True,
            probes=[dict(status="observed", peak_end_ns=900_015_000_000, post_peak_ms=8.25)],
        )

    def test_observer_and_target_in_sqlite_nanoseconds(self):
        result = align(self.db, self.marks, self.sample)
        self.assertEqual(result["host_ns"]["post_peak_start"], 900_006_750_000)
        lo, hi = result["sqlite_ns"]["first_plan"]
        self.assertLess(lo, 7_000_000)
        self.assertGreater(hi, 7_000_000)
        self.assertEqual(result["overlapping_kernel_rows"], {"CUPTI_ACTIVITY_KIND_KERNEL": 1})
        self.assertEqual(
            result["post_peak_kernel_rows"]["CUPTI_ACTIVITY_KIND_KERNEL"],
            dict(possible=1, certain=1),
        )

    def test_peak_boundary_is_uncertain_and_an_earlier_kernel_is_excluded(self):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (6500000,6750000), (5200000,5300000)"
        )
        result = align(self.db, self.marks, self.sample)
        self.assertEqual(result["overlapping_kernel_rows"]["CUPTI_ACTIVITY_KIND_KERNEL"], 3)
        self.assertEqual(
            result["post_peak_kernel_rows"]["CUPTI_ACTIVITY_KIND_KERNEL"],
            dict(possible=2, certain=1),
        )

    def test_missing_kernel_records_and_merged_tokens_are_not_inferred(self):
        self.sample.update(probes=[dict(status="merged")], usable=False)
        self.db.execute("DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL")
        result = align(self.db, self.marks, self.sample)
        self.assertNotIn("post_peak_end", result["sqlite_ns"])
        self.assertFalse(result["overlapping_kernel_rows"])
        self.assertFalse(result["usable"])

    def test_drift_duplicate_drop_and_extrapolation_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "outside calibrated"):
            align(self.db, self.marks, dict(self.sample, first_ns=900_022_000_000))
        self.db.execute("UPDATE NVTX_EVENTS SET start=start+2500000 WHERE textId=1")
        with self.assertRaisesRegex(ValueError, "Unstable"):
            align(self.db, self.marks, self.sample)
        self.db.execute("INSERT INTO NVTX_EVENTS VALUES (8000000,NULL,1)")
        with self.assertRaisesRegex(ValueError, "Repeated"):
            mark_times(self.db)
        self.db.execute("DELETE FROM NVTX_EVENTS WHERE textId=1")
        with self.assertRaisesRegex(ValueError, "no drops"):
            align(self.db, self.marks, self.sample)
