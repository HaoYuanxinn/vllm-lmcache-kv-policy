import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops.batch import digest, dump, read
from ops.teardown import SHUTDOWN, collect, difference, review


class ExitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.d = self.base / "runs" / "run1"
        group = self.d / "pair"
        self.work = group / "attempt-1"
        self.work.mkdir(parents=True)
        dump(self.d / "manifest.json", dict(groups=[dict(id="pair")]))
        dump(self.d / "status.json", dict(state="complete"))
        (self.d / "runner.exit").write_text("0")
        dump(
            self.work / "pair.json",
            dict(pids={"mp": 100001111, "vllm": 100001112, "vllm1": 100001113}),
        )
        dump(
            group / "complete.json",
            dict(
                attempt=self.work.name,
                signature="stub",
                hashes={"pair.json": digest(self.work / "pair.json")},
            ),
        )
        # Mimic the exported flat directory for the offline check.
        (group / "pair.json").write_bytes((self.work / "pair.json").read_bytes())
        (self.work / "vllm.log").write_text(
            "do not forward arbitrary job content\nINFO: Application shutdown complete.\n"
            "UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown\n"
            "warnings.warn('resource_tracker: There appear to be %d '\n"
        )
        (self.work / "vllm1.log").write_text(SHUTDOWN)

    @patch("ops.teardown.idle_snapshot", return_value={})
    def test_confirm_attempt_and_restrict_to_shutdown_messages(self, _):
        data = collect(self.base, ["run1"])
        self.assertNotIn("arbitrary", str(data))
        check = review(self.base, data)
        self.assertEqual(check["engine_logs"], 2)
        self.assertEqual(check["warning_logs"], 1)
        self.assertEqual(check["warnings_after_shutdown"], 1)
        self.assertEqual(check["pid_entries_in_receipts"], 3)
        self.assertEqual(check["api_shutdown_complete"], 2)
        data["groups"][0]["pids"]["vllm"] = 10
        with self.assertRaisesRegex(ValueError, "differs"):
            review(self.base, data)

    @patch("ops.teardown.idle_snapshot", return_value={})
    def test_post_shutdown_log_is_the_collected_one(self, _):
        path = self.work.parent / "log-placement.json"
        dump(path, {"logs": {"vllm.log": {"sha256": digest(self.work / "vllm.log")}}})
        receipt = path.parent / "complete.json"
        meta = read(receipt)
        meta["hashes"][path.name] = digest(path)
        dump(receipt, meta)
        review(self.base, collect(self.base, ["run1"]))
        (self.work / "vllm.log").write_text("changed after stop")
        with self.assertRaisesRegex(ValueError, "measured placement"):
            review(self.base, collect(self.base, ["run1"]))

    def test_in_progress_and_invalid_jobs_rejected(self):
        dump(self.d / "status.json", dict(state="running"))
        for jobs in (["run1"], ["../run1"], [], ["run1", "run1"]):
            with self.assertRaises(ValueError):
                collect(self.base, jobs)

    def test_second_snapshot_requires_same_logs_and_later_clock(self):
        def snapshot(sec, user, remaining):
            return dict(
                groups=[dict(logs={"vllm": "same"}, pids_still_present=[])],
                system=dict(
                    login=dict(boot_epoch_s=1, user_created_mono_us=user),
                    checked=f"2026-12-14T10:00:{sec:02d}+00:00",
                    named_semaphores=0,
                    shm_used_bytes=remaining,
                ),
            )

        a, b = snapshot(1, 10, 1024), snapshot(26, 12, 0)
        self.assertEqual(difference(a, b)["used_bytes"], [1024, 0])
        self.assertTrue(difference(a, b)["newer_login_record"])
        with self.assertRaisesRegex(ValueError, "Reversed"):
            difference(b, a)
        b["groups"][0]["logs"]["vllm"] = "changed"
        with self.assertRaisesRegex(ValueError, "Different group"):
            difference(a, b)
