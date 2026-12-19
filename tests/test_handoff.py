"""The last successful receipt, not the mere release of a lock, permits handoff."""

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from ops.batch import digest, dump, read
from ops.handoff import acquire, describe
from ops.study_queue import guard


class HandoffTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.q = self.root / "series"
        self.parent = self.q / "first"
        self.child = self.q / "second"
        self.export = self.root / "export"
        for d in (self.parent, self.child, self.export):
            d.mkdir(parents=True)
        self.plan = dict(
            name="first", steps=["public-chat", "public-api"], protocol="old", code="version1"
        )
        self.marker = dict(
            name="second", steps=["logs-smoke"], protocol="old", code="version2", diagnostic="time"
        )
        self.status = self.parent / "status.json"
        self.planfile = self.parent / "plan.json"
        self.pending = self.child / "pending.json"
        dump(self.planfile, self.plan)
        dump(self.status, dict(state="running", job="first-public-api"))
        self.lock = self.enterContext((self.q / "gpu0.lock").open("a"))
        self.enterContext(redirect_stdout(StringIO()))

    def finish(self):
        for step in self.plan["steps"]:
            job = f"first-{step}"
            archive = self.export / ("kv-" + job + ".tar.gz")
            archive.write_bytes(job.encode())
            dump(self.parent / (step + ".json"), dict(job=job, sha256=digest(archive)))
        dump(self.status, dict(state="complete", steps=self.plan["steps"]))

    def simulate(self, action=None, after="first", **changes):
        marker = {**self.marker, **changes}

        def locked(lock, mode):
            self.assertIs(lock, self.lock)
            self.assertEqual(mode, 2 if after else 6)
            if after:
                self.assertEqual(read(self.pending), marker)
                if not (self.child / "plan.json").exists():
                    self.assertEqual(read(self.child / "status.json")["state"], "waiting")
            if action:
                action()

        api = SimpleNamespace(flock=locked, LOCK_EX=2, LOCK_NB=4)
        with patch.dict(sys.modules, {"fcntl": api}):
            acquire(self.root, self.lock, marker, after, guard)
        return marker

    def test_regular_try_lock_and_handoff_restart(self):
        self.assertEqual(self.simulate(after=""), self.marker)
        self.assertFalse(self.pending.exists())
        first = self.simulate(self.finish)
        self.assertEqual(first["after"], dict(name="first", plan=digest(self.planfile)))
        self.assertEqual(first, self.simulate())
        with self.assertRaisesRegex(ValueError, "dependency"):
            self.simulate(after="")
        for change in (dict(code="changed"), dict(steps=["logs-grid"]), dict(diagnostic="other")):
            with self.assertRaisesRegex(ValueError, "original queued"):
                self.simulate(**change)
        dump(self.child / "plan.json", dict(first, origins={}))
        dump(self.child / "status.json", dict(state="complete"))
        self.assertEqual(first, self.simulate())
        self.assertEqual(read(self.child / "status.json")["state"], "complete")

    def test_released_by_failed_parent_stops_and_allows_later_recovery(self):
        for state in ("failed", "running"):
            dump(self.status, dict(state="running", job="first-public-chat"))
            with self.assertRaisesRegex(ValueError, "completed predecessor"):
                self.simulate(lambda state=state: dump(self.status, dict(state=state)))
            self.assertEqual(read(self.child / "status.json")["state"], "blocked")
        self.finish()
        self.assertEqual(self.simulate()["after"]["name"], "first")

    def test_missing_receipt_drift_truncation_and_changed_order(self):
        self.finish()
        archive = self.export / "kv-first-public-chat.tar.gz"
        receipt = self.parent / "public-api.json"
        actions = [
            lambda: archive.write_bytes(b"bad"),
            lambda: receipt.unlink(),
            lambda: dump(receipt, dict(read(receipt), job="other")),
            lambda: dump(
                self.status, dict(state="complete", steps=list(reversed(self.plan["steps"])))
            ),
            lambda: dump(self.planfile, dict(self.plan, code="newer")),
        ]
        for action in actions:
            self.finish()
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.simulate(action)
            self.assertEqual(read(self.child / "status.json")["state"], "blocked")

    def test_no_late_injection_or_untrusted_parent(self):
        dump(self.child / "plan.json", self.marker)
        with self.assertRaisesRegex(ValueError, "existing series"):
            self.simulate()
        for name in ("second", "", "../escape", "first/child"):
            with self.assertRaises(ValueError):
                describe(self.root, name, self.marker, guard)
        for state in (
            dict(state="running", job="wrong"),
            dict(state="waiting"),
            dict(state="failed"),
            {},
        ):
            dump(self.status, state)
            with self.assertRaisesRegex(ValueError, "Predecessor"):
                self.simulate()
        self.finish()
        for update in (
            dict(protocol="new"),
            dict(name="wrong"),
            dict(diagnostic="other"),
            dict(steps=["unknown"]),
        ):
            dump(self.planfile, dict(self.plan, **update))
            with self.assertRaises(ValueError):
                describe(self.root, "first", self.marker, guard)
        self.assertFalse(self.pending.exists())

    @unittest.skipUnless(sys.platform == "linux", "Requires independent Linux flock handles")
    def test_linux_kernel_lock_wait_and_receipt_gate(self):
        import fcntl

        locked = Event()
        completed = Event()
        caught = []

        def take():
            try:
                acquire(self.root, self.lock, dict(self.marker), "first", guard)
            except BaseException as exc:
                caught.append(exc)
            finally:
                completed.set()

        flock = fcntl.flock

        def observe(handle, mode):
            if handle is self.lock:
                locked.set()
            return flock(handle, mode)

        with patch.object(fcntl, "flock", observe):
            with (self.q / "gpu0.lock").open("a") as previous:
                flock(previous, fcntl.LOCK_EX)
                worker = Thread(target=take, daemon=True)
                worker.start()
                self.assertTrue(locked.wait(5))
                self.assertFalse(completed.wait(0.05))
                self.finish()
            worker.join(5)
            self.assertTrue(completed.is_set())
            self.assertEqual(caught, [])
            with (self.q / "gpu0.lock").open("a") as third:
                with self.assertRaises(BlockingIOError):
                    flock(third, fcntl.LOCK_EX | fcntl.LOCK_NB)
