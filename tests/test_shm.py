import stat
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ops.shm import BILLION, capture, summarize
from ops.teardown import log_evidence


def group(start):
    return dict(
        job="one",
        group="C-" + str(start),
        attempt="attempt-" + str(start),
        completed="1970-01-01T00:00:01+00:00",
        logs={"vllm": dict(engine_core_pids=[500])},
    )


def fake(name, mode=stat.S_IFREG, uid=42):
    entry = Mock()
    entry.name = name
    entry.lstat.return_value = SimpleNamespace(
        st_size=80064,
        st_blocks=160,
        st_mtime_ns=BILLION,
        st_mode=mode,
        st_uid=uid,
    )
    return entry


class SharedTests(unittest.TestCase):
    def setUp(self):
        self.rows = [group(1)]
        files = [
            fake("torch_500_599345_0"),
            fake("cuda.shm.4fe2.1d.7"),
            fake("sem.unrelated"),
            fake("torch_999_1_0", mode=stat.S_IFLNK),
            fake("torch_600_2_0", uid=43),
        ]
        shm = Mock()
        shm.iterdir.return_value = files
        with patch("ops.shm.os") as system:
            system.getuid.return_value = 42
            system.statvfs.return_value = SimpleNamespace(f_frsize=4096, f_blocks=512)
            self.snapshot = capture(self.rows, shm)
        for f in files:
            f.open.assert_not_called()
            f.unlink.assert_not_called()
            self.assertNotIn(f.name, str(self.snapshot))
        self.torch = next(r for r in self.snapshot["items"] if r["kind"] == "torch")

    def test_account_for_page_rounding_and_match_torch_only(self):
        result = summarize(self.rows, self.snapshot)
        self.assertEqual(result["allocated_bytes"], 2 * 160 * 512)
        self.assertEqual(result["torch_pid_matches"], 1)
        self.assertEqual(result["by_kind"], {"torch": 1, "cuda.shm": 1})
        self.assertEqual(result["other_entries"], 3)
        self.assertEqual(result["matching_windows"], 1)
        self.torch["matched_core"] = 501
        with self.assertRaises(ValueError):
            summarize(self.rows, self.snapshot)

    def test_nearby_file_times_are_not_unique_proof_of_origin(self):
        self.torch.update(matched_core=None, pid_present=None)
        self.torch["time_ns"] = 2 * BILLION
        result = summarize(self.rows + [group(BILLION)], self.snapshot)
        self.assertEqual(result["ambiguous"], 1)
        self.assertEqual(result["outside"], 1)
        self.assertFalse(result["by_job"])

    def test_only_engine_core_numbers_in_logs(self):
        path = Mock()
        path.open.return_value = nullcontext(
            ["(APIServer pid=32) abc", "(EngineCore_DP0 pid=23) xyz", "(EngineCore pid=23)"]
        )
        with patch("ops.teardown.digest", return_value="a" * 64):
            data = log_evidence(path)
        self.assertEqual(data["engine_core_pids"], [23])
        self.assertNotIn("xyz", str(data))
