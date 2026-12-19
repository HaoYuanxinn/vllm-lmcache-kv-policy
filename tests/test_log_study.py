import io
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

from benchmark.log_placement import MOVES, LogStack, TimedFile, mount, save_file
from benchmark.matrix import append_jsonl
from ops.batch import read
from ops.stack import Stack
from ops.study_queue import stream_plan
from profiling.log_checks import placements, time_overlaps, verify, write_details
from profiling.log_study import CHECK, GRID, SEEDS, SMOKE, decision, deployments, effect, policies


def control(seed, arm="C", mode="disk", over=3):
    return dict(
        seed=seed,
        arm=arm,
        mode=mode,
        n=256,
        over=over,
        missing=0,
        ttft_ms_p95=880,
        tpot_ms_p95=37,
        loaded_gib=1.0,
        goodput=2.0,
        errors=0,
    )


class PlacementTests(unittest.TestCase):
    def test_manifest_and_position_balance(self):
        cfg = Path("configs")
        self.assertFalse(set(SEEDS[GRID]) & set(SEEDS[CHECK]))
        for stage in (SMOKE, GRID, CHECK):
            self.assertEqual(read(cfg / (stage + ".json")), stream_plan(stage, cfg))
        for stage in (GRID, CHECK):
            groups = list(deployments(stage))
            for j in range(4):
                self.assertEqual(
                    sorted(Counter((a, m) for _, a, m, _ in groups[j::4]).values()), [1] * 4
                )
            adjacency = Counter()
            for seed in SEEDS[stage]:
                order = [(a, m) for s, a, m, _ in groups if seed == s]
                adjacency.update(zip(order, order[1:], strict=False))
            self.assertEqual(sorted(adjacency.values()), [1] * 12)

    def test_gate_needs_consistency_observability_and_volume(self):
        seeds = (*SEEDS[CHECK], "all")
        rows = [
            control(seed, a, m, 4 if m == "disk" else 2)
            for seed in seeds
            for a in "CT"
            for m in ("disk", "both")
        ]
        result, _ = decision(rows, CHECK)
        self.assertTrue(all(x["passed"] for x in result.values()))
        rows[-1]["missing"] = 1
        rows[-3]["loaded_gib"] = 1.12
        result, _ = decision(rows, CHECK)
        self.assertFalse(result["C"]["passed"] or result["T"]["passed"])
        self.assertIsNone(effect(control(1, over=0), control(1, mode="api"))["worst_ratio"])
        with self.assertRaises(ValueError):
            effect(control(1), control(2, mode="api"))
        table = [
            dict(
                seed=seed,
                arm=arm,
                mode=mode,
                limit_ms=100,
                goodput_lo=2 if arm == "T" else 1,
                goodput_hi=2 if arm == "T" else 1,
            )
            for seed in SEEDS[CHECK]
            for arm in "CT"
            for mode in ("disk", "both")
        ]
        table[-1]["goodput_lo"] = 1
        test = policies(rows, table, read(Path("configs/confirm-protocol.json"))["guard"])
        self.assertFalse(test["both"]["stream_pass"])
        self.assertTrue(test["disk"]["stream_pass"])

    def test_spans_are_flush_intervals(self):
        file = io.StringIO()
        timestamps = []
        handle = TimedFile(file, timestamps)
        append_jsonl(handle, dict(ok=True))
        self.assertEqual(file.getvalue(), '{"ok":true}\n')
        self.assertEqual(len(timestamps), 1)
        with self.assertRaises(ValueError):
            handle.flush()
        handle.write("a")
        with self.assertRaises(ValueError):
            handle.write("b")
        rows = [dict(index=-1, end_ns=2, key="w"), dict(index=0, end_ns=105, key="t")]
        window = dict(first_ns=100, last_ns=120, drained_ns=135)
        spans = write_details(rows, [[2, 3], [106, 115]], window, 150, 156)
        self.assertEqual(spans[0]["start_ns"], 6)
        with self.assertRaises(ValueError):
            write_details(rows, [[2, 3], [104, 115]], window, 150, 156)
        with self.assertRaises(ValueError):
            write_details(rows, [[2, 3], [106, 115]], window, 132, 156)
        e = [dict(start_ns=12_000_000, end_ns=65_000_000)]
        self.assertTrue(
            next(time_overlaps(e, [dict(start_ns=1, end_ns=32_000_000)]))["record_ge20ms"]
        )
        self.assertFalse(next(time_overlaps(e, []))["record_ge20ms"])

    def test_distinct_devices_checked(self):
        disk, tmp = dict(kind="ext4", device="254:16"), dict(kind="tmpfs", device="0:25")
        info = dict(bytes=12, sha256="a" * 64)
        valid = dict(
            schema=1,
            placement="api",
            tmp=tmp,
            storage=disk,
            output=disk,
            descriptors={"mp.log": disk, "requests.jsonl": disk, "vllm.log": tmp},
            logs={"vllm.log": info, "requests.jsonl": info},
        )
        placements(valid, "api")
        names = ("mp.log", "mp.jsonl", "vllm.log", "requests.jsonl")
        isolated = dict(
            valid,
            placement="isolated",
            descriptors=dict.fromkeys(names, tmp),
            logs=dict.fromkeys(names, info),
        )
        placements(isolated, "isolated")
        with self.assertRaises(ValueError):
            placements(
                dict(isolated, descriptors=isolated["descriptors"] | {"mp.jsonl": disk}), "isolated"
            )
        for key, value in (("storage", tmp), ("tmp", disk), ("descriptors", {}), ("logs", {})):
            with self.assertRaises(ValueError):
                placements(valid | {key: value}, "api")

    def test_never_overwrite_logs(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "temp", Path(d) / "final"
            a.write_bytes(b"result")
            self.assertEqual(save_file(a, b)["bytes"], 6)
            a.write_bytes(b"another")
            with self.assertRaises(FileExistsError):
                save_file(a, b)
            self.assertEqual(b.read_bytes(), b"result")
            self.assertEqual(a.read_bytes(), b"another")

    @unittest.skipUnless(
        sys.platform == "linux", "requires private Linux files and descriptor checks"
    )
    def test_live_descriptors_and_deferred_copy(self):
        def fake(stack):
            stack.storage.mkdir()
            for tag in ("mp", "vllm"):
                command = [
                    sys.executable,
                    "-B",
                    "-c",
                    "import time; print('testing',flush=True); time.sleep(8)",
                ]
                stack._launch(tag, command, dict(os.environ))

        for mode in MOVES:
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
                folder = Path(d)
                if mount(folder)["kind"] == "tmpfs":
                    self.skipTest("requires a disk-backed folder")
                with (
                    patch.object(Stack, "start", fake),
                    LogStack(None, folder, folder, placement=mode) as s,
                ):
                    s.start()
                    with s.request_records() as file:
                        start = monotonic_ns()
                        append_jsonl(file, dict(index=0, end_ns=monotonic_ns(), key="trial"))
                    self.assertEqual(
                        (folder / "requests.jsonl").exists(), "requests.jsonl" not in MOVES[mode]
                    )
                    import time

                    until = time.monotonic() + 4
                    while not s.path("vllm.log").stat().st_size and time.monotonic() < until:
                        time.sleep(0.01)
                    end = monotonic_ns()
                self.assertFalse(s.tmp.exists())
                info, times = verify(
                    folder, mode, dict(first_ns=start, last_ns=end, drained_ns=end)
                )
                self.assertEqual(len(times), 1)
                self.assertEqual(info["client_fs"] == "tmpfs", mode in ("both", "client"))
                self.assertEqual((folder / "vllm.log").read_text(), "testing\n")
