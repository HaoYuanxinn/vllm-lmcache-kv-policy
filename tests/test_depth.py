"""Freeze one fs_native change and reject false savings or clock mismatches."""

import json
from collections import Counter
from itertools import permutations
from pathlib import Path
from unittest import TestCase

from benchmark.depth import (
    CELL,
    DEFAULT_BYTES,
    FS_DIGEST,
    FS_VERSION,
    GRID,
    LIMITS,
    ORDERS,
    SEEDS,
    SMOKE,
    WARM,
    adapter_proof,
    cases,
    check_adapter,
    deployments,
    device_delta,
    setup,
)
from ops.batch import read
from ops.study_queue import stream_plan
from profiling.depth import assess


def measurement():
    fields = dict(
        reads=3,
        read_bytes=CELL,
        read_ms=5,
        writes=2,
        write_bytes=4096,
        pending=0,
        busy_ms=7,
        weighted_ms=8,
    )
    return dict(
        device_before=dict(start_ns=1, end_ns=2, **fields),
        device_after=dict(fields, start_ns=7, end_ns=8, reads=5, read_ms=17, read_bytes=2 * CELL),
        sent_ns=3,
        end_ns=6,
        jobs=[dict(submitted_bytes=CELL)],
        block=dict(read_bytes=CELL, reads=2, writes=0, write_bytes=0),
    )


def trials():
    for seed in ("all", *SEEDS[GRID]):
        for n in ("2-4", "8", "16"):
            for arm in LIMITS:
                yield dict(
                    seed=seed,
                    blocks=n,
                    arm=arm,
                    n=24,
                    read_mib=42 if arm != "D" else 0,
                    p95_ms=90 if arm in ("one", "two") and n == "2-4" else 100,
                    mean_ms=60,
                )


class Budget(TestCase):
    def test_schedule_matched_and_balanced(self):
        for stage in (SMOKE, GRID):
            self.assertEqual(
                stream_plan(stage, Path("configs")), read(Path("configs", stage + ".json"))
            )
        self.assertEqual([arm for _, arm in deployments(SMOKE)], ["one"])
        self.assertEqual(len(list(deployments(GRID))), 16)
        self.assertTrue(all(set(col) == set(LIMITS) for col in zip(*ORDERS, strict=False)))
        self.assertEqual(
            Counter(pair for row in ORDERS for pair in zip(row, row[1:], strict=False)),
            Counter(permutations(LIMITS, 2)),
        )
        for seed in SEEDS[GRID]:
            plan = list(cases(GRID, seed))
            self.assertEqual(len(set(d for d, _ in plan)), len(plan))
            self.assertEqual(
                Counter(c.blocks for _, c in plan[len(WARM) :]),
                {1: 8, 2: 24, 3: 24, 4: 24, 8: 8, 16: 8},
            )
            for _, c in plan:
                self.assertEqual(c.missing, c.blocks)
                self.assertEqual(c.features().memory, 0)
        with self.assertRaises(ValueError):
            list(cases(GRID, SEEDS[SMOKE][0]))

    def test_effective_adapter_must_match_declared_byte_cap(self):
        self.assertEqual(CELL, 14 * 1024 * 1024)
        self.assertRegex(FS_DIGEST, "^[a-f0-9]{64}$")
        reference = None
        for arm, cells in LIMITS.items():
            conf = setup(arm, Path("configs"))
            mp = conf.server("/test/kv")
            pos = mp.index("--l2-adapter") + 1
            args = json.loads(mp[pos])
            limit = args.pop("read_max_bytes_in_flight", None)
            self.assertEqual(limit, CELL * cells or None)
            self.assertTrue(args["use_odirect"])
            nominal = [*mp[:pos], args, *mp[pos + 1 :]]
            if reference is None:
                reference = nominal
            self.assertEqual(nominal, reference)
            message = f"info: Created FS native L2 adapter: /test/kv (workers=4, odirect=True, read_ahead=None, num_read_workers=256, read_max_bytes_in_flight={limit or DEFAULT_BYTES})"
            record = dict(version=FS_VERSION, source=FS_DIGEST, **adapter_proof(message))
            check_adapter(dict(mp=mp), conf, record)
            for field, value in [
                ("direct", False),
                ("source", "other"),
                ("bytes", 0),
                ("readers", 1),
            ]:
                with self.assertRaisesRegex(ValueError, "adapter|fs_native"):
                    check_adapter(dict(mp=mp), conf, {**record, field: value})
            with self.assertRaises(ValueError):
                adapter_proof(message + "\n" + message)
            with self.assertRaises(ValueError):
                check_adapter(dict(mp=mp + ["--test"]), conf, record)

    def test_device_interval_is_a_bound_not_a_label(self):
        row = measurement()
        diff = device_delta(row)
        self.assertEqual(diff["average_read_ms"], 6)
        self.assertTrue(diff["matched_read_volume"])
        self.assertEqual(diff["reads"], 2)
        row["device_after"]["read_bytes"] += 512
        self.assertFalse(device_delta(row)["matched_read_volume"])
        idle = measurement()
        idle["device_before"]["pending"] = 1
        self.assertFalse(device_delta(idle)["matched_read_volume"])
        for side, key, value in [
            ("device_before", "end_ns", 4),
            ("device_after", "start_ns", 5),
            ("device_after", "reads", 3),
            ("device_after", "read_ms", 4),
        ]:
            row = measurement()
            row[side][key] = value
            with self.assertRaises(ValueError):
                device_delta(row)
        row = measurement()
        row["block"].update(read_bytes=0, reads=0)
        row["jobs"][0]["submitted_bytes"] = 0
        row["device_after"].update(read_bytes=CELL, reads=3, read_ms=5)
        self.assertIsNone(device_delta(row)["average_read_ms"])

    def test_only_a_followup_can_be_selected(self):
        table = list(trials())
        self.assertEqual(assess(table)["followup"], "one")
        self.assertFalse(assess(table)["changes_default"])
        for r in table:
            if r["arm"] == "one" and r["seed"] == "all" and r["blocks"] == "8":
                r["p95_ms"] = 111
        self.assertEqual(assess(table)["followup"], "two")
        for r in table:
            if r["arm"] == "two" and r["seed"] in SEEDS[GRID][:2]:
                r["p95_ms"] = 100
        self.assertIsNone(assess(table)["followup"])
        for r in table:
            if r["arm"] == "one" and r["seed"] == "all" and r["blocks"] == "2-4":
                r["read_mib"] -= 14
        with self.assertRaisesRegex(ValueError, "Unequal"):
            assess(table)

    def test_mean_and_p95_guard_are_independent(self):
        table = list(trials())
        for r in table:
            if r["blocks"] == "2-4" and r["seed"] == "all":
                if r["arm"] == "two":
                    r["mean_ms"] = 63.1
                if r["arm"] == "one":
                    r["p95_ms"] = 90.1
        self.assertIsNone(assess(table)["followup"])
