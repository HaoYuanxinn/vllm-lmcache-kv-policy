import unittest
from copy import deepcopy

from profiling.writeback import OBJECT_BYTES, audit_receipts, reconcile


def pair(i, new):
    shared = dict(l2_name="fs_native", adapter_index=0, task_id=i)
    a = dict(
        ns=15,
        event="L2_STORE_SUBMITTED",
        meta=dict(shared, key_count=2, total_bytes=2 * OBJECT_BYTES),
    )
    b = dict(
        ns=18,
        event="L2_STORE_COMPLETED",
        meta=dict(shared, succeeded_count=2, failed_count=0, bytes_transferred=new),
    )
    return a, b


class WriteBackTests(unittest.TestCase):
    def test_boundaries_and_total_in_compact_export(self):
        records = reconcile([*pair(10, 0), *pair(11, OBJECT_BYTES)])
        window = dict(first_ns=14, drained_ns=18)
        report = dict(
            events={"L2_STORE_SUBMITTED": 2, "L2_STORE_COMPLETED": 2},
            metrics={
                "L2_STORE_SUBMITTED.key_count": 4,
                "L2_STORE_SUBMITTED.total_bytes": 4 * OBJECT_BYTES,
                "L2_STORE_COMPLETED.succeeded_count": 4,
                "L2_STORE_COMPLETED.failed_count": 0,
                "L2_STORE_COMPLETED.bytes_transferred": OBJECT_BYTES,
            },
            writebacks=records,
        )
        totals = audit_receipts(report, window)
        self.assertEqual(totals["write_repeated_keys"], 3)
        self.assertEqual(totals["write_mixed_tasks"], 1)
        with self.assertRaises(ValueError):
            audit_receipts(report, dict(window, drained_ns=17))
        with self.assertRaises(ValueError):
            audit_receipts(dict(report, writebacks=records[:1]), window)
        with self.assertRaises(ValueError):
            audit_receipts(dict(report, writebacks=records * 2), window)

    def test_successful_credited_volume_can_differ(self):
        a, b = pair(6, 0)
        c, d = pair(10, OBJECT_BYTES)
        e, f = pair(5, 2 * OBJECT_BYTES)
        records = reconcile([a, c, e, b, f, d])
        self.assertEqual([r["task"] for r in records], [5, 6, 10])
        self.assertEqual(sum(r["new_bytes"] for r in records), 3 * OBJECT_BYTES)
        self.assertEqual(sum(r["submitted_bytes"] for r in records), 6 * OBJECT_BYTES)
        self.assertEqual(reconcile([]), [])

    def test_ignore_no_missing_or_failed_writes(self):
        a, b = pair(11, 0)
        for events in ([a], [b], [a, a, b], [a, b, b], [a, dict(b, ns=14)]):
            with self.assertRaises(ValueError):
                reconcile(events)
        for edit in (
            dict(bytes_transferred=-1),
            dict(bytes_transferred=1),
            dict(bytes_transferred=3 * OBJECT_BYTES),
            dict(succeeded_count=1),
            dict(failed_count=1),
            dict(l2_name="other"),
            dict(task_id=12),
        ):
            target = deepcopy(b)
            target["meta"].update(edit)
            with self.assertRaises(ValueError):
                reconcile([a, target])
