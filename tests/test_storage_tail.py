import unittest

from profiling.storage_tail import CELL, load_window, match_tasks, sensitivity


def send(t, k, job=2, count=2, kind="LOAD_TASK", end=False):
    m = dict(adapter_index=0, task_id=k, request_id=job, total_bytes=count * CELL, key_count=count)
    return dict(
        kind="event",
        ns=t * 10**6,
        event="L2_" + kind + ("_COMPLETED" if end else "_SUBMITTED"),
        meta=m,
    )


class StorageEffects(unittest.TestCase):
    def test_agreement_is_a_result_not_an_error(self):
        rows = [dict(seed=i, changed=False, S_minus_U_ms=0.0) for i in (0, 1)]
        total, first, _ = list(sensitivity(rows))
        self.assertEqual(first["omit_seed"], 0)
        self.assertIsNone(total["different_median_ms"])
        self.assertEqual(total["all_S_minus_U_ms"], 0)
        rows[0]["S_minus_U_ms"] = 0.3
        with self.assertRaises(ValueError):
            list(sensitivity(rows))
        rows[0]["changed"] = True
        self.assertIsNone(list(sensitivity(rows))[1]["different_median_ms"])

    def test_outstanding_writes_counted_at_submission(self):
        traces = [
            send(0, 4, kind="STORE"),
            send(1, 5),
            send(2, 6, job=7),
            send(4, 6, job=7, end=True),
            send(3, 4, kind="STORE", end=True),
            send(6, 5, end=True),
        ]
        table = match_tasks(traces)
        self.assertEqual(table[7][0]["other_reads"], 1)
        job = dict(loaded_objects=2, job=2, submitted_bytes=2 * CELL)
        task = load_window(job, table)
        self.assertEqual((task["writes"], task["duration_ms"]), (1, 5))
        with self.assertRaises(ValueError):
            load_window(dict(job, loaded_objects=1), table)
        self.assertIsNone(load_window(dict(job=9, loaded_objects=None, submitted_bytes=0), table))
        for events in [
            traces[1:],
            traces[:-1],
            traces + [send(20, 5)],
            traces[:-1] + [send(8, 5, job=99, end=True)],
        ]:
            with self.assertRaises(ValueError):
                match_tasks(events)

    def test_global_mean_keeps_unchanged_pairs_and_rare_losses(self):
        items = [
            dict(seed=i % 2, S_minus_U_ms=v, changed=v != 0)
            for i, v in enumerate([3, 4, 1, 0, 0, -10])
        ]
        full, a, b = list(sensitivity(items))
        self.assertEqual((full["different"], full["U_wins"], full["S_wins"]), (4, 3, 1))
        self.assertEqual(full["all_S_minus_U_ms"], -2 / 6)
        self.assertGreater(full["different_median_ms"], 0)
        self.assertEqual(a["all_S_minus_U_ms"], -2)
        self.assertAlmostEqual(b["all_S_minus_U_ms"], 4 / 3)
