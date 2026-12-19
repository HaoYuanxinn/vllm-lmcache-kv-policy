import unittest

from profiling.episode_io import aggregate, windows

MS = 1_000_000


def client(a, b):
    return dict(
        id="x",
        key="ans",
        first_ns=a * MS,
        last_ns=b * MS,
        event_counts=[1, 1],
        event_ns=[a * MS, b * MS],
        sent_ns=0,
    )


class EpisodeIOTests(unittest.TestCase):
    def test_no_double_count_on_simultaneous_read_and_edge(self):
        rows = [client(100, 300)]
        tasks = [
            dict(start_ns=25 * MS, end_ns=120 * MS, n=31),
            dict(start_ns=110 * MS, end_ns=185 * MS, n=16),
            dict(start_ns=1100 * MS, end_ns=1120 * MS - 1, n=32),
        ]
        actual, shift = list(windows(rows, 0, 1500 * MS, tasks))
        self.assertEqual([r["loads"] for r in (actual, shift)], [2, 0])
        self.assertEqual(actual["max_overlap_ms"], 75)
        self.assertEqual(aggregate([actual])["at_least_31"], 1)
        self.assertEqual(shift["start_ns"], 1100 * MS)
        self.assertTrue(shift["paired"])

    def test_move_earlier_or_keep_only_real(self):
        real, control = list(windows([client(1500, 1790)], 0, 2100 * MS, []))
        self.assertEqual(control["start_ns"], 500 * MS)
        (real,) = windows([client(100, 390)], 0, 500 * MS, [])
        self.assertFalse(real["paired"])
        (long,) = windows([client(100, 1390)], 0, 3000 * MS, [])
        self.assertFalse(long["paired"])
        with self.assertRaises(ValueError):
            list(windows([client(100, 390)], 0, 300 * MS, []))
