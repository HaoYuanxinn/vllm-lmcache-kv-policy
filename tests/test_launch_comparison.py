import unittest

from profiling.batch_gpu import label
from profiling.launch_comparison import compare


class LaunchComparisonTests(unittest.TestCase):
    def test_disjoint_and_intersecting_submissions(self):
        p = 7 << 24
        t = p + 12
        trace = dict(
            schema="batch-launch-v1",
            ranges=[[label(0), 10, 30, t], [label(1), 30, 45, t]],
            launches=[
                [t, 0, 8, 9, 0, "launch"],
                [t, 1, 12, 16, 0, "graph"],
                [t + 1, 2, 18, 19, 0, "other"],
                [t, 3, 30, 32, 0, "launch"],
            ],
            kernels=[
                [p, 0, 9, 13, 0, None],
                [p, 1, 20, 26, 0, 8],
                [p, 1, 20, 26, 1, 8],
                [p, 2, 21, 23, 3, None],
                [p, 1, 23, 38, 3, 8],
                [p, 1, 30, 40, 2, 8],
                [p, 3, 46, 48, 3, None],
            ],
        )
        a, b = list(compare(trace))
        self.assertEqual((a["only_submit"], a["only_overlap"], a["both"]), (1, 2, 3))
        self.assertEqual(
            (b["only_submit"], b["only_overlap"], b["submitted_from_other_mark"]), (1, 2, 2)
        )
        self.assertEqual((a["inside_ns"], a["outside_ns"]), (10, 10))
