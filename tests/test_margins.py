import unittest

from profiling.margins import MS, comparisons, contrast, count

SLO = dict(ttft_ms=1150, tpot_ms=45)


def answer(gaps, widths=None, sent=0, ttft=1150):
    stamps = [(sent + ttft) * MS]
    for g in gaps:
        stamps.append(stamps[-1] + g * MS)
    if widths is None:
        widths = [1] * len(stamps)
    return dict(
        ok=True,
        scheduled_ns=0,
        sent_ns=sent * MS,
        output_n=sum(widths),
        first_ns=stamps[0],
        last_ns=stamps[-1],
        end_ns=stamps[-1] + 1,
        event_ns=stamps,
        event_counts=widths,
        merged=any(w > 1 for w in widths),
    )


class TestPartialMargins(unittest.TestCase):
    def test_change_one_factor_at_a_time(self):
        grid = {"C16/C8": 1, "T16/T8": 2, "T8/C8": 3, "T16/C16": 4}
        data = {"comparisons": grid}
        members = {"C8", "T8", "C16", "T16"}
        self.assertEqual(
            list(comparisons(data, "", members, True)),
            [("C8", "C16", 1), ("T8", "T16", 2), ("C8", "T8", 3), ("C16", "T16", 4)],
        )
        with self.assertRaises(ValueError):
            list(comparisons(data, "", members - {"T8"}, True))
        self.assertEqual(
            list(comparisons({"T": 2, "V": 4}, "", {"V", "T", "C"}, False)),
            [("C", "T", 2), ("C", "V", 4)],
        )
        self.assertEqual(
            list(comparisons({"policies": {"disk": 1}}, "disk", {"C", "T"}, False)), [("C", "T", 1)]
        )

    def test_clocks_and_missingness(self):
        result = count(
            [
                answer([100, 0, 35]),
                answer([101, 1, 2]),
                answer([90], [2, 1]),
                answer([], [7], sent=1),
                answer([1], [2, 1], ttft=1151),
            ],
            SLO,
        )
        self.assertEqual(
            result,
            dict(
                n=5,
                good=4,
                planned=3,
                merged=3,
                unknown=2,
                token=1,
                silent=1,
                missing=1,
                sse=2,
                single=1,
                planned_sse=2,
                planned_single=0,
            ),
        )
        with self.assertRaises(ValueError):
            count([dict(answer([1]), merged=True)], SLO)

    def test_two_distinct_reasons_for_not_passing(self):
        ref = dict(n=100, seconds=50, token=60, unknown=2)
        for value, expect in [
            (56, "cannot_lead"),
            (58, "cannot_lead"),
            (59, "unresolved"),
            (62, "unresolved"),
            (63, "ahead"),
        ]:
            b = dict(ref, token=value)
            actual = contrast(ref, b, "token", "unknown")
            self.assertEqual(actual["result"], expect)
            self.assertAlmostEqual(actual["low"], (value - 62) / 50)
            self.assertAlmostEqual(actual["high"], (value + 2 - 60) / 50)
        b = dict(ref, seconds=60)
        self.assertEqual(contrast(ref, b, "token", "unknown")["result"], "cannot_lead")
        with self.assertRaises(ValueError):
            contrast(ref, dict(b, n=99), "token", "unknown")
