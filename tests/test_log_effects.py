import unittest

from profiling.log_effects import outcomes, transitions


def event(i, value):
    return dict(
        id=str(i),
        seed="1",
        key="k" + str(i),
        n="33",
        events="1" if value is None else "2",
        sse_ms=str(value) if value is not None else "",
    )


def read(times):
    return outcomes(event(i, v) for i, v in enumerate(times))


class LogOutcomes(unittest.TestCase):
    def test_count_answers_once_and_no_assumption_about_missing_values(self):
        a = read([100, 100.05, 200, 80, 104, None, None])
        b = read([104, 200, 100, 30, None, 105, None])
        self.assertEqual(
            transitions(a, b),
            dict(n=7, cleared=1, new_over=1, over_both=1, missing_pair=3, neither=1),
        )

    def test_reject_mismatched_pairs(self):
        for row in (
            [event(1, 110), event(1, 90)],
            [dict(event(1, 110), events="1")],
            [dict(event(1, None), events="4")],
        ):
            with self.assertRaises(ValueError):
                outcomes(row)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            transitions(read([120]), read([120, 121]))
        with self.assertRaisesRegex(ValueError, "output length"):
            transitions(read([120]), outcomes([dict(event(0, 120), n="34")]))
