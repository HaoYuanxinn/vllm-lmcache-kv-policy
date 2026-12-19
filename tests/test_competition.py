from unittest import TestCase

from profiling.competition import blocks, by_remainder, differences, explain


def step(own, peer=0, tail=0):
    return dict(own=own, other_prompt=peer, after_prompt=tail, unused=512 - own - peer - tail)


class BreakdownTests(TestCase):
    def test_split_before_charging_following_singles(self):
        requests = [
            dict(id="a", prompt_n=257, cached=256),
            dict(id="b", prompt_n=511, cached=0),
            dict(id="c", prompt_n=2, cached=0),
        ]
        steps = [dict(assigned={"a": 1, "b": 511, "c": 0}), dict(assigned={"a": 1, "b": 1, "c": 2})]
        self.assertEqual(
            list(blocks(steps, requests)),
            [
                ("a", dict(step=1, **step(1, 511))),
                ("b", dict(step=1, **step(511, 1))),
                ("c", dict(step=2, **step(2, 0, 2))),
            ],
        )
        with self.assertRaisesRegex(ValueError, "Unfulfilled"):
            list(blocks(steps[:1], requests))
        with self.assertRaisesRegex(ValueError, "Multiple"):
            list(blocks([*steps, dict(assigned={"a": 2})], requests))

    def test_headroom_equality_and_strict_excess(self):
        self.assertEqual(explain(511, [step(511, 0, 1)])["extra"], 0)
        for kind, first in (
            ("other_prompt", step(510, 2)),
            ("after_prompt", step(510, 0, 2)),
            ("combined", step(510, 1, 1)),
            ("unused_needed", step(510, 0, 1)),
            ("either", step(508, 2, 2)),
        ):
            remaining = 511 - first["own"]
            result = explain(511, [first, step(remaining)])
            self.assertEqual(result["slack"], 1)
            self.assertEqual(result["outstanding"], remaining)
            self.assertEqual(result["sufficient"], kind)
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            explain(100, [step(99)])

    def test_extra_steps_can_cancel_in_a_difference(self):
        def episode(arm, local, rows):
            return dict(seed="s", id="r", arm=arm, **explain(local, rows))

        c = episode("C", 511, [step(510, 0, 2), step(1)])
        e = episode("E", 767, [step(508, 0, 4), step(258, 254), step(1)])
        v = episode("V", 511, [step(511, 1)])
        pair = dict(seed="s", id="r", key="k", predicted="1", observed="1", matched="True")
        (actual,) = differences([c, e, v], [pair])
        self.assertEqual(actual["status"], "equal_excess")
        self.assertEqual(actual["extra_delta"], 0)
        (summary,) = by_remainder([actual], [dict(c, local=511), e, v])
        self.assertEqual(summary["equal_excess"], 1)
        self.assertEqual(summary["misses"], 0)
        with self.assertRaisesRegex(ValueError, "Difference"):
            list(differences([c, e, v], [dict(pair, observed="0")]))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            list(differences([c, e, v], []))
