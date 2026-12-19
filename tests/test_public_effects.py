import unittest

from policy.core import Selector
from profiling.public_effects import allocation, paired_changes


class TestChanges(unittest.TestCase):
    def test_reference_uses_actual_loads_per_job(self):
        first = dict(searched=7, memory=1, full=5, disk=2, action="full")
        terminal = dict(searched=7, memory=5, full=5, disk=0, action="full")
        rule = Selector("threshold", threshold=5)
        request = dict(
            jobs=[
                dict(plans=[first, terminal], loaded_objects=1),
                dict(plans=[dict(first, memory=0)], loaded_objects=2),
                dict(plans=[], loaded_objects=None),
            ]
        )
        out = allocation(request, dict(T=rule))
        self.assertEqual((out["offers"], out["with_tail"], out["declined"]), (2, 2, 0))
        self.assertEqual((out["complete_loads"], out["T_jobs"], out["T_cells"]), (3, 1, 1))

    def test_opportunities_and_realized_savings_can_differ(self):
        rows = []
        for i in range(3):
            base = dict(
                trace="A",
                window="test1",
                line=i,
                id=str(i),
                key=str(i),
                input_tokens=1000,
                output_tokens=32,
                offers=1,
                planned_good=False,
                sse_ms=99,
            )
            rows.append(
                dict(
                    base,
                    arm="C",
                    complete_loads=1 + i,
                    T_jobs=int(not i),
                    T_cells=int(not i),
                    declined=0,
                    good=i == 0,
                )
            )
            rows.append(
                dict(
                    base,
                    arm="T",
                    complete_loads=0 if i else 1,
                    T_jobs=int(i == 1),
                    T_cells=0,
                    declined=int(i == 1),
                    good=i > 0,
                    sse_ms=None if i == 2 else 99,
                )
            )
        out = [r for r in paired_changes(rows) if r["window"] == "all"]
        total, chosen, other = out
        self.assertEqual(total["eligible_share"], 1 / 6)
        self.assertEqual(total["declined_elsewhere"], 1)
        self.assertEqual(total["fewer_cells"], 5)
        self.assertEqual(total["net_good"], 1)
        self.assertEqual(total["sse_missing_pairs"], 1)
        self.assertEqual(total["sse_gained"], 1)
        self.assertEqual(total["lost"], 1)
        for field in ("n", "net_good", "fewer_cells", "ref_cells", "ref_eligible_requests"):
            self.assertEqual(chosen[field] + other[field], total[field])
        for mutation in (
            rows[:-1],
            rows + rows[:1],
            [*rows[:-1], dict(rows[-1], line=7)],
            [*rows[:-1], dict(rows[-1], declined=1)],
        ):
            with self.assertRaises(ValueError):
                list(paired_changes(mutation))
