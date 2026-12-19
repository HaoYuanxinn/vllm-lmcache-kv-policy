"""Exercise the real planner and LMCache native bitmaps when the pinned wheel is installed."""

import itertools
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from policy.core import Selector, reference


@unittest.skipUnless(find_spec("lmcache"), "requires the LMCache 0.5.9 native build")
class NativeTests(unittest.TestCase):
    @staticmethod
    def state(bits):
        from lmcache.v1.distributed.storage_controllers.utils import Bitmap2D, MapState

        state = MapState()
        grid = Bitmap2D.zeros(1, len(bits))
        for i, bit in enumerate(bits):
            if bit:
                grid[0].set(i)
        state[0] = grid
        return state

    def test_native_vs_reference(self):
        from policy.mp import PrefixPlanner, count

        p = PrefixPlanner()
        n = 4
        group = SimpleNamespace(keys=list(range(n)), sliding_window_size=-1)
        for bits in itertools.product((False, True), repeat=2 * n):
            a, b = bits[:n], bits[n:]
            x = reference(a, b)
            l1, l2 = self.state(a), self.state(b)
            for mode, expected in (
                ("memory", (x.memory, 0)),
                ("full", (x.full - x.disk, x.disk)),
                ("none", (0, 0)),
            ):
                p.selector = Selector(mode)
                # The upstream planner enumerates descriptor indices, then consults locked keys.
                out = p.plan_load([group], l1, l2, {0: object()}, {0: object()}, "prefix")
                self.assertEqual((count(out.l1_planned_keys), count(out.l2_planned_keys)), expected)
                self.assertEqual(count(out.l1_planned_keys - l1), 0)
                self.assertEqual(count(out.l2_planned_keys - l2), 0)
                self.assertEqual(count(l1), sum(a))
                self.assertEqual(count(l2), sum(b))

    def test_first_disk_gap_across_managers(self):
        from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
            DefaultPrefetchPolicy,
            MapState,
        )

        from policy.mp import PrefixPlanner

        # Cross a bitmap word boundary. Adapter 0 serves a later cell than
        # adapter 1. Both managers have L1 islands after the two disk cells.
        group = SimpleNamespace(keys=list(range(80)), sliding_window_size=-1)
        l1 = self.state([i < 33 or 67 <= i < 71 for i in group.keys])
        l1[1] = self.state([30 <= i < 65 or i >= 71 for i in group.keys])[0]
        l2 = self.state([i == 66 for i in group.keys])
        l2[1] = self.state([i == 65 for i in group.keys])[0]
        desc = {0: object(), 1: object()}
        native = DefaultPrefetchPolicy.plan_load
        planner = PrefixPlanner()

        def assignments(plan):
            return [
                {k: g[0].get_indices_list() for k, g in tier.items()}
                for tier in (plan.l1_planned_keys, plan.l2_planned_keys)
            ]

        for selector, disk in (
            (Selector("memory"), MapState()),
            (Selector("threshold", threshold=5), l2),
        ):
            planner.selector = selector
            expected = native(planner, [group], l1, disk, desc, desc, "prefix")
            with patch.object(
                DefaultPrefetchPolicy, "plan_load", autospec=True, side_effect=native
            ) as call:
                actual = planner.plan_load([group], l1, l2, desc, desc, "prefix")
                call.assert_called_once()
            self.assertEqual(assignments(actual), assignments(expected))

    def test_unsupported_delegates(self):
        from policy.mp import PrefixPlanner, count

        p = PrefixPlanner()
        p.selector = Selector("none")
        g = SimpleNamespace(keys=list(range(3)), sliding_window_size=-1)
        result = p.plan_load(
            [g], self.state([0, 1, 0]), self.state([1, 0, 1]), {0: object()}, {0: object()}, "full"
        )
        self.assertEqual(count(result.l2_planned_keys), 2)
