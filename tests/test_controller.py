"""Faults at the allocation/adapter boundary. Controller transitions and native bitmaps are real."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from policy.core import Features, Selector, fit


@unittest.skipUnless(find_spec("lmcache"), "requires the pinned native LMCache wheel")
class ControllerTests(unittest.TestCase):
    @staticmethod
    def state(bits):
        from lmcache.v1.distributed.storage_controllers.utils import Bitmap2D, MapState

        state = MapState()
        b = Bitmap2D.zeros(1, len(bits))
        for i, bit in enumerate(bits):
            if bit:
                b[0].set(i)
        state[0] = b
        return state

    def setUp(self):
        from lmcache.v1.distributed.api import ObjectKey
        from lmcache.v1.distributed.storage_controllers import prefetch_controller as pc

        from policy.mp import PrefixPlanner

        self.pc = pc
        controller = pc.PrefetchController.__new__(pc.PrefetchController)
        self.controller = controller
        controller._l1_managers = {0: MagicMock()}
        controller._l2_adapters = {0: MagicMock()}
        self.l1, self.l2 = controller._l1_managers[0], controller._l2_adapters[0]
        controller._l1_manager_descriptors = {0: object()}
        controller._adapter_descriptors = {0: SimpleNamespace(type_name="test")}
        controller._is_l2_eligible = MagicMock(return_value=True)
        controller._get_l2_affinity_manager = MagicMock(return_value=0)
        controller._event_bus = MagicMock()
        controller._publish_result = MagicMock()
        controller._policy = PrefixPlanner()
        controller._policy.selector = Selector("full")
        controller._policy.plan_load = MagicMock(wraps=controller._policy.plan_load)
        self.keys = [
            ObjectKey(chunk_hash=i.to_bytes(4, "big"), kv_rank=0, model_name="toy")
            for i in range(4)
        ]
        group = SimpleNamespace(keys=self.keys, sliding_window_size=-1, num_kv_readers=1)
        states = pc.PrefetchKeyState(
            l1_locked_keys=self.state([1, 0, 1, 0]), l2_locked_keys=self.state([0, 1, 0, 1])
        )
        self.req = SimpleNamespace(
            key_groups=[group],
            key_states=states,
            request_id=570,
            allowed_l1_memory_tags=None,
            fetching_policy="prefix",
            lock_mode=pc.PrefetchLockMode.NO_LOCK,
            inflight_load_tasks={},
            load_bytes_by_adapter={},
            l2_loaded_cells=pc.Bitmap2D([]),
            found_cells=self.state([1, 1, 1, 1])[0],
        )

    def keys_in(self, mock):
        return [self.keys.index(k) for c in mock.call_args_list for k in c.args[0]]

    def assert_only_first_hit(self):
        self.controller._finish_request(self.req)
        result = self.controller._publish_result.call_args.args[1]
        self.assertEqual(result.hit_cells[0].popcount(), 1)
        self.assertEqual(self.keys_in(self.l1.touch_keys), [0])
        self.assertCountEqual(self.keys_in(self.l2.submit_unlock), [1, 3])

    def test_reservation_replans_and_releases_later_island(self):
        c = self.controller
        c._submit_load_tasks = MagicMock()
        c._build_l1_allocation_plans = MagicMock(return_value=({0: object()}, object()))
        # The reserve operation succeeds only for the last requested L2 key.
        reserved = (self.state([0, 0, 0, 1])[0], {self.keys[3]: object()}, 1)
        with patch.object(self.pc, "_reserve_l1_cells", return_value=reserved):
            c._transition_to_load_phase(self.req)
        self.assertEqual(c._policy.plan_load.call_count, 2)
        self.assertEqual(c._submit_load_tasks.call_args.args[1], {})
        self.assertEqual(self.keys_in(self.l1.finish_write_and_delete), [3])
        self.assert_only_first_hit()
        self.assertCountEqual(self.keys_in(self.l1.finish_read), [0, 2])

    def test_partial_io_does_not_skip_failed_chunk(self):
        r, c = self.req, self.controller
        r.key_states.l1_reserved_keys = self.state([0, 1, 0, 1])
        r.inflight_load_tasks = {0: 417}
        r.load_bytes_by_adapter = {0: 200}
        self.l2.query_load_result.return_value = self.state([0, 1])[0][0]
        c._poll_load_results(r, {0})
        self.assertFalse(r.inflight_load_tasks)
        self.assertFalse(r.load_bytes_by_adapter)
        self.assertEqual(self.keys_in(self.l1.finish_write_and_delete), [1])
        self.assertEqual(self.keys_in(self.l1.finish_write_and_reserve_read), [3])
        self.assert_only_first_hit()
        self.assertCountEqual(self.keys_in(self.l1.finish_read), [0, 2, 3])

    def test_cancellation_cleanup_idempotent(self):
        self.req.key_states.l1_reserved_keys = self.state([0, 1, 0, 1])
        for _ in range(2):
            self.controller._release_all_locks(self.req)
        self.assertCountEqual(self.keys_in(self.l1.finish_read), [0, 2])
        self.assertCountEqual(self.keys_in(self.l2.submit_unlock), [1, 3])
        self.assertCountEqual(self.keys_in(self.l1.finish_write_and_delete), [1, 3])

    def test_cost_policy_skips_all_l2_and_releases_island(self):
        x = Features(4, 1, 4, 2)
        table = fit((str(i), x, {"full": 150, "memory": 53}) for i in range(10))
        self.controller._policy.selector = Selector("cost", table=table)
        self.controller._plan_load(self.req, self.controller._adapter_descriptors)
        self.assert_only_first_hit()
        self.assertCountEqual(self.keys_in(self.l1.finish_read), [0, 2])
