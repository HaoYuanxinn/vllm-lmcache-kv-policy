"""Derive the contiguous L1 alternative from a single native prefix plan."""

from time import perf_counter_ns

from lmcache.v1.distributed.api import FULL_ATTENTION_WINDOW_CHUNKS
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
    DefaultPrefetchPolicy,
    MapState,
    PrefetchPlan,
    register_prefetch_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import Bitmap2D

from policy.core import Features, Selector
from policy.feedback import Monitored
from profiling.mp_trace import decision


def count(grid_by_tier):
    return sum(bits.popcount() for _, bits in grid_by_tier.items())


def memory_prefix(full, features):
    """Keep native manager assignments, excluding any L1 islands beyond the first gap."""
    if not features.disk:
        return full
    if not features.memory:
        return PrefetchPlan(MapState(), MapState())
    if features.memory == features.full - features.disk:
        return PrefetchPlan(full.l1_planned_keys, MapState())
    mask = Bitmap2D.zeros(1, features.searched)
    mask[0].set_range(0, features.memory)
    kept = MapState()
    for manager, grid in full.l1_planned_keys.items():
        prefix = grid & mask
        if prefix.popcount():
            kept[manager] = prefix
    return PrefetchPlan(kept, MapState())


class PrefixPlanner(DefaultPrefetchPolicy):
    selector = Selector()

    def plan_load(
        self,
        key_groups,
        l1_locked_keys,
        l2_locked_keys,
        l1_manager_descs,
        l2_adapter_descs,
        fetching_policy,
    ):
        start = perf_counter_ns()
        full = super().plan_load(
            key_groups,
            l1_locked_keys,
            l2_locked_keys,
            l1_manager_descs,
            l2_adapter_descs,
            fetching_policy,
        )
        ready = perf_counter_ns()
        if (
            len(key_groups) != 1
            or fetching_policy != "prefix"
            or key_groups[0].sliding_window_size != FULL_ATTENTION_WINDOW_CHUNKS
        ):
            decision(action="full", reason="unsupported_layout", elapsed_ns=ready - start)
            return full
        disk = count(full.l2_planned_keys)
        total = count(full.l1_planned_keys) + disk
        # Native prefix planning assigns L1 before L2. The first assigned L2
        # position, across all adapters, is the end of the continuous L1 run.
        n_mem = (
            min(grid[0].count_leading_zeros() for _, grid in full.l2_planned_keys.items())
            if disk
            else total
        )
        try:
            features = Features(len(key_groups[0].keys), n_mem, total, disk)
        except ValueError:
            decision(action="full", reason="invalid_features", elapsed_ns=perf_counter_ns() - start)
            return full
        if isinstance(self.selector, Monitored):
            (action, reason), metadata = self.selector.vote(features)
        else:
            action, reason = self.selector.choose(features)
            metadata = {}
        if action == "none":
            chosen = PrefetchPlan(MapState(), MapState())
        elif action == "memory":
            chosen = memory_prefix(full, features)
        else:
            chosen = full
        end = perf_counter_ns()
        decision(
            searched=features.searched,
            memory=n_mem,
            full=total,
            disk=disk,
            action=action,
            reason=reason,
            native_ns=ready - start,
            extra_ns=end - ready,
            elapsed_ns=end - start,
            **metadata,
        )
        return chosen


class BufferPlanner(PrefixPlanner):
    """Isolation experiment only. Follow the official skip_l1 retention rule."""

    plan_l1_retention = BufferOnlyPrefetchPolicy.plan_l1_retention


def register(selector):
    PrefixPlanner.selector = selector
    register_prefetch_policy("kvlab", PrefixPlanner)
    register_prefetch_policy("kvlab_buffer", BufferPlanner)
