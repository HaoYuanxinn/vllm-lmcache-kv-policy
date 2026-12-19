"""Use the native planner twice, under identical locks. Never manipulate lock ownership."""

from time import perf_counter_ns

from lmcache.v1.distributed.api import FULL_ATTENTION_WINDOW_CHUNKS
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
    DefaultPrefetchPolicy,
    MapState,
    PrefetchPlan,
    register_prefetch_policy,
)

from policy.core import Features, Selector
from policy.feedback import Monitored
from profiling.mp_trace import decision


def count(grid_by_tier):
    return sum(bits.popcount() for _, bits in grid_by_tier.items())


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
        native = super().plan_load
        full = native(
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
        # Dropping L2 cells from the full plan would leave a hole if L1 has a later island.
        memory = (
            native(key_groups, l1_locked_keys, MapState(), l1_manager_descs, {}, fetching_policy)
            if disk
            else full
        )
        n_mem = count(memory.l1_planned_keys) if disk else total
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
            chosen = memory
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


# Control only. Everything above is the archived 9d1ab8239a3d policy/mp.py.
if __name__ == "__main__":
    from policy.serve import main

    main(register)
