"""vLLM 0.33.0, single GPU, FCFS + LMCache MP. No changes to allocation or KV ownership."""

import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from profiling.step_trace import StepClock


class StepBudget:
    """Fit on active 1024/2048 steps, then correct the prediction online."""

    step_ms = 64
    rescue_ms = 88
    stream_ms = 44
    recovery_ms = 36

    def __init__(self):
        self.correction = 1.0

    @staticmethod
    def estimate(total, decode, context, prefix):
        # ms, calibrated on the 4090. Attention costs rise with the position
        # of a prefill chunk, even when decode batch size and context stay fixed.
        chunk = max(0, total - decode)
        position = prefix + chunk / 2
        return (5.18 + .563 * decode + .2256 * context / 10000
                + chunk * (.0805 + .00000315 * position))

    def update(self, total, decode, context, ms, prefix):
        if total - decode >= 128 and 8 < ms < 350:
            ratio = ms / self.estimate(total, decode, context, prefix)
            self.correction += .125 * (min(1.35, max(.8, ratio)) - self.correction)

    @classmethod
    def stream_limit(cls, slack_ms, future_tokens):
        # Reduce the mixed step only if even future recovery steps would
        # leave this stream in debt. All three terms are milliseconds.
        recoverable_ms = future_tokens * (cls.stream_ms - cls.recovery_ms)
        return max(cls.recovery_ms, min(cls.step_ms, cls.stream_ms + slack_ms + recoverable_ms))

    @classmethod
    def slack_limit(cls, slack_ms):
        # Allow two recovery steps of debt, independent of the requested output cap.
        buffer = 2 * (cls.stream_ms - cls.recovery_ms)
        return max(cls.recovery_ms, min(cls.step_ms, cls.stream_ms + slack_ms + buffer))

    @classmethod
    def required_budget(cls, work, now):
        # Earliest deadline first. By each deadline all earlier work also
        # has to be done. Keep the floor within the measured small baseline.
        due = needed = 0
        for deadline, remaining in sorted(work):
            due += remaining
            steps = max(1, int((deadline - now) * 1000 / cls.step_ms))
            needed = max(needed, math.ceil(due / steps))
        return min(512, 128 * math.ceil(needed / 128))

    def choose(self, ceiling, decode, context, prefix=0, target=step_ms, floor=0):
        if not decode:
            return ceiling
        # Give a stream in debt priority over the prefill pace guarantee.
        minimum = min(ceiling, max(128, floor)) if target >= self.step_ms else 128
        for tokens in range(ceiling, minimum, -128):
            if self.estimate(tokens, decode, context, prefix) * self.correction <= target:
                return tokens
        return minimum

    def rescue(self, budget, ceiling, decode, context, prefix, slack, remaining,
               assigned, ahead, time_left):
        """Extra tokens for a reachable deadline, using only earned decode credit (ms)."""
        limit = min(self.rescue_ms, self.stream_ms + slack)
        if limit <= self.step_ms or time_left <= 0 or remaining <= assigned:
            return 0
        large = self.choose(ceiling, decode, context, prefix, limit)
        extra = min(large - budget, remaining - assigned)
        if extra <= 0:
            return 0

        def duration(total, start):
            return self.estimate(total, decode, context, start) * self.correction

        # Project the rest of the prefix, including earlier queued work. A
        # larger step only helps when avoiding later steps pays for its cost.
        def finish(boost):
            added = extra if boost else 0
            elapsed = duration(budget + added, prefix)
            left = remaining - assigned - added
            if not left:
                return elapsed
            credit = slack + self.stream_ms - elapsed
            work = left + ahead
            pos = prefix + assigned + added
            while work > 0 and elapsed <= time_left + self.step_ms:
                total = budget
                if boost and credit > self.step_ms - self.stream_ms:
                    bound = min(self.rescue_ms, self.stream_ms + credit)
                    if duration(large, pos) <= bound:
                        total = large
                chunk = min(total - decode, work)
                ms = duration(chunk + decode, pos)
                elapsed += ms
                credit += self.stream_ms - ms
                work -= chunk
                pos += chunk
            return elapsed

        normal = finish(False)
        if normal + self.step_ms < time_left:
            return 0
        fast = finish(True)
        return extra if fast <= time_left and fast < normal else 0


@dataclass
class Candidate:
    request: object
    remaining: int
    ready: bool
    protected: bool

    def rank(self):
        arrival = self.request.arrival_time
        if not self.ready:
            return (2, arrival)
        if self.protected:
            return (0, arrival)
        return (1, self.remaining, arrival)


def split_prefill(pool, running, guaranteed, waiting):
    """Return per-running-request caps. The unallocated remainder belongs to WAITING."""
    caps = {r.request_id: 0 for r in running}
    # Leave room for native lookup / async load polling even while a very
    # long chunk runs. A completed remote lookup is not a completed transfer.
    reserve = int(waiting is not None and not waiting.ready and pool > 0)
    pool -= reserve
    # Protected chunks share a guaranteed slice. Shrink their shares when
    # a ready tail can finish without starving any of them.
    floor_pool = pool
    if waiting and waiting.ready and waiting.remaining + len(guaranteed) <= pool:
        floor_pool -= waiting.remaining
    elif waiting and waiting.ready and waiting.protected:
        floor_pool -= min(128, pool // 2)
    for i, req in enumerate(guaranteed):
        quota = min(128, floor_pool // (len(guaranteed) - i), req.num_tokens - req.num_computed_tokens)
        caps[req.request_id] = quota
        pool -= quota
        floor_pool -= quota
    if waiting and waiting.ready:
        if waiting.remaining <= pool:
            reserve = waiting.remaining
        elif waiting.protected:
            reserve = min(128, pool)
        pool -= reserve
    for req in running:
        key = req.request_id
        extra = min(pool, req.num_tokens - req.num_computed_tokens - caps[key])
        caps[key] += extra
        pool -= extra
    return caps, reserve


def blend_work(spans, start, count):
    """Charge all rows through scoring and just the selected rows afterwards."""
    stop = start + count - 1  # always keep this step's last query
    hits = sum(max(0, min(b, stop) - max(a, start)) for a, b in spans)
    skipped = hits - math.ceil(.15 * hits)
    return count - .7 * skipped


def fit_blend(spans, start, remaining, budget):
    # Charging at least .30 per position bounds the search even on a full hit.
    lo, hi = 0, min(remaining, int(budget / .3))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if blend_work(spans, start, mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def reserve_blend_pages(engine):
    """Reserve the complete target once. Lookahead grants slots, never progress."""
    manager = engine.kv_cache_manager
    allocate = manager.allocate_slots

    def allocate_private(request, num_new_tokens, **kwargs):
        if (not request.num_computed_tokens
                and engine.connector.blend_spans.get(request.request_id)):
            kwargs["num_lookahead_tokens"] = max(0, request.num_prompt_tokens - num_new_tokens)
        return allocate(request, num_new_tokens, **kwargs)

    manager.allocate_slots = allocate_private


class JointPolicy:
    window = 16
    variant = "joint"

    def _step_target(self, decode):
        target = self.budget.step_ms
        if self.variant in ("fixed64", "queue512"):
            return target
        for req in decode:
            slack = self.slack.get(req.request_id, 0)
            if self.variant == "slack":
                limit = self.budget.slack_limit(slack)
            else:
                issued = max(1, req.num_output_tokens + req.num_output_placeholders)
                future = max(0, req.max_tokens - issued - 1)
                limit = self.budget.stream_limit(slack, future)
            target = min(target, limit)
        return target

    def _rescue_prefill(self, budget, ceiling, decode, prefills, prefix, now):
        # Async scheduling may already have committed a slow step. Reserve
        # its cost before spending the same stream's credit a second time.
        credit = min(self.slack.get(r.request_id, 0) for r in decode)
        pending = 0
        for issued, total, count, ctx, pos in self.clock.pending.values():
            ms = self.budget.estimate(total, count, ctx, pos) * self.budget.correction
            credit -= max(0, ms - self.budget.stream_ms)
            start = max(issued, self.clock.last_end)
            pending += max(0, ms - (time.monotonic_ns() - start) / 1e6)
        if credit <= self.budget.step_ms - self.budget.stream_ms:
            return budget
        ahead = 0
        context = sum(r.num_computed_tokens for r in decode)
        for req in prefills:
            key = req.request_id
            left = req.num_tokens - req.num_computed_tokens
            assigned = self.caps[key]
            available = (self.due[key] - now) * 1000 - pending
            if left > 512 and available > 0:
                extra = self.budget.rescue(
                    budget, ceiling, len(decode), context, max(prefix, req.num_computed_tokens),
                    credit, left, assigned, ahead, available,
                )
                if extra:
                    # Preserve the normal short-tail reservation and all
                    # protected shares. Only this request gets the increment.
                    self.caps[key] += extra
                    self.stats["rescue_steps"] += 1
                    self.stats["rescue_tokens"] += extra
                    return budget + extra
            ahead += left - assigned
        return budget

    def _candidate(self, req, now):
        # The coordinator lookup is read-only. Do not submit or poll another
        # connector lookup: that can change the lifetime of L1 read locks.
        hit = req.num_computed_tokens
        if not hit and self.kv_cache_manager.prefix_cache_lookup_enabled(req):
            _, hit, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
                req.block_hashes, req.num_tokens - 1
            )
        adapter = getattr(self.connector, "scheduler_adapter", None)
        lookup = getattr(adapter, "_lookups", {}).get(req.request_id)
        remote = lookup.get_result() if lookup is not None else None
        ready = (req.num_computed_tokens > 0 or adapter is None
                 or (remote is not None and remote <= hit))
        remaining = max(1, req.num_tokens - max(hit, remote or 0))
        age = now - req.arrival_time
        protected = self.bypassed[req.request_id] >= 8 or age >= max(.575, .00007 * remaining)
        return Candidate(req, remaining, ready, protected)

    def _head(self, now):
        # Retain the native priority of requests that already hold KV blocks.
        for req in self.kv_holding_waiting:
            if req.request_id in self.finished_recving_kv_req_ids:
                return self._candidate(req, now), []
        if self.variant == "budget":
            first = next(iter(self.waiting), None)
            return (self._candidate(first, now) if first is not None else None), []
        window = [self._candidate(r, now) for r in islice(self.waiting, self.window)]
        if not window:
            return None, []
        chosen = min(window, key=Candidate.rank)
        if chosen is not window[0]:
            self.waiting.remove_request(chosen.request)
            self.waiting.prepend_request(chosen.request)
        return chosen, window

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        # Both vLLM loops use this hook before allocating slots. Cap RUNNING
        # chunks only. Keep real token counts and KV offsets in the base class.
        cap = self.caps.get(request.request_id)
        if cap is not None:
            num_new_tokens = min(num_new_tokens, cap)
        elif (request.request_id == self.probe and num_new_tokens == 1
              and request.num_tokens - num_computed_tokens > 512):
            # The lookup resolved synchronously. Avoid turning a query slot
            # into another long running prefill on the strength of one token.
            return 0
        if not num_computed_tokens and self.blend_mixed:
            spans = self.blend_spans.get(request.request_id)
            if spans:
                # One scatter per prompt. Reserve its estimated time from
                # the first mixed step without stalling an active decoder.
                ms = 6 + .004 * sum(b-a for a,b in spans)
                left = max(32, num_new_tokens - math.ceil(ms / .0805))
                num_new_tokens = min(num_new_tokens, fit_blend(spans, 0, num_new_tokens, left))
        return super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)

    def schedule(self, throttle_prefills=False):
        now = time.time()
        decode, prefills = [], []
        for req in self.running:
            (prefills if req.is_prefill_chunk else decode).append(req)
        ceiling = self.max_num_scheduled_tokens
        self.blend_mixed = bool(decode and self.blend_spans is not None)
        head, window = None, []
        slots = self.max_num_active_reqs - len(self.running) - self.num_waiting_for_streaming_input
        if slots > 0 and (self.waiting or self.kv_holding_waiting):
            head, window = self._head(now)

        target = self._step_target(decode)
        # Freeze the forecast at the first real allocation. Unlike the offline
        # score this uses only live prefix hits, never the reference trace.
        work = [(self.due[r.request_id], r.num_tokens - r.num_computed_tokens) for r in prefills]
        floor = self.budget.required_budget(work, now)
        if self.variant != "budget":
            prefills.sort(key=lambda r: (0, r.num_tokens - r.num_computed_tokens)
                          if r.num_tokens - r.num_computed_tokens <= 512 else (1, self.due[r.request_id]))
        prefix = prefills[0].num_computed_tokens if prefills else 0
        if head and (not prefills or (self.variant != "budget" and head.ready and head.remaining <= 512)):
            prefix = head.request.num_tokens - head.remaining
        budget = 512 if self.variant == "queue512" else self.budget.choose(
            ceiling, len(decode), sum(r.num_computed_tokens for r in decode), prefix, target, floor)
        self.last_decision = (budget, target)
        reserve = 0
        if prefills and self.variant != "budget":
            # Stable partition leaves the existing decode order unchanged.
            self.running[:] = decode + prefills
            protected = [r for r in prefills if r.request_id in self.protected
                         or now >= (r.arrival_time + self.due[r.request_id]) / 2]
            self.protected.update(r.request_id for r in protected)
            self.caps, reserve = split_prefill(budget - len(decode), prefills, protected, head)
            # Decode and the reserved waiting share stay untouched. Expand
            # each running grant only into the corresponding cached range.
            if self.blend_mixed:
                for req in prefills:
                    rid = req.request_id
                    spans = self.blend_spans.get(rid)
                    quota = self.caps[rid]
                    if not spans or not quota or budget >= ceiling:
                        continue
                    start = req.num_computed_tokens
                    limit = min(req.num_tokens - start, quota + ceiling - budget)
                    logical = fit_blend(spans, start, limit, quota)
                    self.caps[rid] = logical
                    budget += logical - quota
                    self.stats["extra_logical_tokens"] += logical - quota
            if self.enable_rescue and decode and target >= self.budget.step_ms:
                budget = self._rescue_prefill(budget, ceiling, decode, prefills, prefix, now)
        self.probe = head.request.request_id if reserve and not head.ready and not head.protected else None
        self.max_num_scheduled_tokens = budget
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = ceiling
            self.caps = {}
        self.clock.issued(self, output)
        assigned = output.num_scheduled_tokens
        if self.blend_spans:
            saved = 0.
            for rid, count in assigned.items():
                spans = self.blend_spans.get(rid)
                if spans:
                    start = self.requests[rid].num_computed_tokens - count
                    saved += count - blend_work(spans, start, count)
            if saved:
                self.discounts[id(output)] = saved
        for key, count in assigned.items():
            req = self.requests.get(key)
            if req and req.is_prefill_chunk and key not in self.due:
                initial = req.num_tokens - req.num_computed_tokens + count
                self.due[key] = req.arrival_time + max(1.150, .00014 * initial)
        for key in list(self.due):
            if key not in self.requests or not self.requests[key].is_prefill_chunk:
                del self.due[key]
        if reserve:
            if not head.ready:
                self.stats["lookup_steps"] += 1
            else:
                self.stats["reserved"] += 1
                if head.request.request_id in assigned:
                    self.stats["admitted"] += 1
        if window:
            admitted = [i for i, c in enumerate(window) if c.request.request_id in assigned]
            for i, c in enumerate(window):
                key = c.request.request_id
                if key in assigned:
                    if c.protected:
                        self.protected.add(key)
                    self.bypassed.pop(key, None)
                elif admitted:
                    self.bypassed[key] += sum(j > i for j in admitted)
        if self.protected or self.bypassed:
            self.protected.intersection_update(k for k in self.protected if k in self.requests)
            for key in list(self.bypassed):
                if key not in self.requests:
                    del self.bypassed[key]
        if output.total_num_scheduled_tokens > len(decode):
            self.stats[str(budget)] += 1
            if self.stats_path and sum(self.stats.values()) % 128 == 0:
                self.stats_path.write_text(json.dumps(self.stats), encoding="utf-8")
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        sample = self.clock.completed(scheduler_output)
        if sample is not None:
            self.budget.update(sample[0] - self.discounts.pop(id(scheduler_output), 0), *sample[1:])
            for rid, n in scheduler_output.num_scheduled_tokens.items():
                req = self.requests.get(rid)
                if n == 1 and req and req.num_output_tokens:
                    self.slack[rid] = self.slack.get(rid, 0) + self.budget.stream_ms - sample[3]
        result = super().update_from_output(scheduler_output, model_runner_output)
        for rid in list(self.slack):
            if rid not in self.requests:
                del self.slack[rid]
        return result

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            if self.stats_path:
                self.stats_path.write_text(json.dumps(self.stats), encoding="utf-8")


class JointScheduler:
    def __new__(cls, *, vllm_config, **kwargs):
        config = vllm_config.scheduler_config
        if version("vllm") != "0.33.0" or config.policy != "fcfs" or vllm_config.speculative_config:
            raise ValueError("JointScheduler requires vLLM 0.33.0 FCFS without speculative decoding")
        if config.async_scheduling:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler as Base
        else:
            from vllm.v1.core.sched.scheduler import Scheduler as Base

        class Engine(JointPolicy, Base):
            pass

        engine = Engine(vllm_config=vllm_config, **kwargs)
        engine.budget = StepBudget()
        engine.discounts = {}
        engine.blend_spans = getattr(engine.connector, "blend_spans", None)
        if engine.blend_spans is not None:
            if vllm_config.cache_config.enable_prefix_caching:
                raise ValueError("Blend reservations require private GPU pages")
            reserve_blend_pages(engine)
        engine.enable_rescue = os.getenv("KVLAB_RESCUE") == "1"
        engine.clock = StepClock()
        engine.bypassed = Counter()
        engine.protected = set()
        engine.caps = {}
        engine.stats = Counter()
        engine.slack = {}
        engine.due = {}
        engine.probe = None
        path = os.getenv("KVLAB_BUDGET_LOG")
        engine.stats_path = Path(path) if path else None
        return engine
