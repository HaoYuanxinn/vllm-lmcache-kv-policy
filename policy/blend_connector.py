"""LMCache MP bridge. Only source requests use the regular STORE path."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

logger = logging.getLogger(__name__)


class BlendConnector(LMCacheMPConnector):
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        if "kvfull-" in rid or "kvblend-" in rid:
            # Measure both paths on the same target. No target, including
            # approximate KV, may enter the shared source corpus.
            tracker = self._get_or_create_request_tracker(request)
            tracker.max_offload_tokens = 0
            if num_computed_tokens:
                raise RuntimeError("Target must start without GPU prefix hits")
            return 0, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        for new in scheduler_output.scheduled_new_reqs:
            if "kvblend-" not in new.req_id:
                continue
            t = self.request_trackers[new.req_id]
            if scheduler_output.total_num_scheduled_tokens != t.num_prompt_tokens:
                raise RuntimeError("Blend requires one complete prefill")
            meta.blend = (new.req_id, t.packed_token_ids(), t.num_prompt_tokens,
                          t.cache_salt, list(t.allocated_block_ids[0]))
        return meta

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        plan = getattr(connector_metadata, "blend", None)
        if plan is not None:
            # vLLM may defer start_load_kv until after forward on a zero
            # prefix hit. Bind the plan to this forward instead.
            from vllm.forward_context import get_forward_context
            get_forward_context().additional_kwargs["kvlab_blend"] = (self.worker_adapter, plan)


def _register(adapter, model):
    from lmcache.v1.platform.devices.cuda.ipc_wrapper import CudaIPCWrapper

    if not getattr(adapter, "_blend_registered", False):
        client = adapter.req_client
        protocol = client.cb_protocol_handshake(1).result(timeout=30)
        if tuple(protocol) != (1, True):
            raise RuntimeError("Incompatible LMCache Blend protocol")
        rope = model.layers[0].self_attn.rotary_emb.cos_sin_cache
        client.cb_register_rope(adapter.instance_id, [CudaIPCWrapper(rope)], 128, True,
                                [], [], [], "fp8_e4m3").result(timeout=30)
        adapter._blend_registered = True


def _lookup(client, key):
    """Drain both lookup legs before releasing the unused native prefix."""
    deadline = time.monotonic() + 30
    while True:
        found = client.cb_unified_lookup(key, 1).result(timeout=30)
        if found is not None:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Blend lookup")
        time.sleep(.0005)
    if found.prefix_coverage_tokens:
        prefix = replace(key, end=found.prefix_coverage_tokens)
        client.free_lookup_locks(prefix, 1).result(timeout=30)
    return found.non_prefix_segments


def _scatter(adapter, key, blocks, segments):
    from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend

    backend = get_event_ipc_backend(0)
    event = backend.create_event(0)
    backend.record_event(event, None)
    done = adapter.req_client.cb_retrieve_pre_computed(
        key, segments, [blocks], adapter.instance_id, backend.export_event(event, 0)
    ).to_device_future().result(timeout=30)
    return [(s.cur_st, s.cur_ed) for s in segments] if done else []


def load_segments(adapter, plan, model):
    """Single-request variant: look up and scatter inside the worker."""
    rid, tokens, n, salt, blocks = plan
    key = adapter._create_key(tokens, 0, n, rid, cache_salt=salt)
    _register(adapter, model)
    segments = _lookup(adapter.req_client, key.no_worker_id_version())
    if not segments:
        return []
    if len(blocks) * 32 < n or any(s.cur_st < 0 or s.cur_ed > n for s in segments):
        raise ValueError("Invalid target page coverage")
    return _scatter(adapter, key, blocks, segments)


def _eligible_spans(segments, n):
    """Union of matched target positions; an overlap must never earn credit twice."""
    spans = []
    for a, b in sorted((s.cur_st, s.cur_ed) for s in segments):
        if not 0 <= a < b <= n:
            return []
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
        else:
            spans.append((a, b))
    hits = sum(b - a for a, b in spans)
    skipped = 85 * hits // 100
    saved_ms = 0.7 * skipped * 0.0805
    return spans if skipped >= 2048 and saved_ms > 6 + hits * 0.004 else []


class BatchBlendConnector(BlendConnector):
    """Single-GPU prefill with one lookup and one scatter per admitted prompt."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        if hasattr(self, "scheduler_adapter"):
            self.blend_spans: dict[str, list[tuple[int, int]]] = {}
            self._pending = {}
            self._segments = {}
            self._pollers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cb-lookup")

    def on_new_request(self, request):
        rid = request.request_id
        if "kvblend-" in rid:
            self._begin(request)
        elif "kvfull-" not in rid and "kvbg-" not in rid:
            super().on_new_request(request)

    def _begin(self, request):
        rid = request.request_id
        if rid in self._pending or rid in self.blend_spans:
            return
        t = self._get_or_create_request_tracker(request)
        t.max_offload_tokens = 0
        adapter = self.scheduler_adapter
        client, = adapter.req_clients.values()
        key = adapter._create_key(t.packed_token_ids(), 0, t.num_prompt_tokens, rid,
                                  cache_salt=t.cache_salt)
        # Keep RPC polling and prefix FREE acknowledgements off the scheduler.
        self._pending[rid] = self._pollers.submit(_lookup, client, key)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        if "kvbg-" in rid:
            self._get_or_create_request_tracker(request).max_offload_tokens = 0
            return 0, False
        if "kvblend-" not in rid:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        if num_computed_tokens:
            raise RuntimeError("Blend requires private target pages")
        if rid not in self.blend_spans:
            self._begin(request)
            future = self._pending[rid]
            if not future.done():
                return None, False
            del self._pending[rid]
            try:
                segments = future.result()
            except Exception:
                logger.exception("Blend lookup failed for %s, using full prefill", rid)
                segments = []
            spans = _eligible_spans(segments, self.request_trackers[rid].num_prompt_tokens)
            self.blend_spans[rid] = spans
            self._segments[rid] = segments if spans else []
            if not spans:
                # Destroying an unconsumed session releases its sparse read locks.
                self.scheduler_adapter.end_session(rid)
        return 0, False

    def build_connector_meta(self, scheduler_output):
        # Keep native seed STORE and tracker updates, bypass the single-prompt check.
        meta = LMCacheMPConnector.build_connector_meta(self, scheduler_output)
        meta.blend_batch = []
        for new in scheduler_output.scheduled_new_reqs:
            rid = new.req_id
            if "kvblend-" in rid:
                t = self.request_trackers[rid]
                meta.blend_batch.append((rid, t.packed_token_ids(), t.num_prompt_tokens,
                                         t.cache_salt, list(t.allocated_block_ids[0]),
                                         self._segments.pop(rid)))
        return meta

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        if getattr(connector_metadata, "blend_batch", None):
            from vllm.forward_context import get_forward_context
            get_forward_context().additional_kwargs["kvlab_batch"] = (
                self.worker_adapter, connector_metadata.blend_batch)

    def request_finished(self, request, block_ids):
        rid = request.request_id
        future = self._pending.pop(rid, None)
        spans = self.blend_spans.pop(rid, None)
        self._segments.pop(rid, None)
        if future is not None or spans == []:
            # These targets have no native STORE/LOOKUP. A cancelled CB lookup
            # must finish before END_SESSION, and a rejected one has already ended.
            self._cleanup_request_tracker(rid)
            if future is not None and not future.cancel():
                future.add_done_callback(lambda _: self.scheduler_adapter.end_session(rid))
            return False, None
        return super().request_finished(request, block_ids)

    def shutdown(self):
        if hasattr(self, "_pollers"):
            self._pollers.shutdown()
        super().shutdown()


def load_batch_segments(adapter, plan, model):
    """Scatter once, before any prompt chunks run. Never skip unpopulated rows."""
    rid, tokens, n, salt, blocks, segments = plan
    if not segments or len(blocks) * 32 < n:
        return []
    _register(adapter, model)
    key = adapter._create_key(tokens, 0, n, rid, cache_salt=salt)
    return _scatter(adapter, key, blocks, segments)
