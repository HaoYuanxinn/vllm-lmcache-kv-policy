"""Separate source-document lookup from the final, prompt-wide KV handoff."""

from functools import wraps
from types import SimpleNamespace

from policy.blend_connector import _eligible_spans, _lookup
from policy.pd_probe import ProbeConnector


class SplitConnector(ProbeConnector):
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if "kvfull-bg" in request.request_id:
            # Background decodes are already resident on D at QA arrival.
            self._get_or_create_request_tracker(request).max_offload_tokens = 0
            return 0, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)


class WholeProducer(SplitConnector):
    """The original STORE runs after all layers and owns the logical pages until done."""

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        for new in scheduler_output.scheduled_new_reqs:
            rid = new.req_id
            if "pdstore-" not in rid:
                continue
            t = self.request_trackers[rid]
            n = t.num_prompt_tokens
            if (scheduler_output.total_num_scheduled_tokens != n or not t.store_scheduled
                    or not t.cache_salt.startswith("handoff-")):
                raise RuntimeError("Expected a complete, independently keyed P store")
            # Only the read side uses the unsalted document corpus. Do not
            # reuse its session, locks or match mask for the outbound STORE.
            adapter = self.scheduler_adapter
            client, = adapter.req_clients.values()
            tokens = t.packed_token_ids()
            key = adapter._create_key(tokens, 0, n, "doc-" + rid, cache_salt="")
            segments = _lookup(client, key)
            if not _eligible_spans(segments, n):
                segments = []
            meta.document = (rid, tokens, n, "", list(t.allocated_block_ids[0]), segments)
        return meta

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        plan = getattr(connector_metadata, "document", None)
        if plan is None:
            return
        from vllm.forward_context import get_forward_context

        # BatchForward indexes regions by the vLLM id. Translate only the
        # outbound CB read key, keeping the original id for the sampler.
        if not hasattr(self, "documents"):
            a = self.worker_adapter

            def read_key(tokens, start, end, rid, cache_salt):
                return a._create_key(tokens, start, end, "doc-" + rid, cache_salt="")

            self.documents = SimpleNamespace(
                req_client=a.req_client, instance_id=a.instance_id, _create_key=read_key)
        get_forward_context().additional_kwargs["kvlab_batch"] = self.documents, [plan]

    def request_finished(self, request, block_ids):
        if "pdstore-" in request.request_id:
            self.scheduler_adapter.end_session("doc-" + request.request_id)
        return super().request_finished(request, block_ids)


def serve():
    """LMCache 0.5.9 keys L1 by salt, but indexes Blend fingerprints by hash alone."""
    from lmcache.v1.multiprocess.modules.blend.fingerprint_eviction import (
        FingerprintEvictionTracker,
    )
    from lmcache.v1.multiprocess.modules.blend.store import StoreMixin

    from policy.serve import main

    original = StoreMixin.store

    @wraps(original)
    def store(self, key, instance_id, gpu_block_ids, event_ipc_handle):
        # Unaligned tails have their own STORE op. They can be read by D,
        # but LMCache's document matcher can fingerprint only full chunks.
        if key.cache_salt.startswith("handoff-") or key.end % self._ctx.default_chunk_size:
            return self._transfer_module.store(key, instance_id, gpu_block_ids, event_ipc_handle)
        return original(self, key, instance_id, gpu_block_ids, event_ipc_handle)

    def documents_only(callback):
        @wraps(callback)
        def notify(self, keys, *args, **kwargs):
            docs = [k for k in keys if not k.cache_salt.startswith("handoff-")]
            return callback(self, docs, *args, **kwargs)
        return notify

    # This MP process is L1-only. Evicting a handoff must not delete the
    # document fingerprint of an identical chunk from another namespace.
    StoreMixin.store = store
    tracker = FingerprintEvictionTracker
    tracker.on_l1_committed = documents_only(tracker.on_l1_committed)
    tracker.on_l1_evicted = documents_only(tracker.on_l1_evicted)
    main()


if __name__ == "__main__":
    serve()
