"""vLLM plugin. Loaded only for the native service and cancellation diagnostics."""

import json
import logging
import os
from importlib.metadata import version

from lmcache.integration.vllm.lmcache_mp_connector import (
    LMCacheMPConnector,
    LMCacheMPRequestState,
)

from policy.cancellation import retire_lookup


class CancelAwareMPConnector(LMCacheMPConnector):
    """Keep normal allocation, retrieve, store and shutdown in the stock connector."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        if (version("lmcache"), version("vllm")) != ("0.5.9", "0.33.0"):
            raise RuntimeError("Review lookup ownership before changing the pinned MP versions")
        super().__init__(vllm_config, role, kv_cache_config)
        if (
            self.lazy_offload
            or self._save_unfull_chunk
            or self._eager_prefetch
            or self._prefix_replay_tokens
        ):
            raise ValueError("Cancellation handling requires the studied full-chunk configuration")
        self._cancel_trace = os.getenv("KVLAB_CANCEL_TRACE")

    def request_finished(self, request, block_ids):
        rid = request.request_id
        try:
            event = retire_lookup(
                self.scheduler_adapter,
                rid,
                self.request_trackers.get(rid),
                LMCacheMPRequestState.PREFETCHING,
            )
            if event is not None and self._cancel_trace:
                with open(self._cancel_trace, "a", encoding="utf8") as log:
                    log.write(json.dumps(event, separators=(",", ":")) + "\n")
        except Exception:
            # No custom failure should suppress the upstream session cleanup.
            logging.getLogger(__name__).exception("Cancellation observer failed")
        return super().request_finished(request, block_ids)
