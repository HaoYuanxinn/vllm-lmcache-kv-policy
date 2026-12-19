"""Fault injection only. Hold two real cache hits between QUERY and allocation."""

import os
from pathlib import Path
from time import monotonic_ns

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

from benchmark.cancel_probe import CANCEL, READER
from ops.batch import dump
from policy.cancel_connector import CancelAwareMPConnector


class HoldBeforeAllocation:
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        name = next((key for key in (CANCEL, READER) if key in rid), None)
        if name is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        gate = Path(os.environ["KVLAB_PROBE_GATE"])
        if not hasattr(self, "_held"):
            self._held = {}
        if name not in self._held:
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            if not result[0]:
                return result
            self._held[name] = result
            dump(gate / (name + ".hit"), dict(tokens=result[0], at_ns=monotonic_ns()))
        # Do not block the engine: it must be able to process the HTTP disconnect.
        if name == READER and (gate / "allow").exists():
            return self._held[name]
        return None, True

    def request_finished(self, request, block_ids):
        result = super().request_finished(request, block_ids)
        if CANCEL in request.request_id:
            gate = Path(os.environ["KVLAB_PROBE_GATE"])
            dump(gate / "cancelled", dict(at_ns=monotonic_ns()))
        return result


class StockHold(HoldBeforeAllocation, LMCacheMPConnector):
    pass


class GuardedHold(HoldBeforeAllocation, CancelAwareMPConnector):
    pass
