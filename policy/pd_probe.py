"""One-shot producer and consumer roles for the two-GPU LMCache MP probe."""

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector


class ProbeConnector(LMCacheMPConnector):
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self._can_store:
            # P always computes from scratch. The one-GPU reference must
            # neither prepopulate the external cache nor read the PD result.
            tracker = self._get_or_create_request_tracker(request)
            if "pdref-" in request.request_id:
                tracker.max_offload_tokens = 0
            return 0, False

        # D receives prompt + P's first answer token. Look up precisely the
        # original prompt, including its partial last LMCache chunk.
        self._reserve_last_token_for_lookup = True
        return super().get_num_new_matched_tokens(request, num_computed_tokens)
