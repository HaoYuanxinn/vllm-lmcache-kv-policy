"""Retire an unallocated lookup on the pinned single-server MP adapter."""

import logging
from time import monotonic_ns

logger = logging.getLogger(__name__)


def retire_lookup(adapter, request_id, tracker, pending_state):
    """Only PREFETCHING still owns a lookup. After allocation the worker owns it.

    A completed QUERY can have transferred ownership to the session even if
    the scheduler hasn't seen its reply yet. Close and drain the old RPCs,
    then let MP resolve the actual locks against its own hit and APC floor.
    Never infer a range from global occupancy, and never retry a reference
    decrement after an ambiguous RPC failure.
    """
    if tracker is None or tracker.state != pending_state:
        return None
    lookup = adapter._lookups.get(request_id)
    if lookup is None:
        return None
    started = monotonic_ns()
    key = lookup._key
    extras = tuple(tracker.pending_free_ranges)
    record = dict(
        req=request_id,
        start=key.start,
        end=key.end,
        hit=lookup.get_result(),
        extra_ranges=extras,
        begin_ns=started,
    )
    try:
        chunk = adapter.lmcache_tokens_per_chunk
        if (
            adapter.tp_size != 1
            or len(adapter.req_clients) != 1
            or chunk != 256
            or key.request_id != request_id
            or not 0 <= key.start <= key.end
            or key.start % chunk
            or key.end % chunk
            or any(not 0 <= a < b <= key.end or a % chunk or b % chunk for a, b in extras)
        ):
            raise ValueError("Unexpected MP lookup ownership or alignment")
        if not adapter.is_healthy:
            raise ConnectionError("MP unavailable during cancellation")
        expired = lookup.drain()
        if expired is not None:
            adapter._mark_lookup_timed_out(expired)
            raise TimeoutError("Lookup RPC still pending")
        client = next(iter(adapter.req_clients.values()))
        # Wait for this specific FREE before upstream sends END_SESSION.
        # An acknowledgement alone does not prove the prefetch has drained.
        client.free_lookup_locks(key, adapter.tp_size, extras).result(timeout=adapter._mq_timeout)
        record["status"] = "ack"
    except Exception as error:
        record["status"] = type(error).__name__
        logger.exception("Unable to confirm pending MP lookup release")
    finally:
        adapter.cleanup_lookup_result(request_id)
        record["end_ns"] = monotonic_ns()
    return record
