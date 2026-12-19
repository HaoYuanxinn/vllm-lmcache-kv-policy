"""Align real SSE events with API collector puts and engine output batch timestamps."""

import sys
from dataclasses import asdict

from benchmark.decode_probe import ProbeConfig
from profiling.delivery import HEADER
from profiling.evidence import read_jsonl

NS = 1_000_000


class ObservedConfig(ProbeConfig):
    def vllm(self, model):
        return [sys.executable, "-m", "profiling.delivery", *super().vllm(model)[1:]]


class PulseConfig(ObservedConfig):
    def vllm(self, model):
        argv = super().vllm(model)
        return [*argv[:3], "--kvlab-pulse", *argv[3:]]


def observed_config(cfg, *, pulse=False):
    if not isinstance(cfg, ProbeConfig) or cfg.reset or not cfg.invariant:
        raise ValueError("Dual-clock capture needs an explicitly budgeted mixed replay")
    return (PulseConfig if pulse else ObservedConfig)(**asdict(cfg))


def gap(stamps):
    if not stamps or any(type(x) is not int or x < 0 for x in stamps):
        raise ValueError("Unexpected event timestamps")
    deltas = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    if any(x < 0 for x in deltas):
        raise ValueError("Event clock ran backwards")
    return max(deltas) / NS if deltas else None


def align(row, puts=None):
    """Compute three within-layer intervals. Never interpolate missing client token times."""
    stamps, widths = row["event_ns"], row["event_counts"]
    peak = gap(stamps)
    if (
        len(stamps) != len(widths)
        or any(type(w) is not int or w < 1 for w in widths)
        or sum(widths) != row["output_n"]
        or len(row["output_ids"]) != row["output_n"]
        or row["first_ns"] != stamps[0]
        or row["last_ns"] != stamps[-1]
        or not row["sent_ns"] <= stamps[0] <= stamps[-1] <= row["end_ns"]
        or row["merged"] is not (max(widths) > 1)
        or row["itl_ms"]
        != (
            None
            if row["merged"]
            else [(b - a) / NS for a, b in zip(stamps, stamps[1:], strict=False)]
        )
    ):
        raise ValueError("Inconsistent token-bearing SSE events")
    result = dict(
        events=len(stamps),
        widest=max(widths),
        merged_events=sum(w > 1 for w in widths),
        sse_ms=peak,
        core_ms=None,
        api_ms=None,
        max_wait_ms=None,
        max_flush_ms=None,
    )
    if puts is None:
        return result
    counts, ids, core, api = [], [], [], []
    for engine, put, pending, tokens in puts:
        if (
            type(pending) is not int
            or pending < 0
            or len(tokens) != 1
            or type(tokens[0]) is not int
        ):
            raise ValueError("Expected one measured token per put")
        if not pending:
            counts.append(1)
        else:
            if not counts or pending != counts[-1]:
                raise ValueError("Unexplained collector backlog")
            counts[-1] += 1
        core.append(engine)
        api.append(put)
        ids.extend(tokens)
    if ids != row["output_ids"] or counts != widths:
        raise ValueError("API collector and SSE token identities or merge boundaries differ")
    # Engine differences are computed within the engine clock only. Client and API share
    # a Linux monotonic clock on this host. Enforce ordering at every individual event.
    result.update(core_ms=gap(core), api_ms=gap(api))
    start = 0
    waits, flushes = [], []
    for stamp, width in zip(stamps, widths, strict=True):
        end = start + width - 1
        if not row["sent_ns"] <= api[start] <= api[end] <= stamp:
            raise ValueError("API/client event order or clock violation")
        waits.append(stamp - api[start])
        flushes.append(stamp - api[end])
        start = end + 1
    result.update(max_wait_ms=max(waits) / NS, max_flush_ms=max(flushes) / NS)
    return result


def validate(out, mode):
    if mode not in ("dual", "client"):
        raise ValueError("Expected event recording")
    records = read_jsonl(out / "requests.jsonl")
    trace = {}
    if mode == "dual":
        header, *lines = read_jsonl(out / "delivery.jsonl")
        trace = {r["id"]: r["puts"] for r in lines}
        if header != HEADER or len(lines) != len(trace) or set(trace) != {r["id"] for r in records}:
            raise ValueError("Unmatched client or output processor records")
    elif (out / "delivery.jsonl").exists():
        raise ValueError("Unexpected API observer in a client-only run")
    details = {r["id"]: align(r, trace.get(r["id"])) for r in records}
    if not records or len(records) != len(details):
        raise ValueError("Empty or duplicate answers")
    counts = dict(
        answers=len(records),
        tokens=sum(r["output_n"] for r in records),
        api_puts=sum(map(len, trace.values())),
        sse_events=sum(r["events"] for r in details.values()),
        merged_events=sum(r["merged_events"] for r in details.values()),
        merged_answers=sum(r["merged"] for r in records),
        widest=max(r["widest"] for r in details.values()),
    )
    return counts, details
