"""Counterexamples to assigning a client pause to the single slowest GPU token."""

from collections import Counter
from unittest import TestCase

from benchmark.delivery import NS
from profiling.silence import increment, spans


def replay(puts, arrivals, widths, core=None):
    ids = list(range(len(puts)))
    pending = [i for width in widths for i in range(width)]
    if core is None:
        core = puts
    # Different clock origin. Only core-to-core differences should be used.
    events = [
        [c * NS + 900 * NS, v * NS, k, [j]]
        for j, (v, k, c) in enumerate(zip(puts, pending, core, strict=True))
    ]
    item = dict(
        sent_ns=5 * NS,
        end_ns=arrivals[-1] * NS + 1,
        first_ns=arrivals[0] * NS,
        last_ns=arrivals[-1] * NS,
        event_counts=widths,
        event_ns=[t * NS for t in arrivals],
        output_n=len(puts),
        output_ids=ids,
        merged=max(widths) > 1,
        itl_ms=None
        if max(widths) > 1
        else [b - a for a, b in zip(arrivals, arrivals[1:], strict=False)],
    )
    return list(spans(item, events))


class EventIdentity(TestCase):
    def test_one_long_silence_can_span_multiple_short_transitions(self):
        first, g = replay([10, 75, 125], [14, 126], [1, 2])
        self.assertEqual(first["component"], "first")
        self.assertEqual(g["component"], "combined")
        self.assertEqual(g["api_peak_ms"], 65)
        self.assertEqual(g["sse_ms"], 112)
        self.assertEqual(g["api_span_ms"], 115)
        self.assertEqual(g["change_ms"], -3)
        self.assertEqual(g["core_over"], 0)

    def test_intervals_on_different_clocks(self):
        _, a, b = replay([10, 80, 198], [11, 120, 202], [1, 1, 1])
        self.assertEqual((a["sse_ms"], a["api_span_ms"], a["change_ms"]), (109, 70, 39))
        self.assertEqual(a["component"], "delivery_delta")
        self.assertEqual(b["component"], "within")
        self.assertEqual(b["coincident_over"], 1)
        c = Counter()
        for v in (a, b):
            increment(c, v)
        self.assertEqual((c["long_delta"], c["long_core_steps_in_short"]), (1, 1))

    def test_first_event_and_misaligned_peaks(self):
        seq = replay([10, 131, 250, 255], [135, 260], [2, 2], core=[1, 110, 117, 230])
        c = Counter()
        for s in seq:
            increment(c, s)
        self.assertEqual(seq[1]["component"], "api_gap")
        self.assertEqual(c["first_merged"], 1)
        self.assertEqual(c["displayed_intervals"], 1)
        self.assertEqual(c["token_intervals"], 3)
        self.assertEqual(c["long_displayed_with_core"], 1)
        self.assertEqual(c["long_displayed_with_matching_step"], 0)
        self.assertEqual(c["long_core_steps_in_first"], 1)

    def test_no_interpolated_silence_with_single_frame(self):
        [s] = replay([10, 230], [260], [2])
        self.assertIsNone(s["sse_ms"])
        self.assertEqual(s["core_over"], 1)
        self.assertEqual(s["component"], "first")
        _, s = replay([10, 110], [12, 112], [1, 1])
        self.assertEqual(s["component"], "within")
        self.assertEqual(s["api_over"], 0)
