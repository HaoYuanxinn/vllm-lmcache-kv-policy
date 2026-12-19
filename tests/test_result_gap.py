import unittest

from profiling.result_gap import capture, summarize


class GapTests(unittest.TestCase):
    def test_delayed_callback_and_multiple_notifications(self):
        events = [
            dict(kind="load", start_ns=30, job=9),
            dict(kind="load", start_ns=80, job=9),
            dict(
                kind="event",
                ns=120,
                event="L2_PREFETCH_LOAD_COMPLETED",
                meta=dict(request_id=9, loaded_count=1),
            ),
            dict(
                kind="event",
                ns=50,
                event="L2_PREFETCH_LOAD_COMPLETED",
                meta=dict(request_id=9, loaded_count=2),
            ),
        ]
        job = dict(job=9, loaded_objects=3, load_to_result_ms=80 / 10**6)
        reply = dict(id="r", key="question-3", jobs=[job])
        ref = {9: ("r", 1, 110)}
        result = list(capture(events, [reply], ref))
        self.assertEqual(result[0]["callback_to_result_ms"], -10 / 10**6)
        self.assertEqual(result[0]["notifications"], 2)
        self.assertEqual(summarize(result)["negative"], 1)
        self.assertEqual(summarize(result)["cells"], 3)
        with self.assertRaises(ValueError):
            list(capture(events, [reply, reply], ref))
        with self.assertRaises(ValueError):
            list(capture(events[:-1], [reply], ref))

    def test_count_unresolved_loads_without_inventing_durations(self):
        rows = [
            dict(cells=1, callback_ns=7, result_ns=None),
            dict(
                cells=1,
                callback_ns=7,
                result_ns=1000000007,
                to_callback_ms=12,
                callback_to_result_ms=1000,
                load_to_result_ms=1012,
            ),
        ]
        summary = summarize(rows)
        self.assertEqual((summary["jobs"], summary["missing"], summary["long"]), (2, 1, 1))
        self.assertEqual(summary["load_to_result_ms_p50"], 1012)
        self.assertIsNone(summarize([])["load_to_result_ms_p95"])
