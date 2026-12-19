import asyncio
import gc
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmark.delivery import NS, observed_config
from benchmark.mixed import config
from ops.batch import read
from ops.study_queue import guard, stream_plan
from profiling.episodes import long_intervals, overlapping
from profiling.evidence import read_jsonl
from profiling.loop_health import align, loop_records, states, summarize
from profiling.pulse import HEADER, POLL_NS, Pulse, state
from profiling.pulse_report import GRID, SEEDS, SMOKE, deployments


def trace(role, pid):
    head = dict(HEADER, role=role, pid=pid, tid=pid, loop="loop", gc_enabled=True)
    values = [0, 10, 20, 150, 160, 170, 180, 1210]
    return [head] + [
        [
            i,
            t * NS,
            i * 4,
            i * 8,
            i * 3,
            3 + i,
            t * NS + 1,
            [[2, 28 * NS, 66 * NS, pid]] if i == 3 else [],
        ]
        for i, t in enumerate(values)
    ]


class LoopTests(TestCase):
    def test_event_loop_clock_section(self):
        from profiling.clock_plot import section

        item = dict(
            offset_ms="0",
            start_ns="40000000",
            end_ns="150000000",
            api_overlap_ms=110,
            client_overlap_ms=110,
            api_observations=1,
            client_observations=1,
            api_uninterruptible=1,
            client_uninterruptible=0,
        )
        probes = [
            (50 * NS, ("R", "running"), ("D", "wait"), 51 * NS),
            (149 * NS, ("D", "wait"), ("D", "wait"), 151 * NS),
        ]
        clocks = {who: trace(who, i) for i, who in enumerate(["api", "client"], 1)}
        duration, lanes = section(item, 0, clocks, probes)
        self.assertEqual(duration, 110 * NS)
        self.assertEqual(lanes[0][0], [(10 * NS, "D")])
        with self.assertRaisesRegex(ValueError, "Thread observations"):
            section(dict(item, api_overlap_ms=90), 0, clocks, probes)

    def test_common_overlap_not_connected_union(self):
        def span(rid, a, b):
            return dict(id=rid, start=a, end=b)

        spans = [span(4, 35, 45), span(2, 20, 40), span(3, 8, 30), span(1, 0, 11)]
        result = [[p["id"] for p in group] for group in overlapping(spans)]
        self.assertEqual(result, [[1, 3], [2, 4]])
        with self.assertRaises(ValueError):
            list(overlapping([span("same", 10, 20), span("same", 12, 23)]))
        r = dict(id="a", key="b", event_ns=[0, 100 * NS, 200 * NS + 1], event_counts=[1, 1, 2])
        [e] = list(long_intervals([r]))
        self.assertEqual((e["event"], e["width"]), (3, 2))

    def test_timer_brackets_and_gc_against_shift(self):
        begin, end = 2 * NS, 1190 * NS
        a = trace("api", 73)
        # No comparator stall. Keep a complete record for the entire shifted interval.
        a = a[:-1] + [
            [i, (i * 10 + 120) * NS, i * 4, i * 8, i * 3, 3 + i, (i * 10 + 120) * NS + 1, []]
            for i in range(7, 110)
        ]
        api = loop_records(a, "api", 73, begin, end)
        self.assertEqual(api.coverage["gc_long"], 1)
        header = dict(client=33, api=73, poll_ns=POLL_NS)
        s = [
            [t * NS, ["S", "idle"], ["D", "unknown"], t * NS + 1] for t in [0, 40, 107, 1090, 1200]
        ]
        pid, points = states([header, *s], 73, begin, end)
        self.assertEqual(pid, 33)
        episode = dict(start_ns=20 * NS, end_ns=126 * NS)
        r, f = align(episode, begin, end, api, api, points)
        self.assertTrue(r["api_late"] and r["api_gc"])
        self.assertEqual(r["api_uninterruptible"], 2)
        self.assertFalse(f["api_late"] or f["api_gc"])
        self.assertEqual(f["offset_ms"], 1000)
        self.assertEqual(summarize([r, f])["gc"], 1)
        self.assertEqual(summarize([])["episodes"], 0)
        with self.assertRaises(ValueError):
            states([header, *s[:-1]], 73, begin, end)
        for invalid in [a[:-4], a[:2] + a[3:], [dict(a[0], pid=88), *a[1:]]]:
            with self.assertRaises(ValueError):
                loop_records(invalid, "api", 73, begin, end)

    def test_state_minimization(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            d = Path(temp)
            (d / "stat").write_text("1 (name (space) >) D 1234")
            (d / "wchan").write_text("bad path /x/")
            self.assertEqual(state(d), ("D", "unknown"))
            (d / "wchan").write_text("wait_on_page")
            self.assertEqual(state(d), ("D", "wait_on_page"))

    def test_balanced_arms_and_opt_in(self):
        guard("newloop", [SMOKE, GRID])
        with self.assertRaises(ValueError):
            guard("newloop", [GRID, SMOKE])
        for stage in (SMOKE, GRID):
            self.assertEqual(
                stream_plan(stage, Path("configs")), read(Path("configs") / (stage + ".json"))
            )
        self.assertEqual(
            [x[1] for x in list(deployments(GRID))[::2]], ["base", "timer", "base", "timer"]
        )
        self.assertEqual(len(SEEDS), 4)
        x = config("C", 4 << 30, 4, False, Path("configs"), batch_tokens=512)
        dual = observed_config(x).vllm("model")
        enabled = observed_config(x, pulse=True).vllm("model")
        self.assertEqual(enabled[:3] + enabled[4:], dual)
        self.assertEqual(enabled[3], "--kvlab-pulse")

    @unittest.skipUnless(sys.platform == "linux", "Linux per-thread timers")
    def test_linux_clock_and_cleanup(self):
        async def run(root):
            with Pulse(root, "api"):
                await asyncio.sleep(0.09)

        before = list(gc.callbacks)
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            asyncio.run(run(root))
            records = read_jsonl(root / "pulse-api.jsonl")
            self.assertGreaterEqual(len(records), 3)
            info = loop_records(records, "api", os.getpid(), records[1][6], records[-1][1])
            self.assertEqual(info.coverage["samples"], len(records) - 2)
        self.assertEqual(before, gc.callbacks)
