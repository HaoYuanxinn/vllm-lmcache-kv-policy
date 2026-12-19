import itertools
import unittest
from collections import Counter
from pathlib import Path

from benchmark.contention import (
    FILL_BLOCKS,
    FILLERS,
    GRID,
    PROFILE,
    RATE,
    SEEDS,
    SMOKE,
    check,
    layouts,
    prepare,
)
from benchmark.prompts import prefix_length
from ops.batch import read, spec_id
from ops.study_queue import stream_plan
from profiling.contention import deployments
from profiling.contention_steps import account, compare, reduce_rows, split
from profiling.protocol import expected_profile


def case(arm, suffix=257, missing=False):
    """A real shape with miniature clocks: one main request and one one-token decode."""
    take = arm == "C" or (arm == "V" and (suffix // 256) % 2)
    n = suffix + 256 - int(take) * 256
    p = dict(
        searched=1 + suffix // 256, memory=0, full=1, disk=1, action="full" if take else "memory"
    )
    j = dict(plans=[p], loaded_objects=int(take))
    r = dict(
        id="x",
        key="target",
        cached=256 * int(take),
        prompt_n=suffix + 256,
        output_n=2,
        sent_ns=5,
        first_ns=70,
        jobs=[] if missing else [j],
        ttft_ms={"C": 7, "E": 8, "V": 6}[arm],
    )
    q = dict(id="y", cached=0, prompt_n=1, output_n=2, sent_ns=1, first_ns=8)
    parts = [{"y": 1}, {"y": 1, "x": min(n, 511)}]
    while n > 511:
        n -= 511
        parts.append({"x": min(n, 511)})
    parts.append({"x": 1})
    events = [dict(base="AsyncScheduler", pid=2)]
    for i, a in enumerate(parts):
        events.append(dict(start_ns=5 + 4 * i, end_ns=7 + 4 * i, assigned=a))
    engine = {"local_compute": r["prompt_n"] - r["cached"], "num_preemptions_total": 0}
    return [r], [r, q], events, engine


class ContentionTests(unittest.TestCase):
    def test_design_orders_and_layout_balance(self):
        cfg = Path("configs")
        for name in (GRID, SMOKE):
            self.assertEqual(read(cfg / (name + ".json")), stream_plan(name, cfg))
            for g in stream_plan(name, cfg)["groups"]:
                self.assertEqual(expected_profile(g["argv"]), PROFILE)
        self.assertEqual(expected_profile(["-m", "benchmark.mixed"]), "original")
        self.assertEqual(
            expected_profile(["-m", "benchmark.mixed", "--profile", "branches"]), "branches"
        )
        self.assertEqual(expected_profile(["-m", "benchmark.bailian", "--trace", "A"]), "bailian-A")
        groups = list(deployments(GRID))
        orders = {tuple(a for s, a in groups if seed == s) for seed in SEEDS[GRID]}
        self.assertEqual(orders, set(itertools.permutations("CEV")))
        w, t = prepare(SEEDS[GRID][0])
        self.assertEqual((len(t), len(w)), (72, 72 + FILLERS))
        stems = {p.query.doc: p for p in w}
        self.assertEqual(sum(x.query.blocks == FILL_BLOCKS for x in w), FILLERS)
        counts = Counter()
        for p in t:
            self.assertEqual(prefix_length(p.ids, stems[p.query.doc].ids), 256)
            counts[divmod(len(p.ids) - 256, 256), p.query.output] += 1
        self.assertEqual(counts, {(xy, n): 2 for xy in layouts() for n in (32, 128)})
        self.assertEqual(t[0].offset_ns, 0)
        self.assertEqual(t[-1].offset_ns, round(71 / RATE * 1e9))

    def test_exact_trajectory(self):
        seed = SEEDS[SMOKE][0]
        w, t = prepare(seed)
        trajectory = [p.spec() for p in w + t]
        summary = dict(
            profile=PROFILE,
            seed=seed,
            rate=RATE,
            concurrency=None,
            batch_tokens=512,
            table_sha256=None,
            trajectory=spec_id(trajectory),
        )
        rows = [
            dict(p.spec(), output_n=p.query.output, shared=256, skip=False, response_id=p.query.rid)
            for p in t
        ]
        check(summary, trajectory, rows, len(w))
        rows[1]["offset_ns"] += 1
        with self.assertRaises(ValueError):
            check(summary, trajectory, rows, len(w))

    def test_prompt_and_competing_tokens(self):
        _, raw, steps, engine = case("E")
        x = split(steps, raw)["x"]
        self.assertEqual(
            (x["steps"], x["allocations"], x["other"], x["decode_steps"]), (2, "511 2", "1 0", 1)
        )
        engine["local_compute"] += 1
        with self.assertRaises(ValueError):
            list(account([raw[0]], raw, steps, engine, 1, "E"))
        steps[2]["assigned"]["y"] += 1
        with self.assertRaises(ValueError):
            split(steps, raw)

    def test_full_subset_and_counterexample_retained(self):
        all_rows = []
        for i, suf in enumerate((257, 255, 513)):
            for arm in "CEV":
                r = next(account(*case(arm, suf, missing=i == 2 and arm == "C"), 1, arm))
                all_rows.append(dict(r, id=str(i)))
        pairs = list(compare(all_rows))
        self.assertEqual([p["matched"] for p in pairs], [True, True, False])
        self.assertEqual([p["observed"] for p in pairs], [1, 0, 0])
        totals = next(reduce_rows(pairs))
        self.assertEqual((totals["n"], totals["exact"], totals["V_earlier"]), (3, 2, 3))
        # At a 255-token residual, two other prompt tokens leave room
        # for only 510 prefill tokens. The isolated no-spill prediction fails.
        raw, all_raw, events, engine = case("E", 255)
        for k in ("prompt_n", "output_n"):
            all_raw[1][k] = 1
        events[2]["assigned"]["x"] = 510
        events[2]["assigned"].pop("y")
        events[2]["assigned"]["z"] = 2
        all_raw.append(dict(all_raw[1], id="z", prompt_n=2, first_ns=22))
        events.insert(-1, dict(start_ns=12, end_ns=12, assigned={"x": 1}))
        changed = next(account(raw, all_raw, events, engine, 1, "E"))
        all_rows[4] = dict(changed, id="1")
        self.assertFalse(list(compare(all_rows))[1]["exact"])
        with self.assertRaises(ValueError):
            list(compare(all_rows[:-1]))
        with self.assertRaises(ValueError):
            list(compare(all_rows + [all_rows[-1]]))

    def test_missing_decode_and_inconsistent_phases(self):
        _, raw, events, _ = case("E")
        with self.assertRaises(ValueError):
            split(events[:-1], raw)
        raw[0]["first_ns"] = 10
        with self.assertRaises(ValueError):
            split(events, raw)
