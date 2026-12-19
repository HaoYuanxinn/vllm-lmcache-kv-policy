import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmark.mixed import io_totals
from ops.batch import digest, dump
from policy.core import Features
from profiling.evidence import transfers_by_request
from profiling.store_followup import (
    FOUR,
    OBJECT_BYTES,
    check_transfer,
    event_index,
    first_plans,
    followup,
    thresholds,
    trace,
)


def job(idx, x, ns):
    plan = dict(
        job=idx,
        ns=ns,
        searched=x.searched,
        memory=x.memory,
        full=x.full,
        disk=x.disk,
        action="memory" if x.disk else "full",
    )
    return dict(
        job=idx,
        req="r",
        requested=x.searched,
        plans=[plan],
        l1=x.memory,
        l2=0,
        loaded_objects=0,
    )


def lookup(tokens, engine):
    return dict(
        event="MP_LOOKUP_PREFETCH_END",
        session="r",
        meta=dict(requested_tokens=tokens, engine_hit_tokens=engine),
    )


def visit(key, x, ns, transfers=()):
    j = job(ns, x, ns)
    r = dict(key=key, doc="doc", shared=1024, cached=16, jobs=[j], transfers=list(transfers))
    return r, j, j["plans"][0], x, {}


def example(end=20, blocks=4, between=False, next_blocks=4):
    source = visit("a", FOUR, 10, [dict(key="a#1", direction="store", count=blocks)])
    other = dict(key="b", doc="doc", jobs=[], transfers=[])
    if between:
        other["transfers"].append(dict(key="b#1", direction="store", count=4))
    x = Features(4, next_blocks, 4, 4 - next_blocks)
    last = visit("c", x, 30, [dict(key="c#1", direction="retrieve", count=4)])
    rows = [last[0], other, source[0]]
    return next(followup(1, "S", rows, [last, source], {"a#1": end, "b#1": 25}))


class StoreFollowupTests(TestCase):
    def test_lookup_join_retains_both_lengths_and_ignores_replan(self):
        jobs = [job(0, Features(1, 0, 1, 1), 10), job(1, FOUR, 20)]
        jobs[0]["plans"].append(jobs[1]["plans"][0])
        lookups, _ = event_index([lookup(1024, 16), lookup(256, 832)])
        records = list(first_plans([{"jobs": jobs}], lookups))
        self.assertEqual([x[4]["engine_hit_tokens"] for x in records], [832, 16])
        self.assertEqual([x[3].disk for x in records], [1, 4])
        for events in ([lookup(1024, 16)], [lookup(1024, 16), lookup(256, 832), lookup(256, 16)]):
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                list(first_plans([{"jobs": jobs}], event_index(events)[0]))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(first_plans([{"jobs": jobs + jobs}], lookups))

    def test_threshold_replay_uses_extra_not_read_count(self):
        bridge = Features(16, 4, 16, 1)
        hist = Counter([3, 4, 4, 5, bridge.extra, 32])
        rows = list(thresholds("all", hist, 4))
        self.assertEqual([rows[i]["changed_vs_T"] for i in (3, 4, 5, 12)], [2, 0, 1, 2])
        self.assertEqual(rows[4]["declined"], 3)
        self.assertEqual(rows[16]["offers"], 6)

    def test_followup_orders_by_plan_and_separates_observation_from_evidence(self):
        clean = example()
        self.assertEqual((clean["key"], clean["next_key"]), ("a", "c"))
        self.assertEqual(clean["store_then_full_l1"], 1)
        self.assertEqual(example(next_blocks=2)["outcome"], "partial_l1")
        for params in (dict(blocks=0), dict(end=31), dict(between=True)):
            with self.subTest(params=params):
                hit = example(**params)
                self.assertEqual(hit["outcome"], "full_l1")
                self.assertEqual(hit["store_then_full_l1"], 0)

    def test_same_request_is_not_a_later_document_reuse(self):
        first = visit("a", FOUR, 10)
        second = visit("a", Features(1, 1, 1, 0), 15)
        first[0]["jobs"].append(second[1])
        result = list(followup(1, "T", [first[0]], [first, second], {}))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["outcome"], "no_next")
        self.assertIsNone(result[0]["next_key"])

    def test_mp_transfer_units_and_zero_bytes(self):
        check_transfer(dict(direction="store", count=0, bytes=0, tokens=0))
        with self.assertRaisesRegex(ValueError, "units"):
            check_transfer(dict(direction="store", count=4, bytes=OBJECT_BYTES, tokens=256))

    def test_mp_and_adapter_are_independent_and_tamper_fails(self):
        rid = "kv" + "a" * 24
        adapter = dict(adapter_index=0, l2_name="fs_native", task_id=7)
        events = []

        def emit(name, **meta):
            ns = len(events) + 1
            events.append(dict(kind="event", event=name, meta=meta, session=rid, ns=ns, ts=ns))

        for direction, k in (("STORE", "stored_count"), ("RETRIEVE", "retrieved_count")):
            emit(f"MP_{direction}_START", transfer_key=direction)
            emit(
                f"MP_{direction}_END",
                transfer_key=direction,
                num_tokens=256,
                total_bytes=OBJECT_BYTES,
                **{k: 1},
            )
        emit("L2_STORE_SUBMITTED", **adapter, key_count=1, total_bytes=OBJECT_BYTES)
        emit(
            "L2_STORE_COMPLETED", **adapter, succeeded_count=1, failed_count=0, bytes_transferred=0
        )
        with TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            mp = path / "mp.jsonl"
            mp.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            dump(
                path / "window.json",
                dict(first_ns=0, drained_ns=10, host_drained=dict(write_bytes=99)),
            )
            dump(path / "complete.json", dict(hashes={mp.name: digest(mp)}))
            dump(path / "result.json", dict(events=io_totals(mp, 0, 10)))
            rows = [dict(id=rid, jobs=[], transfers=transfers_by_request(mp)[rid])]
            tally = trace(path, rows)
            self.assertEqual(tally["mp_total"], 2 * OBJECT_BYTES)
            self.assertEqual(tally["l2_submitted"], OBJECT_BYTES)
            self.assertEqual(tally["l2_new"], 0)
            self.assertEqual(tally["repeated_keys"], 1)
            self.assertEqual(tally["device_write"], 99)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                trace(path, rows + rows)
            mp.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest"):
                trace(path, rows)
