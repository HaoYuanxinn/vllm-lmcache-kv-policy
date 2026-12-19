import sqlite3
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from ops.batch import read
from ops.study_queue import stream_plan
from profiling.batch_gpu import WORKER, extract, join, label, union_ns, verify_batches
from profiling.link_report import GRID, SMOKE

PROC = (1 << 24) + 72
TID = (PROC << 24) + 75
PID = PROC << 24
CFG = Path(__file__).resolve().parents[1] / "configs"


def trace():
    return dict(
        schema="batch-launch-v1",
        ranges=[[label(0), 100, 200, TID], [label(1), 240, 260, TID]],
        launches=[
            [TID, 1, 130, 150, 0, "cudaGraphLaunch"],
            [TID + 1, 2, 132, 145, 0, "cudaLaunchKernel"],
            [TID, 3, 245, 259, 0, "cuLaunchKernelEx"],
        ],
        kernels=[
            [PID, 1, 144, 185, 8, 3],
            [PID, 1, 155, 215, 9, 3],
            [PID, 2, 170, 194, 4, 0],
            [PID, 3, 288, 315, 8, 0],
        ],
    )


class TestLinks(unittest.TestCase):
    def test_projection_excludes_other_process_and_keeps_graph_nodes(self):
        data = trace()
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS(text TEXT, textId INTEGER, start INTEGER, end INTEGER, globalTid INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid INTEGER,correlationId INTEGER,start INTEGER,
                end INTEGER,streamId INTEGER,graphId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid INTEGER,correlationId INTEGER,start INTEGER,
                end INTEGER,returnValue INTEGER,nameId INTEGER);
            """)
            for i, (name, a, b, tid) in enumerate(data["ranges"]):
                db.execute("INSERT INTO StringIds VALUES (?,?)", (i, name))
                db.execute(
                    "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)",
                    (name if i else None, None if i else 0, a, b, tid),
                )
            for i, r in enumerate(data["launches"], 10):
                db.execute("INSERT INTO StringIds VALUES (?,?)", (i, r[-1]))
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?,?)", (*r[:-1], i)
                )
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)",
                data["kernels"] + [[PID + (1 << 24), 1, 140, 200, 2, 3]],
            )
            picked = extract(db)
            self.assertEqual(
                {k: list(map(list, v)) if k != "schema" else v for k, v in picked.items()}, data
            )
        batches = join(picked)
        self.assertEqual(len(batches[label(0)]), 2)
        self.assertEqual(len(batches[None]), 1)
        self.assertEqual(batches[label(1)][0][0], 288)
        union = union_ns([e[:2] for e in batches[label(0)]])
        self.assertEqual(union, 71)
        self.assertEqual(union_ns([(17, 31), (13, 21), (3, 9)], (12, 22)), 9)

    def test_refuse_ambiguous_or_unbacked_launch(self):
        for typ, row, key, value in [
            ("launches", 1, 1, 1),
            ("kernels", 1, 1, 4),
            ("kernels", 1, 0, PID + (1 << 24)),
            ("ranges", 1, 0, label(2)),
            ("ranges", 1, 1, 199),
            ("launches", 0, 4, 1),
            ("kernels", 1, 2, 50),
            ("kernels", 1, 3, 150),
        ]:
            obj = trace()
            obj[typ][row][key] = value
            with self.subTest(typ=typ, row=row, key=key), self.assertRaises(ValueError):
                join(obj)

    def test_clock_and_worker_assignment(self):
        mapping = {"clock_offset_ns": [5, 15]}
        calls = [
            dict(pid=72, worker=WORKER),
            dict(label=label(0), assigned={"a": 21}, thread=75, start_ns=90, end_ns=190),
            dict(label=label(1), assigned={"b": 11}, thread=75, start_ns=230, end_ns=250),
        ]
        steps = [
            dict(pid=72),
            dict(end_ns=88, assigned={"a": 21}),
            dict(end_ns=201, assigned={"b": 11}),
        ]
        self.assertEqual(verify_batches(steps, calls, trace(), mapping), calls[1:])
        for k, v in (
            ("thread", 76),
            ("label", label(7)),
            ("start_ns", 98),
            ("end_ns", 101),
            ("assigned", {"z": 21}),
        ):
            mutated = deepcopy(calls)
            mutated[1][k] = v
            with self.assertRaises(ValueError):
                verify_batches(steps, mutated, trace(), mapping)
        with self.assertRaises(ValueError):
            verify_batches(steps[1:], calls, trace(), mapping)

    def test_predeclared_link_design(self):
        for stage in (SMOKE, GRID):
            self.assertEqual(read(CFG / (stage + ".json")), stream_plan(stage, CFG))
        self.assertEqual(len(stream_plan(GRID, CFG)["groups"]), 16)
