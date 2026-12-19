"""Freeze the paired measurement repeat and exercise the cross-snapshot chain."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ops.batch import build_id, digest, dump, read, spec_id
from ops.refinement import verify_origin
from ops.study_queue import original_worker, stream_plan
from profiling.public_plan import CHAT, REPEATS, TESTS, verify_rates

CFG = Path(__file__).resolve().parents[1] / "configs"


class RepeatTest(unittest.TestCase):
    def test_paired_inputs_arguments_and_reversed_order(self):
        for repeat, parent in REPEATS.items():
            if not (CFG / (repeat + ".json")).exists():
                self.skipTest("Public comparison has not been selected in this snapshot")
            before = stream_plan(parent, CFG)
            after = stream_plan(repeat, CFG)
            self.assertEqual(after, read(CFG / (repeat + ".json")))
            expected = []
            for w in TESTS:
                groups = [
                    g for g in before["groups"] if w in g["argv"] and g["argv"][-3] in ("C", "T")
                ]
                self.assertEqual(len(groups), 2)
                expected.extend(reversed(groups))
            self.assertEqual(expected, after["groups"])
            for k in set(before["context"]) - {
                "files",
                "phase",
                "experiment",
                "candidates",
                "primary",
            }:
                self.assertEqual(before["context"][k], after["context"][k])
            self.assertEqual(
                after["context"]["files"],
                {**before["context"]["files"], parent + ".json": digest(CFG / (parent + ".json"))},
            )
        with self.assertRaisesRegex(ValueError, "original public"):
            verify_rates(CFG, Path("absent"), {"repeat-chat"})

    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.code = self.root / "new"
        self.cfg = self.code / "configs"
        self.cfg.mkdir(parents=True)
        self.worker = self.root / "src" / "original"
        (self.worker / "configs").mkdir(parents=True)
        self.item = dict(id="A-test1-C")
        self.plan = dict(context=dict(phase=CHAT), groups=[self.item])
        for d in (self.worker, self.code):
            dump(d / "configs" / "public-chat.json", self.plan)
        dump(self.cfg / "repeat-chat.json", dict(follow=CHAT))
        self.version, self.coordinator = build_id(self.worker), build_id(self.code)
        self.worker = self.worker.rename(self.root / "src" / self.version[:12])
        self.job = "trial4-public-chat"
        self.folder = self.root / "runs" / self.job
        self.series = self.root / "series" / "trial4"
        self.series.mkdir(parents=True)
        (self.folder / self.item["id"]).mkdir(parents=True)
        dump(self.series / "plan.json", dict(code=self.version, name="trial4", steps=[CHAT]))
        dump(self.folder / "manifest.json", self.plan)
        dump(self.folder / "status.json", dict(state="complete"))
        self.stamp = self.folder / self.item["id"] / "complete.json"
        dump(
            self.stamp,
            dict(
                signature=spec_id(
                    dict(code=self.version, context=self.plan["context"], item=self.item)
                )
            ),
        )
        self.receipt = self.series / (CHAT + ".json")
        dump(
            self.receipt,
            dict(job=self.job, receipts=spec_id({self.item["id"]: digest(self.stamp)})),
        )

    def select(self, parent="trial4"):
        return original_worker(self.root, self.code, parent, "repeat-chat", self.coordinator)

    def test_prior_worker_and_receipts(self):
        worker, anchor = self.select()
        self.assertEqual((worker, anchor["worker"]), (self.worker, self.version))
        self.assertEqual(anchor["receipt"], digest(self.receipt))
        for unsafe in ["", "../trial4", "a/b"]:
            with self.assertRaisesRegex(ValueError, "KVLAB_REPEAT_OF"):
                self.select(unsafe)
        dump(self.stamp, dict(read(self.stamp), attempt="another"))
        with self.assertRaisesRegex(ValueError, "receipts"):
            self.select()
        dump(self.stamp, dict(signature="another"))
        with self.assertRaisesRegex(ValueError, "signature"):
            self.select()
        dump(worker / "configs" / "other.json", {})
        with self.assertRaisesRegex(ValueError, "original worker"):
            self.select()

    def test_offline_chain_binds_both_snapshots(self):
        _, anchor = self.select()
        (self.root / "sources").mkdir()
        with ZipFile(self.root / "sources" / (self.coordinator + ".zip"), "x") as z:
            for file in self.cfg.iterdir():
                z.write(file, "configs/" + file.name)
        row = dict(job="trial6-repeat-chat", code=self.version)
        rows = [
            row,
            dict(job=self.job, code=self.version, receipt=digest(self.receipt)),
            dict(job="trial5-logs-smoke", code=self.coordinator),
        ]
        (self.root / row["job"]).mkdir()
        proof = self.root / row["job"] / "receipt.json"

        def check():
            verify_origin(self.root, self.cfg, "repeat-chat", row, rows)

        dump(proof, dict(origin=anchor))
        check()
        for k in anchor:
            dump(proof, dict(origin=dict(anchor, **{k: "changed"})))
            with self.assertRaisesRegex(ValueError, "worker and receipt"):
                check()
        dump(proof, dict(origin=anchor))
        dump(self.cfg / "repeat-chat.json", {})
        with self.assertRaisesRegex(ValueError, "coordinator configuration"):
            check()
