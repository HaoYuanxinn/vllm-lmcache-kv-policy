import csv
import json
import sqlite3
import subprocess
import sys
import tarfile
import unittest
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import decode_probe
from benchmark.prompts import CHUNK, ids_digest
from ops.batch import dump, read
from profiling import capture, diag_export
from profiling.evidence import request_id
from profiling.step_trace import correlate

MS = 1_000_000


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def fixture(folder, *, steps=False, gpu=False, token=7):
    """Synthesize one recomputed target and one uninterrupted 96-token observer."""
    folder.mkdir()
    d = decode_probe.design("D", 99, 2048, [4], [1], 1, 0)
    cfg = decode_probe.setup(d, 0)
    doc = decode_probe.trials(d)[0]["doc"]
    n = 4 * CHUNK
    a, b, obs = [1] * n + [2] * 32, [1] * n + [3] * 32, [5] * 128
    dump(folder / "design.json", d)
    dump(
        folder / "stack.json", dict(cfg=asdict(cfg), vllm=cfg.vllm("/private/model"), mp="private")
    )
    lines(folder / "inputs.jsonl", [dict(doc=doc, prefix=n, a=a, b=b, probes=[obs])])

    def row(rid, prompt, sent, count=1):
        times = [sent + MS * (i + 1) for i in range(count)]
        return dict(
            id=rid,
            ok=True,
            response_id="cmpl-" + rid,
            skip=False,
            prompt_n=len(prompt),
            prompt_sha256=ids_digest(prompt),
            output_ids=[token] * count,
            sent_ns=sent,
            first_ns=times[0],
            last_ns=times[-1],
            end_ns=times[-1] + 1,
            finish_reason="length",
            merged=False,
            itl_ms=[1.0] * (count - 1),
            ttft_ms=1.0,
            tpot_ms=1.0 if count > 1 else None,
            scheduled_ns=None,
            late_ms=None,
            token_ns=times,
            event_ns=times,
            event_counts=[1] * count,
        )

    prime = row(request_id(doc, "prime"), a, 0)
    prime["engine"] = dict(local_compute=len(a))
    observer = row(request_id(doc, "observer", 0), obs, 2 * MS, decode_probe.TOKENS)
    trigger = observer["event_ns"][decode_probe.TRIGGER - 1]
    sent = trigger + MS // 4
    rid = request_id(doc, "target")
    target = row(rid, b, sent)
    target.update(
        trigger_ns=trigger,
        eviction=dict(ok=True, skipped=0, deleted=4),
        block=dict(read_bytes=0),
        engine=dict(local_compute=len(b) + len(obs), external_kv_transfer=0, local_cache_hit=0),
    )
    lines(folder / "requests.jsonl", [prime, observer, target])
    lines(
        folder / "mp.jsonl",
        [
            dict(kind="submit", job=1, req=rid, start_ns=sent, objects=4),
            dict(
                kind="plan",
                job=1,
                ns=sent + 1,
                searched=4,
                memory=0,
                full=4,
                disk=4,
                action="memory",
            ),
            dict(kind="result", job=1, req=rid, ns=sent + 2, cells=0, l1_cells=0, l2_cells=0),
        ],
    )
    sample = capture.diagnostic_sample(folder)
    dump(folder / "diagnostic.json", sample)
    (folder / "collector.log").write_text("private")
    mapping = None
    if gpu:
        marks = [
            dict(label=f"kvlab_clock_{i:04d}", before_ns=t, after_ns=t + 1)
            for i, t in enumerate([0, 20 * MS, 120 * MS])
        ]
        dump(folder / "anchors.json", marks)
        with closing(sqlite3.connect(folder / "trace.sqlite")) as db:
            db.execute("CREATE TABLE NVTX_EVENTS(start INTEGER, text TEXT)")
            db.executemany(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?)",
                [(m["before_ns"], m["label"]) for m in marks] + [(1, "private")],
            )
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, name)")
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)",
                [(sent, sent + 100, "private"), (0, 100, "private")],
            )
            db.commit()
            mapping = capture.align(db, marks, sample)
        dump(folder / "alignment.json", mapping)
    if steps:
        log = folder / "steps.jsonl"
        lines(
            log,
            [
                dict(base="Scheduler"),
                dict(start_ns=sent, end_ns=sent + 1, assigned={rid: len(b), observer["id"]: 1}),
            ],
        )
        dump(folder / "step_alignment.json", correlate(log, sample, mapping))
    return folder


class DiagnosticExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=".")))
        self.out = self.root / "diag.tar.gz"
        self.dest = self.root / "export"

    def test_offline_roundtrip_without_site_packages(self):
        cases = [
            fixture(self.root / "both", steps=True, gpu=True),
            fixture(self.root / "plain"),
            fixture(self.root / "gpu", gpu=True),
            fixture(self.root / "host", steps=True),
        ]
        cmd = [sys.executable, "-B", "-S", "-m", "profiling.diag_export"]
        first = subprocess.check_output([*cmd, "--out", self.out, *cases])
        with tarfile.open(self.out) as archive:
            archive.extractall(self.dest, filter="data")
        again = subprocess.check_output([*cmd, "--verify", self.dest])
        self.assertEqual(first, again)
        for p in self.dest.rglob("*"):
            if p.is_file():
                self.assertNotIn(p.suffix, (".sqlite", ".log"))
                self.assertNotIn(b"private/model", p.read_bytes())
        data = read(self.dest / "both" / diag_export.GPU)
        self.assertEqual(len(data["markers"]), 3)
        self.assertEqual(list(map(len, data["kernels"].values())), [1])
        self.assertNotIn("private", str(data))
        rows = {r["case"]: r for r in csv.DictReader(first.decode().splitlines())}
        self.assertEqual(rows["both"]["coassigned_target_tokens"], "1056")
        self.assertEqual(rows["both"]["coassigned_observer_tokens"], "1")
        self.assertEqual(rows["gpu"]["peak_certain_rows"], "1")
        self.assertEqual(rows["gpu"]["coassigned_steps"], "")
        self.assertEqual(rows["host"]["overlapping_kernel_rows"], "")
        self.assertEqual(rows["plain"]["target_tokens_total"], "")
        self.assertEqual(rows["plain"]["post_peak_ms"], "1.0")
        (self.dest / "summary.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "summary"):
            diag_export.verify(self.dest)

    def test_reject_inconsistent_pair_or_partial_capture(self):
        one = fixture(self.root / "one", steps=True)
        two = fixture(self.root / "two", token=8)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            diag_export.export(self.out, [one, two])
        dump(one / "step_alignment.json", {})
        with self.assertRaisesRegex(ValueError, "schedule"):
            diag_export.export(self.out, [one])
        (one / "anchors.json").touch()
        with self.assertRaisesRegex(ValueError, "Missing or unsafe"):
            diag_export.export(self.out, [one])
        self.assertFalse(self.out.exists())

    def test_single_folder_detects_altered_gpu_intervals(self):
        one = fixture(self.root / "one", gpu=True)
        diag_export.export(self.out, [one])
        with tarfile.open(self.out) as archive:
            archive.extractall(self.dest, filter="data")
        diag_export.verify(self.dest)
        path = self.dest / "one" / diag_export.GPU
        data = read(path)
        data["kernels"][diag_export.TABLES[0]][0] = [0, 1]
        dump(path, data)
        with self.assertRaisesRegex(ValueError, "GPU alignment"):
            diag_export.verify(self.dest)
