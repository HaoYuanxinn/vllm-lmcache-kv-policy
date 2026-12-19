import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

from ops.audit import job_check, verify_bundle
from ops.batch import build_id, digest, dump, spec_id
from ops.download_model import fetch
from ops.provenance import source_files, verify_zip
from ops.study_queue import guard
from profiling.study import check_previous


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_bundle(self):
        file = self.root / "evidence"
        file.write_bytes(b"first")
        dump(self.root / "SHA256.json", {"evidence": digest(file)})
        verify_bundle(self.root)
        file.write_bytes(b"other")
        with self.assertRaises(ValueError):
            verify_bundle(self.root)

    def test_missing_raw_artifacts_in_batch(self):
        job = self.root / "run"
        base = job / "g"
        base.mkdir(parents=True)
        item = dict(id="g", samples=1, argv=["-m", "fixture"])
        meta = dict(item=item, code="x", context={})
        sig = spec_id(meta)
        dump(job / "manifest.json", dict(context={}, groups=[item]))
        dump(base / "spec.json", dict(**meta, signature=sig))
        (base / "samples.jsonl").write_text('{"id":"a","ok":true}\n')
        dump(base / "result.json", dict(ok=True, samples=1, artifacts=["mp.jsonl"]))
        hashes = {p: digest(base / p) for p in ["result.json", "samples.jsonl"]}
        hashes["mp.jsonl"] = "0" * 64
        dump(base / "complete.json", dict(hashes=hashes, signature=sig))
        files = {
            p.relative_to(self.root).as_posix(): digest(p) for p in job.rglob("*") if p.is_file()
        }
        self.assertEqual(job_check(job, files)[1], 1)
        with self.assertRaisesRegex(ValueError, "Run digest"):
            job_check(job, files, require_raw=True)

    def test_version_zip(self):
        for name in ("ops", "policy", "tests", "configs", "profiling"):
            sub = self.root / name
            sub.mkdir()
            (sub / "core.py").write_bytes(name.encode())
        (self.root / "configs/requirements.in").write_text("uv")
        code = build_id(self.root)
        archive = self.root / "src.zip"
        with ZipFile(archive, "w") as z:
            for file in source_files(self.root):
                z.writestr(file.relative_to(self.root).as_posix(), file.read_bytes())
        verify_zip(archive, code)
        with ZipFile(archive, "a") as z:
            z.writestr("../altered.py", "test")
        with self.assertRaises(ValueError):
            verify_zip(archive, code)

    def test_download_uses_file_revision(self):
        payload = self.root / "ref"
        payload.write_bytes(b"abc")
        snap = dict(
            revision="master",
            files={"config.json": dict(size=3, revision="f" * 40, sha256=digest(payload))},
        )

        def fake_call(args):
            self.assertEqual(parse_qs(urlparse(args[-1]).query)["Revision"], ["f" * 40])
            Path(args[args.index("-o") + 1]).write_bytes(payload.read_bytes())
            from subprocess import CompletedProcess

            return CompletedProcess(args, 0)

        with patch("ops.download_model.subprocess.run", side_effect=fake_call):
            fetch(self.root, snap, "config.json")
        self.assertEqual((self.root / "config.json").read_bytes(), b"abc")

    def test_series(self):
        guard("demo", ["main80", "main95"])
        for name, steps in (
            ("../demo", ["main80"]),
            ("demo", ["main80", "main80"]),
            ("demo", []),
            ("demo", ["a"]),
        ):
            with self.assertRaises(ValueError):
                guard(name, steps)

    def test_pair_before_commit(self):
        items = [dict(id="A"), dict(id="F")]
        cfg = {"clock": "test"}
        paths = [self.root / x["id"] / "attempt-1" for x in items]
        for p in paths:
            p.mkdir(parents=True)
            dump(p / "result.json", dict(seed=1, trajectory="same", rate=1.0))
            (p / "samples.jsonl").write_text(
                json.dumps(dict(id="k", prompt_sha256="ok", offset_ns=1, output_ids=[5, 8])) + "\n"
            )
        dump(
            paths[0].parent / "complete.json",
            dict(
                attempt="attempt-1",
                signature=spec_id(dict(code="id", context=cfg, item=items[0])),
                hashes={"samples.jsonl": digest(paths[0] / "samples.jsonl")},
            ),
        )
        check_previous(paths[1], items, items[1], cfg, "id")
        (paths[1] / "samples.jsonl").write_text(
            json.dumps(dict(id="k", prompt_sha256="ok", offset_ns=1, output_ids=[5, 9])) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "token 2"):
            check_previous(paths[1], items, items[1], cfg, "id")
