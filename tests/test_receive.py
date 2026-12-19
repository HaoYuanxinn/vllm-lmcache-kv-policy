import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ops.batch import digest, dump, read
from ops.receive import receive, unpack
from ops.stream_live import validate_supplement


class TestReceive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tar = self.root / "bundle.tar.gz"
        self.job = "unit-delivery-smoke"
        self.receipt = self.root / "receipt.json"
        self.source = self.root / "src.zip"
        self.source.write_bytes(b"unit test fixture")
        self.live = self.root / "study" / "live"
        self.scratch = self.root / "scratch"

    def build(self, extra=None, link=False):
        names = {
            self.job + "/manifest.json": {"groups": [{"id": "a"}]},
            self.job + "/a/spec.json": {"code": "f" * 64},
        }
        rows = [*names.items(), ("SHA256.json", dict.fromkeys(names, "abc"))]
        if extra:
            rows.append((extra, {}))
        with tarfile.open(self.tar, "w:gz") as z:
            for name, value in rows:
                f = tarfile.TarInfo(name)
                if link and name == extra:
                    f.type = tarfile.SYMTYPE
                    f.linkname = "outside"
                data = json.dumps(value).encode()
                f.size = len(data)
                z.addfile(f, io.BytesIO(data))
        dump(self.receipt, dict(job=self.job, sha256=digest(self.tar)))

    def import_trial(self):
        return receive(self.tar, self.receipt, self.source, live=self.live, scratch=self.scratch)

    def test_unexpected_members_never_commit(self):
        for name in (
            "../unsafe.json",
            "x://other.json",
            "bad/a/spec.json",
            self.job + "/a/nul.json",
            self.job + "/a/SPEC.JSON",
            self.job + "/a/unsafe.py",
            self.job + "/a/info.json",
        ):
            with self.subTest(name=name):
                self.build(name)
                with self.assertRaises(ValueError):
                    self.import_trial()
                self.assertFalse(self.live.exists())
        self.build(self.job + "/a/link.json", link=True)
        with self.assertRaises(ValueError):
            self.import_trial()
        self.assertFalse(self.live.exists())

    def test_reject_bad_digest_and_stop_before_install(self):
        self.build()
        self.assertEqual(unpack(self.tar, self.root / "raw", self.job), "f" * 64)
        with (
            patch("ops.receive.verify_zip"),
            patch("ops.receive.verify", side_effect=ValueError("bad output")),
        ):
            with self.assertRaisesRegex(ValueError, "bad output"):
                self.import_trial()
        self.assertFalse(self.live.exists())
        self.tar.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "Transfer"):
            self.import_trial()
        self.assertFalse(self.live.exists())

    def test_idempotent_and_sealed(self):
        self.build()
        info = dict(receipt=digest(self.receipt), source_sha256=digest(self.source))
        with patch("ops.receive.verify_zip"), patch("ops.receive.verify", return_value=[info]):
            self.assertEqual(self.import_trial(), info)
            self.assertTrue((self.live / self.job / "raw" / self.job / "manifest.json").is_file())
            self.assertEqual(self.import_trial(), info)
            self.source.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "different import"):
                self.import_trial()
        self.live = self.root / "study" / "other"
        dump(self.live.parent / "index.json", {})
        with self.assertRaisesRegex(ValueError, "sealed"):
            self.import_trial()

    def full_pair(self, change=""):
        base = self.root / "traces"
        group = base / self.job / "a"
        group.mkdir(parents=True)
        dump(group.parent / "manifest.json", {"groups": [{"id": "a"}]})
        dump(group / "spec.json", {"code": "f" * 64})
        mp = group / "mp.jsonl"
        mp.write_bytes(b'{"plan":1}\n')
        dump(group / "complete.json", {"hashes": {mp.name: digest(mp)}})
        full = self.root / "verbose.tar.gz"
        for target in (self.tar, full):
            if target == full and change:
                dump(group / change, {"code": "a" * 64})
            paths = {
                p.relative_to(base).as_posix(): p
                for p in base.glob(self.job + "/**/*")
                if p.is_file() and (p != mp or target == full)
            }
            dump(base / "SHA256.json", {name: digest(p) for name, p in paths.items()})
            paths["SHA256.json"] = base / "SHA256.json"
            with tarfile.open(target, "w:gz") as z:
                for name, p in paths.items():
                    z.add(p, arcname=name)
        dump(self.receipt, dict(job=self.job, sha256=digest(self.tar)))
        return full

    def supplement(self, full, sha):
        return receive(
            self.tar,
            self.receipt,
            self.source,
            live=self.live,
            scratch=self.scratch,
            full=full,
            full_sha256=sha,
        )

    def test_restore_committed_raw_without_replacing_receipt(self):
        full = self.full_pair()
        with self.assertRaisesRegex(ValueError, "matching SHA256"):
            self.supplement(full, "a" * 64)
        with (
            patch("ops.receive.verify_zip"),
            patch("ops.receive.verify", return_value=[dict(source_sha256=digest(self.source))]),
        ):
            self.supplement(full, digest(full))
        folder = self.live / self.job
        self.assertEqual(digest(folder / "receipt.json"), digest(self.receipt))
        files = read(folder / "raw" / "SHA256.json")
        meta = folder / "supplement.json"
        self.assertEqual(read(meta)["restored"], [self.job + "/a/mp.jsonl"])
        self.assertEqual(validate_supplement(folder, files), {"supplement": digest(meta)})
        dump(meta, dict(read(meta), compact_index="0" * 64))
        with self.assertRaisesRegex(ValueError, "compact inventory"):
            validate_supplement(folder, files)

    def test_supplement_must_match_prior_file(self):
        full = self.full_pair("spec.json")
        with self.assertRaisesRegex(ValueError, "strictly extend"):
            self.supplement(full, digest(full))
        self.assertFalse(self.live.exists())

    def test_supplement_must_be_precommitted(self):
        full = self.full_pair("mp.jsonl")
        with self.assertRaisesRegex(ValueError, "original completion"):
            self.supplement(full, digest(full))
        self.assertFalse(self.live.exists())
