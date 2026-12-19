import os
import socket
import sys
import unittest
import uuid
from pathlib import Path

from profiling.capture import private_runtime


@unittest.skipUnless(sys.platform == "linux", "requires Linux AF_UNIX")
class PrivateRuntimeTests(unittest.TestCase):
    def test_bind_uuid_and_cleanup_on_failure(self):
        out = Path(
            "/data/kvlab/runs/ref05-link-smoke/D-245039-n4-b512/attempt-1797548962171060293/private"
        )
        saved = os.environ.get("TMPDIR")
        name = str(uuid.uuid4())
        self.assertGreater(len(os.fsencode(out / name)), 107)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with private_runtime(out) as env:
                tmp = Path(env["TMPDIR"])
                self.assertEqual(env["VLLM_RPC_BASE_PATH"], str(tmp))
                self.assertEqual(env["KVLAB_PRIVATE_CAPTURE"], str(out))
                self.assertEqual(tmp.stat().st_mode & 0o077, 0)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                    server.bind(str(tmp / name))
                raise RuntimeError("interrupted")
        self.assertFalse(tmp.exists())
        self.assertEqual(os.environ.get("TMPDIR"), saved)
