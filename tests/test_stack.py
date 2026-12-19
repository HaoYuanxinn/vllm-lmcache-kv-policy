import json
import unittest
from pathlib import Path

from benchmark.stream import CLIENT_IDLE_S
from ops.stack import HOST, StackConfig


class CommandTests(unittest.TestCase):
    def test_http_idle_deadlines(self):
        self.assertGreater(StackConfig("native").server_keepalive_s, CLIENT_IDLE_S)
        for seconds in (5, CLIENT_IDLE_S):
            with self.assertRaisesRegex(ValueError, "idle timeout"):
                StackConfig("tiered", server_keepalive_s=seconds)

    def test_controls(self):
        a = StackConfig("native").vllm("/model")
        b = StackConfig("l1").vllm("/model")
        c = StackConfig("tiered").vllm("/model")
        self.assertEqual(a, b[:-2])
        self.assertEqual(b, c)
        self.assertEqual(json.loads(b[-1])["kv_role"], "kv_both")
        self.assertEqual(a[a.index("--host") + 1], HOST)
        self.assertNotIn("0.0.0.0", " ".join(b))
        m = StackConfig("disk").server(Path("/data/bin"))
        self.assertIn("kvlab_buffer", m)
        self.assertTrue(json.loads(m[m.index("--l2-adapter") + 1])["use_odirect"])
        self.assertNotIn("--l2-adapter", StackConfig("l1").server(Path("/data/bin")))
        self.assertEqual(StackConfig("native").server(Path(".")), [])

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            StackConfig("tiered", mode="cost", stock_policy=True)
        with self.assertRaises(ValueError):
            StackConfig("native", mode="memory")
        with self.assertRaises(ValueError):
            StackConfig("disk", mp=8000)
