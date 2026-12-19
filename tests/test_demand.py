from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET

from profiling.demand import draw, point


class DemandTest(TestCase):
    def test_same_rate_does_not_imply_same_output_volume(self):
        a = dict(trace="A", arm="C", output_tokens=800, n=8, elapsed_s=4, completed_rate=2)
        b = dict(
            trace="A",
            arm="C",
            window="test1",
            output_tokens=1600,
            n=10,
            rate=1.5,
            prompt_tokens=3000,
            elapsed_s=9,
            scaled_span_s=6,
        )
        c = dict(
            trace="A",
            arm="C",
            window="test1",
            n=10,
            seconds=9,
            mean_waiting=2,
            mean_reply=6,
            mean_active=8,
            ttft_p95=2700,
            good=7,
        )
        r = point(a, b, c)
        self.assertEqual(r["ratio"], 1.2)
        self.assertEqual(r["mean_output"], 160)
        self.assertEqual(r["ttft_s"], 2.7)
        for wrong in (dict(c, window="test2"), dict(c, mean_active=7), dict(c, seconds=6)):
            with self.assertRaises(ValueError):
                point(a, b, wrong)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.svg"
            rows = [dict(r, trace=t, window=f"test{w}") for t in "AB" for w in range(1, 5)]
            draw(rows, p)
            self.assertIn("120.0%", "".join(ET.parse(p).getroot().itertext()))
            with self.assertRaises(ValueError):
                draw(rows[:-1], p)
