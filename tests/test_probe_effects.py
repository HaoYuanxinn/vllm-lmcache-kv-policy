import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from profiling.probe_effects import BUDGETS, METRICS, contrasts, draw, summarize


def rows():
    out = []
    for blocks in (4, 16):
        for seed in (8, 9):
            for budget in BUDGETS:
                r = dict(
                    seed=seed,
                    rep=0,
                    blocks=str(blocks),
                    doc=f"{seed}-{blocks}",
                    budget=str(budget),
                    observers=1,
                    usable="True",
                    pairs="4",
                )
                for field in METRICS:
                    for arm, factor in (("C", 1), ("D", 3), ("D_minus_C", 2)):
                        r[f"{arm}_{field}"] = str(factor * budget)
                r["D_minus_C_all_ttft_ms"] = str(-budget)
                out.append(r)
    return out


class ProbeEffects(unittest.TestCase):
    def test_paired_difference_and_coverage(self):
        records = rows()
        records[0]["usable"] = "False"
        values = contrasts(records)
        self.assertEqual(len(values), 12)
        self.assertIsNone(values[0]["D_post_peak_ms"])
        first = summarize(values)[0]
        self.assertEqual(first["D_minus_C_ttft_ms"], 2 * (512 - 2048))
        self.assertEqual(first["D_minus_C_ttft_ms_negative"], 2)
        self.assertIsNone(first["D_minus_C_post_peak_ms"])
        self.assertEqual(first["D_minus_C_post_peak_ms_negative"], 1)
        self.assertEqual(first["usable"], 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            contrasts(records[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            contrasts(records + records[:1])

    def test_figure_retains_missing_coverage(self):
        grid = [r for r in rows() if r["seed"] == 8]
        for r in grid:
            r["usable"] = "4"
        grid[0].update(usable="0", D_minus_C_peak_change_ms="", D_minus_C_total_change_ms="")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "budget.svg"
            draw(grid, path)
            self.assertIn("0/4", "".join(ElementTree.parse(path).getroot().itertext()))
            self.assertEqual(path.read_text(encoding="utf8").count("缺测"), 2)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                draw(grid[1:], path)
