"""Acceptance plots must tell the same story as the raw accounting."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from ops.batch import dump
from profiling.public_plots import LIMITS, SCOPES, observation, overlap, panel, render
from profiling.stats import write_csv


def fake_study(root, scope):
    chat, api, base, candidate, *_ = SCOPES[scope]
    active = scope == "active"
    studies = {}
    margins = []
    for name in (chat, api):
        job = root / name
        (job / "raw" / name).mkdir(parents=True)
        report = job / "report"
        report.mkdir()
        studies[name] = job
        ticks = {
            "max_read_ratio": 1.1 if active else 0.90,
            "min_goodput_ratio": 1.05 if active else 0.95,
            "max_tpot_p95_ratio": 1.10,
            "max_ttft_p95_ratio": 0.9 if active else 1.10,
        }
        context = {"admission_guard" if active else "guard": ticks}
        dump(job / "raw" / name / "manifest.json", dict(context=context))
        changes = []
        ratios = {}
        for metric, threshold in LIMITS.items():
            ratios[metric] = ticks[threshold]
            changes.append(
                dict(
                    reference=base,
                    arm=candidate,
                    metric=metric,
                    ratio=ticks[threshold],
                    low=0.78,
                    high=1.25,
                    defined=254,
                    draws=256,
                )
            )
        write_csv(report / "sensitivity.csv", changes)
        gap = {}
        for i, (lo, hi, label) in enumerate(
            [
                (-0.2, -0.0002, "cannot_lead"),
                (-0.01, 0.012, "unresolved"),
                (0.001, 0.001, "ahead"),
                (0.002, 0.003, "ahead"),
            ],
            1,
        ):
            w = ("slot" if active else "test") + str(i)
            gap[w] = lo
            margins.append(
                dict(
                    study=name,
                    metric="token",
                    reference=base,
                    arm=candidate,
                    window=w,
                    low=lo,
                    high=hi,
                    result=label,
                )
            )
        checks = {k: True for k in ratios}
        checks["no_errors"] = True
        result = dict(
            primary=True,
            ratios=ratios,
            checks=checks,
            passed=True,
            stream_pass=False,
            joint_pass=False,
            margins=gap,
        )
        obj = {"comparisons": {candidate + "/" + base: result}} if active else {candidate: result}
        dump(report / "decision.json", obj)
    write_csv(root / "strict-margins.csv", margins)
    return studies, margins


def fake_repeats(root):
    rows = []
    totals = []
    for t in "AB":
        row = dict(
            trace=t, window="all", n=3080, ever_changed=15, reversed=2, both_gain=2, both_loss=1
        )
        for x, y, f, n in (
            ("C1", "T1", "first_flips", 11),
            ("C2", "T2", "second_flips", 9),
            ("C1", "C2", "c_flips", 10),
            ("T1", "T2", "t_flips", 8),
        ):
            row[(x + y).lower()] = n - 8
            row[f] = n
            rows.append(
                dict(
                    trace=t, window="all", n=3080, before=x, after=y, gained=n - 4, lost=4, flips=n
                )
            )
        totals.append(row)
    write_csv(root / "repeat-comparisons.csv", rows)
    write_csv(root / "repeat-overlap.csv", totals)
    return totals[0]


class TestFigures(unittest.TestCase):
    def test_threshold_boundaries_and_labels(self):
        for scope in SCOPES:
            with self.subTest(scope=scope), TemporaryDirectory(dir=Path.cwd()) as tmp:
                root = Path(tmp)
                steps, m = fake_study(root, scope)
                if scope == "repeat":
                    fake_repeats(root)
                render(steps, root)
                chart = ET.parse(root / (scope + "-gates.svg"))
                labels = list(chart.getroot().itertext())
                self.assertEqual(labels.count("无法判定"), 2)
                self.assertEqual(labels.count("无法领先"), 2)
                self.assertEqual(labels.count("领先"), 4)
                self.assertEqual(labels.count("254"), 8)
                self.assertEqual(labels.count("服务项通过"), 2)
                if scope == "repeat":
                    tree = ET.parse(root / "repeat-pairs.svg")
                    self.assertIn("两轮方向相反", list(tree.getroot().itertext()))
                first, _, x, y, *_ = SCOPES[scope]
                m[0]["result"] = "ahead"
                with self.assertRaisesRegex(ValueError, "delivery bound"):
                    panel(first, steps[first], m, x, y)

    def test_undefined_baseline_and_wrong_decision(self):
        row = dict(metric="loaded_gib", draws=256, defined=0, ratio="", low="", high="")
        rule = {"max_read_ratio": 0.9}
        gate = dict(checks={"loaded_gib": False}, ratios={"loaded_gib": None})
        self.assertIsNone(observation(row, rule, gate)["estimate"])
        with self.assertRaises(ValueError):
            observation(dict(row, defined=1), rule, gate)
        gate["ratios"]["loaded_gib"] = 0.9
        with self.assertRaises(ValueError):
            observation(dict(row, ratio=0.9, defined=256, low=0.8, high=1.2), rule, gate)

    def test_intersection_decomposition(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            row = fake_repeats(Path(tmp))
            self.assertEqual(overlap(row), (2, 1, 2, 10))
            with self.assertRaises(ValueError):
                overlap(dict(row, ever_changed=13))
