import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ops.batch import digest, dump
from profiling.continuity import (
    ARMS,
    MS,
    alignment,
    alignment_audit,
    analyze,
    guard_bounds,
    longest_gap,
    match_runs,
    measure,
    summarize,
    write_report,
)

SLO = dict(ttft_ms=1150, tpot_ms=45)
FOUR = dict(searched=4, memory=0, full=4, disk=4, action="memory")
LONG = dict(searched=8, memory=0, full=8, disk=8, action="full")


def answer(key="a", gaps=(5, 110, 5), first=100, merged=False, jobs=()):
    return dict(
        key=key,
        ok=True,
        scheduled_ns=0,
        offset_ns=0,
        sent_ns=0,
        first_ns=first * MS,
        last_ns=(first + sum(gaps)) * MS,
        end_ns=(first + sum(gaps) + 1) * MS,
        output_ids=list(range(len(gaps) + 1)),
        output_n=len(gaps) + 1,
        itl_ms=None if merged else list(gaps),
        merged=merged,
        ttft_ms=first,
        tpot_ms=sum(gaps) / len(gaps),
        prompt_sha256="abc",
        prompt_n=1058,
        shared=1024,
        jobs=list(jobs),
    )


def triple(row):
    return dict.fromkeys(ARMS, measure(row, 0, SLO))


class ContinuityTests(TestCase):
    def test_average_can_hide_a_pause_and_ties_use_first_endpoint(self):
        row = measure(answer(), 0, SLO)
        self.assertTrue(row.good)
        self.assertEqual(row.gap_ns, 110 * MS)
        self.assertEqual(row.gap_end_ns, 215 * MS)
        self.assertEqual(longest_gap(answer(gaps=(2, 110, 110))), (110 * MS, 212 * MS))
        self.assertEqual(longest_gap(answer(merged=True)), (None, None))

    def test_bad_timing_data_is_not_silently_dropped(self):
        for patch in (
            {"merged": True},
            {"itl_ms": []},
            {"itl_ms": None},
            {"output_n": 5},
            {"itl_ms": [0, 110, 1]},
            {"itl_ms": [-1, 110, 11]},
            {"itl_ms": [float("nan"), 110, 10]},
            {"scheduled_ns": 1},
            {"tpot_ms": 39},
            {"ttft_ms": 110},
            {"ok": False},
            {"jobs": [{"plans": []}]},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                measure(answer() | patch, 0, SLO)

    def test_goodput_bounds_use_full_window_and_only_original_passes(self):
        pairs = [
            triple(answer(first=1150, gaps=(15, 100, 20))),
            triple(answer()),
            triple(answer(merged=True)),
            triple(answer(first=1151, merged=True)),
            triple(answer(merged=True, gaps=(16, 100, 20))),
        ]
        limits = list(guard_bounds(1, pairs, dict.fromkeys(ARMS, 2_000_000_000)))
        strict, relaxed = limits[:2]
        self.assertEqual((strict["good"], strict["unknown"]), (3, 1))
        self.assertEqual((strict["goodput_lo"], strict["goodput_hi"]), (0.5, 1))
        self.assertEqual((relaxed["good_lo"], relaxed["good_hi"]), (2, 3))

    def test_matched_cohort_keeps_only_jointly_unmerged_intervals(self):
        first = triple(answer(gaps=(15, 100, 20)))
        second = triple(answer())
        second["S"] = measure(answer(merged=True), 0, SLO)
        rows = list(summarize(1, [first, second]))
        self.assertEqual([r["merged"] for r in rows[:3]], [0, 1, 0])
        for row in rows:
            self.assertEqual((row["n"], row["good"], row["common"]), (2, 2, 1))
            self.assertEqual(row["max_itl_p95_ms"], 100)
            self.assertEqual(row["over_100_pct"], 0)
        empty = next(summarize(1, [second]))
        self.assertIsNone(empty["over_100_pct"])
        self.assertIsNone(empty["max_itl_p50_ms"])

    def test_key_pairing_rejects_changed_tokens_arrivals_and_prompts(self):
        for patch in ({"output_ids": [3, 2, 1, 0]}, {"offset_ns": 2}, {"prompt_sha256": "def"}):
            runs = {a: ({"a": answer()}, 0, 1) for a in ARMS}
            runs["S"][0]["a"].update(patch)
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "Unpaired"):
                match_runs(runs, SLO)
        runs["S"][0].clear()
        with self.assertRaisesRegex(ValueError, "Different request sets"):
            match_runs(runs, SLO)

    def test_alignment_uses_first_plans_and_recomputes_shifted_matches(self):
        targets = [triple(answer(k)) for k in ("a", "b")]
        # Only the second job has a qualifying first plan. Replans cannot create a peer.
        exact = triple(answer("x", first=215, jobs=[dict(plans=[LONG, FOUR])]))
        near = triple(answer("n", first=217, jobs=[dict(plans=[LONG]), dict(plans=[FOUR])]))
        control = triple(answer("y", first=465, jobs=[dict(plans=[FOUR])]))
        audit = list(alignment_audit(1, [*targets, exact, near, control]))
        self.assertEqual(len(audit), 6)
        self.assertEqual({r["peer"] for r in audit}, {"n"})
        self.assertEqual({r["delta_ms"] for r in audit}, {2})
        one, two, five = list(alignment(1, audit))[:3]
        self.assertEqual([r["matches"] for r in (one, two, five)], [0, 2, 2])
        self.assertEqual((one["minus250_matches"], one["plus250_matches"]), (0, 2))
        self.assertEqual(two["distinct_peers"], 1)

    def test_rebuild_is_deterministic_and_never_pairs_between_deployments(self):
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            plan = root / "protocol.json"
            dump(plan, dict(arms=dict(zip(ARMS, ARMS, strict=True)), slo=SLO, seeds=[1, 2], n=2))
            for seed in (1, 2):
                for arm in ARMS:
                    run = root / f"{arm}-{seed}"
                    run.mkdir()
                    # Only S-1 has a peer, despite identical clocks across all six runs.
                    peer = FOUR if arm == "S" and seed == 1 else LONG
                    rows = [answer(), answer("b", first=215, jobs=[dict(plans=[peer])])]
                    if arm == "T":
                        rows.reverse()
                    end = max(r["end_ns"] for r in rows)
                    (run / "samples.jsonl").write_text(
                        "\n".join(map(json.dumps, rows)), encoding="utf-8"
                    )
                    dump(
                        run / "window.json",
                        dict(first_ns=0, last_ns=end, elapsed_s=end / 1e9, errors=0, timeouts=0),
                    )
                    dump(run / "stack.json", dict(cfg=dict(mode=arm, trace=True)))
                    dump(run / "result.json", dict(ok=True, arm=arm, seed=seed, samples=2))
                    dump(
                        run / "spec.json",
                        dict(signature="x", context=dict(confirmation=digest(plan))),
                    )
                    files = {f.name: digest(f) for f in run.iterdir()}
                    dump(run / "complete.json", dict(signature="x", hashes=files))
            reports = analyze(root, plan)
            rows = [
                r
                for r in reports["alignment.csv"]
                if r["seed"] == "pooled" and r["tolerance_ms"] == 5
            ]
            self.assertEqual([r["matches"] for r in rows], [0, 1, 0])
            pooled = next(r for r in reports["guard_bounds.csv"] if r["seed"] == "pooled")
            self.assertAlmostEqual(pooled["goodput"], 4 / 0.672)
            out = root / "out"
            write_report(reports, out)
            with (out / "alignment_audit.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6)
            original = {p.name: digest(p) for p in out.iterdir()}
            write_report(analyze(root, plan), out)
            self.assertEqual(original, {p.name: digest(p) for p in out.iterdir()})
            (root / "C-1" / "samples.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                analyze(root, plan)
