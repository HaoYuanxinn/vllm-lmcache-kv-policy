"""Rebuild an eight-group synthetic budget trial without the model or NumPy."""

import csv
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark.mixed import config
from benchmark.workload import offsets, workload
from ops.batch import check_artifacts, dump, read, spec_id, validate
from profiling import branches
from profiling import budget_trial as trial
from profiling.continuity import MS
from profiling.evidence import read_jsonl
from profiling.protocol import GPU_BYTES
from tests.test_probe_report import CFG, write_rows

START = 10**10


def stack(arm, budget):
    service = config(arm, GPU_BYTES, 4, False, CFG, batch_tokens=budget)
    return dict(cfg=asdict(service), vllm=service.vllm("/model"), started="2026-12-01T00:00:00")


def responses(seed):
    warm, timed = workload(seed, trial.N, trial.PROFILE)
    schedule = offsets(seed, trial.N, trial.RATE)
    for query in warm + timed:
        i = query.index
        offset = schedule[i] if i >= 0 else None
        spec = dict(
            **asdict(query),
            id=query.rid,
            offset_ns=offset,
            prompt_sha256=spec_id(query.key),
            prompt_n=query.shared + 32,
        )
        scheduled = START + offset if i >= 0 else None
        sent = scheduled if i >= 0 else START + i * 10 * MS
        first = sent + (1200 if i == 1 else 1) * MS
        gaps = [20] * (query.output - 1)
        if 2 <= i <= 5:
            gaps[0] = (100, 120, 150, 151)[i - 2]
        last = first + sum(gaps) * MS
        merged = i in (0, 1)  # One original pass and one original failure.
        yield (
            spec,
            dict(
                **spec,
                shared=query.shared,
                skip=False,
                ok=True,
                scheduled_ns=scheduled,
                late_ms=0.0 if i >= 0 else None,
                sent_ns=sent,
                first_ns=first,
                last_ns=last,
                end_ns=last + 1,
                ttft_ms=(first - sent) / MS,
                tpot_ms=(last - first) / len(gaps) / MS if gaps else None,
                merged=merged,
                itl_ms=None if merged else gaps,
                output_n=query.output,
                output_ids=[7] * query.output,
                finish_reason="length",
                response_id="cmpl-" + query.rid,
            ),
        )


def commit(path):
    hashes = check_artifacts(path, trial.N)
    sig = read(path / "spec.json")["signature"]
    dump(path / "complete.json", dict(attempt="attempt-1", signature=sig, hashes=hashes))


def export(folder, plan):
    folder.mkdir()
    dump(folder / "manifest.json", plan)
    for job, (seed, arm, budget) in zip(plan["groups"], trial.deployments(), strict=True):
        base = folder / job["id"]
        base.mkdir()
        meta = dict(item=job, code="a" * 64, context=plan["context"])
        dump(base / "spec.json", dict(**meta, signature=spec_id(meta)))
        dump(base / "stack.json", stack(arm, budget))
        dump(base / "ready.json", dict(ready="2026-12-01T00:00:02"))
        trace, raw = zip(*responses(seed), strict=True)
        rows = [dict(r, jobs=[], transfers=[]) for r in raw if r["index"] >= 0]
        write_rows(base / "requests.jsonl", raw)
        write_rows(base / "trajectory.jsonl", trace)
        write_rows(base / "samples.jsonl", rows)
        write_rows(base / "mp.jsonl", [{"kind": "idle"}])
        end = max(r["end_ns"] for r in rows)
        device = dict(read_bytes=0, write_bytes=0)
        window = dict(
            first_ns=START,
            last_ns=end,
            drained_ns=end + 100 * MS,
            elapsed_s=(end - START) / 1e9,
            drain_s=0.1,
            warm_s=1.0,
            warm_n=len(raw) - len(rows),
            peak_clients=8,
            pre={},
            post={},
            host_window=device,
            host_drained=device,
            engine=dict(
                num_preemptions_total=0,
                local_compute=sum(r["prompt_n"] for r in rows),
                local_cache_hit=0,
                external_kv_transfer=0,
            ),
            errors=0,
            timeouts=0,
        )
        dump(base / "window.json", window)
        artifacts = sorted(
            p.name for p in base.iterdir() if p.name not in ("spec.json", "samples.jsonl")
        )
        result = dict(
            ok=True,
            arm=arm,
            seed=seed,
            samples=len(rows),
            trajectory=spec_id(trace),
            rate=trial.RATE,
            concurrency=None,
            kv_tokens=74896,
            profile=trial.PROFILE,
            batch_tokens=budget,
            events=dict(events={}, metrics={}, writebacks=[]),
            artifacts=artifacts,
        )
        dump(base / "result.json", result)
        commit(base)


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class BudgetTrialTests(unittest.TestCase):
    def test_mirrored_groups_and_independent_seeds(self):
        plan = trial.design(CFG)
        jobs = plan["groups"]
        self.assertEqual(len({g["id"] for g in jobs}), 8)
        self.assertEqual(sum(g["samples"] for g in jobs), 2048)
        self.assertFalse(set(trial.SEEDS) & set(branches.SEEDS))
        self.assertEqual(len(set(trial.SEEDS)), 2)
        order = []
        for group in jobs:
            validate(group)
            argv = group["argv"]
            opts = dict(zip(argv[2::2], argv[3::2], strict=True))
            self.assertEqual(opts["--profile"], "boundary")
            self.assertEqual(opts["--progress-mode"], "worker")
            self.assertEqual(opts["--l1-gib"], "4")
            self.assertEqual(opts["--rate"], "2.032")
            order.append((opts["--arm"], int(opts["--batch-tokens"])))
        self.assertEqual(set(order[:4]), {(a, n) for a in "CT" for n in (512, 2048)})
        self.assertEqual(order[4:], order[:4][::-1])

    def test_check_actual_vllm_flags(self):
        s = stack("T", 512)
        trial.check_launch(s, CFG, "T", 512)
        with self.assertRaises(ValueError):
            trial.check_launch(s, CFG, "C", 512)
        for argv in (stack("T", 2048)["vllm"], s["vllm"] + ["--max-num-batched-tokens=2048"]):
            with self.assertRaisesRegex(ValueError, "launch"):
                trial.check_launch(dict(s, vllm=argv), CFG, "T", 512)

    def test_whole_report_and_rehashed_mismatch(self):
        plan = trial.design(CFG)
        with TemporaryDirectory(dir=Path.cwd()) as td:
            folder, out = Path(td) / "run", Path(td) / "report"
            export(folder, plan)

            def read_plan(path):
                return plan if path == CFG / trial.PLAN else read(path)

            with patch.object(trial, "read", side_effect=read_plan):
                trial.analyze(folder, CFG, out)
                service = table(out / "service.csv")
                proofs = table(out / "proofs.csv")
                bounds = table(out / "bounds.csv")
                self.assertEqual((len(service), len(proofs), len(bounds)), (8, 8, 24))
                self.assertEqual(len({r["trajectory"] for r in proofs}), 2)
                for r in bounds:
                    lo = {100: 251, 120: 252, 150: 253}[int(r["limit_ms"])]
                    counts = tuple(int(r[k]) for k in ("n", "good", "merged", "unknown"))
                    self.assertEqual(counts, (256, 255, 2, 1))
                    self.assertEqual((int(r["good_lo"]), int(r["good_hi"])), (lo, lo + 1))
                    self.assertEqual(float(r["goodput_lo"]), lo / float(r["elapsed_s"]))
                    self.assertEqual(float(r["goodput_hi"]), (lo + 1) / float(r["elapsed_s"]))

                group = folder / plan["groups"][2]["id"]
                raw = read_jsonl(group / "requests.jsonl")
                raw[0]["output_ids"] = [8]
                write_rows(group / "requests.jsonl", raw)
                commit(group)
                with self.assertRaisesRegex(ValueError, "warm or timed tokens"):
                    trial.analyze(folder, CFG, out)
                dump(folder / "manifest.json", dict(plan, min_free_gib=1))
                with self.assertRaisesRegex(ValueError, "protocol"):
                    trial.analyze(folder, CFG, out)
