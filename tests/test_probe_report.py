"""Synthetic records exercise the actual receipt, raw replay and pairing code on CPU."""

import csv
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.decode_probe import TOKENS, TRIGGER, reconstruct, setup, trials
from benchmark.matrix import append_jsonl
from benchmark.prompts import CHUNK, KV_BYTES, ids_digest
from ops.batch import check_artifacts, digest, dump, read, spec_id, validate
from ops.bundle import collect as export
from profiling.evidence import read_jsonl, request_id
from profiling.probe_report import REQUIRED, aggregate, deployments, evaluate, freeze, manifest

CFG = Path(__file__).resolve().parents[1] / "configs"
MS = 1_000_000


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as f:
        for r in rows:
            append_jsonl(f, r)


def stream(rid, prompt, sent, delay, probe=False, bump=0):
    count = TOKENS if probe else 1
    times = [sent + delay * MS]
    gaps = []
    for i in range(1, count):
        gaps.append(35 + (bump if i == TRIGGER else 0))
        times.append(times[-1] + gaps[-1] * MS)
    row = dict(
        id=rid,
        response_id="cmpl-" + rid,
        skip=False,
        ok=True,
        prompt_n=len(prompt),
        prompt_sha256=ids_digest(prompt),
        sent_ns=sent,
        first_ns=times[0],
        last_ns=times[-1],
        end_ns=times[-1] + 1,
        output_ids=[7] * count,
        finish_reason="length",
        merged=False,
        ttft_ms=float(delay),
        tpot_ms=(times[-1] - times[0]) / len(gaps) / MS if gaps else None,
        itl_ms=gaps,
        scheduled_ns=None,
        late_ms=None,
    )
    if probe:
        row.update(event_counts=[1] * count, event_ns=times, token_ns=times)
    return row


def make_trial(case, arm, i):
    doc, n, b = case["doc"], case["observers"], case["blocks"]
    blocks = b if arm == "C" else 0
    size = blocks * CHUNK * KV_BYTES
    prefix = [i] * (b * CHUNK)
    inputs = dict(
        doc=doc,
        prefix=len(prefix),
        a=prefix + [1] * 32,
        b=prefix + [2] * 32,
        probes=[[8 + j] * 128 for j in range(n)],
    )
    now = i * 20_000 * MS
    prime = stream(request_id(doc, "prime"), inputs["a"], now, 10)
    prime["engine"] = dict(local_compute=len(inputs["a"]))
    probes = [
        stream(request_id(doc, "observer", j), p, now + 30 * MS, 10, True, 0 if blocks else 80 + j)
        for j, p in enumerate(inputs["probes"])
    ]
    trigger = probes[0]["event_ns"][TRIGGER - 1] if probes else None
    rid = request_id(doc, "target")
    sent = (trigger or now + 40 * MS) + 1
    target = stream(rid, inputs["b"], sent, 300 if blocks else 120)
    target.update(
        trigger_ns=trigger,
        eviction=dict(ok=True, skipped=0, deleted=b),
        block=dict(read_bytes=size),
        engine=dict(
            local_compute=n * 128 + len(inputs["b"]) - blocks * CHUNK,
            external_kv_transfer=blocks * CHUNK,
            local_cache_hit=0,
        ),
    )
    events = [
        dict(kind="submit", job=i, req=rid, start_ns=sent, objects=b),
        dict(
            kind="plan",
            job=i,
            searched=b,
            memory=0,
            full=b,
            disk=b,
            action="full" if blocks else "memory",
        ),
        dict(kind="load", job=i, start_ns=sent + 1, submitted_bytes=size),
        dict(
            kind="result", job=i, req=rid, ns=sent + 10, cells=blocks, l1_cells=0, l2_cells=blocks
        ),
    ]
    if blocks:
        events.append(
            dict(
                kind="event",
                event="L2_PREFETCH_LOAD_COMPLETED",
                meta=dict(request_id=i, loaded_count=b, failed_count=0),
            )
        )
        for j, phase in enumerate(("START", "END")):
            events.append(
                dict(
                    kind="event",
                    event="MP_RETRIEVE_" + phase,
                    ts=1 + j,
                    session=rid,
                    meta=dict(
                        transfer_key=str(i),
                        engine_id=1,
                        num_tokens=b * CHUNK,
                        total_bytes=size,
                        retrieved_count=b,
                    ),
                )
            )
    return inputs, [prime, *probes, target], events


def commit(p, sig):
    hashes = check_artifacts(p, 6)
    dump(p.parent / "complete.json", dict(attempt=p.name, signature=sig, hashes=hashes))


def fake_run(job):
    job.mkdir()
    spec = manifest("smoke")
    dump(job / "manifest.json", spec)
    for item, d in zip(spec["groups"], deployments("smoke"), strict=True):
        p = job / item["id"] / "attempt-1"
        p.mkdir(parents=True)
        meta = dict(code="a" * 64, item=item, context=spec["context"])
        sig = spec_id(meta)
        dump(p / "spec.json", dict(**meta, signature=sig))
        cfg = setup(d, 0)
        dump(p / "stack.json", dict(cfg=asdict(cfg), vllm=cfg.vllm("m")))
        dump(p / "design.json", d)
        dump(p / "ready.json", dict(ready=True))
        rows = [make_trial(c, d["arm"], i) for i, c in enumerate(trials(d))]
        write_rows(p / "inputs.jsonl", [r[0] for r in rows])
        write_rows(p / "requests.jsonl", [s for r in rows for s in r[1]])
        write_rows(p / "mp.jsonl", [s for r in rows for s in r[2]])
        write_rows(p / "samples.jsonl", reconstruct(p))
        dump(p / "result.json", dict(ok=True, samples=6, usable=6, artifacts=sorted(REQUIRED)))
        commit(p, sig)
    dump(job / "status.json", dict(state="complete"))
    (job / "runner.exit").write_text("0", encoding="ascii")


class ProtocolTests(unittest.TestCase):
    def test_fixed_deployments_and_cross_budget_inputs(self):
        for name, total, n in [("smoke", 2, 12), ("grid", 16, 216)]:
            spec = manifest(name)
            self.assertEqual(spec, read(CFG / f"decode-{name}.json"))
            self.assertEqual(len(spec["groups"]), total)
            self.assertEqual(sum(g["samples"] for g in spec["groups"]), n)
            for g in spec["groups"]:
                validate(g)
        orders = {}
        main = {}
        for d in deployments("grid"):
            seq = orders.setdefault(d["budget"], [])
            seq.append(d["arm"])
            docs = {c["doc"] for c in trials(d) if c["rep"] >= 0}
            if d["budget"] == 2048:
                main[d["seed"]] = docs
        for d in deployments("grid"):
            self.assertTrue(all(c["doc"] in main[d["seed"]] for c in trials(d) if c["rep"] >= 0))
        self.assertEqual(set(map(tuple, orders.values())), {tuple("CDDC"), tuple("DCCD")})

    def test_different_manifest_not_overwritten(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            cfg = Path(folder)
            freeze(cfg)
            freeze(cfg)
            dump(cfg / "decode-grid.json", {})
            with self.assertRaises(FileExistsError):
                freeze(cfg)


class ReportTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.job = self.root / "smoke"
        self.out = self.root / "report"
        fake_run(self.job)

    def test_live_and_indexed_flat_bundle_match(self):
        summary = evaluate(self.job, CFG, self.out)
        self.assertEqual(summary["usable_pairs"], 6)
        self.assertEqual(summary["observer_streams"], 20)
        with (self.out / "grid.csv").open() as f:
            grid = list(csv.DictReader(f))
        for row in grid:
            self.assertEqual(float(row["D_minus_C_ttft_ms"]), -180)
            n = int(row["observers"])
            if not n:
                self.assertEqual(row["D_post_over_100ms"], "")
                continue
            self.assertEqual(float(row["D_post_over_100ms"]), n)
            self.assertEqual(float(row["D_minus_C_peak_change_ms"]), 79 + n)
            self.assertEqual(float(row["D_minus_C_total_change_ms"]), sum(range(80, 80 + n)))
        flat = self.root / "bundle" / "smoke"
        flat.parent.mkdir()
        export(self.job, flat, verbose=True)
        dump(
            flat.parent / "SHA256.json",
            {
                p.relative_to(flat.parent).as_posix(): digest(p)
                for p in flat.rglob("*")
                if p.is_file()
            },
        )
        out = self.root / "recheck"
        self.assertEqual(evaluate(flat, CFG, out), summary)
        for p in self.out.iterdir():
            self.assertEqual(p.read_bytes(), (out / p.name).read_bytes())
        mp = next(flat.glob("*/mp.jsonl"))
        mp.write_bytes(mp.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            evaluate(flat, CFG, out)

    def test_warmup_output_change_with_consistent_hashes_rejected(self):
        p = next(self.job.glob("D-*/attempt-1"))
        raw = read_jsonl(p / "requests.jsonl")
        raw[0]["output_ids"] = [4]
        write_rows(p / "requests.jsonl", raw)
        commit(p, read(p / "spec.json")["signature"])
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            evaluate(self.job, CFG, self.out)

    def test_even_rehashed_summary_changes_rejected(self):
        p = next(self.job.glob("C-*/attempt-1"))
        rows = read_jsonl(p / "samples.jsonl")
        rows[0]["usable"] = False
        write_rows(p / "samples.jsonl", rows)
        commit(p, read(p / "spec.json")["signature"])
        with self.assertRaisesRegex(ValueError, "reconstructed"):
            evaluate(self.job, CFG, self.out)

    def test_seed_without_usable_observers_is_not_zero(self):
        from profiling.probe_report import paired

        c, d = [read_jsonl(next(self.job.glob(a + "-*/attempt-1/samples.jsonl"))) for a in "CD"]
        r = next(paired(a, b) for a, b in zip(c, d, strict=True) if a["observers"] == 1)
        seeds, [cell] = aggregate([r, dict(r, seed=777, usable=False)])
        self.assertEqual(len(seeds), 2)
        self.assertEqual(cell["contributing_seeds"], 1)
        self.assertIsNone(cell["D_post_peak_ms"])
        self.assertIsNone(cell["D_minus_C_ttft_ms"])
