"""Small paired experiment with gains, losses, opposing flips and missing resolution."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.batch import digest, dump, read
from profiling.public_plan import TESTS
from profiling.replicate import GIB, LEGS, case, environment, study
from profiling.stats import write_csv


class Replication(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(t.cleanup)
        self.first, self.second = Path(t.name) / "full", Path(t.name) / "again"
        self.sides = {"C1": "01001", "T1": "10101", "C2": "01110", "T2": "10010"}
        self.make(self.first, 1)
        self.make(self.second, 2)

    def make(self, base, i):
        report = base / "report"
        report.mkdir(parents=True)
        proofs, answers, times, bounds = [], [], [], []
        for w in TESTS:
            for a in "CT" if i == 1 else "TC":
                action = a + str(i)
                side = self.sides[action]
                good = side.count("1")
                path = base / "raw" / base.name / f"A-{w}-{a}"
                path.mkdir(parents=True)
                stack = path / "stack.json"
                dump(
                    stack,
                    dict(
                        vllm=["test"],
                        cfg={},
                        policy={"arm": a},
                        mp=[
                            "worker",
                            "--l2-adapter",
                            '{"type":"fs_native","use_odirect":true,"base_path":"'
                            + base.name
                            + '"}',
                        ],
                    ),
                )
                dump(path / "complete.json", dict(hashes={"stack.json": digest(stack)}))
                proofs.append(
                    dict(
                        trace="A",
                        window=w,
                        arm=a,
                        code="same",
                        trajectory=w,
                        seed=w,
                        warm=3,
                        n=5,
                        input_output_sha256=w,
                        warm_input_output_sha256="warm",
                        output_tokens=42,
                    )
                )
                times.append(
                    dict(
                        window=w,
                        arm=a,
                        n=5,
                        load=1,
                        kv_capacity=44,
                        good=good,
                        elapsed_s=4,
                        goodput=good / 4,
                        loaded_gib=(a == "C") * GIB,
                        ttft_ms_p95=5,
                        tpot_ms_p95=6,
                    )
                )
                bounds.append(dict(window=w, arm=a, limit_ms=100, good_lo=good - 1, good_hi=good))
                for j, status in enumerate(side):
                    answers.append(
                        dict(
                            trace="A",
                            window=w,
                            arm=a,
                            id=j,
                            key=j,
                            line=int(w[-1]) * 5 + j,
                            input_tokens=3,
                            output_tokens=7,
                            prior_prompt_tokens=0,
                            good=str(status == "1"),
                            T_jobs=int(j == 1),
                            complete_loads=int(a == "C" and j == 1),
                        )
                    )
        for r in times[-2:]:
            times.append(
                dict(
                    r,
                    window="all",
                    n=20,
                    good=r["good"] * 4,
                    elapsed_s=16,
                    loaded_gib=r["loaded_gib"] * 4,
                )
            )
        for name, data in [
            ("proofs", proofs),
            ("answers", answers),
            ("service", times),
            ("bounds", bounds),
        ]:
            write_csv(report / (name + ".csv"), data)
        dump(
            report / "decision.json",
            dict(T=dict(margins={w: (0 if i == 1 else -0.5) for w in TESTS})),
        )

    def test_all_four_sides_and_direction(self):
        rows, c, stats = study(self.first, self.second)
        self.assertEqual((len(rows), len(c), len(stats)), (20, 20, 5))
        self.assertEqual((c[0]["gained"], c[0]["lost"], c[0]["net"]), (2, 1, 1))
        self.assertEqual(c[0]["result"], "unresolved")
        self.assertEqual(c[1]["result"], "cannot_lead")
        self.assertIsNone(c[3]["ratio_loaded_gib"])
        self.assertEqual(c[0]["ratio_loaded_gib"], 0)
        self.assertEqual(
            (stats[-1]["both_gain"], stats[-1]["both_loss"], stats[-1]["reversed"]), (4, 4, 4)
        )
        self.assertEqual((stats[-1]["c1c2"], stats[-1]["t1t2"]), (4, -4))
        self.assertEqual((stats[-1]["c1t1"], stats[-1]["c2t2"]), (4, -4))

    def test_reject_changed_mark_or_order(self):
        p = self.second / "report" / "proofs.csv"
        prev = p.read_bytes()
        p.write_bytes(prev.replace(b",warm,42", b",other,42", 1))
        with self.assertRaisesRegex(ValueError, "Different build"):
            study(self.first, self.second)
        h, a, b, *rest = prev.splitlines(keepends=True)
        p.write_bytes(b"".join([h, b, a, *rest]))
        with self.assertRaisesRegex(ValueError, "order"):
            study(self.first, self.second)

    def test_storage_and_deployment(self):
        p = self.first / "raw" / "full" / "A-test1-C" / "stack.json"
        s = read(p)
        s["mp"][-1] = s["mp"][-1].replace("true", "false")
        with self.assertRaisesRegex(ValueError, "storage"):
            environment(s)
        with self.assertRaisesRegex(ValueError, "Missing"):
            case({k: {} for k in LEGS[1:]})
