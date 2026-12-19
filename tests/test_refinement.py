"""The offline verifier must reject a different decision even if a manifest is self-consistent."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from ops.batch import digest, dump, read
from ops.refinement import inventory, verify_configs
from ops.study_queue import guard
from ops.teardown import export_json
from profiling.public_plan import CAP, CAP_RATES, CHAT, FINAL_RATES, PILOT, rates, verify_rates


class RefinementTests(unittest.TestCase):
    def test_portable_exit_capture_is_exclusive(self):
        p = self.root / "exit.json"
        self.assertEqual(export_json({"session": 1}, p), digest(p))
        with self.assertRaises(FileExistsError):
            export_json({"session": 2}, p)
        self.assertEqual(read(p), {"session": 1})

    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "live"
        self.cfg = Path(temp.name) / "configs"
        (self.root / "sources").mkdir(parents=True)
        self.cfg.mkdir()

    def proof(self, name, values):
        job = "unit-" + name
        target = self.root / job
        (target / "report").mkdir(parents=True)
        decision = target / "report" / "decision.json"
        dump(decision, values)
        dump(target / "verified.json", dict(job=job, reports={"decision.json": digest(decision)}))
        return decision

    def test_frozen_public_decisions_rederived_from_audited_precursors(self):
        self.proof(CAP, {"A": dict(n=256, elapsed_s=384.0), "B": dict(n=256, elapsed_s=96.0)})
        pilot = dict(
            peak=9,
            at_last=7,
            preemptions=0,
            late_p95=1.0,
            U_declines=1,
            U_diff_E=2,
            V_diff_E=1,
            V_declines=2,
        )
        plan = self.proof(
            PILOT, {"A": dict(pilot, rate=0.5), "B": dict(pilot, rate=2.0, peak=32, V_diff_E=0)}
        )
        self.proof("quantum-grid", dict(followup=True))
        for next_stage in (PILOT, "test"):
            name, value = rates(self.root, next_stage)
            dump(self.cfg / name, value)
        completed = {CAP, PILOT, "quantum-grid", CHAT}
        verify_rates(self.cfg, self.root, completed)
        self.assertEqual(read(self.cfg / CAP_RATES)["rates"], {"A": 0.5, "B": 2.0})
        self.assertEqual(
            read(self.cfg / FINAL_RATES)["traces"],
            {"A": dict(arms="CTEV", rate=0.5), "B": dict(arms="CTEU", rate=1.6)},
        )
        with self.assertRaisesRegex(ValueError, "precursors"):
            verify_rates(self.cfg, self.root, completed - {"quantum-grid"})
        bad = read(self.cfg / FINAL_RATES)
        bad["traces"]["B"]["rate"] = 1.7
        dump(self.cfg / FINAL_RATES, bad)
        with self.assertRaisesRegex(ValueError, "Frozen selection"):
            verify_rates(self.cfg, self.root, completed)
        self.assertEqual(read(self.cfg / FINAL_RATES), bad)
        dump(plan, {"A": {}})
        with self.assertRaisesRegex(ValueError, "Changed precursor"):
            rates(self.root, "test")

    def test_configuration_is_bound_to_execution_snapshot(self):
        step = "delivery-smoke"
        row = dict(job="unit-" + step, code="test", samples=1, groups=1, reports={})
        with ZipFile(self.root / "sources" / "test.zip", "x") as z:
            for name in (
                step + ".json",
                "model.lock.json",
                "requirements.lock.txt",
                "paths.json",
                "protocol.json",
                "confirm-protocol.json",
            ):
                (self.cfg / name).write_bytes(b"ok")
                z.writestr("configs/" + name, b"ok")
        self.proof(step, {})
        self.assertIn(step, verify_configs(self.root, self.cfg, [row]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            inventory(self.root, self.cfg, [row], seal=True)
        with self.assertRaisesRegex(ValueError, "once"):
            verify_configs(self.root, self.cfg, [row, row])
        (self.cfg / "requirements.lock.txt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "bind"):
            verify_configs(self.root, self.cfg, [row])

    def test_inventory_binds_both_resource_snapshots(self):
        step = "delivery-smoke"
        self.proof(step, {})
        job = "unit-" + step
        row = dict(job=job, code="test", samples=1, groups=1, reports={})
        first = self.root.parent / "exit.json"
        second = self.root.parent / "reconnect.json"
        dump(first, dict(marker=1))
        dump(second, dict(marker=2))
        with (
            patch("ops.refinement.verify_configs", return_value={step: self.root / job}),
            patch("ops.refinement.FOLLOWUP", (step,)),
            patch("ops.refinement.review", return_value={"groups": 1}),
            patch("ops.refinement.difference", return_value={}),
            patch("ops.transport.review", return_value={"errors": 3, "groups": 8}) as inspect,
        ):
            diagnostic = self.root.parent / "transport"
            diagnostic.mkdir()
            sealed = inventory(self.root, self.cfg, [row], seal=True)
            inspect.assert_called_once_with(diagnostic, self.cfg)
            self.assertEqual(sealed["deployments"], 1)
            self.assertEqual(sealed["diagnostic"]["groups"], 8)
            self.assertEqual(sealed, inventory(self.root, self.cfg, [row]))
            diagnostic.rmdir()
            with self.assertRaisesRegex(ValueError, "changed"):
                inventory(self.root, self.cfg, [row])
            diagnostic.mkdir()
            dump(second, dict(marker=3))
            with self.assertRaisesRegex(ValueError, "changed"):
                inventory(self.root, self.cfg, [row], seal=True)
            self.assertEqual(read(self.root.parent / "index.json"), sealed)

    def test_smoke_before_expansion_in_same_queue(self):
        for name, full in (
            ("link", "grid"),
            ("quantum", "grid"),
            ("storage", "grid"),
            ("pulse", "grid"),
            ("contention", "grid"),
            ("delivery", "cost"),
        ):
            steps = [name + "-smoke", name + "-" + full]
            guard("unit", steps)
            guard("unit", steps[1:])
            with self.assertRaisesRegex(ValueError, "smoke"):
                guard("unit", steps[::-1])
