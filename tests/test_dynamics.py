import unittest
from collections import Counter
from importlib.util import find_spec

from policy.core import Selector
from profiling.dynamics import (
    breakdown,
    classify,
    contrast,
    opportunity,
    pressure,
    sensitivity,
    snapshot,
    timing,
)
from profiling.study import Observation


def row(i, start, first, end):
    return dict(
        sent_ns=start * 10**6,
        first_ns=first * 10**6,
        last_ns=end * 10**6,
        end_ns=end * 10**6,
        scheduled_ns=(start - 2) * 10**6,
        offset_ns=(start - 2) * 10**6,
        ttft_ms=first - start,
        tpot_ms=end - first,
        id=f"r{i}",
        index=i,
        late_ms=2,
        phase=0,
        doc="demo",
        kind="tail",
        shared=256,
        prompt_n=268,
        cached=256,
        output_n=2,
        ok=True,
    )


class DiagnosticsTests(unittest.TestCase):
    def test_mixed_io_rates_include_drain(self):
        from profiling.dynamics import io_stats

        mib = 2**20
        s = dict(events=dict(metrics={"L2_STORE_COMPLETED.bytes_transferred": 28 * mib}))
        w = dict(
            elapsed_s=9, drain_s=1, host_drained={"read_bytes": 15 * mib, "write_bytes": 30 * mib}
        )
        job = dict(submitted_bytes=14 * mib, loaded_objects=1, load_to_result_ms=50)
        sample = [(s, w, [{"jobs": [job]}])]
        z, d = io_stats(80, "C", sample)
        self.assertEqual(z["achieved_read_mib_s"], 1.4)
        self.assertEqual(z["achieved_write_mib_s"], 2.8)
        self.assertEqual(z["device_read_mib_s"], 1.5)
        self.assertEqual(z["per_job_mib_s_p50"], 280)
        self.assertEqual(d[0]["load_to_result_ms_p50"], 50)
        job["loaded_objects"] = 2
        with self.assertRaises(ValueError):
            io_stats(80, "C", sample)

    slo = {"ttft_ms": 10, "tpot_ms": 20}

    def test_client_overlap_and_origin(self):
        rows = [row(0, 2, 5, 20), row(1, 6, 14, 18), row(2, 17, 25, 48), row(3, 20, 30, 51)]
        obs = list(timing(rows, 0))
        self.assertEqual([p["active"] for p in obs], [1, 2, 3, 2])
        self.assertEqual([p["already_streaming"] for p in obs], [0, 1, 2, 0])
        self.assertEqual(obs[0]["scheduled_ttft_ms"], 5)
        rows[2]["ttft_ms"] += 1
        with self.assertRaisesRegex(ValueError, "ttft_ms"):
            list(timing(rows, 0))

    def test_slo_is_joint(self):
        for ttft, tpot, key in (
            (10, 20, "pass"),
            (11, 20, "ttft"),
            (10, 21, "tpot"),
            (11, 21, "both"),
        ):
            self.assertEqual(classify(dict(ttft_ms=ttft, tpot_ms=tpot), self.slo), key)

    def test_snapshot_does_not_count_replan(self):
        policies = {"F": Selector("threshold", threshold=2), "G": Selector("bridge")}
        r = row(0, 2, 5, 20)
        first = dict(searched=4, memory=2, full=4, disk=2, action="full", reason="baseline")
        j = dict(
            plans=[first, dict(first, disk=0, memory=4)],
            job=5,
            submitted_bytes=28 << 20,
            lookup_ms=8,
        )
        self.assertIsNone(opportunity(dict(plans=[])))
        r["jobs"] = [j]
        t = next(timing([r], 0))
        z = snapshot(r, t, 17, "C", policies, self.slo)
        measurements = pressure(80, "C", [z], 0.022)
        self.assertEqual(measurements["offer_jobs"], 1)
        self.assertEqual(measurements["F_G_differ_same_snapshot"], 1)
        self.assertEqual(z["loaded_bytes"], 28 << 20)
        different = dict(z, arm="F", slo="both", offers=[dict(z["offers"][0], actual="memory")])
        counts = contrast(80, [z], [different])
        self.assertEqual(counts["reference_only"], 1)
        self.assertEqual(counts["same_features_new_action"], 1)
        self.assertEqual(contrast(80, [z], [dict(different, offers=[])])["differing_offer"], 1)
        with self.assertRaises(ValueError):
            contrast(80, [z], [dict(different, id="mismatch")])
        layers = breakdown(80, [z], [dict(different, offers=[])])
        observed = next(r for r in layers if r["axis"] == "observed_offer")
        self.assertEqual((observed["subset"], observed["net_pass_F"]), ("one", -1))
        self.assertEqual(sum(r["n"] for r in layers), 3)
        with self.assertRaisesRegex(ValueError, "slice"):
            breakdown(80, [z], [dict(different, kind="new")])

    @unittest.skipUnless(find_spec("numpy"), "optional report dependency")
    def test_sensitivity_preserves_primary(self):
        def obs(seed, arm, delay):
            return Observation(
                seed,
                arm,
                10,
                [(i + delay, 2, 2) for i in range(1000)],
                Counter(),
                Counter(),
                [],
                [],
                [],
                [],
                True,
                10,
            )

        groups = {k: [obs(s, k, dt) for s in (1, 2, 3)] for k, dt in (("C", 8), ("G", 0), ("F", 3))}
        probes = sensitivity(groups, dict(block_size=50, draws=10, seed=120))
        self.assertEqual(len(probes), 14)
        for r in probes:
            self.assertAlmostEqual(r["ref_minus_policy_ms"], 5 if r["reference"] == "C" else -3)
        self.assertEqual(groups["F"][0].rows[0], (3, 2, 2))
