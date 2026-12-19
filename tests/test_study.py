import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from profiling.study import agreement, assess, observe, paired_intervals, summary_row


def probe(s, arm, delta=0):
    return SimpleNamespace(seed=s, arm=arm, rows=[(i * 2 + s + delta,) for i in range(100)])


class StudyTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "optional for SVG report statistics")
    def test_block_pairing(self):
        data = {
            k: [probe(seed, k, delta) for seed in (17, 18, 19)]
            for k, delta in (("C", 31), ("F", 0), ("G", -3))
        }
        cfg = dict(block_size=10, draws=150, seed=781)
        a, b = paired_intervals(data, cfg)
        self.assertAlmostEqual(a["lo_ms"], 31)
        self.assertAlmostEqual(b["hi_ms"], -3)
        self.assertEqual(a["seed_wins"], 3)
        self.assertEqual(b["seed_wins"], 0)
        self.assertEqual(paired_intervals(data, cfg), [a, b])
        data["C"].reverse()
        with self.assertRaises(ValueError):
            paired_intervals(data, cfg)

    def test_identity(self):
        a = dict(id="d1", prompt_sha256="abc", offset_ns=0, output_ids=[1334, 3])
        v = agreement(None, [a])
        self.assertEqual(agreement(v, [dict(a)]), v)
        with self.assertRaisesRegex(ValueError, "token 2"):
            agreement(v, [dict(a, output_ids=[1334, 2])])
        with self.assertRaisesRegex(ValueError, "arrival"):
            agreement(v, [dict(a, offset_ns=1)])

    def test_secondary_gate(self):
        rows = [
            dict(arm=k, load=80, tpot_ms_p95=t, goodput=g, errors=0)
            for k, t, g in [("C", 50, 1.0), ("F", 54, 1.0), ("G", 48, 1.0)]
        ]
        diffs = [dict(load=80, reference=k, lo_ms=50) for k in ["C", "G"]]
        proto = dict(
            primary=dict(
                load=80,
                compare=["C", "G"],
                max_tpot_p95_ratio=1.1,
                min_goodput_ratio=0.95,
                max_errors=0,
            )
        )
        self.assertFalse(assess(rows, diffs, proto)["passed"])
        rows[-1]["tpot_ms_p95"] = 50
        self.assertTrue(assess(rows, diffs, proto)["passed"])
        diffs[-1]["lo_ms"] = -1
        self.assertFalse(assess(rows, diffs, proto)["passed"])

    @unittest.skipUnless(find_spec("numpy"), "optional for SVG report statistics")
    def test_pooled_elapsed_goodput_and_itl(self):
        rows = [
            dict(
                id="t1",
                ttft_ms=149,
                tpot_ms=20,
                output_n=2,
                prompt_n=200,
                kind="hot",
                phase=0,
                merged=False,
                itl_ms=[20],
                offset_ns=10,
                scheduled_ns=100,
                late_ms=0.1,
            )
        ]
        service = dict(gpu=0, tier="native", trace=True)
        desc = dict(seed=1, arm="A", kv_tokens=74896, events=None)
        w = dict(
            engine=dict(
                num_preemptions_total=0,
                local_cache_hit=128,
                external_kv_transfer=0,
                local_compute=72,
                request_prefill_time_seconds_sum=0.04,
                request_queue_time_seconds_sum=0.10,
            ),
            first_ns=90,
            errors=0,
            timeouts=0,
            host_window=dict(read_bytes=0, write_bytes=0),
            host_drained=dict(read_bytes=0, write_bytes=0),
            drain_s=0.8,
            warm_s=1.0,
            elapsed_s=1.0,
        )

        def observe_one():
            return observe(desc, w, rows, service, dict(ttft_ms=150, tpot_ms=20))

        a = observe_one()
        w["elapsed_s"] = 3.0
        w["engine"]["request_queue_time_seconds_sum"] = 0.14
        rows[0].update(merged=True, itl_ms=None, ttft_ms=180)
        desc["seed"] = 2
        b = observe_one()
        info = summary_row([a, b], 80, "pooled")
        self.assertEqual(info["goodput"], 0.25)
        self.assertEqual(info["pass_fraction"], 0.5)
        self.assertEqual(info["throughput"], 0.5)
        self.assertEqual(info["itl_ms_p95"], 20)
        self.assertEqual(info["merged"], 1)
        self.assertEqual(info["mp_fraction"], 0)
        self.assertAlmostEqual(info["engine_queue_mean_ms"], 120)
        self.assertAlmostEqual(info["engine_prefill_mean_ms"], 40)
        self.assertEqual(info["ttft_mean_ms"], 164.5)
        self.assertEqual(info["compute_per_request"], 72)
