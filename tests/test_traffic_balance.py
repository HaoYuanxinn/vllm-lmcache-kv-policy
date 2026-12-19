import unittest

from profiling.traffic_balance import GIB, OBJECT, balance, counts, discrepancy


def summary(read, write, gpu, mp):
    return dict(
        n=2,
        prompt=1024,
        generated=15,
        gpu_hit=gpu,
        mp_hit=mp,
        compute=1024 - gpu - mp,
        good=1,
        loaded_gib=read * OBJECT / GIB,
        written_gib=write * OBJECT / GIB,
        device_read_gib=read * OBJECT / GIB,
        device_write_gib=(write * OBJECT + 4096) / GIB,
    )


class TrafficTests(unittest.TestCase):
    def test_extra_write_and_subchunk_compute(self):
        before = summary(2, 4, 32, 480)
        after = summary(1, 5, 0, 288)
        diff = balance(before, after)
        self.assertEqual(diff["read_change"], -0.5)
        self.assertEqual(diff["l2_io_change"], 0)
        self.assertEqual(diff["compute_delta"], 224)
        self.assertEqual(diff["gpu_hit_delta"] + diff["mp_hit_delta"], -224)
        self.assertEqual(diff["device_io_change"], 0)
        after["device_write_gib"] += 4096 / GIB
        self.assertGreater(balance(before, after)["device_io_change"], 0)
        self.assertEqual(balance(before, after)["l2_io_change"], 0)

    def test_zero_baselines_and_no_silent_rounding(self):
        before = summary(0, 0, 0, 1024)
        diff = balance(before, summary(1, 0, 0, 512))
        for k in ("read_change", "l2_io_change", "compute_change"):
            self.assertIsNone(diff[k])
        for invalid in (
            dict(mp_hit=1025),
            dict(loaded_gib=(OBJECT + 1) / GIB),
            dict(device_read_gib=-1),
            dict(written_gib=0.5 / GIB),
        ):
            with self.assertRaises(ValueError):
                counts(before | invalid)
        with self.assertRaises(ValueError):
            balance(before, before | dict(generated=16))

    def test_changed_state_is_not_a_decision_at_reference(self):
        request = dict(
            trace="B",
            window="test2",
            line=65568,
            id="case",
            input_tokens=7383,
            output_tokens=356,
            cached_tokens=6656,
        )
        c = request | dict(arm="C", complete_loads=22, T_cells=0, T_jobs=0)
        t = request | dict(arm="T", complete_loads=24, declined=0)
        self.assertEqual(discrepancy(c, t, "T")["residual"], -2)
        self.assertEqual(discrepancy(c, t | dict(complete_loads=0), "T")["residual"], 22)
        for invalid in (dict(T_cells=23), dict(T_cells=1), dict(id="wrong"), dict(line=65569)):
            with self.assertRaises(ValueError):
                discrepancy(c | invalid, t, "T")
