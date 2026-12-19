import unittest

from benchmark.gaps import MAIN, Layout, cases, validate
from benchmark.prompts import CHUNK, KV_BYTES
from policy.core import reference


class GapTests(unittest.TestCase):
    def test_main_bins_distinguish_extra_from_read_cost(self):
        keys = {Layout(*p).features().key for p in MAIN}
        self.assertEqual(len(keys), len(MAIN))

    def test_cases(self):
        rows = list(cases(117, 2))
        self.assertEqual(len(rows), 30)
        self.assertEqual(rows, list(cases(117, 2)))
        for _, layout in rows:
            l1 = [i not in layout.positions() for i in range(layout.blocks)]
            self.assertEqual(layout.features(), reference(l1, [True] * layout.blocks))
        with self.assertRaises(ValueError):
            Layout(16, 8, 9)

    def test_signed_evidence(self):
        lay = Layout(16, 4, 1)
        unit = CHUNK * KV_BYTES
        row = dict(
            layout=vars(lay),
            mode="full",
            engine=dict(local_cache_hit=0, external_kv_transfer=4096),
            block={"read_bytes": unit},
        )
        job = dict(
            plans=[dict(action="full", **vars(lay.features()))],
            cells=16,
            l1=15,
            l2=1,
            submitted_bytes=unit,
            failed_objects=0,
            loaded_objects=1,
        )
        validate(row, [job], [dict(direction="retrieve", bytes=16 * unit)])
        self.assertEqual(row["x"]["disk"], 1)
        with self.assertRaises(ValueError):
            validate(row, [job], [dict(direction="retrieve", bytes=unit)])
