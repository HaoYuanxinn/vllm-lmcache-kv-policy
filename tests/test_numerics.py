import unittest

from profiling.numerics import episode, score_check


class GreedyTests(unittest.TestCase):
    def test_tie_can_produce_either_greedy_candidate(self):
        scores = {f"token_id:{n}": (-1.5 if n < 2 else -6.0) for n in range(5)}
        a = dict(output_ids=[3, 1], repeat=1, top=[dict(scores, **{"token_id:3": -0.4}), scores])
        b = dict(a, output_ids=[3, 0])
        score_check(a, True)
        score_check(b, True)
        x = episode(a, b, dict(b))
        self.assertEqual((x["common"], x["first_position"]), (1, 2))
        self.assertEqual(x["cold_scores"], {"0": -1.5, "1": -1.5})
        self.assertIsNone(episode(a, a, a)["first_position"])

    def test_reject_invalid_argmax_and_invalid_control(self):
        scores = {f"token_id:{n}": -n - 1 for n in range(5)}
        with self.assertRaisesRegex(ValueError, "top-scoring"):
            score_check(dict(output_ids=[3], top=[scores]), True)
        with self.assertRaisesRegex(ValueError, "top five"):
            score_check(
                dict(output_ids=[0], top=[dict(scores, **{"token_id:3": float("nan")})]), True
            )
        with self.assertRaisesRegex(ValueError, "unstable"):
            episode(dict(output_ids=[1]), dict(output_ids=[1]), dict(output_ids=[3]))
