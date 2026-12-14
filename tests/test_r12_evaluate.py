from __future__ import annotations

import unittest

import numpy as np

from whatsllm.experiments.r12.evaluate import (
    arithmetic_blend,
    arithmetic_seed_mean,
    bootstrap_draws,
    decide_r12,
    error_taxonomy,
    paired_prompt_bootstrap,
    predictions,
    per_prompt_hit_deltas,
    stable_ranks,
    switch_taxonomy,
)


class R12EvaluateTests(unittest.TestCase):
    def test_probability_space_blend_and_seed_mean(self):
        d = np.full((2, 18), 1 / 18, dtype=np.float64)
        m = np.full((2, 18), 1 / 18, dtype=np.float64)
        np.testing.assert_allclose(arithmetic_blend(d, m), d, rtol=0, atol=1e-15)
        first = d.copy()
        second = d.copy()
        first[:, 0] = 0.5
        first[:, 1:] = 0.5 / 17
        second[:, 1] = 0.5
        second[:, [index for index in range(18) if index != 1]] = 0.5 / 17
        mean = arithmetic_seed_mean([first, second])
        np.testing.assert_allclose(mean, (first + second) / 2, rtol=0, atol=1e-15)
        np.testing.assert_allclose(mean.sum(axis=1), 1.0, rtol=0, atol=1e-15)

    def test_bootstrap_draw_hash_and_identical_prediction_zero_interval(self):
        draws, digest = bootstrap_draws()
        self.assertEqual(draws.shape, (2000, 50))
        self.assertEqual(
            digest,
            "e55537e131209dcbb9afaa5983f1a8613c5b63abe3ce0e3320b493e0e87c28ec",
        )
        labels = np.tile(np.arange(18, dtype=np.int64), 50)
        prompt_ids = [f"PROMPT-{index:02d}" for index in range(50) for _ in range(18)]
        probabilities = np.full((900, 18), 0.05 / 17, dtype=np.float64)
        probabilities[np.arange(900), labels] = 0.95
        predicted = predictions(probabilities)
        prompts, deltas = per_prompt_hit_deltas(labels, prompt_ids, predicted, predicted.copy())
        self.assertEqual(len(prompts), 50)
        result = paired_prompt_bootstrap(deltas, draws=draws)
        self.assertEqual(result["estimate_ba_delta"], 0.0)
        self.assertEqual(result["ci_95"], [0.0, 0.0])
        self.assertEqual(result["bootstrap_wins"], 0)
        self.assertEqual(result["bootstrap_ties"], 2000)
        self.assertEqual(result["bootstrap_losses"], 0)

    def test_stable_tied_ranks_and_switch_taxonomy(self):
        tied = np.full((1, 18), 1 / 18, dtype=np.float64)
        np.testing.assert_array_equal(stable_ranks(tied)[0], np.arange(1, 19))
        self.assertEqual(int(predictions(tied)[0]), 0)
        y = np.arange(18, dtype=np.int64)
        probabilities = np.full((18, 18), 0.05 / 17, dtype=np.float64)
        probabilities[np.arange(18), y] = 0.95
        switched = switch_taxonomy(y, probabilities, probabilities.copy())
        self.assertEqual(switched["rescues"], 0)
        self.assertEqual(switched["losses"], 0)
        self.assertEqual(switched["wrong_to_wrong"], 0)
        self.assertEqual(switched["unchanged"], 18)
        self.assertEqual(switched["switch_taxonomy_sum"], 0)
        self.assertEqual(switched["net_hits"], 0)

    def test_three_tier_error_taxonomy_sums_and_bidirectional_class_costs(self):
        truth = np.asarray([0, 0, 5, 9, 11, 11, 16, 17], dtype=np.int64)
        guess = np.asarray([1, 5, 6, 10, 12, 16, 17, 0], dtype=np.int64)
        result = error_taxonomy(truth, guess)
        self.assertEqual(result["same_vendor"], 4)
        self.assertEqual(result["same_group_different_vendor"], 2)
        self.assertEqual(result["cross_group"], 2)
        self.assertEqual(result["all_errors"], 8)

    def test_decision_ladder_distinguishes_invalid_no_gain_inconclusive_and_dev_gain(self):
        common = dict(
            nonconverged_fits=0,
            hits_p=520,
            hits_r=500,
            hits_d=510,
            seed_nets=(10, 10),
            fold_nets={0: 1, 1: 2, 2: 0, 3: 3, 4: -1},
            delta_ll=0.01,
            ba_ci_low=0.005,
        )
        status, gates = decide_r12(valid=False, **common)
        self.assertEqual(status, "INCOMPLETE_OR_INVALID")
        self.assertFalse(gates["valid_oof"])
        status, _ = decide_r12(valid=True, **{**common, "hits_p": 500})
        self.assertEqual(status, "NO_GAIN")
        status, _ = decide_r12(valid=True, **{**common, "ba_ci_low": -0.001})
        self.assertEqual(status, "INCONCLUSIVE")
        status, gates = decide_r12(valid=True, **common)
        self.assertEqual(status, "DEV_GAIN")
        self.assertTrue(all(gates.values()))
        status, _ = decide_r12(valid=True, source_ci_high=0.02, **common)
        self.assertEqual(status, "RECOMMEND_FOLLOWUP")


if __name__ == "__main__":
    unittest.main()
