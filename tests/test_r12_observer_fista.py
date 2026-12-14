from __future__ import annotations

import unittest

import numpy as np

from whatsllm.experiments.r12.contracts import R12ContractError
from whatsllm.experiments.r12.fista_head import (
    GRADIENT_LIMIT,
    fit_fista_head,
    fista_reference_parameter_count,
    fit_weighted_standardizer,
    objective_and_gradient,
)
from whatsllm.experiments.r12.observer_features import (
    MomentBatch,
    build_arm_features,
    build_causal_inputs,
    chunked_logsumexp,
    full_vocabulary_moments,
    guard_variance,
    empty_inference_probabilities,
    logsumexp_fp64,
    make_sign_projections,
    moments_from_distribution,
)


class R12ObserverAndFistaTests(unittest.TestCase):
    def test_exact_projection_hashes_sums_and_shapes(self):
        projections = make_sign_projections()
        self.assertEqual(projections.a_raw.shape, (960, 32))
        self.assertEqual(projections.b_raw.shape, (960, 64))
        self.assertEqual(int(projections.a_raw.sum()), -136)
        self.assertEqual(int(projections.b_raw.sum()), 316)
        self.assertEqual(projections.a_raw_sha256, "42cb223d4563c07acc64a30fcb3b93c79c00001eec5f605e181032eaa4d0856f")
        self.assertEqual(projections.b_raw_sha256, "85936f117825593b7aa0abe91ecb769c153b9146198a773c3bfaec064047d679")
        self.assertEqual(projections.a_scaled_sha256, "f8691aa2012f7c1a9d85e268e654a6eceb9fe3f73b2c281b3a1a8e58ed234a09")
        self.assertEqual(projections.b_scaled_sha256, "68053f51bbeaae2cd685c53025dde041f78a6907511299d9002fc31d010b3d5d")

    def test_fixed_toy_full_vocabulary_moment_references_and_orthogonality(self):
        q = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        vectors = np.asarray([[1, 0], [-0.5, 2], [0, -1], [2, 0.5]], dtype=np.float64)
        moments = moments_from_distribution(q, vectors)
        np.testing.assert_allclose(moments.mu[2], [0.8, 0.3], rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(moments.sigma2[2]), 0.18092168665391792, places=14)
        np.testing.assert_allclose(
            moments.covariance[2],
            [0.2215360771116154, -0.08188520230059007],
            rtol=0,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            moments.e[2],
            [-0.8929157402707185, -1.265656048946179],
            rtol=0,
            atol=1e-14,
        )
        centered_logp = np.log(q) - moments.m[0]
        np.testing.assert_allclose(q @ moments.e, np.zeros(2), rtol=0, atol=1e-14)
        np.testing.assert_allclose(q @ (moments.e * centered_logp[:, None]), np.zeros(2), rtol=0, atol=1e-14)

    def test_full_and_chunked_logsumexp_and_fp64_moment_reduction(self):
        rng = np.random.Generator(np.random.PCG64(91))
        values = rng.normal(size=(7, 29)) * 30
        full = logsumexp_fp64(values, axis=1)
        chunked = chunked_logsumexp(values, chunk_size=4, axis=1)
        np.testing.assert_allclose(full, chunked, rtol=0, atol=1e-12)
        vectors = rng.normal(size=(29, 32))
        targets = np.asarray([0, 1, 3, 7, 12, 20, 28], dtype=np.int64)
        a = full_vocabulary_moments(values.astype(np.float32), vectors, targets, chunk_size=29)
        b = full_vocabulary_moments(values.astype(np.float32), vectors, targets, chunk_size=5)
        self.assertLessEqual(float(np.max(np.abs(a.mu - b.mu))), 1e-8)
        self.assertLessEqual(float(np.max(np.abs(a.covariance - b.covariance))), 1e-8)
        self.assertLessEqual(float(np.max(np.abs(a.sigma2 - b.sigma2))), 1e-8)

    def test_binary_zero_residual_and_three_candidate_direction_difference(self):
        q_binary = np.asarray([0.2, 0.8], dtype=np.float64)
        binary_vectors = np.asarray([[1.0, -2.0], [-1.0, 2.0]], dtype=np.float64)
        binary = moments_from_distribution(q_binary, binary_vectors)
        np.testing.assert_allclose(binary.e, np.zeros_like(binary.e), rtol=0, atol=1e-14)

        q = np.asarray([0.2, 0.2, 0.6], dtype=np.float64)
        vectors = np.asarray([[1.0], [-1.0], [0.0]], dtype=np.float64)
        result = moments_from_distribution(q, vectors)
        self.assertAlmostEqual(float(result.e[0, 0] - result.e[1, 0]), 2.0, places=14)

    def test_uniform_logits_disable_the_variance_projection_and_empty_inference_is_uniform(self):
        uniform = moments_from_distribution(np.full(4, 0.25), np.arange(8, dtype=np.float64).reshape(4, 2))
        self.assertFalse(uniform.valid.any())
        np.testing.assert_array_equal(uniform.e, np.zeros_like(uniform.e))
        np.testing.assert_array_equal(empty_inference_probabilities(), np.full(18, 1 / 18))

    def test_causal_shift_is_future_independent_and_zero_id_is_not_padding(self):
        first, target_a, mask_a = build_causal_inputs([2, 3, 4], bos_token_id=0)
        second, target_b, mask_b = build_causal_inputs([2, 3, 9], bos_token_id=0)
        np.testing.assert_array_equal(first, [0, 2, 3])
        np.testing.assert_array_equal(second, first)
        np.testing.assert_array_equal(mask_a, [1, 1, 1])
        np.testing.assert_array_equal(mask_b, mask_a)
        np.testing.assert_array_equal(target_a[:2], target_b[:2])
        hidden_a = np.cumsum(first.astype(np.float64))
        hidden_b = np.cumsum(second.astype(np.float64))
        np.testing.assert_array_equal(hidden_a[:2], hidden_b[:2])
        output = np.arange(30, dtype=np.float64).reshape(3, 10) / 17
        q_a = np.exp(hidden_a[:, None] * output - np.log(np.exp(hidden_a[:, None] * output).sum(axis=1, keepdims=True)))
        q_b = np.exp(hidden_b[:, None] * output - np.log(np.exp(hidden_b[:, None] * output).sum(axis=1, keepdims=True)))
        np.testing.assert_array_equal(q_a[:2], q_b[:2])
        token_zero_input, token_zero_target, token_zero_mask = build_causal_inputs([0, 7])
        np.testing.assert_array_equal(token_zero_input, [0, 0])
        np.testing.assert_array_equal(token_zero_target, [0, 7])
        np.testing.assert_array_equal(token_zero_mask, [1, 1])

    def test_length_one_has_identical_S_and_P_interactions(self):
        moments = MomentBatch(
            mu=np.zeros((1, 32)),
            m=np.zeros(1),
            covariance=np.zeros((1, 32)),
            sigma2=np.ones(1),
            ell_target=np.asarray([-0.5]),
            s=np.asarray([0.25]),
            r=np.ones((1, 32)),
            e=np.arange(32, dtype=np.float64)[None, :],
            rank_count=np.asarray([1]),
            valid=np.asarray([True]),
        )
        rng = np.random.Generator(np.random.PCG64(33))
        hidden = rng.normal(size=(1, 960))
        vy = rng.normal(size=(1, 32))
        u = rng.normal(size=(1, 64))
        arms = build_arm_features(hidden, vy, u, moments)
        np.testing.assert_array_equal(arms["P"][107:], arms["S"][107:])
        self.assertEqual(arms["R"].shape, (363,))
        self.assertEqual(arms["Z"].shape, (363,))
        np.testing.assert_array_equal(arms["Z"][107:], np.zeros(256))

    def test_variance_below_negative_tolerance_is_rejected(self):
        with self.assertRaises(R12ContractError):
            guard_variance(-1.0001e-8)
        np.testing.assert_array_equal(guard_variance([-1e-9, 0.25]), [0.0, 0.25])

    def test_fista_gradient_matches_finite_differences_and_fixed_fit_converges(self):
        rng = np.random.Generator(np.random.PCG64(2026))
        x_small = rng.normal(size=(15, 4))
        y_small = np.arange(15, dtype=np.int64) % 18
        w_small = np.full(15, 1 / 15, dtype=np.float64)
        b = rng.normal(scale=0.03, size=(5, 18))
        _, gradient = objective_and_gradient(x_small, y_small, w_small, b)
        epsilon = 1e-6
        element = (2, 7)
        plus, minus = b.copy(), b.copy()
        plus[element] += epsilon
        minus[element] -= epsilon
        objective_plus = objective_and_gradient(x_small, y_small, w_small, plus)[0]
        objective_minus = objective_and_gradient(x_small, y_small, w_small, minus)[0]
        numeric = (objective_plus - objective_minus) / (2 * epsilon)
        self.assertAlmostEqual(numeric, float(gradient[element]), places=7)

        n = 360
        labels = np.tile(np.arange(18, dtype=np.int64), n // 18)
        features = rng.normal(0.0, 0.2, size=(n, 363))
        features[np.arange(n), labels] += 3.0
        weights = np.full(n, 1 / n, dtype=np.float64)
        fit = fit_fista_head(features, labels, weights)
        self.assertEqual(fit.B.shape, (364, 18))
        self.assertEqual(fit.iterations, 1000)
        self.assertEqual(fista_reference_parameter_count(), 6552)
        self.assertLess(fit.gradient_norm, GRADIENT_LIMIT)
        self.assertFalse(fit.nonconverged)
        self.assertTrue(np.isfinite(fit.objective))

    def test_weighted_training_standardization_zeroes_constant_columns(self):
        x = np.asarray([[1.0, 3.0], [2.0, 3.0], [5.0, 3.0]])
        w = np.asarray([0.2, 0.3, 0.5])
        standardized, scaling = fit_weighted_standardizer(x, w)
        self.assertTrue(scaling.zero_variance[1])
        np.testing.assert_array_equal(standardized[:, 1], np.zeros(3))


if __name__ == "__main__":
    unittest.main()
