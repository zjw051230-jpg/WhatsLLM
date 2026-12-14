from __future__ import annotations

import ast
from dataclasses import replace
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from whatsllm.experiments.r09 import contracts
from whatsllm.experiments.r09 import track_c_generative as track_c
from whatsllm.experiments.r09 import track_d_convergence as track_d


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _grouped_fixture(
    *,
    n_official: int = 8,
    n_p1: int = 18,
    dimension: int = 3,
    n_p2_per_class_zero: int = 0,
    seed: int = 1307,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=0.4, size=(contracts.NUM_CLASSES, dimension))
    prompt_effect = rng.normal(scale=0.35, size=(n_official + n_p1, dimension))
    rows: list[dict[str, object]] = []
    values: list[np.ndarray] = []
    for source, count, offset in (("official", n_official, 0), ("p1", n_p1, n_official)):
        for prompt_index in range(count):
            prompt = f"{source}-{prompt_index:03d}"
            a = prompt_effect[offset + prompt_index]
            for class_index, label in enumerate(contracts.LABELS):
                row_id = f"{source}-{prompt_index:03d}-{class_index:02d}"
                residual = rng.normal(scale=0.55 + 0.01 * class_index, size=dimension)
                values.append(means[class_index] + a + residual)
                rows.append(
                    {
                        "id": row_id,
                        "prompt_id": prompt,
                        "label": label,
                        "model": label,
                        "source_group": source,
                        "row_pool": "official_dev" if source == "official" else "P1",
                    }
                )
    complete = np.arange(len(rows), dtype=np.int64)
    p2_indices: list[int] = []
    for prompt_index in range(n_p2_per_class_zero):
        row_index = len(rows)
        p2_indices.append(row_index)
        label = contracts.LABELS[0]
        rows.append(
            {
                "id": f"p2-{prompt_index:03d}-00",
                "prompt_id": f"p2-{prompt_index:03d}",
                "label": label,
                "model": label,
                "source_group": "p2",
                "row_pool": "P2",
            }
        )
        values.append(means[0] + rng.normal(scale=0.8, size=dimension))
    frame = pd.DataFrame(rows)
    return np.asarray(values, dtype=np.float64), frame, complete, np.asarray(p2_indices, dtype=np.int64)


def _weighted_cov(values: np.ndarray, raw_weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(raw_weights, dtype=np.float64)
    total = float(weights.sum())
    center = np.average(values, axis=0, weights=weights)
    centered = values - center
    denominator = total - float(np.dot(weights, weights)) / total
    return (centered.T * weights) @ centered / denominator


def _zero_heterogeneity_fixture() -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    prompt_count = 6
    dimension = 2
    base = np.asarray(
        [[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0], [-0.5, -np.sqrt(3.0) / 2.0]],
        dtype=np.float64,
    )
    x = np.tile(base, (2, 1)) * np.sqrt((17.0 / 18.0) / 0.6)
    class_means = np.stack(
        [np.asarray([index / 17.0, ((index * 7) % 17) / 17.0], dtype=np.float64) for index in range(18)]
    )
    class_means -= class_means.mean(axis=0)
    signs = np.asarray([1.0] * 9 + [-1.0] * 9)
    rows: list[dict[str, object]] = []
    observations: list[np.ndarray] = []
    for prompt_index in range(prompt_count):
        for class_index, label in enumerate(contracts.LABELS):
            observations.append(class_means[class_index] + signs[class_index] * x[prompt_index])
            rows.append(
                {
                    "id": f"o-{prompt_index:02d}-{class_index:02d}",
                    "prompt_id": f"o-{prompt_index:02d}",
                    "label": label,
                    "source_group": "official",
                    "row_pool": "official_dev",
                }
            )
    return np.asarray(observations, dtype=np.float64), pd.DataFrame(rows), np.arange(len(rows), dtype=np.int64)


def _cv_fixture(seed: int = 45) -> tuple[dict[str, dict[tuple[int, int], np.ndarray]], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    prompt_latents: dict[str, np.ndarray] = {}
    for prompt_index in range(50):
        prompt_latents[f"official-{prompt_index:03d}"] = rng.normal(size=257)
    for prompt_index in range(18):
        prompt_latents[f"p1-{prompt_index:03d}"] = rng.normal(size=257)
    for prompt_index in range(50):
        fold = prompt_index // 10
        prompt = f"official-{prompt_index:03d}"
        for class_index, label in enumerate(contracts.LABELS):
            rows.append(
                {
                    "id": f"o-{prompt_index:03d}-{class_index:02d}",
                    "prompt_id": prompt,
                    "label": label,
                    "source_group": "official",
                    "row_pool": "official_dev",
                    "fold": fold,
                }
            )
    for prompt_index in range(18):
        prompt = f"p1-{prompt_index:03d}"
        for class_index, label in enumerate(contracts.LABELS):
            rows.append(
                {
                    "id": f"p1-{prompt_index:03d}-{class_index:02d}",
                    "prompt_id": prompt,
                    "label": label,
                    "source_group": "p1",
                    "row_pool": "P1",
                    "fold": -1,
                }
            )
    frame = pd.DataFrame(rows)
    row_count = len(frame)
    features: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    for backbone_index, backbone in enumerate(contracts.BACKBONE_ORDER):
        block = np.empty((row_count, 257), dtype=np.float64)
        for row_index, row in frame.iterrows():
            latent = prompt_latents[str(row["prompt_id"])]
            class_index = contracts.LABEL_TO_IDX[str(row["label"])]
            class_signal = np.zeros(257, dtype=np.float64)
            class_signal[(class_index * 11 + backbone_index * 3) % 257] = 0.4
            block[row_index] = latent + class_signal + rng.normal(scale=0.01, size=257)
        features[backbone] = {(2, pool): block + pool * 0.01 for pool in range(3)}
    return features, frame


class TrackCGenerativeTests(unittest.TestCase):
    def test_01_c05_recovers_c01_at_zero_heterogeneity(self) -> None:
        projected, rows, complete = _zero_heterogeneity_fixture()
        moments = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        c01 = track_c.fit_track_c_model(moments, config="R09-C01")
        c05 = track_c.fit_track_c_model(moments, config="R09-C05", c05_rows=rows)
        self.assertIsNotNone(c05.c05)
        assert c05.c05 is not None
        self.assertLessEqual(
            float(np.max(np.abs(c05.c05.L @ c05.c05.L.T - moments.W_star))), 1e-12
        )
        factor_eigenvalues = np.linalg.eigvalsh(moments.W_star)
        recovered_eigenvectors = c05.c05.L / np.sqrt(factor_eigenvalues)[None, :]
        np.testing.assert_allclose(recovered_eigenvectors.T @ recovered_eigenvectors, np.eye(2), atol=1e-12)
        for column in range(recovered_eigenvectors.shape[1]):
            pivot = int(np.argmax(np.abs(recovered_eigenvectors[:, column])))
            self.assertGreaterEqual(float(recovered_eigenvectors[pivot, column]), 0.0)
        for matrix in c05.c05.brackets:
            eigenvalues = np.linalg.eigvalsh(matrix)
            self.assertGreaterEqual(float(eigenvalues.min()), 0.25 - 1e-12)
            self.assertLessEqual(float(eigenvalues.max()), 4.0 + 1e-12)
        self.assertTrue(np.all(c05.c05.brackets == np.eye(projected.shape[1])))
        np.testing.assert_array_equal(c05.covariances, c01.covariances)
        score_points = projected[[0, 7, 25, 67]]
        logits_01 = track_c.predict_track_c_model(c01, score_points)["R09-C01"][0]
        logits_05 = track_c.predict_track_c_model(c05, score_points)["R09-C05"][0]
        self.assertLessEqual(float(np.max(np.abs(logits_01 - logits_05))), 1e-12)

    def test_weighted_moments_match_hand_calculated_finite_sample_correction(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=5, n_p1=4, dimension=3)
        moments = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        raw_weights = np.asarray([2.0 if source == "official" else 1.0 for source in moments.group_sources])
        groups = moments.group_values
        centers = groups.mean(axis=1)
        residuals = groups - centers[:, None, :]
        sm = _weighted_cov(centers, raw_weights)
        rg = np.stack([_weighted_cov(residuals[:, class_index], raw_weights) for class_index in range(18)])
        w0 = rg.mean(axis=0) / (1.0 - 1.0 / 18.0)
        p0 = sm - w0 / 18.0
        e = (rg - w0[None, :, :] / 18.0) / (1.0 - 2.0 / 18.0)
        np.testing.assert_allclose(moments.P0, p0, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(moments.W0, w0, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(moments.E_raw, e, rtol=0.0, atol=1e-13)
        n_eff = (2 * 5 + 4) ** 2 / (4 * 5 + 4)
        self.assertAlmostEqual(moments.n_eff, n_eff, places=14)
        self.assertAlmostEqual(moments.denominator, 1.0 - 1.0 / n_eff, places=14)

    def test_simulated_random_effects_recover_prompt_and_residual_covariance(self) -> None:
        rng = np.random.default_rng(991)
        n_official, n_p1, dimension = 160, 80, 2
        p_true = np.diag([0.35, 0.60])
        class_residuals = np.stack(
            [np.diag([0.25 + 0.005 * index, 0.45 + 0.004 * index]) for index in range(18)]
        )
        mean = rng.normal(size=(18, dimension))
        rows: list[dict[str, object]] = []
        values: list[np.ndarray] = []
        for source, count, source_scale in (("official", n_official, 1.0), ("p1", n_p1, 1.0)):
            for prompt_index in range(count):
                prompt = f"{source}-{prompt_index:04d}"
                effect = rng.multivariate_normal(np.zeros(dimension), p_true) * source_scale
                for class_index, label in enumerate(contracts.LABELS):
                    residual = rng.multivariate_normal(np.zeros(dimension), class_residuals[class_index])
                    values.append(mean[class_index] + effect + residual)
                    rows.append(
                        {
                            "id": f"{prompt}-{class_index:02d}",
                            "prompt_id": prompt,
                            "label": label,
                            "source_group": source,
                            "row_pool": "official_dev" if source == "official" else "P1",
                        }
                    )
        frame = pd.DataFrame(rows)
        moments = track_c.estimate_random_effects_moments(
            np.asarray(values), frame, complete_row_indices=np.arange(len(frame))
        )
        self.assertLess(float(np.linalg.norm(moments.P0 - p_true) / np.linalg.norm(p_true)), 0.13)
        self.assertLess(float(np.linalg.norm(moments.W0 - class_residuals.mean(axis=0)) / np.linalg.norm(class_residuals.mean(axis=0))), 0.12)
        self.assertTrue(np.isfinite(moments.E_raw).all())

    def test_incomplete_or_duplicate_complete_prompt_fails_closed(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=4, n_p1=3)
        malformed = rows.drop(index=0).reset_index(drop=True)
        malformed_values = np.delete(projected, 0, axis=0)
        with self.assertRaises(ValueError):
            track_c.estimate_random_effects_moments(
                malformed_values, malformed, complete_row_indices=np.arange(len(malformed_values))
            )
        duplicate = rows.copy()
        duplicate.loc[0, "label"] = duplicate.loc[1, "label"]
        with self.assertRaises(ValueError):
            track_c.estimate_random_effects_moments(
                projected, duplicate, complete_row_indices=complete
            )

    def test_psd_floor_zero_trace_and_positive_definite_score(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=5, n_p1=4, dimension=2)
        zero = np.zeros_like(projected)
        zero_moments = track_c.estimate_random_effects_moments(
            zero, rows, complete_row_indices=complete
        )
        self.assertAlmostEqual(zero_moments.h, 1e-8, places=20)
        self.assertTrue(np.all(np.linalg.eigvalsh(zero_moments.P) >= -1e-15))
        self.assertTrue(np.all(np.linalg.eigvalsh(zero_moments.W_star) > 0.0))
        model = track_c.fit_track_c_model(zero_moments, config="R09-C01")
        result = track_c.predict_track_c_model(model, np.zeros((1, 2)))["R09-C01"]
        self.assertTrue(np.isfinite(result[0]).all())
        self.assertAlmostEqual(float(result[1].sum()), 1.0, places=14)

    def test_shared_gaussian_is_lda_up_to_row_constant(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=8, n_p1=18, dimension=3)
        moments = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        covariance = moments.P + moments.W_star
        points = np.random.default_rng(70).normal(size=(11, 3))
        logits = track_c.gaussian_logits(
            points,
            moments.class_means,
            np.repeat(covariance[None, :, :], 18, axis=0),
        )
        inverse_means = np.linalg.solve(covariance, moments.class_means.T).T
        linear = points @ inverse_means.T - 0.5 * np.einsum(
            "gd,gd->g", moments.class_means, inverse_means
        )[None, :]
        centered = logits - linear
        self.assertLess(float(np.max(np.ptp(centered, axis=1))), 1e-11)

    def test_student_t_scale_parameterization_and_extreme_logsumexp(self) -> None:
        covariance = np.asarray([[2.0, 0.3], [0.3, 1.2]], dtype=np.float64)
        scale = track_c.student_t_scale_from_covariance(covariance, 8.0)
        np.testing.assert_allclose(scale * (8.0 / 6.0), covariance, rtol=0.0, atol=1e-15)
        density = track_c.student_t_log_density(np.asarray([[0.2, -0.1]]), np.zeros(2), scale, 8.0)
        self.assertTrue(np.isfinite(density).all())
        logits = np.asarray([[1e4, -1e4] + [0.0] * 16, [-1e4, 1e4] + [0.0] * 16])
        probabilities = track_c.probabilities_from_logits(logits)
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-15)
        projected, rows, complete, _p2 = _grouped_fixture(n_official=8, n_p1=18, dimension=2)
        moments = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        mixture = track_c.MixtureClass(
            centers=np.asarray([[-0.2, 0.0], [0.2, 0.0]]),
            weights=np.asarray([0.4, 0.6]),
            supported=True,
            reason="supported",
            component_counts=np.asarray([20, 20]),
            component_effective_sizes=np.asarray([20.0, 20.0]),
            component_source_counts=np.asarray([[10, 10], [10, 10]]),
            separation=0.2,
        )
        mixture_scores = track_c._mixture_logits(
            np.asarray([[1e100, -1e100]]),
            moments,
            np.repeat(np.eye(2)[None, :, :], 18, axis=0),
            [mixture] * 18,
        )
        self.assertTrue(np.isfinite(mixture_scores).all())
        self.assertAlmostEqual(float(track_c.probabilities_from_logits(mixture_scores).sum()), 1.0, places=14)

    def test_c04_student_t_uses_sigma_plus_prompt_covariance(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=8, n_p1=18, dimension=2)
        base_moments = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        moments = replace(base_moments, P=np.asarray([[0.45, 0.08], [0.08, 0.32]]))
        residual = np.asarray([[1.3, 0.18], [0.18, 0.9]], dtype=np.float64)
        covariances = np.repeat(residual[None, :, :], 18, axis=0)
        unsupported = track_c.MixtureClass(
            centers=np.zeros((2, 2)), weights=np.asarray([1.0, 0.0]), supported=False,
            reason="guarded_fallback", component_counts=np.zeros(2, dtype=np.int64),
            component_effective_sizes=np.zeros(2), component_source_counts=np.zeros((2, 2), dtype=np.int64),
            separation=0.0,
        )
        main_mix = track_c.MixtureClass(
            centers=np.asarray([[-0.24, 0.04], [0.19, -0.03]]),
            weights=np.asarray([0.35, 0.65]), supported=True, reason="supported",
            component_counts=np.asarray([24, 24]), component_effective_sizes=np.asarray([24.0, 24.0]),
            component_source_counts=np.asarray([[12, 12], [12, 12]]), separation=0.2,
        )
        random_mix = track_c.MixtureClass(
            centers=np.asarray([[-0.1, 0.2], [0.3, -0.1]]),
            weights=np.asarray([0.6, 0.4]), supported=True, reason="supported",
            component_counts=np.asarray([24, 24]), component_effective_sizes=np.asarray([24.0, 24.0]),
            component_source_counts=np.asarray([[12, 12], [12, 12]]), separation=0.2,
        )
        model = track_c.TrackCModel(
            "R09-C04",
            moments,
            covariances,
            mixtures=(main_mix, *([unsupported] * 17)),
            random_mixtures=(random_mix, *([unsupported] * 17)),
        )
        point = np.asarray([[0.15, -0.2]], dtype=np.float64)
        predictions = track_c.predict_track_c_model(model, point)
        marginal = residual + moments.P
        scale = track_c.student_t_scale_from_covariance(marginal)
        expected_one = track_c.student_t_log_density(
            point, moments.class_means[0], scale
        )[0]
        expected_main = track_c.logsumexp(
            np.asarray([
                np.log(main_mix.weights[index])
                + track_c.student_t_log_density(
                    point, moments.class_means[0] + main_mix.centers[index], scale
                )[0]
                for index in range(2)
            ])
        )
        expected_random = track_c.logsumexp(
            np.asarray([
                np.log(random_mix.weights[index])
                + track_c.student_t_log_density(
                    point, moments.class_means[0] + random_mix.centers[index], scale
                )[0]
                for index in range(2)
            ])
        )
        self.assertAlmostEqual(predictions["R09-C04-1COMP"][0][0, 0], expected_one, places=12)
        self.assertAlmostEqual(predictions["R09-C04"][0][0, 0], expected_main, places=12)
        self.assertAlmostEqual(predictions["R09-C04-RANDOM"][0][0, 0], expected_random, places=12)
        larger_prompt_moments = replace(moments, P=2.0 * moments.P)
        larger_prompt_model = replace(model, moments=larger_prompt_moments)
        larger_predictions = track_c.predict_track_c_model(larger_prompt_model, point)
        self.assertGreater(
            abs(larger_predictions["R09-C04-1COMP"][0][0, 0] - predictions["R09-C04-1COMP"][0][0, 0]),
            1e-6,
        )
        self.assertGreater(
            abs(larger_predictions["R09-C04"][0][0, 0] - predictions["R09-C04"][0][0, 0]),
            1e-6,
        )

    def test_p2_perturbation_leaves_projection_and_complete_moments_bitwise_unchanged(self) -> None:
        rng = np.random.default_rng(31)
        official_prompts, p1_prompts, excluded_prompts, p2_count = 20, 18, 1, 10
        rows: list[dict[str, object]] = []
        for source, count in (("official", official_prompts + excluded_prompts), ("p1", p1_prompts)):
            for prompt_index in range(count):
                prompt = f"{source}-{prompt_index:03d}"
                for class_index, label in enumerate(contracts.LABELS):
                    rows.append(
                        {
                            "id": f"{source}-{prompt_index:03d}-{class_index:02d}",
                            "prompt_id": prompt,
                            "label": label,
                            "source_group": source,
                            "row_pool": "official_dev" if source == "official" else "P1",
                        }
                    )
        for prompt_index in range(p2_count):
            rows.append(
                {
                    "id": f"p2-{prompt_index:03d}-00",
                    "prompt_id": f"p2-{prompt_index:03d}",
                    "label": contracts.LABELS[0],
                    "source_group": "p2",
                    "row_pool": "P2",
                }
            )
        frame = pd.DataFrame(rows)
        official = np.flatnonzero(frame["source_group"].eq("official").to_numpy())
        p1 = np.flatnonzero(frame["source_group"].eq("p1").to_numpy())
        p2 = np.flatnonzero(frame["source_group"].eq("p2").to_numpy())
        excluded = official[-18:]
        official_train = official[:-18]
        features = {
            backbone: {
                (2, pool): rng.normal(size=(len(frame), 257)).astype(np.float64)
                for pool in range(3)
            }
            for backbone in contracts.BACKBONE_ORDER
        }
        first = track_c.fit_track_c_projection(
            features,
            frame,
            official_train_indices=official_train,
            p1_indices=p1,
            p2_indices=p2,
            excluded_fold_indices=excluded,
            d=3,
            prep_seed=73,
            representation="l100_only",
        )
        changed_features = {
            backbone: {key: value.copy() for key, value in blocks.items()}
            for backbone, blocks in features.items()
        }
        for blocks in changed_features.values():
            for matrix in blocks.values():
                matrix[p2] += rng.normal(scale=1000.0, size=matrix[p2].shape)
        second = track_c.fit_track_c_projection(
            changed_features,
            frame,
            official_train_indices=official_train,
            p1_indices=p1,
            p2_indices=p2,
            excluded_fold_indices=excluded,
            d=3,
            prep_seed=73,
            representation="l100_only",
        )
        self.assertFalse(first.pca.whiten)
        np.testing.assert_array_equal(first.pca.components_, second.pca.components_)
        np.testing.assert_array_equal(first.pca.mean_, second.pca.mean_)
        fit_rows = np.concatenate((official_train, p1))
        np.testing.assert_array_equal(first.projected[fit_rows], second.projected[fit_rows])
        moments_a = track_c.estimate_random_effects_moments(
            first.projected,
            frame,
            complete_row_indices=first.complete_row_indices,
            p2_indices=p2,
        )
        moments_b = track_c.estimate_random_effects_moments(
            second.projected,
            frame,
            complete_row_indices=second.complete_row_indices,
            p2_indices=p2,
        )
        np.testing.assert_array_equal(moments_a.P, moments_b.P)
        np.testing.assert_array_equal(moments_a.W_star, moments_b.W_star)
        self.assertGreater(float(np.max(np.abs(moments_a.E_adjusted - moments_b.E_adjusted))), 0.0)
        c05_a = track_c.fit_c05_covariances(moments_a, frame)
        c05_b = track_c.fit_c05_covariances(moments_b, frame)
        self.assertGreater(float(np.max(np.abs(c05_a.variance_class - c05_b.variance_class))), 0.0)

    def test_c05_p2_jackknife_deletes_all_classes_at_a_prompt_together(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(
            n_official=12, n_p1=18, dimension=2, seed=824
        )
        rng = np.random.default_rng(8241)
        p2_rows: list[dict[str, object]] = []
        p2_values: list[np.ndarray] = []
        for prompt_index in range(12):
            shared = rng.normal(scale=1.1, size=2)
            for class_index in (0, 1):
                p2_rows.append(
                    {
                        "id": f"p2-{prompt_index:02d}-{class_index:02d}",
                        "prompt_id": f"p2-{prompt_index:02d}",
                        "label": contracts.LABELS[class_index],
                        "source_group": "p2",
                        "row_pool": "P2",
                    }
                )
                p2_values.append(shared + rng.normal(scale=0.15, size=2) + class_index * 0.2)
        p2_frame = pd.DataFrame(p2_rows)
        joined_rows = pd.concat((rows, p2_frame), ignore_index=True)
        joined_values = np.concatenate((projected, np.asarray(p2_values)), axis=0)
        p2_indices = np.arange(len(rows), len(joined_rows), dtype=np.int64)
        moments = track_c.estimate_random_effects_moments(
            joined_values,
            joined_rows,
            complete_row_indices=complete,
            p2_indices=p2_indices,
        )
        grouped_fit = track_c.fit_c05_covariances(moments, joined_rows)
        self.assertEqual(grouped_fit.diagnostics["P2_prompt_jackknife_prompt_count"], 12)
        self.assertGreater(
            float(np.max(grouped_fit.diagnostics["P2_prompt_jackknife_variance_family"])), 0.0
        )
        split_rows = joined_rows.copy()
        for row_index in p2_indices:
            split_rows.loc[row_index, "prompt_id"] = (
                f"{split_rows.loc[row_index, 'prompt_id']}-class-{split_rows.loc[row_index, 'label']}"
            )
        split_moments = track_c.estimate_random_effects_moments(
            joined_values,
            split_rows,
            complete_row_indices=complete,
            p2_indices=p2_indices,
        )
        split_fit = track_c.fit_c05_covariances(split_moments, split_rows)
        self.assertEqual(split_fit.diagnostics["P2_prompt_jackknife_prompt_count"], 24)
        self.assertGreater(
            float(np.max(np.abs(
                grouped_fit.diagnostics["P2_prompt_jackknife_variance_family"]
                - split_fit.diagnostics["P2_prompt_jackknife_variance_family"]
            ))),
            1e-10,
        )

    def test_c03_pairing_shuffle_preserves_each_source_class_marginal(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=21, n_p1=19, dimension=2)
        paired = track_c.estimate_random_effects_moments(
            projected,
            rows,
            complete_row_indices=complete,
            break_pairing=True,
            pairing_seed=123,
        )
        actual = track_c.estimate_random_effects_moments(
            projected, rows, complete_row_indices=complete
        )
        self.assertTrue(paired.pairing_broken)
        self.assertEqual(paired.group_sources, actual.group_sources)
        for source in ("official", "p1"):
            source_rows = [i for i, value in enumerate(actual.group_sources) if value == source]
            for class_index in range(18):
                original = actual.group_values[source_rows, class_index]
                permuted = paired.group_values[source_rows, class_index]
                np.testing.assert_array_equal(
                    original[np.lexsort(original.T[::-1])],
                    permuted[np.lexsort(permuted.T[::-1])],
                )
        self.assertFalse(np.array_equal(paired.group_values, actual.group_values))

    def test_c04_low_support_and_degenerate_components_fall_back(self) -> None:
        low = track_c._fit_mixture_class(
            np.zeros((24, 2)),
            np.asarray(["official"] * 12 + ["p1"] * 12, dtype=object),
            np.ones(24),
            seed=3,
            covariance=np.eye(2),
        )
        self.assertFalse(low.supported)
        self.assertEqual(low.reason, "class_support_below_40")
        degenerate = track_c._fit_mixture_class(
            np.zeros((40, 2)),
            np.asarray(["official"] * 20 + ["p1"] * 20, dtype=object),
            np.ones(40),
            seed=3,
            covariance=np.eye(2),
        )
        self.assertFalse(degenerate.supported)
        self.assertIn(degenerate.reason, {"empty_or_degenerate_component", "component_distinct_prompt_support_below_20", "coincident_component_centers"})

    def test_c04_random_assignment_preserves_component_source_marginals(self) -> None:
        rng = np.random.default_rng(432)
        sources = np.asarray(["official"] * 40 + ["p1"] * 40, dtype=object)
        labels = np.tile(np.asarray([0] * 20 + [1] * 20), 2)
        observations = np.stack(
            [np.asarray([(-1.0 if label == 0 else 1.0), 0.0]) + rng.normal(scale=0.1, size=2) for label in labels]
        )
        weights = np.asarray([2.0] * 40 + [1.0] * 40)
        covariance = np.diag([2.0, 1.0])
        fitted = track_c._fit_mixture_class(
            observations,
            sources,
            weights,
            seed=22,
            covariance=covariance,
            labels_override=labels,
        )
        random_fit = track_c._fit_mixture_class(
            observations,
            sources,
            weights,
            seed=22,
            covariance=covariance,
            random_assignment=True,
            labels_override=labels,
        )
        self.assertTrue(fitted.supported)
        self.assertTrue(random_fit.supported)
        np.testing.assert_array_equal(fitted.component_counts, random_fit.component_counts)
        np.testing.assert_array_equal(fitted.component_source_counts, random_fit.component_source_counts)
        factor = np.linalg.cholesky(covariance)
        scaled = np.linalg.solve(factor, fitted.centers.T).T
        self.assertLessEqual(float(np.max(np.linalg.norm(scaled, axis=1))), 1.0 + 1e-12)

    def test_singleton_batch_and_row_order_invariance(self) -> None:
        projected, rows, complete, _p2 = _grouped_fixture(n_official=12, n_p1=18, dimension=3)
        eval_rows = np.arange(complete[-1] + 1, len(rows), dtype=np.int64)
        if len(eval_rows) == 0:
            eval_rows = np.asarray([0, 7, 39], dtype=np.int64)
        else:
            eval_rows = np.asarray([0, 7, 39], dtype=np.int64)
        model_rows, eval_rows = rows, eval_rows
        moments = track_c.estimate_random_effects_moments(
            projected, model_rows, complete_row_indices=complete
        )
        model = track_c.fit_track_c_model(moments, config="R09-C01")
        batch_logits, batch_probs = track_c.predict_track_c_model(model, projected[eval_rows])["R09-C01"]
        singleton_logits = np.stack(
            [track_c.predict_track_c_model(model, projected[[index]])["R09-C01"][0][0] for index in eval_rows]
        )
        np.testing.assert_allclose(singleton_logits, batch_logits, rtol=0.0, atol=1e-12)
        fp32_probs = track_c.predict_track_c_model(model, projected[eval_rows].astype(np.float32))["R09-C01"][1]
        self.assertLessEqual(float(np.max(np.abs(fp32_probs - batch_probs))), 1e-6)
        permutation = np.asarray([2, 0, 1], dtype=np.int64)
        reordered = track_c.predict_track_c_model(model, projected[eval_rows[permutation]])["R09-C01"][1]
        np.testing.assert_allclose(reordered, batch_probs[permutation], rtol=0.0, atol=1e-12)
        row_permutation = np.random.default_rng(27).permutation(len(rows))
        shuffled_moments = track_c.estimate_random_effects_moments(
            projected[row_permutation],
            rows.iloc[row_permutation].reset_index(drop=True),
            complete_row_indices=np.arange(len(row_permutation)),
        )
        np.testing.assert_allclose(shuffled_moments.P, moments.P, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(shuffled_moments.W_star, moments.W_star, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(shuffled_moments.class_means, moments.class_means, rtol=0.0, atol=1e-12)

    def test_five_fold_all_configuration_smoke_and_oof_schema(self) -> None:
        features, rows = _cv_fixture()
        result = track_c.run_track_c_cv(
            features,
            rows,
            d=2,
            seed=208,
            representation="l100_only",
            include_inner_pairs=True,
        )
        self.assertEqual(set(track_c.CONFIGS).issubset(result.outer_oof), True)
        self.assertIn("R09-C04-1COMP", result.outer_oof)
        self.assertIn("R09-C04-RANDOM", result.outer_oof)
        self.assertEqual(len(result.outer_oof["R09-C01"]), 900)
        expected_columns = [
            "id",
            "prompt_id",
            "fold",
            "y_true",
            *[f"prob_{index}" for index in range(18)],
            *[f"prob_{label}" for label in contracts.LABELS],
            *[f"logit_{index}" for index in range(18)],
            "scope_tag",
            "submission_clearance",
        ]
        self.assertEqual(result.outer_oof["R09-C01"].columns.tolist(), expected_columns)
        for name in track_c.OUTPUT_CONFIGS:
            frame = result.outer_oof[name]
            probability = frame[[f"prob_{index}" for index in range(18)]].to_numpy()
            self.assertTrue(np.isfinite(probability).all())
            np.testing.assert_allclose(probability.sum(axis=1), 1.0, rtol=0.0, atol=1e-13)
            for class_index, label in enumerate(contracts.LABELS):
                np.testing.assert_array_equal(
                    frame[f"prob_{class_index}"].to_numpy(),
                    frame[f"prob_{label}"].to_numpy(),
                )
            self.assertEqual(frame["id"].is_unique, True)
            self.assertEqual(set(frame["scope_tag"]), {contracts.SCOPE_TAG})
            self.assertEqual(set(frame["submission_clearance"]), {contracts.SUBMISSION_CLEARANCE})
        supported = [
            fold_data["split"]["configs"]["R09-C04"]["mixture_supported_classes"]
            for fold_data in result.diagnostics["outer"].values()
        ]
        self.assertEqual(len(supported), 5)
        self.assertTrue(all(count >= 0 for count in supported))
        self.assertEqual(set(result.g_candidate_bundles), {"R09-C02", "R09-C04"})
        self.assertNotIn("R09-C05", result.g_candidate_bundles)
        outer_ids = {
            fold: rows.loc[rows["source_group"].eq("official") & rows["fold"].eq(fold), "id"]
            .astype(str).tolist()
            for fold in range(5)
        }
        external_fit_ids = rows.loc[rows["source_group"].ne("official"), "id"].astype(str).tolist()
        for candidate in result.g_candidate_bundles.values():
            self.assertEqual(candidate["track"], "C")
            self.assertEqual(candidate["registry_id"], candidate["provenance_voter"])
            self.assertEqual(set(candidate["inner"]), set(range(5)))
            self.assertEqual(set(candidate["outer"]), set(range(5)))
            self.assertEqual(len(candidate["fit_artifacts"]), 15)
            graph = candidate["provenance_dag"]
            self.assertEqual(graph["schema_version"], "ntl_r09_nested_provenance_v1")
            self.assertTrue(
                track_d.verify_r09_provenance_dag(
                    graph,
                    outer_ids,
                    voters=(candidate["provenance_voter"],),
                    external_fit_ids=external_fit_ids,
                )
            )
            for outer_fold in range(5):
                track_d._validate_candidate_prediction_digests(candidate, graph, outer_fold)

    def test_inner_pair_oof_keeps_target_fold_and_separate_pair_code(self) -> None:
        projected, rows, _complete_all, _p2 = _grouped_fixture(
            n_official=20, n_p1=18, dimension=2, seed=733
        )
        prompt_fold: dict[str, int] = {}
        for prompt in rows.loc[rows["source_group"].eq("official"), "prompt_id"].unique():
            prompt_fold[str(prompt)] = int(str(prompt).rsplit("-", 1)[1]) % 5
        rows["fold"] = [prompt_fold.get(str(prompt), -1) for prompt in rows["prompt_id"]]
        roles = rows["source_group"].to_numpy()
        folds = rows["fold"].to_numpy(dtype=np.int64)
        eval_indices = np.flatnonzero((roles == "official") & np.isin(folds, (0, 1)))
        complete = np.flatnonzero((roles == "p1") | ((roles == "official") & ~np.isin(folds, (0, 1))))
        result = track_c.fit_predict_track_c_split(
            projected,
            rows,
            eval_indices=eval_indices,
            fold=13,
            pair_code=13,
            config="R09-C01",
            complete_row_indices=complete,
        )
        oof = result.oof["R09-C01"]
        expected_fold = rows.set_index("id").loc[oof["id"], "fold"].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(oof["fold"].to_numpy(), expected_fold)
        self.assertEqual(set(oof["fold"]), {0, 1})
        self.assertEqual(set(oof["pair_code"]), {13})
        self.assertEqual(set(oof["scope_tag"]), {contracts.SCOPE_TAG})
        self.assertEqual(set(oof["submission_clearance"]), {contracts.SUBMISSION_CLEARANCE})

    def test_static_ast_forbidden_io_and_serialization_calls(self) -> None:
        source = (PROJECT_ROOT / "src/whatsllm/experiments/r09/track_c_generative.py").read_text()
        tree = ast.parse(source)
        forbidden = {"pick" + "le", "job" + "lib", "un" + "link", "re" + "move", "rm" + "tree"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id.casefold(), forbidden)
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr.casefold(), forbidden)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name.casefold() for alias in node.names]
                self.assertTrue(forbidden.isdisjoint(names))
        for token in forbidden:
            self.assertNotIn(token, source.casefold())


if __name__ == "__main__":
    unittest.main()
