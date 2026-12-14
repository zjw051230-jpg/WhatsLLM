from __future__ import annotations

import ast
import inspect
import itertools
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from whatsllm.experiments.r10 import contracts
from whatsllm.experiments.r10 import track_p_coupling as track_p


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _make_p0(n_rows: int, seed: int = 23) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _softmax_rows(rng.normal(size=(n_rows, 18)) * 2.0)


def _synthetic_official(seed: int = 3):
    rng = np.random.default_rng(seed)
    prompt_count = 50
    labels = np.tile(np.arange(18, dtype=np.int64), prompt_count)
    prompt_ids = np.repeat(np.asarray([f"p{index:02d}" for index in range(prompt_count)], dtype=object), 18)
    folds = np.repeat(np.arange(prompt_count, dtype=np.int64) // 10, 18)
    features = np.zeros((prompt_count * 18, track_p.FEATURE_DIM), dtype=np.float64)
    features[:, 0] = labels.astype(np.float64) / 17.0 + 0.001 * rng.normal(size=len(labels))
    return features, labels, prompt_ids, folds


def _make_inner_folds(
    features: np.ndarray,
    labels: np.ndarray,
    prompt_ids: np.ndarray,
    *,
    outer_prompt_count: int = 40,
) -> tuple[track_p.InnerFold, ...]:
    rows_per_prompt = 18
    outer_features = features[: outer_prompt_count * rows_per_prompt]
    outer_labels = labels[: outer_prompt_count * rows_per_prompt]
    outer_prompts = prompt_ids[: outer_prompt_count * rows_per_prompt]
    prompt_order = np.asarray(list(dict.fromkeys(outer_prompts.tolist())), dtype=object)
    if len(prompt_order) != outer_prompt_count:
        raise ValueError("Synthetic outer training fixture has an unexpected prompt count")
    folds: list[track_p.InnerFold] = []
    for inner_fold in range(4):
        prompt_start = inner_fold * (outer_prompt_count // 4)
        prompt_end = (inner_fold + 1) * (outer_prompt_count // 4)
        valid_prompts = set(prompt_order[prompt_start:prompt_end].tolist())
        is_valid = np.isin(outer_prompts, list(valid_prompts))
        folds.append(
            track_p.InnerFold(
                train_features=outer_features[~is_valid],
                train_labels=outer_labels[~is_valid],
                train_sources=np.full(int((~is_valid).sum()), "official", dtype=object),
                validation_features=outer_features[is_valid],
                validation_labels=outer_labels[is_valid],
                validation_prompt_ids=outer_prompts[is_valid],
                validation_sources=np.full(int(is_valid.sum()), "official", dtype=object),
            )
        )
    return tuple(folds)


class PairEdgeContractTests(unittest.TestCase):
    def test_all_48_edges_are_unique_oriented_and_connected(self) -> None:
        self.assertEqual(len(track_p.PAIR_EDGES), 48)
        self.assertEqual(len(set(track_p.PAIR_EDGES)), 48)
        self.assertTrue(all(left < right for left, right in track_p.PAIR_EDGES))
        expected_counts = (21, 6, 21)
        for group, expected_count in zip(contracts.GROUP_INDICES.values(), expected_counts):
            edges = [edge for edge in track_p.PAIR_EDGES if edge[0] in group and edge[1] in group]
            self.assertEqual(len(edges), expected_count)
            incidence = track_p.build_incidence_matrix(edges, group)
            self.assertEqual(np.linalg.matrix_rank(incidence), len(group) - 1)
            self.assertEqual(set(v for edge in edges for v in edge), set(group))

    def test_pair_orientation_is_antisymmetric(self) -> None:
        values = np.asarray([-7.5, 0.0, 3.25], dtype=np.float64)
        forward = track_p.orient_pair_log_odds(values, (2, 9), 2, 9)
        reverse = track_p.orient_pair_log_odds(values, (2, 9), 9, 2)
        np.testing.assert_array_equal(forward, -reverse)


class AnchoredSolverTests(unittest.TestCase):
    def test_p00_parity_including_extreme_anchor_odds(self) -> None:
        p0 = _make_p0(7)
        result = track_p.apply_p00(p0)
        self.assertLess(float(np.max(np.abs(result - p0))), 1e-12)
        extreme_logits = np.tile(np.linspace(-75.0, 75.0, 18), (3, 1))
        extreme = _softmax_rows(extreme_logits)
        extreme_result = track_p.apply_p00(extreme)
        self.assertLess(float(np.max(np.abs(extreme_result - extreme))), 1e-12)

    def test_extreme_cyclic_equal_and_large_eta_cases_are_spd(self) -> None:
        vertices = contracts.GROUP_INDICES["G1"]
        edges = [edge for edge in track_p.PAIR_EDGES if edge[0] in vertices and edge[1] in vertices]
        anchor = np.log(np.asarray([0.08, 0.17, 0.29, 0.46], dtype=np.float64))
        for logits in (
            np.asarray([8.0, -8.0, 8.0, -8.0, 8.0, -8.0]),
            np.zeros(6, dtype=np.float64),
            np.asarray([7.0, 7.0, -7.0, -7.0, 7.0, -7.0]),
        ):
            solution = track_p.solve_anchored_group_coupling(
                logits,
                anchor,
                edges=edges,
                vertices=vertices,
            )
            self.assertGreater(solution.minimum_eigenvalue, 0.0)
            self.assertTrue(np.isfinite(solution.condition_number))
            self.assertLessEqual(solution.relative_residual, 1e-10)
            self.assertTrue(np.isfinite(solution.probabilities).all())
            self.assertAlmostEqual(float(solution.probabilities.sum()), 1.0, places=14)
        large_eta = track_p.solve_anchored_group_coupling(
            np.asarray([8.0, -8.0, 7.0, -7.0, 6.0, -6.0]),
            anchor,
            edges=edges,
            vertices=vertices,
            eta=1e12,
        )
        self.assertLess(float(np.max(np.abs(large_eta.probabilities - _softmax_rows(anchor[None, :])[0]))), 1e-10)

    def test_empty_missing_and_singleton_edges_fall_back_to_anchor(self) -> None:
        anchor_logits = np.asarray([-0.4, 0.0, 0.3, 0.8])
        anchor = _softmax_rows(anchor_logits[None, :])[0]
        empty = track_p.solve_anchored_group_coupling(
            np.empty(0), np.log(anchor), edges=(), vertices=(5, 6, 7, 8), edge_weights=()
        )
        np.testing.assert_allclose(empty.probabilities, anchor, atol=1e-14, rtol=0.0)
        singleton = track_p.solve_anchored_group_coupling(
            np.empty(0), np.asarray([0.0]), edges=(), vertices=(17,)
        )
        np.testing.assert_array_equal(singleton.probabilities, np.asarray([1.0]))
        partial_edges = ((5, 6), (5, 7))
        partial = track_p.solve_anchored_group_coupling(
            np.asarray([8.0, -8.0]),
            np.log(anchor),
            edges=partial_edges,
            vertices=(5, 6, 7, 8),
            edge_weights=np.zeros(2),
        )
        np.testing.assert_allclose(partial.probabilities, anchor, atol=1e-14, rtol=0.0)
        with self.assertRaises(np.linalg.LinAlgError):
            track_p.solve_anchored_group_coupling(
                np.asarray([1.0]),
                np.log(anchor[:2] / anchor[:2].sum()),
                edges=((5, 6),),
                vertices=(5, 6),
                eta=0.0,
            )

    def test_label_permutation_equivariance(self) -> None:
        rng = np.random.default_rng(8)
        vertices = contracts.GROUP_INDICES["G1"]
        edges = [edge for edge in track_p.PAIR_EDGES if edge[0] in vertices and edge[1] in vertices]
        d = rng.normal(size=len(edges))
        weights = rng.uniform(0.1, 0.8, size=len(edges))
        anchor = rng.normal(size=len(vertices))
        original = track_p.solve_anchored_group_coupling(
            d, anchor, edges=edges, vertices=vertices, edge_weights=weights
        )
        permutation = (7, 5, 8, 6)
        permuted = track_p.solve_anchored_group_coupling(
            d,
            anchor[[vertices.index(index) for index in permutation]],
            edges=edges,
            vertices=permutation,
            edge_weights=weights,
        )
        unpermuted = np.asarray(
            [permuted.probabilities[permutation.index(index)] for index in vertices]
        )
        self.assertLess(float(np.max(np.abs(unpermuted - original.probabilities))), 1e-12)

        # Reindex and reorient the edges as a relabeling would, then undo it.
        new_vertices = tuple(range(len(vertices)))
        old_position = {edge: position for position, edge in enumerate(edges)}
        relabeled_edges = tuple(itertools.combinations(new_vertices, 2))
        relabeled_logits = []
        relabeled_weights = []
        for new_left, new_right in relabeled_edges:
            old_left, old_right = permutation[new_left], permutation[new_right]
            old_edge = (min(old_left, old_right), max(old_left, old_right))
            sign = 1.0 if old_left < old_right else -1.0
            relabeled_logits.append(sign * d[old_position[old_edge]])
            relabeled_weights.append(weights[old_position[old_edge]])
        relabeled = track_p.solve_anchored_group_coupling(
            np.asarray(relabeled_logits),
            anchor[[vertices.index(index) for index in permutation]],
            edges=relabeled_edges,
            vertices=new_vertices,
            edge_weights=np.asarray(relabeled_weights),
        )
        restored = np.asarray([relabeled.probabilities[permutation.index(index)] for index in vertices])
        self.assertLess(float(np.max(np.abs(restored - original.probabilities))), 1e-12)

    def test_full_coupling_conserves_group_mass_and_empty_graph_is_bitwise_anchor(self) -> None:
        p0 = _make_p0(5)
        logits = np.linspace(-8.0, 8.0, len(track_p.PAIR_EDGES))[None, :].repeat(len(p0), axis=0)
        output = track_p.couple_probabilities(p0, logits)
        self.assertLess(float(np.max(np.abs(output.sum(axis=1) - 1.0))), 1e-12)
        for group in contracts.GROUP_INDICES.values():
            ix = np.asarray(group)
            self.assertLess(float(np.max(np.abs(output[:, ix].sum(axis=1) - p0[:, ix].sum(axis=1)))), 1e-12)
        empty = track_p.couple_probabilities(p0, np.empty((len(p0), 0)), edges=())
        np.testing.assert_array_equal(empty, p0)


class PairFittingTests(unittest.TestCase):
    def test_p01_trains_only_pair_rows_with_equal_class_mass(self) -> None:
        y = np.arange(18, dtype=np.int64)
        x = np.zeros((18, track_p.FEATURE_DIM), dtype=np.float64)
        x[:, 0] = y / 17.0
        sources = np.full(18, "official", dtype=object)
        prompts = np.asarray([f"p{index:02d}" for index in range(18)], dtype=object)
        model = track_p.fit_p01(x, y, sources, prompt_ids=prompts)
        self.assertEqual(model.coefficients.shape, (48, 296))
        self.assertEqual(model.intercepts.shape, (48,))
        self.assertTrue(np.any(np.abs(model.coefficients[:, 0]) > 0.0))
        for edge, record in zip(track_p.PAIR_EDGES, model.train_support):
            self.assertEqual(record["train_rows"], 2)
            self.assertEqual(record["class_i_weight"], 0.5)
            self.assertEqual(record["class_j_weight"], 0.5)
            self.assertEqual(record["edge"], edge)
        forward = model.decision_function(x[:1])[0, 0]
        reverse = track_p.orient_pair_log_odds(forward, track_p.PAIR_EDGES[0], 1, 0)
        self.assertEqual(reverse, -forward)

    def test_d2_pair_source_ratios_are_preserved_and_prompt_ess_is_source_qualified(self) -> None:
        labels = np.repeat(np.arange(18, dtype=np.int64), 3)
        sources = np.tile(np.asarray(["official", "official", "P1"], dtype=object), 18)
        prompts = np.tile(np.asarray(["same", "same", "same"], dtype=object), 18)
        rows, weights = track_p._pair_rows_and_weights(labels, sources, (0, 1))
        pair_y = labels[rows]
        for class_index in (0, 1):
            class_mask = pair_y == class_index
            self.assertAlmostEqual(float(weights[class_mask].sum()), 0.5, places=15)
            local_sources = sources[rows][class_mask]
            self.assertAlmostEqual(float(weights[class_mask & (sources[rows] == "official")].sum()), 1.0 / 3.0, places=15)
            self.assertAlmostEqual(float(weights[class_mask & (sources[rows] == "P1")].sum()), 1.0 / 6.0, places=15)
        model = track_p.fit_p01(
            np.zeros((len(labels), 296), dtype=np.float64),
            labels,
            sources,
            prompt_ids=prompts,
        )
        record = model.train_support[0]
        self.assertAlmostEqual(record["class_i_official_weight"], 1.0 / 3.0, places=15)
        self.assertAlmostEqual(record["class_i_external_weight"], 1.0 / 6.0, places=15)
        self.assertGreater(record["source_qualified_prompt_clusters"], 1)
        self.assertGreater(record["kish_ess_source_qualified_prompts"], 1.0)

    def test_p02_frozen_parameter_count_and_zero_start_solution(self) -> None:
        y = np.arange(18, dtype=np.int64)
        x = np.zeros((18, track_p.FEATURE_DIM), dtype=np.float64)
        sources = np.full(18, "official", dtype=object)
        model = track_p.fit_p02_shared_residual(x, y, sources)
        self.assertEqual(model.endpoint_coefficients.shape, (18, 296))
        self.assertEqual(model.residual_coefficients.shape, (48, 296))
        self.assertEqual(model.intercepts.shape, (48,))
        self.assertEqual(18 * 296 + 48 * 297, 19584)
        self.assertEqual(model.optimizer_result["gradient_inf_norm"], 0.0)
        np.testing.assert_array_equal(model.decision_function(x), np.zeros((18, 48)))


class P03P04Tests(unittest.TestCase):
    def test_p03_mass_conservation_and_bitwise_outside_top3(self) -> None:
        p0 = _make_p0(3, seed=101)
        # Give each row a well-separated Top-3 contained in G0.
        p0[:, :] = 0.001
        p0[:, 0] = 0.30
        p0[:, 1] = 0.25
        p0[:, 2] = 0.20
        p0 /= p0.sum(axis=1, keepdims=True)
        logits = np.random.default_rng(13).uniform(-8.0, 8.0, size=(3, 48))
        labels = np.asarray([0, 4, 17])
        result = track_p.apply_p03(p0, logits, labels)
        for row in range(len(p0)):
            top = np.lexsort((np.arange(18), -p0[row]))[:3]
            outside = np.setdiff1d(np.arange(18), top)
            np.testing.assert_array_equal(result.probabilities[row, outside], p0[row, outside])
            self.assertAlmostEqual(float(result.probabilities[row].sum()), 1.0, places=14)
            self.assertAlmostEqual(float(result.probabilities[row, top].sum()), float(p0[row, top].sum()), places=14)
        self.assertEqual(result.diagnostics["eligible_count"], 3)
        self.assertIn("top3_oracle_coverage_rate", result.diagnostics)
        inference_only = track_p.apply_p03(p0, logits)
        self.assertIsNone(inference_only.diagnostics["top3_oracle_coverage_rate"])

    def test_p03_forced_out_of_set_argmax_falls_back_to_exact_anchor(self) -> None:
        p0 = np.full((1, 18), 0.001, dtype=np.float64)
        p0[0, :3] = (0.30, 0.25, 0.20)
        p0 /= p0.sum(axis=1, keepdims=True)
        logits = np.zeros((1, 48), dtype=np.float64)
        fake_solution = SimpleNamespace(probabilities=np.full(3, 1e-6, dtype=np.float64))
        with mock.patch.object(track_p, "solve_anchored_group_coupling", return_value=fake_solution):
            result = track_p.apply_p03(p0, logits, np.asarray([0]))
        np.testing.assert_array_equal(result.probabilities, p0)
        self.assertEqual(result.diagnostics["proposal_escape_count"], 1)
        self.assertEqual(result.diagnostics["total_fallback_count"], 1)
        self.assertEqual(result.diagnostics["proposal_top1_change_count"], 1)

    def test_p04_uses_fixed_log_two_gate(self) -> None:
        p0 = np.full((2, 18), 0.01, dtype=np.float64)
        p0[0, :2] = (0.40, 0.20)  # exact equality is rejected
        p0[1, :2] = (0.30, 0.20)  # margin is below log(2)
        p0 /= p0.sum(axis=1, keepdims=True)
        logits = np.ones((2, 48), dtype=np.float64)
        labels = np.asarray([0, 1])
        result = track_p.apply_p04(p0, logits, labels)
        self.assertEqual(result.diagnostics["accepted_count"], 1)
        np.testing.assert_array_equal(result.probabilities[0], p0[0])


class P02IsolationTests(unittest.TestCase):
    def test_outer_holdout_is_not_an_input_and_predictions_are_batch_invariant(self) -> None:
        x_all, y_all, prompt_all, _folds = _synthetic_official()
        x = x_all[: 40 * 18]
        y = y_all[: 40 * 18]
        prompts = prompt_all[: 40 * 18]
        sources = np.full(len(y), "official", dtype=object)
        inner = _make_inner_folds(x, y, prompts)
        first = track_p.fit_p02(x, y, sources, prompts, inner)

        # Outer evaluation rows can change independently because the fit API never accepts them.
        heldout_x = np.random.default_rng(1).normal(size=(180, 296))
        heldout_y = np.arange(180, dtype=np.int64) % 18
        heldout_x[:] = 1e6
        heldout_y[:] = 17 - heldout_y
        self.assertNotIn("heldout_features", inspect.signature(track_p.fit_p02).parameters)
        self.assertNotIn("heldout_labels", inspect.signature(track_p.fit_p02).parameters)
        second = track_p.fit_p02(x.copy(), y.copy(), sources.copy(), prompts.copy(), inner)
        np.testing.assert_array_equal(first.model.endpoint_coefficients, second.model.endpoint_coefficients)
        np.testing.assert_array_equal(first.model.residual_coefficients, second.model.residual_coefficients)
        np.testing.assert_array_equal(first.model.intercepts, second.model.intercepts)
        np.testing.assert_array_equal(first.edge_weights, second.edge_weights)
        self.assertEqual(len(first.reliability_diagnostics), 48)
        self.assertTrue(all(record["inner_prompt_count"] == 40 for record in first.reliability_diagnostics))
        for record in first.reliability_diagnostics:
            expected = record["outer_prompt_kish_N"] / (record["outer_prompt_kish_N"] + 40.0)
            expected *= np.clip(1.0 - (record["M"] + record["SE"]) / np.log(2.0), 0.0, 1.0)
            self.assertEqual(record["R"], expected)
        for group in contracts.GROUP_INDICES.values():
            positions = [position for position, edge in enumerate(track_p.PAIR_EDGES) if edge[0] in group and edge[1] in group]
            self.assertAlmostEqual(float(first.edge_weights[positions].sum()), float(first.group_mean_weights[positions].sum()), places=14)

        batch = x[:9]
        baseline = first.model.decision_function(batch)
        single = np.vstack([first.model.decision_function(row[None, :])[0] for row in batch])
        np.testing.assert_allclose(single, baseline, atol=1e-12, rtol=0.0)
        order = np.asarray([7, 2, 8, 1, 4, 0, 5, 3, 6])
        shuffled = first.model.decision_function(batch[order])
        np.testing.assert_allclose(shuffled[np.argsort(order)], baseline, atol=1e-12, rtol=0.0)
        duplicated = first.model.decision_function(np.vstack([batch, batch[2], batch[2]]))
        np.testing.assert_allclose(duplicated[: len(batch)], baseline, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(duplicated[-2], duplicated[-1], atol=1e-12, rtol=0.0)
        p0_batch = _make_p0(len(batch), seed=7)
        coupled_batch = track_p.couple_probabilities(p0_batch, baseline, edge_weights=first.edge_weights)
        coupled_single = np.vstack(
            [
                track_p.couple_probabilities(
                    p0_batch[row : row + 1], baseline[row : row + 1], edge_weights=first.edge_weights
                )[0]
                for row in range(len(batch))
            ]
        )
        np.testing.assert_allclose(coupled_single, coupled_batch, atol=1e-12, rtol=0.0)

    def test_p02_five_fold_synthetic_smoke_emits_canonical_oof(self) -> None:
        _x, y, prompts, folds = _synthetic_official(seed=91)
        # Zero features make the smoke deterministic and exercise all nested paths cheaply.
        x = np.zeros((900, 296), dtype=np.float64)
        p0 = _make_p0(900, seed=88)
        ids = np.asarray([f"id{index:03d}" for index in range(900)], dtype=object)
        inner_cache = track_p.P02InnerFitCache()
        frames, fits = track_p.fit_p02_oof(
            x,
            y,
            prompts,
            folds,
            p0,
            ids=ids,
            inner_fit_cache=inner_cache,
        )
        self.assertEqual(set(frames), {"R10-P02", "R10-P02_uniform", "R10-P02_mean"})
        self.assertEqual(len(fits), 5)
        expected_pairs = set(itertools.combinations(range(5), 2))
        self.assertEqual(set(inner_cache.fit_counts), expected_pairs)
        self.assertEqual(inner_cache.total_fits, 10)
        self.assertTrue(all(inner_cache.fit_counts[pair] == 1 for pair in expected_pairs))
        self.assertTrue(all(inner_cache.use_counts[pair] == 2 for pair in expected_pairs))
        for frame in frames.values():
            self.assertEqual(len(frame), 900)
            self.assertEqual(frame["fold"].value_counts().sort_index().tolist(), [180] * 5)
            for column in [*(f"p_{index:02d}" for index in range(18)), *(f"prob_{label}" for label in contracts.CANONICAL_LABELS)]:
                self.assertIn(column, frame.columns)
            self.assertTrue((frame["scope_tag"] == contracts.SCOPE_TAG).all())
            self.assertTrue((frame["submission_clearance"] == contracts.SUBMISSION_CLEARANCE).all())
            np.testing.assert_allclose(frame[[f"p_{index:02d}" for index in range(18)]].sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
        for fit in fits:
            self.assertEqual(len(fit.edge_weights), 48)
            self.assertTrue(np.isfinite(fit.edge_weights).all())

        outer_train = folds != 0
        uncached_reference = track_p.fit_p02(
            x[outer_train],
            y[outer_train],
            np.full(int(outer_train.sum()), "official", dtype=object),
            prompts[outer_train],
            _make_inner_folds(x[outer_train], y[outer_train], prompts[outer_train]),
        )
        np.testing.assert_array_equal(fits[0].edge_weights, uncached_reference.edge_weights)

        perturbed_x = x.copy()
        perturbed_y = y.copy()
        heldout_rows = folds == 0
        perturbed_x[heldout_rows] = 1e6
        perturbed_y[heldout_rows] = 17 - perturbed_y[heldout_rows]
        _perturbed_frames, perturbed_fits = track_p.fit_p02_oof(
            perturbed_x,
            perturbed_y,
            prompts,
            folds,
            p0,
            ids=ids,
        )
        np.testing.assert_array_equal(fits[0].model.endpoint_coefficients, perturbed_fits[0].model.endpoint_coefficients)
        np.testing.assert_array_equal(fits[0].model.residual_coefficients, perturbed_fits[0].model.residual_coefficients)
        np.testing.assert_array_equal(fits[0].model.intercepts, perturbed_fits[0].model.intercepts)
        np.testing.assert_array_equal(fits[0].reliability, perturbed_fits[0].reliability)
        np.testing.assert_array_equal(fits[0].edge_weights, perturbed_fits[0].edge_weights)


class DiagnosticsAndSafetyTests(unittest.TestCase):
    def test_triangle_count_is_74_and_reliability_weighted_metric_is_finite(self) -> None:
        logits = np.random.default_rng(4).normal(size=(9, 48))
        reliability = np.linspace(0.0, 1.0, 48)
        diagnostic = track_p.triangle_cycle_diagnostics(logits, reliability)
        self.assertEqual(diagnostic["triangle_count"], 74)
        self.assertEqual(diagnostic["triangles_by_group"], {"G0": 35, "G1": 4, "G2": 35})
        self.assertTrue(np.isfinite(diagnostic["unweighted_rms"]))
        self.assertIsNotNone(diagnostic["weighted_rms"])

    def test_oof_factory_requires_frozen_900_row_schema(self) -> None:
        _x, _y, prompts, folds = _synthetic_official()
        frame = track_p.make_oof_frame(np.arange(900), prompts, folds, "R10-P00", _make_p0(900))
        self.assertEqual(len(frame), 900)
        self.assertEqual(frame.columns[:4].tolist(), ["id", "prompt_id", "fold", "model"])
        self.assertEqual(frame.columns[-2:].tolist(), ["scope_tag", "submission_clearance"])
        with self.assertRaises(ValueError):
            track_p.make_oof_frame(np.arange(899), prompts[:899], folds[:899], "R10-P00", _make_p0(899))

    def test_anchor_alignment_uses_canonical_id_order(self) -> None:
        canonical_ids = np.asarray(["id-a", "id-b", "id-c"], dtype=object)
        anchor_ids = canonical_ids[[2, 0, 1]]
        anchor = _make_p0(3, seed=19)
        aligned = track_p.align_anchor_probabilities(canonical_ids, anchor_ids, anchor)
        np.testing.assert_array_equal(aligned, anchor[[1, 2, 0]])
        with self.assertRaises(ValueError):
            track_p.align_anchor_probabilities(canonical_ids, anchor_ids[:2], anchor[:2])

    def test_pair_diagnostics_include_support_auc_cycles_residual_and_capacity(self) -> None:
        labels = np.arange(18, dtype=np.int64)
        features = np.zeros((18, 296), dtype=np.float64)
        sources = np.full(18, "official", dtype=object)
        prompts = np.asarray([f"train-{index:02d}" for index in range(18)], dtype=object)
        model = track_p.fit_p01(features, labels, sources, prompt_ids=prompts)
        p0 = _make_p0(18, seed=44)
        coupled = track_p.couple_probabilities(
            p0,
            model.decision_function(features),
            return_diagnostics=True,
        )
        diagnostic = track_p.pair_diagnostics(
            model,
            features,
            labels,
            sources,
            prompts,
            features,
            labels,
            coupled_diagnostics=coupled,
        )
        self.assertEqual(diagnostic["edge_count"], 48)
        self.assertEqual(diagnostic["parameter_count"], 14256)
        self.assertEqual(diagnostic["triangles"]["triangle_count"], 74)
        self.assertEqual(len(diagnostic["edges"]), 48)
        self.assertEqual(diagnostic["edges"][0]["heldout_true_pair_rows"], 2)
        self.assertAlmostEqual(diagnostic["edges"][0]["heldout_binary_auc"], 0.5)
        self.assertIn("G0", diagnostic["weighted_coupling_residual_rms_by_group"])

    def test_ast_safety_has_no_executable_pickle_or_deletion_apis(self) -> None:
        source_path = Path(track_p.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = {"pickle", "joblib", "unlink", "remove", "rmtree"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported = [alias.name.split(".", 1)[0] for alias in node.names]
                self.assertTrue(forbidden.isdisjoint(imported))
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, forbidden)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden)
                if isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden)


if __name__ == "__main__":
    unittest.main()
