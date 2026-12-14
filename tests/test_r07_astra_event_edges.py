"""Fast CPU contract tests for Astra-1 R07-CT event edge heads."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.astra_event_edges import (
    BACKBONES,
    CONDITIONAL_FEATURE_NAMES,
    CURVATURE_FEATURE_NAMES,
    NUISANCE_FEATURE_NAMES,
    ORIENTED_EDGES,
    _PARAMETER_KEYS,
    aggregate_incident_edge_residuals,
    audit_absent_p2_pair_protection,
    curvature_from_log_sizes,
    collect_edge_pair_tables,
    fit_pair_head,
    load_fold_parameters,
    pair_weights_for_sources,
    pairwise_objective_and_gradient,
    permuted_event_type_ids,
    predict_single_passage_probabilities,
    reduce_passage_event_features,
    save_fold_parameters,
)
from whatsllm.experiments.r07.astra_event_cache import EVENT_TYPE_NAMES
from whatsllm.experiments.r07.common import LABELS


def _p2_missing_openai_training() -> pd.DataFrame:
    rows = []
    available = [label for label in LABELS if not label.startswith("gpt-")]
    for source, n_prompts in (("official", 3), ("p2", 2)):
        for prompt_index in range(n_prompts):
            prompt_key = f"{source}::{prompt_index}"
            for label in available:
                rows.append(
                    {
                        "id": f"{prompt_key}::{label}",
                        "prompt_key": prompt_key,
                        "source_group": source,
                        "model": label,
                    }
                )
    return pd.DataFrame(rows)


def _event_fixture() -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    labels = ([1, 2, 3, 4, 0] * 4)
    events = [
        {
            "byte_start": 2 * index,
            "byte_end": 2 * index + 1,
            "event_type_id": label,
            "pos_bin": 0,
            "len_bin": 1,
        }
        for index, label in enumerate(labels)
    ]
    record = {
        "id": "passage-a",
        "event_spans": events,
        "common_byte_intervals": [[0, 2 * len(events)]],
        "common_byte_coverage_ratio": 1.0,
        "common_event_counts": {
            name: labels.count(index) for index, name in enumerate(EVENT_TYPE_NAMES)
        },
    }
    idx = np.arange(len(events), dtype=np.float64)
    stats: dict[str, dict[str, np.ndarray]] = {}
    for backbone_index, backbone in enumerate(BACKBONES):
        stats[backbone] = {
            "event_u": (1.0 + 0.1 * backbone_index + 0.04 * idx + 0.001 * idx**2).astype(np.float64),
            "event_H": (0.2 + 0.01 * backbone_index + 0.003 * idx).astype(np.float64),
            "event_logr": (0.3 + 0.02 * backbone_index + 0.002 * idx).astype(np.float64),
            "event_cov_frac": np.ones(len(events), dtype=np.float64),
            "global_stats": np.asarray([1.0 + backbone_index, 0.4, 0.6], dtype=np.float64),
        }
    return record, stats


def _cold_reload_parameters() -> dict[str, np.ndarray]:
    dims = {
        "nuis": len(NUISANCE_FEATURE_NAMES),
        "full": len(NUISANCE_FEATURE_NAMES) + len(CONDITIONAL_FEATURE_NAMES),
        "perm_nuis": len(NUISANCE_FEATURE_NAMES),
        "perm_full": len(NUISANCE_FEATURE_NAMES) + len(CONDITIONAL_FEATURE_NAMES),
        "curv": len(NUISANCE_FEATURE_NAMES) + len(CURVATURE_FEATURE_NAMES),
    }
    parameters = {}
    for view, key in (
        ("nuis", "nuis"),
        ("full", "full"),
        ("perm_nuis", "perm_nuis"),
        ("perm_full", "perm_full"),
        ("curv", "curv"),
    ):
        dim = dims[view]
        parameters[f"{key}_mean"] = np.zeros(dim, dtype=np.float64)
        parameters[f"{key}_scale"] = np.ones(dim, dtype=np.float64)
    rng = np.random.default_rng(31)
    for head in ("nuis", "full", "perm_nuis", "perm_full", "curv"):
        parameters[f"{head}_w"] = rng.normal(0.0, 0.01, size=(len(ORIENTED_EDGES), dims[head]))
        parameters[f"{head}_c"] = rng.normal(0.0, 0.005, size=len(ORIENTED_EDGES))
    assert set(parameters) == set(_PARAMETER_KEYS)
    return parameters


class AstraEventEdgesTests(unittest.TestCase):
    def test_curvature_is_zero_for_log_affine_and_nonzero_for_quadratic(self) -> None:
        sizes = (1.7, 8.0, 14.0)
        logs = np.log(np.asarray(sizes, dtype=np.float64))
        for intercept in (-2.5, 0.0, 3.1, 11.0):
            for slope in (-1.75, -0.2, 0.0, 2.4):
                values = intercept + slope * logs
                curvature = curvature_from_log_sizes(*values)
                self.assertLess(abs(float(curvature)), 1e-12)
        for coefficient in (-2.0, -0.25, 0.25, 3.0):
            values = coefficient * logs**2
            curvature = float(curvature_from_log_sizes(*values))
            self.assertGreater(abs(curvature), 1e-3)

    def test_incident_edge_signs_and_bounded_logit_shift(self) -> None:
        edges = (
            ("claude-fable-5", "claude-opus-4-6"),
            ("gemini-3.1-pro-preview", "kimi-k3"),
        )
        edge_values = np.asarray([0.6, -0.2], dtype=np.float64)
        residual = aggregate_incident_edge_residuals(edge_values, edges)
        self.assertAlmostEqual(residual[LABELS.index("claude-fable-5")], 0.6)
        self.assertAlmostEqual(residual[LABELS.index("claude-opus-4-6")], -0.6)
        self.assertAlmostEqual(residual[LABELS.index("gemini-3.1-pro-preview")], -0.2)
        self.assertAlmostEqual(residual[LABELS.index("kimi-k3")], 0.2)
        self.assertEqual(residual[LABELS.index("qwen3.8-max")], 0.0)
        self.assertLessEqual(float(np.max(np.abs(0.35 * residual))), 0.35)

    def test_p2_absence_and_pair_source_mass(self) -> None:
        training = _p2_missing_openai_training()
        protected = audit_absent_p2_pair_protection(training)
        self.assertEqual(len(protected), 7)
        self.assertTrue(all(count == 0 for count in protected.values()))
        pair_tables = collect_edge_pair_tables(training)
        for edge in ORIENTED_EDGES:
            if edge[0].startswith("glm-") and edge[1].startswith("claude-"):
                pairs = pair_tables[edge]
                self.assertEqual(int(np.sum(pairs["source_group"] == "p2")), 2)
                weights = pair_weights_for_sources(pairs["source_group"].tolist())
                self.assertAlmostEqual(float(weights[pairs["source_group"].to_numpy() == "official"].sum()), 2.0 / 3.0)
                self.assertAlmostEqual(float(weights[pairs["source_group"].to_numpy() != "official"].sum()), 1.0 / 3.0)
                self.assertEqual(int(len(pairs)), 5)

    def test_analytic_gradient_and_weighted_midpoint_centering(self) -> None:
        rng = np.random.default_rng(22)
        differences = rng.normal(size=(9, 6))
        source_weights = rng.uniform(0.1, 1.0, size=9)
        source_weights /= source_weights.sum()
        coefficients = rng.normal(size=6)
        _, analytic = pairwise_objective_and_gradient(coefficients, differences, source_weights)
        epsilon = 1e-6
        numeric = np.zeros_like(coefficients)
        for index in range(len(coefficients)):
            plus, minus = coefficients.copy(), coefficients.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            numeric[index] = (
                pairwise_objective_and_gradient(plus, differences, source_weights)[0]
                - pairwise_objective_and_gradient(minus, differences, source_weights)[0]
            ) / (2 * epsilon)
        self.assertLess(float(np.max(np.abs(analytic - numeric))), 1e-6)

        X_a = rng.normal(size=(13, 6))
        X_b = rng.normal(size=(13, 6))
        pair_weights = rng.uniform(0.2, 1.0, size=13)
        pair_weights /= pair_weights.sum()
        head = fit_pair_head(X_a, X_b, pair_weights)
        centered_midpoints = 0.5 * (
            X_a @ head.weights - head.center + X_b @ head.weights - head.center
        )
        self.assertLess(abs(float(np.dot(pair_weights, centered_midpoints))), 1e-12)

    def test_within_passage_permutation_preserves_counts_and_measurements_and_cold_reload(self) -> None:
        record, statistics = _event_fixture()
        original_labels = [int(event["event_type_id"]) for event in record["event_spans"]]
        rule = {
            "algorithm": "within_passage_best_cyclic_rotation_v1",
            "seed": 20261207,
            "position_merge_width": 4,
            "movement_gate_pass": True,
        }
        permuted = permuted_event_type_ids(record, rule)
        self.assertEqual(Counter(original_labels), Counter(permuted.tolist()))
        self.assertGreater(
            sum(
                int(original_labels[index] in range(1, len(EVENT_TYPE_NAMES)) and original_labels[index] != permuted[index])
                for index in range(len(original_labels))
            ),
            0,
        )
        before = {
            backbone: {key: value.copy() for key, value in statistics[backbone].items()}
            for backbone in BACKBONES
        }
        original_features = reduce_passage_event_features(record, statistics)
        permuted_features = reduce_passage_event_features(record, statistics, event_type_ids=permuted)
        self.assertEqual(original_features[0][: len(EVENT_TYPE_NAMES)].tolist(), permuted_features[0][: len(EVENT_TYPE_NAMES)].tolist())
        self.assertFalse(np.array_equal(original_features[1], permuted_features[1]))
        for backbone in BACKBONES:
            for key in before[backbone]:
                np.testing.assert_array_equal(statistics[backbone][key], before[backbone][key])

        parameters = _cold_reload_parameters()
        rng = np.random.default_rng(99)
        views = {
            "nuis": rng.normal(size=len(NUISANCE_FEATURE_NAMES)),
            "full": rng.normal(size=len(NUISANCE_FEATURE_NAMES) + len(CONDITIONAL_FEATURE_NAMES)),
            "perm_nuis": rng.normal(size=len(NUISANCE_FEATURE_NAMES)),
            "perm_full": rng.normal(size=len(NUISANCE_FEATURE_NAMES) + len(CONDITIONAL_FEATURE_NAMES)),
            "curv": rng.normal(size=len(NUISANCE_FEATURE_NAMES) + len(CURVATURE_FEATURE_NAMES)),
        }
        B8 = np.full(len(LABELS), 1.0 / len(LABELS), dtype=np.float64)
        seven_group = np.full(len(LABELS), 1.0 / len(LABELS), dtype=np.float64)
        inline = predict_single_passage_probabilities(views, parameters, B8, seven_group)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold_0_parameters.npz"
            save_fold_parameters(path, parameters)
            cold = load_fold_parameters(path)
            reloaded = predict_single_passage_probabilities(views, cold, B8, seven_group)
        for output_name in inline:
            self.assertLess(float(np.max(np.abs(inline[output_name] - reloaded[output_name]))), 1e-6)
            self.assertEqual(int(inline[output_name].argmax()), int(reloaded[output_name].argmax()))


if __name__ == "__main__":
    unittest.main()
