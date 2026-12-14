"""R10 Track P: anchored within-group pairwise odds and nested reliability.

The module operates on the frozen 296-dimensional carrier supplied by the
caller.  It deliberately accepts no passage text and keeps outer evaluation
rows out of every fit API.  All persisted predictions are research-only.
"""

from __future__ import annotations

import itertools
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult, minimize
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from whatsllm.experiments.r10.contracts import (
    CANONICAL_LABELS,
    GROUP_INDICES,
    PAIR_EDGES,
    SCOPE_TAG,
    SUBMISSION_CLEARANCE,
)


FEATURE_DIM = 296
LOGIT_CLIP = 8.0
P01_L2 = 0.10
P02_ENDPOINT_L2 = 0.10
P02_RESIDUAL_L2 = 0.50
DEFAULT_ETA = 1.0
EXPECTED_DEV_ROWS = 900
EXPECTED_DEV_PROMPTS = 50
EXPECTED_FOLDS = 5
EXPECTED_INNER_PROMPTS = 40
_LABEL_TO_INDEX = {label: index for index, label in enumerate(CANONICAL_LABELS)}
_EDGE_TO_POSITION = {edge: position for position, edge in enumerate(PAIR_EDGES)}
_EDGE_GROUP = {
    edge: group_name
    for group_name, group in GROUP_INDICES.items()
    for edge in PAIR_EDGES
    if edge[0] in group and edge[1] in group
}


@dataclass(frozen=True)
class CouplingResult:
    """FP64 solution and numerical checks for one group's anchored system."""

    logits: np.ndarray
    probabilities: np.ndarray
    weighted_residual: float
    relative_residual: float
    condition_number: float
    minimum_eigenvalue: float
    incidence: np.ndarray

    @property
    def b_star(self) -> np.ndarray:
        return self.logits

    @property
    def s_p(self) -> np.ndarray:
        return self.probabilities

    def __iter__(self):
        yield self.logits
        yield self.probabilities


@dataclass(frozen=True)
class P01Model:
    """Forty-eight independently fitted pairwise logistic classifiers."""

    coefficients: np.ndarray
    intercepts: np.ndarray
    optimizer_results: tuple[Mapping[str, Any], ...]
    train_support: tuple[Mapping[str, Any], ...]

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        x = _validate_features(features)
        return np.clip(x @ self.coefficients.T + self.intercepts, -LOGIT_CLIP, LOGIT_CLIP)


@dataclass(frozen=True)
class P02Model:
    """Shared endpoint directions plus pair-specific residual directions."""

    endpoint_coefficients: np.ndarray
    residual_coefficients: np.ndarray
    intercepts: np.ndarray
    optimizer_result: Mapping[str, Any]
    train_support: tuple[Mapping[str, Any], ...]

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        x = _validate_features(features)
        output = np.empty((len(x), len(PAIR_EDGES)), dtype=np.float64)
        for edge_position, (left, right) in enumerate(PAIR_EDGES):
            slope = (
                self.endpoint_coefficients[left]
                - self.endpoint_coefficients[right]
                + self.residual_coefficients[edge_position]
            )
            output[:, edge_position] = x @ slope + self.intercepts[edge_position]
        return np.clip(output, -LOGIT_CLIP, LOGIT_CLIP)


@dataclass(frozen=True)
class InnerFold:
    """One disjoint inner fit and its held-out official prompt rows.

    Features are already transformed with that inner fit's own frozen carrier.
    ``validation_features`` and labels are used only to calculate reliability.
    """

    train_features: np.ndarray
    train_labels: Sequence[Any]
    train_sources: Sequence[Any]
    validation_features: np.ndarray
    validation_labels: Sequence[Any]
    validation_prompt_ids: Sequence[Any]
    validation_sources: Sequence[Any]
    outer_fold: int | None = None
    target_fold: int | None = None


@dataclass
class P02InnerFitCache:
    """Run-local cache keyed by canonical unordered double-excluded fold pair."""

    models: dict[tuple[int, int], P02Model] = field(default_factory=dict)
    fingerprints: dict[tuple[int, int], str] = field(default_factory=dict)
    fit_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    use_counts: dict[tuple[int, int], int] = field(default_factory=dict)

    @property
    def total_fits(self) -> int:
        return int(sum(self.fit_counts.values()))

    def get_or_fit(
        self,
        pair_key: tuple[int, int],
        training_fingerprint: str,
        fit_function: Any,
    ) -> P02Model:
        key = (min(int(pair_key[0]), int(pair_key[1])), max(int(pair_key[0]), int(pair_key[1])))
        if key[0] == key[1]:
            raise ValueError("A P02 inner pair must exclude two distinct folds")
        if key in self.models:
            if self.fingerprints[key] != training_fingerprint:
                raise ValueError("Cached P02 unordered pair does not match its double-excluded fit data")
            self.use_counts[key] += 1
            return self.models[key]
        model = fit_function()
        self.models[key] = model
        self.fingerprints[key] = training_fingerprint
        self.fit_counts[key] = 1
        self.use_counts[key] = 1
        return model


@dataclass(frozen=True)
class P02Fit:
    """P02 predictor, prompt-cluster reliability and frozen controls."""

    model: P02Model
    reliability: np.ndarray
    edge_weights: np.ndarray
    uniform_weights: np.ndarray
    group_mean_weights: np.ndarray
    reliability_diagnostics: tuple[Mapping[str, Any], ...]

    @property
    def reliability_nonconstant_by_group(self) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for group_name, group in GROUP_INDICES.items():
            positions = [
                position
                for position, edge in enumerate(PAIR_EDGES)
                if edge[0] in group and edge[1] in group
            ]
            result[group_name] = bool(np.ptp(self.reliability[positions]) > 0.0)
        return result

    @property
    def supports_reliability_placement_claim(self) -> bool:
        return any(self.reliability_nonconstant_by_group.values())

    def predict_outputs(self, anchor_probabilities: np.ndarray, features: np.ndarray) -> dict[str, np.ndarray]:
        """Return P02 and its two zero-refit, frozen attribution controls."""
        p0 = np.asarray(anchor_probabilities, dtype=np.float64)
        logits = self.model.decision_function(features)
        return {
            "R10-P02": couple_probabilities(p0, logits, edge_weights=self.edge_weights),
            "R10-P02_uniform": couple_probabilities(p0, logits, edge_weights=self.uniform_weights),
            "R10-P02_mean": couple_probabilities(p0, logits, edge_weights=self.group_mean_weights),
        }


@dataclass(frozen=True)
class CoupledPredictions:
    probabilities: np.ndarray
    row_diagnostics: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class RerankPredictions:
    probabilities: np.ndarray
    diagnostics: Mapping[str, Any]


def _validate_features(features: np.ndarray, *, expected_dim: int = FEATURE_DIM) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != expected_dim or not np.isfinite(values).all():
        raise ValueError(f"Features must be finite with shape (n, {expected_dim})")
    return values


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1:
        raise ValueError("Labels must be a one-dimensional vector")
    normalized = np.empty(len(values), dtype=np.int64)
    for position, value in enumerate(values.tolist()):
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            index = int(value)
            if index < 0 or index >= len(CANONICAL_LABELS):
                raise ValueError("Label index is outside the canonical roster")
        else:
            try:
                index = _LABEL_TO_INDEX[str(value)]
            except KeyError as exc:
                raise ValueError("Label is outside the frozen canonical roster") from exc
        normalized[position] = index
    return normalized


def _source_groups(sources: Sequence[Any], n_rows: int) -> np.ndarray:
    names = _source_names(sources, n_rows)
    normalized = np.empty(n_rows, dtype=object)
    normalized[names == "official"] = "official"
    normalized[names != "official"] = "external"
    return normalized


def _source_names(sources: Sequence[Any], n_rows: int) -> np.ndarray:
    values = np.asarray(sources, dtype=object)
    if values.ndim != 1 or len(values) != n_rows:
        raise ValueError("Source groups must align with the feature rows")
    normalized = np.empty(n_rows, dtype=object)
    for position, value in enumerate(values.tolist()):
        source = str(value).casefold()
        if source in {"official", "p1", "p2", "external", "combined_external"}:
            normalized[position] = "external" if source == "combined_external" else source
        else:
            raise ValueError("Source group is outside the admitted D2 population")
    return normalized


def _pair_rows_and_weights(
    labels: Sequence[Any], sources: Sequence[Any], edge: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return pair rows with D2 source ratios and exact 0.5/0.5 class mass."""
    y = _labels_to_indices(labels)
    src = _source_groups(sources, len(y))
    left, right = edge
    mask = (y == left) | (y == right)
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError(f"Pair {edge} has no training rows")
    row_weights = np.zeros(len(indices), dtype=np.float64)
    pair_y = y[indices]
    pair_sources = src[indices]
    for class_index in edge:
        class_mask = pair_y == class_index
        if not class_mask.any():
            raise ValueError(f"Pair {edge} is missing class {class_index}")
        has_official = bool(np.any(class_mask & (pair_sources == "official")))
        has_external = bool(np.any(class_mask & (pair_sources == "external")))
        if has_official and has_external:
            source_masses = {"official": 1.0 / 3.0, "external": 1.0 / 6.0}
        elif has_official:
            source_masses = {"official": 0.5}
        else:
            source_masses = {"external": 0.5}
        for source_name, source_mass in source_masses.items():
            source_mask = class_mask & (pair_sources == source_name)
            count = int(source_mask.sum())
            if count:
                row_weights[source_mask] = source_mass / count
    totals = [float(row_weights[pair_y == class_index].sum()) for class_index in edge]
    if not np.allclose(totals, (0.5, 0.5), atol=1e-15, rtol=0.0):
        raise FloatingPointError("Pair source weights failed exact equal-class mass")
    if not np.isclose(row_weights.sum(), 1.0, atol=1e-15, rtol=0.0):
        raise FloatingPointError("Pair source weights failed unit-sum mass")
    return indices, row_weights


def _support_record(
    labels: np.ndarray,
    sources: np.ndarray,
    prompt_ids: Sequence[Any] | None,
    edge: tuple[int, int],
    weights: np.ndarray,
    *,
    cluster_sources: Sequence[Any] | None = None,
) -> dict[str, Any]:
    left, right = edge
    n_left = int(np.sum(labels == left))
    n_right = int(np.sum(labels == right))
    record: dict[str, Any] = {
        "edge": edge,
        "train_rows": int(len(labels)),
        "class_i_rows": n_left,
        "class_j_rows": n_right,
        "class_i_weight": float(weights[labels == left].sum()),
        "class_j_weight": float(weights[labels == right].sum()),
        "official_rows": int(np.sum(sources == "official")),
        "external_rows": int(np.sum(sources == "external")),
        "kish_ess_rows": float(1.0 / np.sum(weights * weights)),
    }
    for class_index, class_name in ((left, "class_i"), (right, "class_j")):
        class_mask = labels == class_index
        for source_name in ("official", "external"):
            record[f"{class_name}_{source_name}_weight"] = float(
                weights[class_mask & (sources == source_name)].sum()
            )
    if prompt_ids is not None:
        ids = np.asarray(prompt_ids, dtype=object)
        if ids.ndim != 1 or len(ids) != len(labels):
            raise ValueError("Prompt identifiers must align with pair rows")
        cluster_source_values = sources if cluster_sources is None else np.asarray(cluster_sources, dtype=object)
        if cluster_source_values.ndim != 1 or len(cluster_source_values) != len(labels):
            raise ValueError("Source-qualified prompt keys must align with pair rows")
        clustered: dict[tuple[str, str], float] = {}
        for source, prompt_id, weight in zip(cluster_source_values, ids, weights):
            key = (str(source), str(prompt_id))
            clustered[key] = clustered.get(key, 0.0) + float(weight)
        sums = np.fromiter(clustered.values(), dtype=np.float64)
        record["source_qualified_prompt_clusters"] = int(len(sums))
        record["kish_ess_source_qualified_prompts"] = float(1.0 / np.sum(sums * sums))
    return record


def _optimizer_summary(result: OptimizeResult, gradient: np.ndarray) -> dict[str, Any]:
    grad_inf = float(np.max(np.abs(gradient))) if gradient.size else 0.0
    summary = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "gradient_inf_norm": grad_inf,
    }
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(grad_inf) or grad_inf > 1e-5:
        raise RuntimeError("Pairwise logistic optimization did not satisfy the frozen convergence gate")
    return summary


def _lbfgs_options(maxiter: int) -> dict[str, Any]:
    count = int(maxiter)
    if count < 1:
        raise ValueError("Optimizer iteration limit must be positive")
    return {
        "maxiter": count,
        "maxcor": 20,
        "gtol": 1e-8,
        "ftol": 1e-13,
        "maxls": 50,
    }


def fit_p01(
    features: np.ndarray,
    labels: Sequence[Any],
    sources: Sequence[Any],
    *,
    prompt_ids: Sequence[Any] | None = None,
    l2: float = P01_L2,
    maxiter: int = 500,
) -> P01Model:
    """Fit all 48 P01 binary heads using only their two endpoint classes."""
    x = _validate_features(features)
    y = _labels_to_indices(labels)
    src = _source_groups(sources, len(y))
    source_names = _source_names(sources, len(y))
    if len(y) != len(x) or not np.isfinite(float(l2)) or float(l2) != P01_L2 or int(maxiter) != 500:
        raise ValueError("P01 inputs or L2 strength are invalid")
    if prompt_ids is not None and len(prompt_ids) != len(y):
        raise ValueError("Prompt identifiers must align with training rows")
    coefficients = np.zeros((len(PAIR_EDGES), FEATURE_DIM), dtype=np.float64)
    intercepts = np.zeros(len(PAIR_EDGES), dtype=np.float64)
    summaries: list[Mapping[str, Any]] = []
    supports: list[Mapping[str, Any]] = []
    for edge_position, edge in enumerate(PAIR_EDGES):
        row_indices, weights = _pair_rows_and_weights(y, src, edge)
        edge_y = y[row_indices]
        signs = np.where(edge_y == edge[0], 1.0, -1.0)
        edge_x = x[row_indices]
        local_prompt_ids = None if prompt_ids is None else np.asarray(prompt_ids, dtype=object)[row_indices]

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            slope = parameters[:FEATURE_DIM]
            intercept = parameters[FEATURE_DIM]
            logits = edge_x @ slope + intercept
            losses = np.logaddexp(0.0, -signs * logits)
            sigmoid_term = -weights * signs / (1.0 + np.exp(np.clip(signs * logits, -700.0, 700.0)))
            value = float(np.dot(weights, losses) + 0.5 * float(l2) * np.dot(slope, slope))
            gradient = np.empty(FEATURE_DIM + 1, dtype=np.float64)
            gradient[:FEATURE_DIM] = edge_x.T @ sigmoid_term + float(l2) * slope
            gradient[FEATURE_DIM] = float(sigmoid_term.sum())
            return value, gradient

        result = minimize(
            objective,
            np.zeros(FEATURE_DIM + 1, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options=_lbfgs_options(maxiter),
        )
        summary = _optimizer_summary(result, np.asarray(result.jac, dtype=np.float64))
        coefficients[edge_position] = result.x[:FEATURE_DIM]
        intercepts[edge_position] = result.x[FEATURE_DIM]
        summaries.append(summary)
        supports.append(
            _support_record(
                edge_y,
                src[row_indices],
                local_prompt_ids,
                edge,
                weights,
                cluster_sources=source_names[row_indices],
            )
        )
    return P01Model(coefficients, intercepts, tuple(summaries), tuple(supports))


def fit_p02_shared_residual(
    features: np.ndarray,
    labels: Sequence[Any],
    sources: Sequence[Any],
    *,
    prompt_ids: Sequence[Any] | None = None,
    endpoint_l2: float = P02_ENDPOINT_L2,
    residual_l2: float = P02_RESIDUAL_L2,
    maxiter: int = 500,
) -> P02Model:
    """Fit the P02 shared-endpoint and pair-residual convex objective jointly."""
    x = _validate_features(features)
    y = _labels_to_indices(labels)
    src = _source_groups(sources, len(y))
    source_names = _source_names(sources, len(y))
    if (
        len(y) != len(x)
        or float(endpoint_l2) != P02_ENDPOINT_L2
        or float(residual_l2) != P02_RESIDUAL_L2
        or int(maxiter) != 500
    ):
        raise ValueError("P02 inputs or penalty strengths are invalid")
    if prompt_ids is not None and len(prompt_ids) != len(y):
        raise ValueError("Prompt identifiers must align with training rows")

    pair_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    for edge in PAIR_EDGES:
        row_indices, weights = _pair_rows_and_weights(y, src, edge)
        pair_y = y[row_indices]
        signs = np.where(pair_y == edge[0], 1.0, -1.0)
        local_prompt_ids = None if prompt_ids is None else np.asarray(prompt_ids, dtype=object)[row_indices]
        support = _support_record(
            pair_y,
            src[row_indices],
            local_prompt_ids,
            edge,
            weights,
            cluster_sources=source_names[row_indices],
        )
        pair_data.append((x[row_indices], signs, weights, pair_y, support))

    n_edges = len(PAIR_EDGES)
    endpoint_count = len(CANONICAL_LABELS) * FEATURE_DIM
    residual_count = n_edges * FEATURE_DIM
    intercept_start = endpoint_count + residual_count
    parameter_count = intercept_start + n_edges

    def unpack(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        endpoints = parameters[:endpoint_count].reshape(len(CANONICAL_LABELS), FEATURE_DIM)
        residuals = parameters[endpoint_count:intercept_start].reshape(n_edges, FEATURE_DIM)
        biases = parameters[intercept_start:]
        return endpoints, residuals, biases

    group_sizes = {index: len(group) for group in GROUP_INDICES.values() for index in group}

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        endpoints, residuals, biases = unpack(parameters)
        endpoint_gradient = np.zeros_like(endpoints)
        residual_gradient = np.zeros_like(residuals)
        bias_gradient = np.zeros_like(biases)
        loss_value = 0.0
        for edge_position, (left, right) in enumerate(PAIR_EDGES):
            edge_x, signs, weights, _pair_y, _support = pair_data[edge_position]
            slope = endpoints[left] - endpoints[right] + residuals[edge_position]
            logits = edge_x @ slope + biases[edge_position]
            losses = np.logaddexp(0.0, -signs * logits)
            derivative = -weights * signs / (1.0 + np.exp(np.clip(signs * logits, -700.0, 700.0)))
            loss_value += float(np.dot(weights, losses))
            slope_gradient = edge_x.T @ derivative
            endpoint_gradient[left] += slope_gradient
            endpoint_gradient[right] -= slope_gradient
            residual_gradient[edge_position] = slope_gradient
            bias_gradient[edge_position] = float(derivative.sum())
        for label_index, group_size in group_sizes.items():
            penalty_scale = 0.5 * float(endpoint_l2) * (group_size - 1)
            loss_value += penalty_scale * float(np.dot(endpoints[label_index], endpoints[label_index]))
            endpoint_gradient[label_index] += 2.0 * penalty_scale * endpoints[label_index]
        residual_scale = 0.5 * float(residual_l2)
        loss_value += residual_scale * float(np.sum(residuals * residuals))
        residual_gradient += 2.0 * residual_scale * residuals
        gradient = np.concatenate(
            (endpoint_gradient.ravel(), residual_gradient.ravel(), bias_gradient)
        )
        return loss_value, gradient

    result = minimize(
        objective,
        np.zeros(parameter_count, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options=_lbfgs_options(maxiter),
    )
    summary = _optimizer_summary(result, np.asarray(result.jac, dtype=np.float64))
    endpoints, residuals, biases = unpack(result.x)
    return P02Model(
        endpoints.copy(),
        residuals.copy(),
        biases.copy(),
        summary,
        tuple(item[4] for item in pair_data),
    )


def build_incidence_matrix(
    edges: Sequence[tuple[int, int]],
    vertices: Sequence[int],
) -> np.ndarray:
    """Build oriented rows ``+1 at i, -1 at j`` in the supplied vertex order."""
    vertex_order = tuple(int(value) for value in vertices)
    if not vertex_order or len(set(vertex_order)) != len(vertex_order):
        raise ValueError("Incidence vertices must be nonempty and unique")
    positions = {vertex: position for position, vertex in enumerate(vertex_order)}
    matrix = np.zeros((len(edges), len(vertex_order)), dtype=np.float64)
    for edge_position, edge in enumerate(edges):
        if len(edge) != 2:
            raise ValueError("Every edge must have exactly two endpoints")
        left, right = int(edge[0]), int(edge[1])
        if left == right or left not in positions or right not in positions:
            raise ValueError("Edge endpoint is invalid for the supplied vertices")
        matrix[edge_position, positions[left]] = 1.0
        matrix[edge_position, positions[right]] = -1.0
    return matrix


def orient_pair_log_odds(
    edge_logits: Sequence[float] | float,
    canonical_edge: tuple[int, int],
    source_label: int,
    target_label: int,
) -> np.ndarray | float:
    """Read a canonical edge in either direction, enforcing ``d_ji=-d_ij``."""
    left, right = (int(canonical_edge[0]), int(canonical_edge[1]))
    source, target = int(source_label), int(target_label)
    if left >= right or (source, target) not in {(left, right), (right, left)}:
        raise ValueError("Requested pair direction does not match its canonical edge")
    values = np.asarray(edge_logits, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Pair log odds must be finite")
    oriented = values if (source, target) == (left, right) else -values
    return float(oriented) if oriented.ndim == 0 else oriented


def _normalize_edge_weights(edge_weights: Any, n_edges: int, group_size: int) -> np.ndarray:
    if edge_weights is None:
        default_weight = 0.0 if group_size <= 1 else 1.0 / (group_size - 1)
        return np.full(n_edges, default_weight, dtype=np.float64)
    values = np.asarray(edge_weights, dtype=np.float64)
    if values.ndim == 2:
        if values.shape != (n_edges, n_edges):
            raise ValueError("Weight matrix has the wrong shape")
        diagonal = np.diag(values)
        if not np.allclose(values, np.diag(diagonal), atol=1e-14, rtol=0.0):
            raise ValueError("Edge weight matrix must be diagonal")
        values = diagonal
    if values.ndim != 1 or len(values) != n_edges or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Edge weights must be finite nonnegative diagonal values")
    return values


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=np.float64) - float(np.max(values))
    exponentials = np.exp(shifted)
    denominator = float(exponentials.sum())
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("Softmax normalization failed")
    return exponentials / denominator


def solve_anchored_group_coupling(
    edge_logits: Sequence[float],
    anchor_log_probs: Sequence[float],
    *,
    edges: Sequence[tuple[int, int]] | None = None,
    vertices: Sequence[int] | None = None,
    edge_weights: Sequence[float] | np.ndarray | None = None,
    eta: float = DEFAULT_ETA,
) -> CouplingResult:
    """Solve the frozen FP64 anchored graph normal equations by Cholesky."""
    anchor = np.asarray(anchor_log_probs, dtype=np.float64)
    if anchor.ndim != 1 or len(anchor) == 0 or not np.isfinite(anchor).all():
        raise ValueError("Anchor log probabilities must be a finite nonempty vector")
    vertex_order = tuple(range(len(anchor))) if vertices is None else tuple(int(v) for v in vertices)
    if len(vertex_order) != len(anchor) or len(set(vertex_order)) != len(vertex_order):
        raise ValueError("Vertex order must match the anchor length")
    if eta < 0 or not math.isfinite(float(eta)):
        raise ValueError("Anchor precision eta must be finite and nonnegative")
    if edges is None:
        edge_list = tuple(itertools.combinations(vertex_order, 2))
    else:
        raw_edges = tuple(tuple(int(value) for value in edge) for edge in edges)
        if any(len(edge) != 2 for edge in raw_edges):
            raise ValueError("Every anchored graph edge must have two endpoints")
        edge_list = tuple((edge[0], edge[1]) for edge in raw_edges)
    if len(set(edge_list)) != len(edge_list):
        raise ValueError("Anchored graph contains duplicate edges")
    d = np.asarray(edge_logits, dtype=np.float64)
    if d.ndim != 1 or len(d) != len(edge_list) or not np.isfinite(d).all():
        raise ValueError("Edge log odds must be finite and align with the edge roster")
    weights = _normalize_edge_weights(edge_weights, len(edge_list), len(anchor))
    incidence = build_incidence_matrix(edge_list, vertex_order)
    laplacian = incidence.T @ (weights[:, None] * incidence)
    system = laplacian + float(eta) * np.eye(len(anchor), dtype=np.float64)
    rhs = incidence.T @ (weights * d) + float(eta) * anchor
    if not np.isfinite(system).all() or not np.isfinite(rhs).all():
        raise FloatingPointError("Anchored coupling system is non-finite")
    if not np.allclose(system, system.T, atol=1e-13, rtol=0.0):
        raise FloatingPointError("Anchored coupling system lost symmetry")
    eigenvalues = np.linalg.eigvalsh(system)
    minimum_eigenvalue = float(eigenvalues[0])
    if not np.isfinite(eigenvalues).all() or minimum_eigenvalue <= 0.0:
        raise np.linalg.LinAlgError("Anchored coupling system is not positive definite")
    condition_number = float(np.linalg.cond(system))
    if not math.isfinite(condition_number) or condition_number > 1e14:
        raise np.linalg.LinAlgError("Anchored coupling system condition number is unsafe")
    try:
        factor = cho_factor(system, lower=True, check_finite=True)
        solution = cho_solve(factor, rhs, check_finite=True)
    except Exception as exc:
        raise np.linalg.LinAlgError("Anchored coupling Cholesky solve failed") from exc
    residual = system @ solution - rhs
    relative_residual = float(np.linalg.norm(residual, ord=np.inf) / max(1.0, np.linalg.norm(rhs, ord=np.inf)))
    if not np.isfinite(solution).all() or not math.isfinite(relative_residual) or relative_residual > 1e-10:
        raise FloatingPointError("Anchored coupling solve failed its relative residual gate")
    edge_residual = incidence @ solution - d
    weighted_residual = float(np.sqrt(np.dot(weights, edge_residual * edge_residual)))
    probabilities = _softmax(solution)
    return CouplingResult(
        solution,
        probabilities,
        weighted_residual,
        relative_residual,
        condition_number,
        minimum_eigenvalue,
        incidence,
    )


def _anchor_conditionals(anchor_probabilities: np.ndarray) -> None:
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    if p0.ndim != 2 or p0.shape[1] != len(CANONICAL_LABELS):
        raise ValueError("Anchor probabilities must have shape (n, 18)")
    if not np.isfinite(p0).all() or np.any(p0 <= 0.0):
        raise ValueError("Anchor probabilities must be finite and strictly positive")
    row_sums = p0.sum(axis=1)
    if np.max(np.abs(row_sums - 1.0), initial=0.0) >= 1e-12:
        raise ValueError("Anchor rows must be normalized to within 1e-12")
    return None


def couple_probabilities(
    anchor_probabilities: np.ndarray,
    edge_logits: np.ndarray,
    *,
    edge_weights: Sequence[float] | np.ndarray | None = None,
    edges: Sequence[tuple[int, int]] = PAIR_EDGES,
    eta: float = DEFAULT_ETA,
    return_diagnostics: bool = False,
) -> np.ndarray | CoupledPredictions:
    """Couple oriented logits within groups while preserving every group mass."""
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    _anchor_conditionals(p0)
    logits = np.asarray(edge_logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    edge_list = tuple((int(left), int(right)) for left, right in edges)
    if any(edge not in _EDGE_GROUP for edge in edge_list):
        raise ValueError("Coupling edge is outside the frozen within-group roster")
    if logits.shape != (len(p0), len(edge_list)) or not np.isfinite(logits).all():
        raise ValueError("Edge logits must have shape (n_rows, n_edges) and be finite")
    if len(set(edge_list)) != len(edge_list):
        raise ValueError("Edge roster contains duplicate edges")
    if isinstance(edge_weights, Mapping):
        full_weights = np.asarray([float(edge_weights.get(edge, 0.0)) for edge in edge_list], dtype=np.float64)
    elif edge_weights is None:
        full_weights = np.asarray([1.0 / (len(GROUP_INDICES[_EDGE_GROUP[edge]]) - 1) for edge in edge_list], dtype=np.float64)
    else:
        full_weights = np.asarray(edge_weights, dtype=np.float64)
        if full_weights.ndim == 2:
            if full_weights.shape != (len(edge_list), len(edge_list)):
                raise ValueError("Edge weight matrix has the wrong shape")
            if not np.allclose(full_weights, np.diag(np.diag(full_weights)), atol=1e-14, rtol=0.0):
                raise ValueError("Edge weight matrix must be diagonal")
            full_weights = np.diag(full_weights)
    if full_weights.shape != (len(edge_list),) or not np.isfinite(full_weights).all() or np.any(full_weights < 0):
        raise ValueError("Coupling weights must be finite and nonnegative")
    output = p0.copy()
    all_row_diagnostics: list[Mapping[str, Any]] = []
    edge_positions = {edge: position for position, edge in enumerate(edge_list)}
    for row_position in range(len(p0)):
        group_records: dict[str, Any] = {}
        for group_name, group in GROUP_INDICES.items():
            group_edges = tuple(edge for edge in edge_list if edge in _EDGE_GROUP and _EDGE_GROUP[edge] == group_name)
            positions = [edge_positions[edge] for edge in group_edges]
            group_weights = full_weights[positions] if positions else np.zeros(0, dtype=np.float64)
            if not positions or not np.any(group_weights > 0.0):
                group_records[group_name] = {
                    "weighted_residual": 0.0,
                    "relative_residual": 0.0,
                    "condition_number": 1.0,
                    "minimum_eigenvalue": float(eta),
                    "missing_or_zero_weight": True,
                }
                continue
            ix = np.asarray(group, dtype=np.int64)
            group_mass = float(p0[row_position, ix].sum())
            conditional = p0[row_position, ix] / group_mass
            anchor_logs = np.log(conditional)
            group_edge_logits = logits[row_position, positions]
            solution = solve_anchored_group_coupling(
                group_edge_logits,
                anchor_logs,
                edges=group_edges,
                vertices=group,
                edge_weights=group_weights,
                eta=eta,
            )
            output[row_position, ix] = group_mass * solution.probabilities
            group_records[group_name] = {
                "weighted_residual": solution.weighted_residual,
                "relative_residual": solution.relative_residual,
                "condition_number": solution.condition_number,
                "minimum_eigenvalue": solution.minimum_eigenvalue,
                "missing_or_zero_weight": False,
            }
        all_row_diagnostics.append(group_records)
    group_mass_errors = {}
    for group_name, group in GROUP_INDICES.items():
        ix = np.asarray(group, dtype=np.int64)
        group_mass_errors[group_name] = float(np.max(np.abs(output[:, ix].sum(axis=1) - p0[:, ix].sum(axis=1)), initial=0.0))
    row_error = float(np.max(np.abs(output.sum(axis=1) - 1.0), initial=0.0))
    if max(group_mass_errors.values(), default=0.0) >= 1e-12:
        raise FloatingPointError("Coupling violated strict group-mass conservation")
    if row_error >= 1e-12 or not np.isfinite(output).all() or np.any(output <= 0.0):
        raise FloatingPointError("Coupling violated strict 18-class normalization")
    if return_diagnostics:
        return CoupledPredictions(output, tuple(all_row_diagnostics))
    return output


def apply_p00(anchor_probabilities: np.ndarray) -> np.ndarray:
    """Exact algebraic parity fixture with unclipped ``d = B log(s0)``."""
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    _anchor_conditionals(p0)
    logits = np.zeros((len(p0), len(PAIR_EDGES)), dtype=np.float64)
    for group_name, group in GROUP_INDICES.items():
        ix = np.asarray(group, dtype=np.int64)
        conditional = p0[:, ix] / p0[:, ix].sum(axis=1, keepdims=True)
        edge_positions = [position for position, edge in enumerate(PAIR_EDGES) if _EDGE_GROUP[edge] == group_name]
        edge_roster = [PAIR_EDGES[position] for position in edge_positions]
        incidence = build_incidence_matrix(edge_roster, group)
        logits[:, edge_positions] = np.log(conditional) @ incidence.T
    result = couple_probabilities(p0, logits, eta=DEFAULT_ETA)
    if float(np.max(np.abs(result - p0), initial=0.0)) >= 1e-12:
        raise FloatingPointError("P00 anchor-parity fixture exceeded its 1e-12 tolerance")
    return result


def apply_p01(
    anchor_probabilities: np.ndarray,
    model: P01Model,
    features: np.ndarray,
) -> np.ndarray:
    """Apply fitted P01 edge odds with the frozen uniform anchored coupling."""
    logits = model.decision_function(features)
    return couple_probabilities(anchor_probabilities, logits)


def _prompt_key(source: Any, prompt_id: Any) -> tuple[str, str]:
    return str(source).casefold(), str(prompt_id)


def _validate_inner_fold(
    fold: InnerFold,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x = _validate_features(fold.train_features)
    validation_x = _validate_features(fold.validation_features)
    train_y = _labels_to_indices(fold.train_labels)
    validation_y = _labels_to_indices(fold.validation_labels)
    train_sources = _source_groups(fold.train_sources, len(train_y))
    validation_sources = _source_groups(fold.validation_sources, len(validation_y))
    prompt_ids = np.asarray(fold.validation_prompt_ids, dtype=object)
    if (
        len(train_x) != len(train_y)
        or len(validation_x) != len(validation_y)
        or len(prompt_ids) != len(validation_y)
        or len(validation_sources) != len(validation_y)
    ):
        raise ValueError("Inner fold rows, labels, sources, and prompt IDs must align")
    if not len(validation_y) or not np.all(validation_sources == "official"):
        raise ValueError("Inner reliability rows must be official validation data")
    return train_x, train_y, train_sources, validation_x, validation_y, prompt_ids, validation_sources


def _inner_training_fingerprint(
    features: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
) -> str:
    """Hash the exact double-excluded numeric fit population for safe reuse."""
    digest = hashlib.sha256()
    arrays = (
        np.ascontiguousarray(features, dtype=np.float64),
        np.ascontiguousarray(labels, dtype=np.int64),
    )
    for array in arrays:
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.view(np.uint8))
    for source in np.asarray(sources, dtype=object).tolist():
        digest.update(str(source).casefold().encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _inner_reliability(
    inner_folds: Sequence[InnerFold],
    *,
    expected_prompt_count: int = EXPECTED_INNER_PROMPTS,
    maxiter: int = 500,
    inner_fit_cache: P02InnerFitCache | None = None,
) -> tuple[Mapping[str, Any], ...]:
    per_edge_prompt_losses: list[dict[str, float]] = [dict() for _ in PAIR_EDGES]
    seen_prompts: set[str] = set()
    for fold in inner_folds:
        train_x, train_y, train_sources, validation_x, validation_y, prompt_ids, _validation_sources = _validate_inner_fold(fold)
        if inner_fit_cache is None:
            inner_model = fit_p02_shared_residual(train_x, train_y, train_sources, maxiter=maxiter)
        else:
            if fold.outer_fold is None or fold.target_fold is None:
                raise ValueError("Cached P02 inner fits require both outer and target fold IDs")
            outer_fold = int(fold.outer_fold)
            target_fold = int(fold.target_fold)
            if not (0 <= outer_fold < 5 and 0 <= target_fold < 5) or outer_fold == target_fold:
                raise ValueError("P02 inner fold IDs must be distinct frozen folds 0 through 4")
            pair_key = (min(outer_fold, target_fold), max(outer_fold, target_fold))
            fingerprint = _inner_training_fingerprint(train_x, train_y, train_sources)
            inner_model = inner_fit_cache.get_or_fit(
                pair_key,
                fingerprint,
                lambda: fit_p02_shared_residual(
                    train_x,
                    train_y,
                    train_sources,
                    maxiter=maxiter,
                ),
            )
        predictions = inner_model.decision_function(validation_x)
        prompt_groups: dict[str, list[int]] = {}
        for row_position, prompt_id in enumerate(prompt_ids):
            prompt_groups.setdefault(str(prompt_id), []).append(row_position)
        overlap = seen_prompts.intersection(prompt_groups)
        if overlap:
            raise ValueError("Inner validation prompt groups must be disjoint")
        seen_prompts.update(prompt_groups)
        for edge_position, (left, right) in enumerate(PAIR_EDGES):
            for prompt_id, row_positions in prompt_groups.items():
                pair_rows = [
                    row_position
                    for row_position in row_positions
                    if validation_y[row_position] == left or validation_y[row_position] == right
                ]
                if len(pair_rows) != 2 or {int(validation_y[row]) for row in pair_rows} != {left, right}:
                    raise ValueError("Every inner prompt must contain one row for each pair endpoint")
                signed_losses = []
                for row_position in pair_rows:
                    sign = 1.0 if validation_y[row_position] == left else -1.0
                    logit = float(np.clip(predictions[row_position, edge_position], -LOGIT_CLIP, LOGIT_CLIP))
                    signed_losses.append(float(np.logaddexp(0.0, -sign * logit)))
                per_edge_prompt_losses[edge_position][prompt_id] = float(np.mean(signed_losses))
    if len(seen_prompts) != int(expected_prompt_count):
        raise ValueError(f"P02 requires exactly {expected_prompt_count} disjoint inner prompts")
    records: list[Mapping[str, Any]] = []
    for edge_position, edge in enumerate(PAIR_EDGES):
        losses = np.asarray(list(per_edge_prompt_losses[edge_position].values()), dtype=np.float64)
        if len(losses) != expected_prompt_count or not np.isfinite(losses).all():
            raise ValueError("P02 inner edge evidence is incomplete or non-finite")
        mean_loss = float(losses.mean())
        standard_error = float(np.sqrt(np.sum((losses - mean_loss) ** 2) / (len(losses) * (len(losses) - 1))))
        unclipped_evidence = 1.0 - (mean_loss + standard_error) / math.log(2.0)
        records.append(
            {
                "edge": edge,
                "inner_prompt_count": int(len(losses)),
                "M": mean_loss,
                "SE": standard_error,
                "loss_upper_bound": mean_loss + standard_error,
                "saturated_low": bool(unclipped_evidence <= 0.0),
                "saturated_high": bool(unclipped_evidence >= 1.0),
            }
        )
    return tuple(records)


def _reliability_values(
    inner_folds: Sequence[InnerFold],
    outer_labels: Sequence[Any],
    outer_sources: Sequence[Any],
    outer_prompt_ids: Sequence[Any],
    *,
    expected_prompt_count: int,
    maxiter: int,
    inner_fit_cache: P02InnerFitCache | None,
) -> tuple[np.ndarray, tuple[Mapping[str, Any], ...]]:
    inner_records = _inner_reliability(
        inner_folds,
        expected_prompt_count=expected_prompt_count,
        maxiter=maxiter,
        inner_fit_cache=inner_fit_cache,
    )
    # Reconstruct the fixed heuristic from per-edge inner loss and outer-only Kish ESS.
    outer_y = _labels_to_indices(outer_labels)
    outer_src = _source_groups(outer_sources, len(outer_y))
    outer_source_names = _source_names(outer_sources, len(outer_y))
    prompts = np.asarray(outer_prompt_ids, dtype=object)
    if len(prompts) != len(outer_y):
        raise ValueError("Outer training prompt IDs must align with labels")
    result = np.zeros(len(PAIR_EDGES), dtype=np.float64)
    records: list[Mapping[str, Any]] = []
    for edge_position, edge in enumerate(PAIR_EDGES):
        row_indices, weights = _pair_rows_and_weights(outer_y, outer_src, edge)
        sums: dict[tuple[str, str], float] = {}
        for row, weight in zip(row_indices, weights):
            key = _prompt_key(outer_source_names[row], prompts[row])
            sums[key] = sums.get(key, 0.0) + float(weight)
        cluster_weights = np.fromiter(sums.values(), dtype=np.float64)
        kish_n = float(1.0 / np.dot(cluster_weights, cluster_weights))
        inner_record = inner_records[edge_position]
        mean_loss = float(inner_record["M"])
        standard_error = float(inner_record["SE"])
        direct_evidence = float(np.clip(1.0 - (mean_loss + standard_error) / math.log(2.0), 0.0, 1.0))
        reliability = kish_n / (kish_n + float(expected_prompt_count)) * direct_evidence
        result[edge_position] = reliability
        records.append(
            {
                **inner_record,
                "outer_prompt_kish_N": kish_n,
                "direct_evidence": direct_evidence,
                "R": reliability,
                "W": reliability / (len(GROUP_INDICES[_EDGE_GROUP[edge]]) - 1),
            }
        )
    return result, tuple(records)


def fit_p02(
    features: np.ndarray,
    labels: Sequence[Any],
    sources: Sequence[Any],
    prompt_ids: Sequence[Any],
    inner_folds: Sequence[InnerFold],
    *,
    expected_inner_prompts: int = EXPECTED_INNER_PROMPTS,
    maxiter: int = 500,
    inner_fit_cache: P02InnerFitCache | None = None,
) -> P02Fit:
    """Fit outer P02 and estimate reliability only from nested prompt folds.

    Outer evaluation rows are intentionally absent from this signature.  The
    caller must rebuild each inner carrier on that inner fit's training rows.
    """
    x = _validate_features(features)
    y = _labels_to_indices(labels)
    src = _source_groups(sources, len(y))
    prompts = np.asarray(prompt_ids, dtype=object)
    if len(x) != len(y) or len(prompts) != len(y):
        raise ValueError("Outer training features, labels, sources, and prompt IDs must align")
    if len(inner_folds) != 4:
        raise ValueError("P02 requires four disjoint inner prompt folds")
    if int(expected_inner_prompts) != EXPECTED_INNER_PROMPTS:
        raise ValueError("P02 reliability is frozen to exactly forty inner prompts")
    outer_official_prompts = {
        str(prompts[row]) for row in range(len(prompts)) if src[row] == "official"
    }
    inner_official_prompts: set[str] = set()
    for fold in inner_folds:
        (
            _train_x,
            _train_y,
            _train_sources,
            _valid_x,
            _valid_y,
            valid_prompt_ids,
            valid_sources,
        ) = _validate_inner_fold(fold)
        inner_official_prompts.update(
            str(valid_prompt_ids[row])
            for row in range(len(valid_prompt_ids))
            if valid_sources[row] == "official"
        )
    if len(outer_official_prompts) != EXPECTED_INNER_PROMPTS or inner_official_prompts != outer_official_prompts:
        raise ValueError("P02 inner validation prompts must partition the outer-training official prompts")
    model = fit_p02_shared_residual(
        x,
        y,
        src,
        prompt_ids=prompts,
        maxiter=maxiter,
    )
    reliability, records = _reliability_values(
        inner_folds,
        y,
        src,
        prompts,
        expected_prompt_count=expected_inner_prompts,
        maxiter=maxiter,
        inner_fit_cache=inner_fit_cache,
    )
    uniform = np.asarray(
        [1.0 / (len(GROUP_INDICES[_EDGE_GROUP[edge]]) - 1) for edge in PAIR_EDGES],
        dtype=np.float64,
    )
    mean_control = np.zeros(len(PAIR_EDGES), dtype=np.float64)
    for group_name, group in GROUP_INDICES.items():
        positions = [position for position, edge in enumerate(PAIR_EDGES) if _EDGE_GROUP[edge] == group_name]
        group_mean = float(np.mean(reliability[positions]))
        mean_control[positions] = group_mean / (len(group) - 1)
    weighted = np.asarray(
        [reliability[position] / (len(GROUP_INDICES[_EDGE_GROUP[edge]]) - 1) for position, edge in enumerate(PAIR_EDGES)],
        dtype=np.float64,
    )
    return P02Fit(model, reliability, weighted, uniform, mean_control, records)


def _edge_logits_matrix(edge_logits: Any, n_rows: int, edges: Sequence[tuple[int, int]]) -> np.ndarray:
    if isinstance(edge_logits, Mapping):
        columns = []
        for edge in edges:
            if edge not in edge_logits:
                raise ValueError("Edge-logit mapping is missing a required oriented edge")
            column = np.asarray(edge_logits[edge], dtype=np.float64)
            if column.ndim == 0:
                column = np.full(n_rows, float(column), dtype=np.float64)
            if column.shape != (n_rows,) or not np.isfinite(column).all():
                raise ValueError("Mapped edge logits must be finite with one value per row")
            columns.append(column)
        return np.column_stack(columns)
    values = np.asarray(edge_logits, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape != (n_rows, len(edges)) or not np.isfinite(values).all():
        raise ValueError("Edge logits have an invalid shape or non-finite values")
    return values


def _cycle_diagnostics(edge_logits: np.ndarray, reliabilities: Sequence[float] | None = None) -> dict[str, Any]:
    values = np.asarray(edge_logits, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    reliability = np.ones(len(PAIR_EDGES), dtype=np.float64) if reliabilities is None else np.asarray(reliabilities, dtype=np.float64)
    if reliability.shape != (len(PAIR_EDGES),) or not np.isfinite(reliability).all() or np.any(reliability < 0):
        raise ValueError("Triangle reliabilities must be finite nonnegative edge values")
    by_edge = {edge: position for position, edge in enumerate(PAIR_EDGES)}
    cycles: list[np.ndarray] = []
    cycle_weights: list[float] = []
    group_counts: dict[str, int] = {}
    for group_name, group in GROUP_INDICES.items():
        count = 0
        for left, middle, right in itertools.combinations(sorted(group), 3):
            e_lm, e_mr, e_lr = (left, middle), (middle, right), (left, right)
            cycle = values[:, by_edge[e_lm]] + values[:, by_edge[e_mr]] - values[:, by_edge[e_lr]]
            cycles.append(cycle)
            cycle_weights.append(float(reliability[by_edge[e_lm]] * reliability[by_edge[e_mr]] * reliability[by_edge[e_lr]]))
            count += 1
        group_counts[group_name] = count
    matrix = np.column_stack(cycles)
    weights = np.asarray(cycle_weights, dtype=np.float64)
    weighted_denominator = float(weights.sum() * len(values))
    weighted_rms = None
    if weighted_denominator > 0:
        weighted_rms = float(np.sqrt(np.sum((matrix * matrix) * weights[None, :]) / weighted_denominator))
    return {
        "triangle_count": int(matrix.shape[1]),
        "triangles_by_group": group_counts,
        "unweighted_rms": float(np.sqrt(np.mean(matrix * matrix))),
        "weighted_rms": weighted_rms,
        "weighted_triangle_mass": float(weights.sum()),
    }


def pair_diagnostics(
    model: P01Model | P02Model,
    train_features: np.ndarray,
    train_labels: Sequence[Any],
    train_sources: Sequence[Any],
    train_prompt_ids: Sequence[Any],
    heldout_features: np.ndarray,
    heldout_labels: Sequence[Any],
    *,
    coupled_diagnostics: CoupledPredictions | None = None,
    reliabilities: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build edge, cycle, support, residual, and parameter-count diagnostics."""
    train_x = _validate_features(train_features)
    heldout_x = _validate_features(heldout_features)
    train_y = _labels_to_indices(train_labels)
    test_y = _labels_to_indices(heldout_labels)
    train_src = _source_groups(train_sources, len(train_y))
    train_source_names = _source_names(train_sources, len(train_y))
    prompts = np.asarray(train_prompt_ids, dtype=object)
    if len(train_x) != len(train_y) or len(train_x) != len(prompts) or len(heldout_x) != len(test_y):
        raise ValueError("Diagnostic arrays must be aligned")
    heldout_logits = model.decision_function(heldout_x)
    edge_records: list[dict[str, Any]] = []
    residuals_by_group: dict[str, list[float]] = {name: [] for name in GROUP_INDICES}
    if coupled_diagnostics is not None:
        for row in coupled_diagnostics.row_diagnostics:
            for group_name in GROUP_INDICES:
                group_record = row[group_name]
                if not group_record["missing_or_zero_weight"]:
                    residuals_by_group[group_name].append(float(group_record["weighted_residual"]))
    for edge_position, edge in enumerate(PAIR_EDGES):
        train_rows, weights = _pair_rows_and_weights(train_y, train_src, edge)
        edge_train_y = train_y[train_rows]
        support = _support_record(
            edge_train_y,
            train_src[train_rows],
            prompts[train_rows],
            edge,
            weights,
            cluster_sources=train_source_names[train_rows],
        )
        heldout_mask = (test_y == edge[0]) | (test_y == edge[1])
        edge_test_y = test_y[heldout_mask]
        edge_test_logits = heldout_logits[heldout_mask, edge_position]
        if len(edge_test_y):
            targets = (edge_test_y == edge[0]).astype(np.int64)
            predictions = (edge_test_logits >= 0.0).astype(np.int64)
            balanced_accuracy = float(balanced_accuracy_score(targets, predictions))
            auc = float(roc_auc_score(targets, edge_test_logits)) if len(np.unique(targets)) == 2 else None
            false_positives = int(np.sum((predictions == 1) & (targets == 0)))
        else:
            balanced_accuracy = None
            auc = None
            false_positives = 0
        weighted_residuals: list[float] = []
        if coupled_diagnostics is not None:
            for row in coupled_diagnostics.row_diagnostics:
                group_record = row[_EDGE_GROUP[edge]]
                if not group_record["missing_or_zero_weight"]:
                    weighted_residuals.append(float(group_record["weighted_residual"]))
        edge_records.append(
            {
                **support,
                "edge": edge,
                "group": _EDGE_GROUP[edge],
                "heldout_true_pair_rows": int(len(edge_test_y)),
                "heldout_binary_balanced_accuracy": balanced_accuracy,
                "heldout_binary_auc": auc,
                "within_group_false_positives": false_positives,
                "weighted_coupling_residual_rms": (
                    float(np.sqrt(np.mean(np.square(weighted_residuals)))) if weighted_residuals else None
                ),
            }
        )
    if isinstance(model, P01Model):
        parameter_count = int(len(PAIR_EDGES) * (FEATURE_DIM + 1))
        model_name = "R10-P01"
    else:
        parameter_count = int(18 * FEATURE_DIM + len(PAIR_EDGES) * (FEATURE_DIM + 1))
        model_name = "R10-P02"
    return {
        "model": model_name,
        "edge_count": len(PAIR_EDGES),
        "parameter_count": parameter_count,
        "parameters_by_edge": int(FEATURE_DIM + 1),
        "edges": edge_records,
        "triangles": _cycle_diagnostics(heldout_logits, reliabilities),
        "weighted_coupling_residual_rms_by_group": {
            group_name: (
                float(np.sqrt(np.mean(np.square(values)))) if values else None
            )
            for group_name, values in residuals_by_group.items()
        },
        "within_group_false_positives": int(sum(item["within_group_false_positives"] for item in edge_records)),
        "training_rows": int(len(train_x)),
        "heldout_rows": int(len(heldout_x)),
    }


def _top_k_indices(probabilities: np.ndarray, k: int) -> np.ndarray:
    class_indices = np.arange(probabilities.shape[1], dtype=np.int64)
    return np.vstack([np.lexsort((class_indices, -row))[:k] for row in probabilities])


def _top1(probabilities: np.ndarray) -> np.ndarray:
    return np.argmax(probabilities, axis=1)


def rerank_diagnostics(
    anchor_probabilities: np.ndarray,
    candidate_probabilities: np.ndarray,
    labels: Sequence[Any] | None,
    *,
    top3_sets: np.ndarray | None = None,
    eligible_mask: np.ndarray | None = None,
    escape_mask: np.ndarray | None = None,
    fallback_mask: np.ndarray | None = None,
    proposal_probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize top-3 coverage, reranks, escapes, rescues, and losses."""
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    candidate = np.asarray(candidate_probabilities, dtype=np.float64)
    y = None if labels is None else _labels_to_indices(labels)
    if p0.shape != candidate.shape or p0.ndim != 2 or p0.shape[1] != 18 or (y is not None and len(y) != len(p0)):
        raise ValueError("Rerank diagnostics require aligned (n, 18) arrays and labels")
    tops = _top_k_indices(p0, 3) if top3_sets is None else np.asarray(top3_sets, dtype=np.int64)
    if tops.shape != (len(p0), 3):
        raise ValueError("Top-3 sets must have shape (n, 3)")
    eligible = np.ones(len(p0), dtype=bool) if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    escapes = np.zeros(len(p0), dtype=bool) if escape_mask is None else np.asarray(escape_mask, dtype=bool)
    fallbacks = np.zeros(len(p0), dtype=bool) if fallback_mask is None else np.asarray(fallback_mask, dtype=bool)
    if any(mask.shape != (len(p0),) for mask in (eligible, escapes, fallbacks)):
        raise ValueError("Rerank masks must align with rows")
    proposal = candidate if proposal_probabilities is None else np.asarray(proposal_probabilities, dtype=np.float64)
    if proposal.shape != p0.shape or not np.isfinite(proposal).all():
        raise ValueError("Proposal probabilities must be finite and align with anchors")
    before = _top1(p0)
    proposal_top1 = _top1(proposal)
    after = _top1(candidate)
    top3_covered = None if y is None else np.any(tops == y[:, None], axis=1)
    baseline_correct = None if y is None else before == y
    candidate_correct = None if y is None else after == y
    active = np.any(candidate != p0, axis=1)
    total = max(1, len(p0))
    eligible_count = int(eligible.sum())
    escape_count = int(escapes.sum())
    return {
        "rows": int(len(p0)),
        "top3_oracle_coverage_count": None if top3_covered is None else int(top3_covered.sum()),
        "top3_oracle_coverage_rate": None if top3_covered is None else (float(top3_covered.mean()) if len(p0) else 0.0),
        "eligible_count": eligible_count,
        "eligible_rate": eligible_count / total,
        "active_rerank_count": int((active & eligible & ~fallbacks).sum()),
        "active_rerank_fraction": float((active & eligible & ~fallbacks).sum() / max(1, eligible_count)),
        "active_rerank_rate": float((active & eligible & ~fallbacks).sum() / total),
        "no_op_count": int(np.sum(eligible & ~active & ~fallbacks)),
        "no_op_rate": float(np.sum(eligible & ~active & ~fallbacks) / max(1, eligible_count)),
        "no_op_row_rate": float(np.sum(eligible & ~active & ~fallbacks) / total),
        "proposal_escape_count": escape_count,
        "out_of_set_fallback_count": escape_count,
        "out_of_set_fallback_rate": float(escape_count / total),
        "out_of_set_fallback_rate_eligible": float(escape_count / max(1, eligible_count)),
        "total_fallback_count": int(fallbacks.sum()),
        "total_fallback_rate": float(fallbacks.sum() / total),
        "proposal_top1_change_count": int(np.sum(before != proposal_top1)),
        "proposal_top1_change_rate": float(np.sum(before != proposal_top1) / total),
        "accepted_top1_change_count": int(np.sum((before != after) & ~fallbacks)),
        "accepted_top1_change_rate": float(np.sum((before != after) & ~fallbacks) / total),
        "rescues_vs_p0": None if baseline_correct is None else int(np.sum(~baseline_correct & candidate_correct)),
        "rescues_vs_p0_rate": None if baseline_correct is None else float(np.sum(~baseline_correct & candidate_correct) / total),
        "losses_vs_p0": None if baseline_correct is None else int(np.sum(baseline_correct & ~candidate_correct)),
        "losses_vs_p0_rate": None if baseline_correct is None else float(np.sum(baseline_correct & ~candidate_correct) / total),
        "per_row": [
            {
                "row": int(row),
                "eligible": bool(eligible[row]),
                "top3": [int(value) for value in tops[row]],
                "top3_oracle": None if top3_covered is None else bool(top3_covered[row]),
                "p0_top1": int(before[row]),
                "proposal_top1": int(proposal_top1[row]),
                "accepted_top1": int(after[row]),
                "p0_true_rank": (
                    None
                    if y is None
                    else int(np.flatnonzero(np.argsort(-p0[row], kind="stable") == y[row])[0] + 1)
                ),
                "proposal_true_rank": (
                    None
                    if y is None
                    else int(np.flatnonzero(np.argsort(-proposal[row], kind="stable") == y[row])[0] + 1)
                ),
                "accepted_true_rank": (
                    None
                    if y is None
                    else int(np.flatnonzero(np.argsort(-candidate[row], kind="stable") == y[row])[0] + 1)
                ),
                "proposal_top1_changed": bool(before[row] != proposal_top1[row]),
                "accepted_top1_changed": bool(before[row] != after[row]),
                "proposal_escape": bool(escapes[row]),
                "fallback": bool(fallbacks[row]),
                "rescued": None if baseline_correct is None else bool(not baseline_correct[row] and candidate_correct[row]),
                "lost": None if baseline_correct is None else bool(baseline_correct[row] and not candidate_correct[row]),
            }
            for row in range(len(p0))
        ],
    }


def apply_p03(
    anchor_probabilities: np.ndarray,
    edge_logits: np.ndarray,
    labels: Sequence[Any] | None = None,
    *,
    eta: float = DEFAULT_ETA,
) -> RerankPredictions:
    """Strict induced-subset Top-3 coupling with bitwise outside-set copies."""
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    _anchor_conditionals(p0)
    logits = _edge_logits_matrix(edge_logits, len(p0), PAIR_EDGES)
    y = None if labels is None else _labels_to_indices(labels)
    if y is not None and len(y) != len(p0):
        raise ValueError("P03 labels must align with probabilities")
    tops = _top_k_indices(p0, 3)
    proposed = p0.copy()
    raw_proposals = p0.copy()
    eligible = np.zeros(len(p0), dtype=bool)
    escapes = np.zeros(len(p0), dtype=bool)
    fallback = np.zeros(len(p0), dtype=bool)
    for row_position, top in enumerate(tops):
        top_set = set(int(value) for value in top)
        group_subsets: list[tuple[str, tuple[int, ...]]] = []
        for group_name, group in GROUP_INDICES.items():
            subset = tuple(index for index in group if index in top_set)
            if len(subset) >= 2:
                group_subsets.append((group_name, subset))
        if not group_subsets:
            fallback[row_position] = True
            continue
        eligible[row_position] = True
        row_proposal = p0[row_position].copy()
        for group_name, subset in group_subsets:
            subset_edges = tuple(itertools.combinations(sorted(subset), 2))
            positions = [_EDGE_TO_POSITION[edge] for edge in subset_edges]
            group_mass = float(p0[row_position, np.asarray(subset, dtype=np.int64)].sum())
            if group_mass <= 0.0:
                raise FloatingPointError("P03 eligible subset has no anchor mass")
            conditional = p0[row_position, np.asarray(subset, dtype=np.int64)] / group_mass
            solved = solve_anchored_group_coupling(
                logits[row_position, positions],
                np.log(conditional),
                edges=subset_edges,
                vertices=subset,
                edge_weights=np.full(len(positions), 1.0 / (len(subset) - 1), dtype=np.float64),
                eta=eta,
            )
            row_proposal[np.asarray(subset, dtype=np.int64)] = group_mass * solved.probabilities
        raw_proposals[row_position] = row_proposal
        if int(np.argmax(row_proposal)) not in top_set:
            escapes[row_position] = True
            fallback[row_position] = True
            continue
        if not np.isfinite(row_proposal).all() or np.any(row_proposal <= 0.0):
            raise FloatingPointError("P03 produced a non-finite or nonpositive proposal")
        if abs(float(row_proposal.sum()) - 1.0) >= 1e-12:
            raise FloatingPointError("P03 proposal failed strict 18-class normalization")
        for _group_name, subset in group_subsets:
            subset_ix = np.asarray(subset, dtype=np.int64)
            if abs(float(row_proposal[subset_ix].sum() - p0[row_position, subset_ix].sum())) >= 1e-12:
                raise FloatingPointError("P03 proposal failed induced-subset mass conservation")
        proposed[row_position] = row_proposal
    # Rows outside each selected set were copied before solving, including on acceptance.
    outside_violation = False
    for row_position, top in enumerate(tops):
        changed = set(np.flatnonzero(proposed[row_position] != p0[row_position]).tolist())
        if not changed.issubset(set(int(value) for value in top)):
            outside_violation = True
            break
    if outside_violation:
        raise FloatingPointError("P03 changed a probability outside the original Top-3 set")
    diagnostics = rerank_diagnostics(
        p0,
        proposed,
        y,
        top3_sets=tops,
        eligible_mask=eligible,
        escape_mask=escapes,
        fallback_mask=fallback,
        proposal_probabilities=raw_proposals,
    )
    return RerankPredictions(proposed, diagnostics)


def apply_p04(
    anchor_probabilities: np.ndarray,
    edge_logits: np.ndarray,
    labels: Sequence[Any] | None = None,
    *,
    edge_weights: Sequence[float] | np.ndarray | None = None,
    eta: float = DEFAULT_ETA,
) -> RerankPredictions:
    """Apply the frozen fixed ``log(2)`` top-two margin gate to coupling."""
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    _anchor_conditionals(p0)
    logits = _edge_logits_matrix(edge_logits, len(p0), PAIR_EDGES)
    y = None if labels is None else _labels_to_indices(labels)
    if y is not None and len(y) != len(p0):
        raise ValueError("P04 labels must align with probabilities")
    sorted_top = np.sort(p0, axis=1)[:, ::-1]
    accepted = (np.log(sorted_top[:, 0]) - np.log(sorted_top[:, 1])) < math.log(2.0)
    coupled = couple_probabilities(p0, logits, edge_weights=edge_weights, eta=eta)
    output = p0.copy()
    output[accepted] = coupled[accepted]
    diagnostics = rerank_diagnostics(p0, output, y, eligible_mask=accepted)
    return RerankPredictions(
        output,
        {
            **diagnostics,
            "accepted_count": int(accepted.sum()),
            "acceptance_rate": float(accepted.mean()) if len(accepted) else 0.0,
        },
    )


def align_anchor_probabilities(
    canonical_ids: Sequence[Any],
    anchor_ids: Sequence[Any],
    anchor_probabilities: np.ndarray,
) -> np.ndarray:
    """Reorder frozen anchor rows to the canonical Dev ID order exactly."""
    expected = np.asarray(canonical_ids, dtype=object)
    observed = np.asarray(anchor_ids, dtype=object)
    probabilities = np.asarray(anchor_probabilities, dtype=np.float64)
    if expected.ndim != 1 or observed.ndim != 1 or probabilities.shape != (len(observed), 18):
        raise ValueError("Anchor IDs and probabilities must align on the 18-class axis")
    if len(set(expected.tolist())) != len(expected) or len(set(observed.tolist())) != len(observed):
        raise ValueError("Canonical and anchor IDs must be unique")
    if len(expected) != len(observed) or set(expected.tolist()) != set(observed.tolist()):
        raise ValueError("Anchor IDs do not match the canonical Dev population")
    lookup = {value: position for position, value in enumerate(observed.tolist())}
    aligned = probabilities[[lookup[value] for value in expected.tolist()]].copy()
    _anchor_conditionals(aligned)
    return aligned


def make_oof_frame(
    ids: Sequence[Any],
    prompt_ids: Sequence[Any],
    folds: Sequence[int],
    model: str,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Create the canonical, stamped 900-row Track P OOF table."""
    id_values = np.asarray(ids, dtype=object)
    prompt_values = np.asarray(prompt_ids, dtype=object)
    fold_raw = np.asarray(folds)
    try:
        fold_numeric = np.asarray(fold_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("OOF fold identifiers must be integer-valued") from exc
    if not np.isfinite(fold_numeric).all() or not np.equal(fold_numeric, np.floor(fold_numeric)).all():
        raise ValueError("OOF fold identifiers must be integer-valued")
    fold_values = fold_numeric.astype(np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if id_values.ndim != 1 or prompt_values.ndim != 1 or fold_values.ndim != 1:
        raise ValueError("OOF IDs, prompt IDs, and folds must be vectors")
    if len(id_values) != EXPECTED_DEV_ROWS or len(prompt_values) != len(id_values) or len(fold_values) != len(id_values):
        raise ValueError("Canonical Track P OOF output must contain exactly 900 aligned rows")
    if probs.shape != (EXPECTED_DEV_ROWS, len(CANONICAL_LABELS)) or not np.isfinite(probs).all() or np.any(probs <= 0.0):
        raise ValueError("OOF probabilities must be finite, positive, and shaped (900, 18)")
    if np.max(np.abs(probs.sum(axis=1) - 1.0)) >= 1e-12:
        raise ValueError("OOF probability rows must sum to one within 1e-12")
    if pd.isna(id_values).any() or pd.isna(prompt_values).any():
        raise ValueError("Canonical OOF IDs and prompt IDs cannot be missing")
    if len(set(id_values.tolist())) != EXPECTED_DEV_ROWS:
        raise ValueError("Canonical OOF IDs must be unique")
    if set(fold_values.tolist()) != set(range(EXPECTED_FOLDS)):
        raise ValueError("Canonical OOF folds must be exactly 0 through 4")
    if not np.all(np.bincount(fold_values, minlength=EXPECTED_FOLDS) == 180):
        raise ValueError("Every frozen OOF fold must contain exactly 180 rows")
    prompt_counts = pd.Series(prompt_values).value_counts(dropna=False)
    if len(prompt_counts) != EXPECTED_DEV_PROMPTS or not prompt_counts.eq(18).all():
        raise ValueError("Canonical OOF must contain 50 complete 18-row prompt groups")
    prompt_fold_counts = pd.DataFrame({"prompt_id": prompt_values, "fold": fold_values}).groupby(
        "prompt_id", dropna=False
    )["fold"].nunique()
    if not prompt_fold_counts.eq(1).all():
        raise ValueError("Every OOF prompt must belong to exactly one frozen fold")
    for value in id_values.tolist() + prompt_values.tolist():
        text_value = str(value)
        if text_value.startswith("/"):
            raise ValueError("OOF identifiers cannot contain absolute home paths")
    frame = pd.DataFrame(
        {
            "id": id_values,
            "prompt_id": prompt_values,
            "fold": fold_values,
            "model": str(model),
        }
    )
    for index in range(len(CANONICAL_LABELS)):
        frame[f"p_{index:02d}"] = probs[:, index]
    for index, label in enumerate(CANONICAL_LABELS):
        frame[f"prob_{label}"] = probs[:, index]
    frame["scope_tag"] = SCOPE_TAG
    frame["submission_clearance"] = SUBMISSION_CLEARANCE
    return frame


def make_oof_frames(
    ids: Sequence[Any],
    prompt_ids: Sequence[Any],
    folds: Sequence[int],
    outputs: Mapping[str, np.ndarray],
) -> dict[str, pd.DataFrame]:
    """Build one canonical OOF DataFrame for every frozen output in a family."""
    if not outputs:
        raise ValueError("At least one named OOF output is required")
    return {
        str(model_name): make_oof_frame(ids, prompt_ids, folds, str(model_name), probabilities)
        for model_name, probabilities in outputs.items()
    }


def fit_p02_oof(
    features: np.ndarray,
    labels: Sequence[Any],
    prompt_ids: Sequence[Any],
    folds: Sequence[int],
    anchor_probabilities: np.ndarray,
    *,
    ids: Sequence[Any],
    sources: Sequence[Any] | None = None,
    model_name: str = "R10-P02",
    inner_fit_cache: P02InnerFitCache | None = None,
) -> tuple[dict[str, pd.DataFrame], tuple[P02Fit, ...]]:
    """Five-fold synthetic smoke driver with strict nested official folds.

    This convenience path is for synthetic smoke fixtures.  It shares a
    run-local cache across the five outer folds; production fits use the same
    cache with separately rebuilt, pair-specific carrier arrays.
    """
    x = _validate_features(features)
    y = _labels_to_indices(labels)
    prompts = np.asarray(prompt_ids, dtype=object)
    fold_raw = np.asarray(folds)
    try:
        fold_numeric = np.asarray(fold_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Five-fold OOF identifiers must be integer-valued") from exc
    if not np.isfinite(fold_numeric).all() or not np.equal(fold_numeric, np.floor(fold_numeric)).all():
        raise ValueError("Five-fold OOF identifiers must be integer-valued")
    fold_values = fold_numeric.astype(np.int64)
    src = np.asarray(sources if sources is not None else ["official"] * len(y), dtype=object)
    p0 = np.asarray(anchor_probabilities, dtype=np.float64)
    _anchor_conditionals(p0)
    id_values = np.asarray(ids, dtype=object)
    if len(x) != EXPECTED_DEV_ROWS or len(y) != len(x) or len(prompts) != len(x) or len(fold_values) != len(x) or len(src) != len(x) or len(id_values) != len(x) or p0.shape != (len(x), 18):
        raise ValueError("Five-fold OOF driver requires 900 aligned rows")
    if not np.all(_source_groups(src, len(src)) == "official"):
        raise ValueError("Five-fold smoke driver accepts official rows only")
    if set(fold_values.tolist()) != set(range(5)) or not np.all(np.bincount(fold_values, minlength=5) == 180):
        raise ValueError("Five-fold OOF input violates the frozen fold roster")
    for prompt_id in set(prompts.tolist()):
        prompt_labels = y[prompts == prompt_id]
        if len(prompt_labels) != 18 or set(prompt_labels.tolist()) != set(range(18)):
            raise ValueError("Every synthetic OOF prompt must contain one row per canonical class")
    output_probabilities = {
        output_name: np.zeros_like(p0)
        for output_name in ("R10-P02", "R10-P02_uniform", "R10-P02_mean")
    }
    fit_cache = inner_fit_cache if inner_fit_cache is not None else P02InnerFitCache()
    if fit_cache.models or fit_cache.fit_counts or fit_cache.use_counts:
        raise ValueError("A five-fold P02 run must start with an empty inner-fit cache")
    fits: list[P02Fit] = []
    for outer_fold in range(5):
        outer_train = fold_values != outer_fold
        inner_folds: list[InnerFold] = []
        for inner_fold_id in range(5):
            if inner_fold_id == outer_fold:
                continue
            inner_validation = fold_values == inner_fold_id
            inner_train = ~(inner_validation | (fold_values == outer_fold))
            inner_folds.append(
                InnerFold(
                    x[inner_train],
                    y[inner_train],
                    src[inner_train],
                    x[inner_validation],
                    y[inner_validation],
                    prompts[inner_validation],
                    src[inner_validation],
                    outer_fold=outer_fold,
                    target_fold=inner_fold_id,
                )
            )
        fit = fit_p02(
            x[outer_train],
            y[outer_train],
            src[outer_train],
            prompts[outer_train],
            inner_folds,
            inner_fit_cache=fit_cache,
        )
        predictions = fit.predict_outputs(p0[~outer_train], x[~outer_train])
        for output_name, values in predictions.items():
            output_probabilities[output_name][~outer_train] = values
        fits.append(fit)
    expected_pairs = set(itertools.combinations(range(5), 2))
    if set(fit_cache.fit_counts) != expected_pairs or any(
        fit_cache.fit_counts[pair] != 1 or fit_cache.use_counts.get(pair) != 2
        for pair in expected_pairs
    ):
        raise RuntimeError("P02 inner unordered-pair cache must contain ten single fits reused twice")
    if model_name != "R10-P02":
        output_probabilities[model_name] = output_probabilities.pop("R10-P02")
    frames = make_oof_frames(
        id_values,
        prompts,
        fold_values,
        output_probabilities,
    )
    return frames, tuple(fits)


def triangle_cycle_diagnostics(
    edge_logits: np.ndarray,
    reliabilities: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Public diagnostic for the 74 frozen within-group triangles."""
    values = np.asarray(edge_logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(PAIR_EDGES) or not np.isfinite(values).all():
        raise ValueError("Cycle logits must have shape (n, 48) and be finite")
    return _cycle_diagnostics(values, reliabilities)


__all__ = [
    "CoupledPredictions",
    "CouplingResult",
    "FEATURE_DIM",
    "InnerFold",
    "LOGIT_CLIP",
    "P01Model",
    "P02Fit",
    "P02InnerFitCache",
    "P02Model",
    "PAIR_EDGES",
    "RerankPredictions",
    "apply_p00",
    "apply_p01",
    "apply_p03",
    "apply_p04",
    "align_anchor_probabilities",
    "build_incidence_matrix",
    "couple_probabilities",
    "fit_p01",
    "fit_p02",
    "fit_p02_oof",
    "fit_p02_shared_residual",
    "make_oof_frame",
    "make_oof_frames",
    "orient_pair_log_odds",
    "pair_diagnostics",
    "rerank_diagnostics",
    "solve_anchored_group_coupling",
    "triangle_cycle_diagnostics",
]
