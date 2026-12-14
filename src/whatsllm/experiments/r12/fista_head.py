"""Deterministic FP64 full-batch FISTA head used by R12 observer arms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .contracts import R12ContractError

INPUT_DIM = 363
N_CLASSES = 18
L2 = 0.01
MIN_STD = 1.0e-6
N_ITERATIONS = 1000
GRADIENT_LIMIT = 1.0e-4


@dataclass(frozen=True)
class WeightedStandardizer:
    mean: np.ndarray
    scale: np.ndarray
    zero_variance: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.mean.size:
            raise R12ContractError("FISTA evaluation features have the wrong dimension")
        if not np.isfinite(values).all():
            raise R12ContractError("FISTA evaluation features contain non-finite values")
        transformed = (values - self.mean) / self.scale
        transformed[:, self.zero_variance] = 0.0
        return transformed


@dataclass(frozen=True)
class FistaResult:
    B: np.ndarray
    standardizer: WeightedStandardizer
    objective: float
    gradient_norm: float
    nonconverged: bool
    iterations: int
    lipschitz: float

    def logits(self, features: np.ndarray) -> np.ndarray:
        standardized = self.standardizer.transform(features)
        return standardized @ self.B[:-1] + self.B[-1]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        return softmax(self.logits(features))


def _validate_fit_arrays(
    features: np.ndarray, labels: np.ndarray, weights: np.ndarray, *, strict_dimensions: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or w.shape != (len(x),) or len(x) == 0:
        raise R12ContractError("FISTA training arrays have inconsistent shapes")
    if strict_dimensions and (x.shape[1] != INPUT_DIM or (y.size and (y.min() < 0 or y.max() >= N_CLASSES))):
        raise R12ContractError("R12 FISTA expects 363 features and 18 class indices")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise R12ContractError("FISTA features and positive row weights must be finite")
    if not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise R12ContractError("FISTA row weights must carry unit total loss mass")
    if y.min() < 0 or y.max() >= N_CLASSES:
        raise R12ContractError("FISTA class index is outside the canonical 18")
    if strict_dimensions and set(y.tolist()) != set(range(N_CLASSES)):
        raise R12ContractError("every registered FISTA fit must include all 18 classes")
    return x, y, w


def fit_weighted_standardizer(features: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, WeightedStandardizer]:
    x = np.asarray(features, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or w.shape != (len(x),) or len(x) == 0:
        raise R12ContractError("standardizer input arrays have inconsistent shapes")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise R12ContractError("standardizer requires finite features and positive weights")
    if not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise R12ContractError("standardizer weights must sum to one")
    mean = w @ x
    centered = x - mean
    variance = w @ (centered * centered)
    if np.any(variance < -1e-14) or not np.isfinite(variance).all():
        raise R12ContractError("weighted population variance is invalid")
    variance = np.maximum(variance, 0.0)
    zero = variance == 0.0
    scale = np.maximum(np.sqrt(variance), MIN_STD)
    scale[zero] = 1.0
    standardizer = WeightedStandardizer(mean, scale, zero)
    transformed = standardizer.transform(x)
    return transformed, standardizer


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise R12ContractError("softmax logits must be a finite matrix")
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def objective_and_gradient(
    standardized: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    B: np.ndarray,
    *,
    l2: float = L2,
) -> tuple[float, np.ndarray]:
    x = np.asarray(standardized, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    coefficients = np.asarray(B, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or w.shape != (len(x),):
        raise R12ContractError("gradient input arrays have inconsistent shapes")
    if coefficients.shape != (x.shape[1] + 1, N_CLASSES):
        raise R12ContractError("FISTA coefficient matrix has the wrong shape")
    if not np.isfinite(x).all() or not np.isfinite(coefficients).all() or not np.isfinite(w).all():
        raise R12ContractError("FISTA gradient inputs must be finite")
    logits = x @ coefficients[:-1] + coefficients[-1]
    probabilities = softmax(logits)
    true_probability = probabilities[np.arange(len(y)), y]
    loss = -float(np.sum(w * np.log(np.maximum(true_probability, 1e-300)), dtype=np.float64))
    objective = loss + 0.5 * l2 * float(np.sum(coefficients[:-1] ** 2, dtype=np.float64))
    residual = probabilities
    residual[np.arange(len(y)), y] -= 1.0
    weighted = residual * w[:, None]
    gradient = np.empty_like(coefficients)
    gradient[:-1] = x.T @ weighted + l2 * coefficients[:-1]
    gradient[-1] = weighted.sum(axis=0, dtype=np.float64)
    return objective, gradient


def fit_fista_head(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    *,
    strict_dimensions: bool = True,
) -> FistaResult:
    """Fit exactly 1,000 deterministic steps and report final convergence."""
    x, y, w = _validate_fit_arrays(features, labels, weights, strict_dimensions=strict_dimensions)
    standardized, standardizer = fit_weighted_standardizer(x, w)
    design = np.column_stack((standardized, np.ones(len(x), dtype=np.float64)))
    gram = design.T @ (w[:, None] * design)
    gram = (gram + gram.T) * 0.5
    largest_eigenvalue = float(np.linalg.eigvalsh(gram)[-1])
    lipschitz = 0.5 * largest_eigenvalue + L2
    if not np.isfinite(lipschitz) or lipschitz <= 0:
        raise R12ContractError("FISTA Lipschitz bound is invalid")
    B = np.zeros((standardized.shape[1] + 1, N_CLASSES), dtype=np.float64)
    Y = np.zeros_like(B)
    t = 1.0
    for _ in range(N_ITERATIONS):
        _objective, gradient = objective_and_gradient(standardized, y, w, Y)
        next_B = Y - gradient / lipschitz
        next_B[-1] -= next_B[-1].mean(dtype=np.float64)
        next_t = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        next_Y = next_B + ((t - 1.0) / next_t) * (next_B - B)
        B, Y, t = next_B, next_Y, next_t
    objective, gradient = objective_and_gradient(standardized, y, w, B)
    gradient_norm = float(np.linalg.norm(gradient.ravel(), ord=2))
    if not np.isfinite(objective) or not np.isfinite(gradient_norm) or not np.isfinite(B).all():
        raise R12ContractError("FISTA produced a non-finite final fit")
    return FistaResult(
        B=B,
        standardizer=standardizer,
        objective=objective,
        gradient_norm=gradient_norm,
        nonconverged=gradient_norm > GRADIENT_LIMIT,
        iterations=N_ITERATIONS,
        lipschitz=lipschitz,
    )


def fista_reference_parameter_count(input_dim: int = INPUT_DIM, classes: int = N_CLASSES) -> int:
    return (input_dim + 1) * classes
