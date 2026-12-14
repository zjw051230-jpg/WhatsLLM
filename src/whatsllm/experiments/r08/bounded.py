"""R08 N-track bounded style operators over the Row 08 uniform carrier.

All fitting geometry is computed from complete Official-train and P1 prompts.
P2 rows are accepted by the shared mixer only as readout-loss rows and never
enter carrier or scatter fitting.  Numeric artifacts are written through the
R08 path and hashing contracts; this module never serializes Python objects.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import pathlib
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from whatsllm.experiments.r08 import contracts, mixer


ARM_NAMES = {
    "08": "identity",
    "10": "whole_soft_nap",
    "11": "matched_rank_random",
    "12": "discriminative_bounded_dual",
}
_ARM_ALIASES = {
    **{key: key for key in ARM_NAMES},
    **{value: key for key, value in ARM_NAMES.items()},
}
MAX_RANK = 32
GAIN_CAP = 0.75
GAIN_EPS = 1e-6


def _arm_id(arm: str | int) -> str:
    key = str(arm)
    if key not in _ARM_ALIASES:
        raise ValueError(f"Unknown Track N arm: {arm!r}")
    return _ARM_ALIASES[key]


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (value + value.T)


def _row_role(value: Any) -> str:
    text = str(value).strip().casefold()
    if text in {"official", "official_train", "official-train", "dev"}:
        return "official"
    if text == "p1":
        return "p1"
    if text == "p2":
        return "p2"
    return text


def _indices(values: Sequence[int] | np.ndarray, *, name: str, n_rows: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer index array")
    array = array.astype(np.int64, copy=False)
    if np.any(array < 0) or np.any(array >= n_rows):
        raise ValueError(f"{name} contains an out-of-range row index")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} contains duplicate row indices")
    return array


def _label_index(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        index = int(value)
        if 0 <= index < contracts.NUM_CLASSES:
            return index
        raise ValueError(f"Canonical class index out of range: {value!r}")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Complete prompt contains a missing class")
    try:
        return contracts.LABEL_TO_IDX[str(value)]
    except KeyError as exc:
        raise ValueError(f"Unknown canonical class label: {value!r}") from exc


def _prompt_key(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Complete prompt contains a missing prompt key")
    return str(value)


def build_complete_prompt_tensor(
    carrier_vectors: np.ndarray,
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Build a class-ordered FP64 tensor from every declared Official/P1 prompt.

    The indices define the declared complete-prompt set.  Every such prompt is
    checked before any moments are computed: it must have exactly 18 rows and
    exactly one row for each canonical class.
    """
    vectors = np.asarray(carrier_vectors)
    if vectors.ndim != 2 or vectors.shape[1] != 1024:
        raise ValueError("carrier_vectors must have shape (N, 1024)")
    if vectors.dtype.hasobject or not np.issubdtype(vectors.dtype, np.number):
        raise ValueError("carrier_vectors must be numeric")
    vectors = vectors.astype(np.float64, copy=False)
    if not np.isfinite(vectors).all():
        raise ValueError("carrier_vectors contain NaN or Inf")
    y = np.asarray(labels, dtype=object)
    prompts = np.asarray(prompt_keys, dtype=object)
    pools = np.asarray(row_pools, dtype=object)
    n_rows = vectors.shape[0]
    if any(value.ndim != 1 or len(value) != n_rows for value in (y, prompts, pools)):
        raise ValueError("labels, prompt_keys, row_pools, and carrier_vectors must align")
    official = _indices(official_train_indices, name="official_train_indices", n_rows=n_rows)
    p1 = _indices(p1_indices, name="p1_indices", n_rows=n_rows)
    if set(official) & set(p1):
        raise ValueError("Official-train and P1 indices overlap")
    selected = np.concatenate((official, p1))
    if len(selected) == 0:
        raise ValueError("At least one complete Official-train or P1 prompt is required")
    for indices, expected in ((official, "official"), (p1, "p1")):
        bad = [int(row) for row in indices if _row_role(pools[row]) != expected]
        if bad:
            raise ValueError(f"{expected} indices contain rows from another pool: {bad[:5]}")

    grouped: dict[str, list[int]] = {}
    source_by_key: dict[str, str] = {}
    for row in selected:
        key = _prompt_key(prompts[row])
        role = _row_role(pools[row])
        previous = source_by_key.setdefault(key, role)
        if role != previous:
            raise ValueError(f"Prompt {key!r} mixes Official and P1 rows")
        grouped.setdefault(key, []).append(int(row))

    prompt_ids = tuple(sorted(grouped))
    prompt_sources: list[str] = []
    tensor = np.empty((len(prompt_ids), contracts.NUM_CLASSES, 1024), dtype=np.float64)
    for prompt_position, key in enumerate(prompt_ids):
        rows = grouped[key]
        if len(rows) != contracts.NUM_CLASSES:
            raise ValueError(
                f"Declared complete prompt {key!r} has {len(rows)} rows; expected exactly 18"
            )
        classes = [_label_index(y[row]) for row in rows]
        if len(set(classes)) != contracts.NUM_CLASSES:
            raise ValueError(f"Declared complete prompt {key!r} has duplicate classes")
        if set(classes) != set(range(contracts.NUM_CLASSES)):
            raise ValueError(f"Declared complete prompt {key!r} is missing a canonical class")
        for row, class_index in zip(rows, classes, strict=True):
            tensor[prompt_position, class_index] = vectors[row]
        prompt_sources.append(source_by_key[key])
    return tensor, prompt_ids, tuple(prompt_sources)


@dataclass(frozen=True)
class BoundedScatter:
    """FP64 prompt, between-class, within-class, and optional source moments."""

    mu: np.ndarray
    P: np.ndarray
    B: np.ndarray
    W: np.ndarray
    S: np.ndarray
    M: np.ndarray
    prompt_tensor: np.ndarray
    prompt_keys: tuple[str, ...]
    prompt_sources: tuple[str, ...]
    normalized_prompt_weights: np.ndarray
    eta_source: float

    @property
    def dimension(self) -> int:
        return int(self.mu.shape[0])


def _compute_scatter_moments(
    prompt_tensor: np.ndarray,
    prompt_sources: Sequence[str],
    *,
    eta_source: float,
    prompt_keys: Sequence[str] | None = None,
) -> BoundedScatter:
    values = np.asarray(prompt_tensor, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != contracts.NUM_CLASSES or values.shape[0] < 1:
        raise ValueError("prompt_tensor must have shape (n_prompts, 18, D)")
    if values.dtype.hasobject or not np.isfinite(values).all():
        raise ValueError("prompt_tensor must contain finite numeric values")
    sources = tuple(_row_role(value) for value in prompt_sources)
    if len(sources) != values.shape[0] or any(source not in {"official", "p1"} for source in sources):
        raise ValueError("prompt_sources must identify each prompt as Official or P1")
    if eta_source not in (0.0, 1.0):
        raise ValueError("eta_source is frozen to 0.0; 1.0 is available for synthetic preregistration")
    keys = tuple(str(value) for value in prompt_keys) if prompt_keys is not None else tuple(
        f"prompt-{index}" for index in range(values.shape[0])
    )
    if len(keys) != values.shape[0]:
        raise ValueError("prompt_keys length must match prompt_tensor")

    raw_weights = np.asarray([2.0 if source == "official" else 1.0 for source in sources], dtype=np.float64)
    weights = raw_weights / raw_weights.sum()
    prompt_means = values.mean(axis=1, dtype=np.float64)
    mu = np.einsum("p,pd->d", weights, prompt_means, optimize=False)
    residuals = values - prompt_means[:, None, :]
    delta = np.einsum("p,pcd->cd", weights, residuals, optimize=False)

    centered_prompt_means = prompt_means - mu
    weighted_prompt_means = centered_prompt_means * np.sqrt(weights)[:, None]
    P = weighted_prompt_means.T @ weighted_prompt_means
    B = (delta.T @ delta) / contracts.NUM_CLASSES
    centered_residuals = residuals - delta[None, :, :]
    weighted_residuals = centered_residuals * np.sqrt(weights / contracts.NUM_CLASSES)[:, None, None]
    W = weighted_residuals.reshape(-1, values.shape[2]).T @ weighted_residuals.reshape(
        -1, values.shape[2]
    )
    P, B, W = _symmetrize(P), _symmetrize(B), _symmetrize(W)

    S = np.zeros_like(P)
    if eta_source == 1.0:
        if "official" not in sources or "p1" not in sources:
            raise ValueError("eta_source=1.0 requires both Official and P1 complete prompts")
        official_mean = values[np.asarray(sources) == "official"].mean(axis=0, dtype=np.float64)
        p1_mean = values[np.asarray(sources) == "p1"].mean(axis=0, dtype=np.float64)
        differences = official_mean - p1_mean
        S = (differences.T @ differences) / contracts.NUM_CLASSES
        S = _symmetrize(S)
    M = _symmetrize(P + float(eta_source) * S)
    return BoundedScatter(
        mu=np.asarray(mu, dtype=np.float64),
        P=P,
        B=B,
        W=W,
        S=S,
        M=M,
        prompt_tensor=values.copy(),
        prompt_keys=keys,
        prompt_sources=sources,
        normalized_prompt_weights=weights,
        eta_source=float(eta_source),
    )


def fit_bounded_scatter(
    carrier_vectors: np.ndarray,
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    eta_source: float = 0.0,
) -> BoundedScatter:
    """Fit complete-prompt scatter moments from Official train and P1 rows only."""
    tensor, keys, sources = build_complete_prompt_tensor(
        carrier_vectors,
        labels,
        prompt_keys,
        row_pools,
        official_train_indices=official_train_indices,
        p1_indices=p1_indices,
    )
    return _compute_scatter_moments(tensor, sources, eta_source=eta_source, prompt_keys=keys)


def _positive_eigenspace(
    matrix: np.ndarray,
    *,
    max_rank: int,
    project_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return positive eigendirections above the frozen FP64 tolerance."""
    symmetric = _symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    lambda_max = max(float(eigenvalues[-1]) if len(eigenvalues) else 0.0, 0.0)
    tolerance = max(1e-12, 1e-10 * lambda_max)
    selected = np.flatnonzero(eigenvalues > tolerance)[::-1][: max(0, int(max_rank))]
    basis = eigenvectors[:, selected].copy()
    if project_out is not None and basis.shape[1]:
        basis -= project_out @ (project_out.T @ basis)
        basis, triangular = np.linalg.qr(basis, mode="reduced")
        signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
        basis *= signs[None, :]
        # QR can return a numerically empty column only for a degenerate input.
        keep = np.linalg.norm(basis, axis=0) > 1e-14
        basis = basis[:, keep]
        selected = selected[: basis.shape[1]]
    return basis.astype(np.float64, copy=False), eigenvalues[selected], tolerance


@dataclass(frozen=True)
class BoundedOperator:
    """One Track N operator and its exact FP64 construction state."""

    arm: str
    arm_name: str
    mu: np.ndarray
    A: np.ndarray
    Q: np.ndarray
    U: np.ndarray
    a: np.ndarray
    mechanism_active: bool
    rank: int
    head_seed: int
    tol_B: float
    tol_M: float
    p_values: np.ndarray
    w_values: np.ndarray
    scatter: BoundedScatter
    dual_channel: bool = False

    @property
    def dimension(self) -> int:
        return int(self.mu.shape[0])

    def apply_numpy(self, x: np.ndarray, *, dual_channel: bool | None = None) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if values.shape[-1] != self.dimension:
            raise ValueError(f"Expected input width {self.dimension}, got {values.shape[-1]}")
        if self.arm == "08" or self.rank == 0:
            return values
        h = values - self.mu
        use_dual = self.dual_channel if dual_channel is None else bool(dual_channel)
        if use_dual and self.arm == "12":
            style = (h @ self.Q) @ self.Q.T if self.Q.shape[1] else np.zeros_like(h)
            residual = h - style
            if self.rank:
                residual = residual - ((h @ self.U) * self.a) @ self.U.T
            return self.mu + style + residual
        return self.mu + h @ self.A.T


def _make_operator(
    scatter: BoundedScatter,
    arm: str,
    U: np.ndarray,
    gains: np.ndarray,
    *,
    Q: np.ndarray,
    mechanism_active: bool,
    head_seed: int,
    tol_B: float,
    tol_M: float,
    p_values: np.ndarray | None = None,
    w_values: np.ndarray | None = None,
    dual_channel: bool = False,
) -> BoundedOperator:
    dimension = scatter.dimension
    U = np.asarray(U, dtype=np.float64).reshape(dimension, -1)
    gains = np.asarray(gains, dtype=np.float64).reshape(-1)
    if U.shape[1] != len(gains):
        raise ValueError("Operator basis and gains have different ranks")
    if Q.shape[1] and np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord=2) > 1e-12:
        raise FloatingPointError("Between-class basis lost FP64 orthonormality")
    if U.shape[1] and np.linalg.norm(U.T @ U - np.eye(U.shape[1]), ord=2) > 1e-12:
        raise FloatingPointError("Nuisance basis lost FP64 orthonormality")
    if arm in {"11", "12"} and np.linalg.norm(Q.T @ U) > 1e-12:
        raise FloatingPointError("Attenuation basis is not orthogonal to the style basis")
    if np.any(gains < 0.0) or np.any(gains >= GAIN_CAP):
        raise FloatingPointError("Attenuation gains must lie in [0, 0.75)")
    A = np.eye(dimension, dtype=np.float64)
    if len(gains):
        A -= (U * gains[None, :]) @ U.T
    A = _symmetrize(A)
    if arm == "12" and Q.shape[1] and np.linalg.norm(A @ Q - Q, ord=2) > 1e-10:
        raise FloatingPointError("Dual operator failed to preserve the style basis")
    if not np.isfinite(A).all():
        raise FloatingPointError("Bounded operator contains NaN or Inf")
    return BoundedOperator(
        arm=arm,
        arm_name=ARM_NAMES[arm],
        mu=scatter.mu.copy(),
        A=A,
        Q=Q.copy(),
        U=U,
        a=gains,
        mechanism_active=bool(mechanism_active),
        rank=int(len(gains)),
        head_seed=int(head_seed),
        tol_B=float(tol_B),
        tol_M=float(tol_M),
        p_values=np.asarray([] if p_values is None else p_values, dtype=np.float64),
        w_values=np.asarray([] if w_values is None else w_values, dtype=np.float64),
        scatter=scatter,
        dual_channel=bool(dual_channel),
    )


def fit_bounded_operator(
    scatter: BoundedScatter,
    *,
    arm: str | int = "12",
    head_seed: int = 20261207,
    max_rank: int = MAX_RANK,
    target_rank: int | None = None,
    shared_gains: np.ndarray | None = None,
) -> BoundedOperator:
    """Fit one R08 N operator; use :func:`fit_track_n_operators` for controls."""
    arm_key = _arm_id(arm)
    dimension = scatter.dimension
    if scatter.B.shape != (dimension, dimension) or scatter.P.shape != (dimension, dimension):
        raise ValueError("Scatter matrix dimensions disagree")
    if max_rank < 0:
        raise ValueError("max_rank must be non-negative")
    Q, _q_values, tol_B = _positive_eigenspace(scatter.B, max_rank=17)
    identity = np.eye(dimension, dtype=np.float64)
    if arm_key == "08":
        return _make_operator(
            scatter, arm_key, np.empty((dimension, 0)), np.empty(0), Q=Q,
            mechanism_active=False, head_seed=head_seed, tol_B=tol_B, tol_M=1e-12,
        )
    if arm_key == "12":
        J = Q @ Q.T
        R = identity - J
        RMR = _symmetrize(R @ scatter.M @ R)
        eigvals, eigvecs = np.linalg.eigh(RMR)
        lambda_max = max(float(eigvals[-1]) if len(eigvals) else 0.0, 0.0)
        tol_M = max(1e-12, 1e-10 * lambda_max)
        chosen = np.flatnonzero(eigvals > tol_M)[::-1][: min(int(max_rank), max(dimension - Q.shape[1], 0))]
        U = eigvecs[:, chosen].copy()
        if U.shape[1]:
            U -= Q @ (Q.T @ U)
            U, triangular = np.linalg.qr(U, mode="reduced")
            signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
            U *= signs[None, :]
            keep = np.linalg.norm(U, axis=0) > 1e-14
            U = U[:, keep]
        p_values = np.maximum(0.0, np.einsum("di,de,ei->i", U, scatter.M, U, optimize=False))
        w_values = np.maximum(0.0, np.einsum("di,de,ei->i", U, scatter.W, U, optimize=False))
        gains = GAIN_CAP * p_values / (p_values + w_values + GAIN_EPS)
        if shared_gains is not None:
            gains = np.asarray(shared_gains, dtype=np.float64)[: U.shape[1]].copy()
        return _make_operator(
            scatter, arm_key, U, gains, Q=Q, mechanism_active=bool(len(gains)),
            head_seed=head_seed, tol_B=tol_B, tol_M=tol_M,
            p_values=p_values, w_values=w_values, dual_channel=True,
        )
    if arm_key == "10":
        if target_rank is None:
            target_rank = fit_bounded_operator(
                scatter, arm="12", head_seed=head_seed, max_rank=max_rank
            ).rank
        if int(target_rank) < 0:
            raise ValueError("target_rank must be non-negative")
        rank_cap = min(int(max_rank), int(target_rank))
        U, _positive_values, tol_M = _positive_eigenspace(scatter.P, max_rank=rank_cap)
        p_values = np.maximum(0.0, np.einsum("di,de,ei->i", U, scatter.P, U, optimize=False))
        within = scatter.W + scatter.B
        w_values = np.maximum(0.0, np.einsum("di,de,ei->i", U, within, U, optimize=False))
        gains = GAIN_CAP * p_values / (p_values + w_values + GAIN_EPS)
        return _make_operator(
            scatter, arm_key, U, gains, Q=Q, mechanism_active=bool(len(gains)),
            head_seed=head_seed, tol_B=tol_B, tol_M=tol_M,
            p_values=p_values, w_values=w_values,
        )
    if shared_gains is None:
        raise ValueError("Arm 11 requires the exact ordered gains fitted by Arm 12")
    gains = np.asarray(shared_gains, dtype=np.float64)
    rank = min(len(gains), int(max_rank), max(dimension - Q.shape[1], 0))
    gains = gains[:rank].copy()
    if rank == 0:
        return _make_operator(
            scatter, arm_key, np.empty((dimension, 0)), np.empty(0), Q=Q,
            mechanism_active=False, head_seed=head_seed, tol_B=tol_B, tol_M=1e-12,
        )
    generator = np.random.Generator(np.random.PCG64(int(head_seed)))
    gaussian = generator.standard_normal((dimension, rank), dtype=np.float64)
    J = Q @ Q.T
    R = identity - J
    projected = R @ gaussian
    U, triangular = np.linalg.qr(projected, mode="reduced")
    diagonal = np.diag(triangular)
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    U *= signs[None, :]
    return _make_operator(
        scatter, arm_key, U, gains, Q=Q, mechanism_active=True,
        head_seed=head_seed, tol_B=tol_B, tol_M=1e-12,
        p_values=np.asarray([]), w_values=np.asarray([]),
    )


def fit_track_n_operators(
    scatter: BoundedScatter,
    *,
    head_seed: int = 20261207,
    max_rank: int = MAX_RANK,
) -> dict[str, BoundedOperator]:
    """Fit the four matched N arms with shared scatter, rank, and gain contract."""
    dual = fit_bounded_operator(scatter, arm="12", head_seed=head_seed, max_rank=max_rank)
    if not dual.mechanism_active:
        identity = fit_bounded_operator(scatter, arm="08", head_seed=head_seed, max_rank=max_rank)
        inactive: dict[str, BoundedOperator] = {"08": identity}
        for arm in ("10", "11", "12"):
            inactive[arm] = _make_operator(
                scatter, arm, np.empty((scatter.dimension, 0)), np.empty(0),
                Q=dual.Q, mechanism_active=False, head_seed=head_seed,
                tol_B=dual.tol_B, tol_M=dual.tol_M, dual_channel=(arm == "12"),
            )
        return inactive
    whole = fit_bounded_operator(
        scatter,
        arm="10",
        head_seed=head_seed,
        max_rank=max_rank,
        target_rank=dual.rank,
    )
    random = fit_bounded_operator(
        scatter, arm="11", head_seed=head_seed, max_rank=max_rank, shared_gains=dual.a
    )
    return {"08": fit_bounded_operator(scatter, arm="08", head_seed=head_seed, max_rank=max_rank),
            "10": whole, "11": random, "12": dual}


class BoundedLinearOperatorTorch(nn.Module):
    """Device-aware FP32 affine application of a fitted bounded operator."""

    def __init__(self, operator: BoundedOperator) -> None:
        super().__init__()
        if not isinstance(operator, BoundedOperator):
            raise TypeError("operator must be a BoundedOperator")
        self.arm = operator.arm
        self.dual_channel = operator.dual_channel and operator.arm == "12"
        self.rank = operator.rank
        self.register_buffer("mu", torch.as_tensor(operator.mu.copy(), dtype=torch.float32))
        self.register_buffer("A", torch.as_tensor(operator.A.copy(), dtype=torch.float32))
        self.register_buffer("Q", torch.as_tensor(operator.Q.copy(), dtype=torch.float32))
        self.register_buffer("U", torch.as_tensor(operator.U.copy(), dtype=torch.float32))
        self.register_buffer("a", torch.as_tensor(operator.a.copy(), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.mu.numel():
            raise ValueError(f"operator input must have shape (B, {self.mu.numel()})")
        if self.arm == "08" or self.rank == 0:
            return x
        mu = self.mu.to(device=x.device, dtype=x.dtype)
        h = x - mu
        if self.dual_channel:
            Q = self.Q.to(device=x.device, dtype=x.dtype)
            U = self.U.to(device=x.device, dtype=x.dtype)
            gains = self.a.to(device=x.device, dtype=x.dtype)
            style = (h @ Q) @ Q.T if Q.shape[1] else torch.zeros_like(h)
            residual = h - style
            if U.shape[1]:
                residual = residual - ((h @ U) * gains) @ U.T
            return mu + style + residual
        A = self.A.to(device=x.device, dtype=x.dtype)
        return mu + h @ A.T

    def apply_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the direct ``mu + A (x-mu)`` reference path."""
        if x.ndim != 2 or x.shape[1] != self.mu.numel():
            raise ValueError(f"operator input must have shape (B, {self.mu.numel()})")
        if self.arm == "08" or self.rank == 0:
            return x
        # Use FP64 accumulation for the parity reference.  The production
        # operator still returns the input dtype; this avoids treating the
        # summation error of a dense 1024-way FP32 matmul as a dual-channel
        # mismatch.
        work_dtype = torch.float64 if x.dtype == torch.float32 else x.dtype
        mu = self.mu.to(device=x.device, dtype=work_dtype)
        A = self.A.to(device=x.device, dtype=work_dtype)
        reference = mu + (x.to(dtype=work_dtype) - mu) @ A.T
        return reference.to(dtype=x.dtype)

    def verify_parity(self, x: torch.Tensor, *, atol: float | None = None) -> float:
        """Return max dual/direct difference and fail when it exceeds tolerance."""
        if self.arm != "12" or not self.dual_channel:
            return 0.0
        tolerance = (1e-6 if x.dtype == torch.float32 else 1e-12) if atol is None else float(atol)
        difference = float(torch.max(torch.abs(self.forward(x) - self.apply_matrix(x))).detach().cpu())
        if difference > tolerance:
            raise AssertionError(f"Dual-channel and matrix operator differ by {difference} > {tolerance}")
        return difference


def compute_heldout_geometry_ratios(
    operator: BoundedOperator | np.ndarray,
    eval_prompt_carriers: np.ndarray,
) -> dict[str, Any]:
    """Report pre-readout held-out prompt and between-class trace ratios."""
    values = np.asarray(eval_prompt_carriers, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != contracts.NUM_CLASSES or values.shape[0] < 1:
        raise ValueError("eval_prompt_carriers must have shape (n_eval_prompts, 18, D)")
    if not np.isfinite(values).all():
        raise ValueError("eval_prompt_carriers contain NaN or Inf")
    A = operator.A if isinstance(operator, BoundedOperator) else np.asarray(operator, dtype=np.float64)
    dimension = values.shape[2]
    if A.shape != (dimension, dimension):
        raise ValueError("Operator and held-out carrier dimensions disagree")
    prompt_means = values.mean(axis=1, dtype=np.float64)
    mu = prompt_means.mean(axis=0, dtype=np.float64)
    residuals = values - prompt_means[:, None, :]
    delta = residuals.mean(axis=0, dtype=np.float64)
    centered_means = prompt_means - mu
    P_test = _symmetrize((centered_means.T @ centered_means) / len(values))
    B_test = _symmetrize((delta.T @ delta) / contracts.NUM_CLASSES)

    def ratio(matrix: np.ndarray) -> float | str:
        denominator = float(np.trace(matrix))
        if denominator <= 1e-15:
            return "UNAVAILABLE"
        transformed_trace = float(np.trace(A @ matrix @ A))
        return transformed_trace / denominator

    prompt_ratio = ratio(P_test)
    between_ratio = ratio(B_test)
    return {
        "prompt_trace_ratio": prompt_ratio,
        "between_class_trace_ratio": between_ratio,
        "prompt_trace_reduction_pct": (
            "UNAVAILABLE" if isinstance(prompt_ratio, str) else (1.0 - prompt_ratio) * 100.0
        ),
        "between_class_retention_pct": (
            "UNAVAILABLE" if isinstance(between_ratio, str) else between_ratio * 100.0
        ),
        "prompt_trace_test": float(np.trace(P_test)),
        "between_class_trace_test": float(np.trace(B_test)),
        "evaluation_only": True,
    }


def _carrier_fit_sha256(carrier: mixer.MixerCarrier) -> str:
    digest = hashlib.sha256()
    digest.update(carrier.representation.encode("utf-8"))
    digest.update(np.asarray(carrier.fit_row_indices, dtype=np.int64).tobytes())
    digest.update(np.asarray([carrier.prep_seed], dtype=np.int64).tobytes())
    for name in carrier.backbones:
        fit = carrier.per_backbone[name]
        digest.update(name.encode("utf-8"))
        arrays = [fit.scaler.mean_, fit.scaler.scale_, fit.pca.mean_, fit.pca.components_]
        for key in sorted(fit.diff_scalers):
            arrays.extend((fit.diff_scalers[key].mean_, fit.diff_scalers[key].scale_))
        for array in arrays:
            value = np.ascontiguousarray(array, dtype=np.float64)
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(value.tobytes())
    return digest.hexdigest()


def _mask_stream_sha256(
    n_train: int,
    backbones: Sequence[str],
    *,
    epochs: int,
    head_seed: int,
    mask_seed: int,
    batch_size: int = mixer.BATCH_SIZE,
) -> str:
    """Mirror mixer split RNG consumption to fingerprint its mask stream."""
    digest = hashlib.sha256()
    rng_batches = np.random.default_rng(int(head_seed))
    rng_masks = np.random.default_rng(int(mask_seed))
    n_atoms = len(mixer.atom_labels("all_depths_diffs"))
    for _ in range(int(epochs)):
        permutation = rng_batches.permutation(n_train)
        batches = [permutation[start : start + batch_size] for start in range(0, n_train, batch_size)]
        batches = [batch for batch in batches if len(batch) >= 32]
        for batch in batches:
            masks = mixer.sample_atom_masks(
                len(batch), backbones, n_atoms, mixer.ATOM_DROPOUT, rng=rng_masks
            )
            for name in backbones:
                digest.update(name.encode("utf-8"))
                digest.update(np.ascontiguousarray(masks[name], dtype=np.float32).tobytes())
    return digest.hexdigest()


@dataclass
class _BoundedSplitSetup:
    scatter: BoundedScatter
    operators: dict[str, BoundedOperator]
    carrier: mixer.MixerCarrier
    carrier_sha256: str
    fit_carrier: np.ndarray
    evaluation_carrier: np.ndarray
    geometry: dict[str, Any]
    fit_indices: np.ndarray
    validation_indices: np.ndarray
    prep_seed: int
    head_seed: int
    mask_seed: int


def _prepare_bounded_split(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    prep_seed: int,
    head_seed: int,
    mask_seed: int,
    eta_source: float,
    backbones: Sequence[str] | None,
    contention_monitor: Any | None,
    stop_check: Callable[..., Any] | None,
) -> _BoundedSplitSetup:
    _check_fit_boundary(contention_monitor, stop_check, "bounded_setup:start")
    if not raw_by_backbone:
        raise ValueError("raw_by_backbone must be non-empty")
    first_name = tuple(backbones)[0] if backbones is not None else next(iter(raw_by_backbone))
    raw_first = raw_by_backbone[first_name]
    n_rows = next(iter(raw_first.values())).shape[0] if isinstance(raw_first, Mapping) else np.asarray(raw_first).shape[0]
    official = _indices(official_train_indices, name="official_train_indices", n_rows=n_rows)
    p1 = _indices(p1_indices, name="p1_indices", n_rows=n_rows)
    p2 = _indices(p2_indices, name="p2_indices", n_rows=n_rows)
    excluded = _indices(excluded_fold_indices, name="excluded_fold_indices", n_rows=n_rows)
    val = _indices(validation_indices, name="validation_indices", n_rows=n_rows)
    pools = np.asarray(row_pools, dtype=object)
    y = np.asarray(labels, dtype=object)
    prompt_values = np.asarray(prompt_keys, dtype=object)
    if any(value.ndim != 1 or len(value) != n_rows for value in (pools, y, prompt_values)):
        raise ValueError("labels, prompt_keys, and row_pools must align with feature rows")
    fit_rows = np.concatenate((official, p1))
    # Validate the declared scatter prompts before any data-dependent fitting.
    _validate_vectors = np.zeros((n_rows, 1024), dtype=np.float64)
    # The placeholder contains no feature information; this pass validates only
    # prompt completeness. Actual carrier vectors are checked again after fit.
    build_complete_prompt_tensor(
        _validate_vectors, y, prompt_values, pools,
        official_train_indices=official, p1_indices=p1,
    )
    _check_fit_boundary(contention_monitor, stop_check, "carrier_fit:start")
    carrier = mixer.fit_mixer_carrier(
        raw_by_backbone,
        official,
        p1,
        p2_indices=p2,
        excluded_fold_indices=excluded,
        row_pools=pools,
        backbones=backbones,
        representation="all_depths_diffs",
        prep_seed=int(prep_seed),
    )
    _check_fit_boundary(contention_monitor, stop_check, "carrier_fit:complete")
    fit_atoms = mixer.transform_mixer_atoms(carrier, raw_by_backbone, fit_rows)
    fit_carrier = mixer.compose_uniform_carrier(fit_atoms).astype(np.float64)
    local_pools = pools[fit_rows]
    local_official = np.flatnonzero(np.asarray([_row_role(value) == "official" for value in local_pools]))
    local_p1 = np.flatnonzero(np.asarray([_row_role(value) == "p1" for value in local_pools]))
    _check_fit_boundary(contention_monitor, stop_check, "bounded_scatter_fit:start")
    scatter = fit_bounded_scatter(
        fit_carrier,
        y[fit_rows],
        prompt_values[fit_rows],
        local_pools,
        official_train_indices=local_official,
        p1_indices=local_p1,
        eta_source=eta_source,
    )
    validation_atoms = mixer.transform_mixer_atoms(carrier, raw_by_backbone, val)
    evaluation_carrier = mixer.compose_uniform_carrier(validation_atoms).astype(np.float64)
    evaluation_tensor, _eval_keys, eval_sources = build_complete_prompt_tensor(
        evaluation_carrier,
        y[val],
        prompt_values[val],
        pools[val],
        official_train_indices=np.arange(len(val), dtype=np.int64),
        p1_indices=np.empty(0, dtype=np.int64),
    )
    if any(source != "official" for source in eval_sources):
        raise ValueError("Held-out geometry evaluation permits Official prompts only")
    operators = fit_track_n_operators(scatter, head_seed=head_seed)
    _check_fit_boundary(contention_monitor, stop_check, "bounded_operator_fit:complete")
    geometry = {
        arm: compute_heldout_geometry_ratios(operator, evaluation_tensor)
        for arm, operator in operators.items()
    }
    return _BoundedSplitSetup(
        scatter=scatter,
        operators=operators,
        carrier=carrier,
        carrier_sha256=_carrier_fit_sha256(carrier),
        fit_carrier=fit_carrier,
        evaluation_carrier=evaluation_carrier,
        geometry=geometry,
        fit_indices=fit_rows,
        validation_indices=val,
        prep_seed=int(prep_seed),
        head_seed=int(head_seed),
        mask_seed=int(mask_seed),
    )


def _persist_bounded_artifacts(
    result: Mapping[str, Any],
    artifact_dir: str | pathlib.Path,
    *,
    project_root: str | pathlib.Path,
) -> dict[str, str]:
    output_dir = _ensure_bounded_artifact_dir(artifact_dir, project_root=project_root)
    fold = result["fold_report"].get("fold")
    stem = f"bounded_{result['arm']}_fold{fold if fold is not None else 'split'}"
    operator: BoundedOperator = result["operator"]
    arrays = {
        "mu": operator.mu,
        "A": operator.A,
        "Q": operator.Q,
        "U": operator.U,
        "a": operator.a,
        "P": operator.scatter.P,
        "B": operator.scatter.B,
        "W": operator.scatter.W,
        "S": operator.scatter.S,
        "M": operator.scatter.M,
        "p_values": operator.p_values,
        "w_values": operator.w_values,
        "fit_indices": np.asarray(result["fit_indices"], dtype=np.int64),
        "validation_indices": np.asarray(result["validation_indices"], dtype=np.int64),
        "logits": np.asarray(result["logits"], dtype=np.float32),
        "probabilities": np.asarray(result["probabilities"], dtype=np.float64),
        "validation_labels": np.asarray(result["validation_labels"], dtype=np.int64),
    }
    npz_path = output_dir / f"{stem}_fit.npz"
    json_path = output_dir / f"{stem}_diagnostics.json"
    npz_sha = contracts.write_atomic_npz(npz_path, arrays, "r08_fit_npz", project_root=project_root)
    report = {
        "schema_version": "ntl_r08_bounded_fit_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "arm": result["arm"],
        "arm_name": result["arm_name"],
        "operator_rank": operator.rank,
        "mechanism_active": operator.mechanism_active,
        "head_seed": operator.head_seed,
        "carrier_fit_sha256": result["carrier_fit_sha256"],
        "mask_stream_sha256": result["mask_stream_sha256"],
        "geometry": result["geometry"],
        "fold_report": result["fold_report"],
        "sha256": {npz_path.name: npz_sha},
    }
    json_sha = contracts.write_atomic_json(json_path, report, "r08_report_json", project_root=project_root)
    return {npz_path.name: npz_sha, json_path.name: json_sha}


def _run_prepared_arm(
    setup: _BoundedSplitSetup,
    arm: str,
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    backbones: Sequence[str] | None,
    epochs: int,
    device: str | torch.device,
    fold: int | None,
    contention_monitor: Any | None,
    stop_check: Callable[..., Any] | None,
) -> dict[str, Any]:
    operator = setup.operators[arm]
    torch_operator = BoundedLinearOperatorTorch(operator).to(device)
    with torch.no_grad():
        probe = torch.as_tensor(setup.evaluation_carrier[: min(2, len(setup.evaluation_carrier))], dtype=torch.float32, device=device)
        torch_operator.verify_parity(probe)
    _check_fit_boundary(contention_monitor, stop_check, f"arm_{arm}_fit:start")
    mixer_kwargs = {
        "official_train_indices": official_train_indices,
        "p1_indices": p1_indices,
        "p2_indices": p2_indices,
        "validation_indices": validation_indices,
        "excluded_fold_indices": excluded_fold_indices,
        "row_pools": row_pools,
        "backbones": backbones,
        "representation": "all_depths_diffs",
        "gate_mode": "uniform",
        "prep_seed": setup.prep_seed,
        "head_seed": setup.head_seed,
        "mask_seed": setup.mask_seed,
        "epochs": epochs,
        "device": device,
        "operator_fn": torch_operator,
        "fold": fold,
    }
    mixer_kwargs.update(_mixer_guard_kwargs(contention_monitor, stop_check))
    result = mixer.fit_predict_mixer_split(
        raw_by_backbone,
        labels,
        prompt_keys,
        source_groups,
        **mixer_kwargs,
    )
    _check_fit_boundary(contention_monitor, stop_check, f"arm_{arm}_fit:complete")
    fitted_carrier = result["carrier"]
    carrier_sha = _carrier_fit_sha256(fitted_carrier)
    if carrier_sha != setup.carrier_sha256:
        raise AssertionError("Track N arm did not reproduce the shared Row 08 carrier bitwise")
    if not np.array_equal(result["carrier"].fit_row_indices, setup.carrier.fit_row_indices):
        raise AssertionError("Track N arm carrier fit rows differ from the shared fit")
    if result["fold_report"]["mask_seed"] != setup.mask_seed:
        raise AssertionError("Track N arm did not use the shared atom mask seed")
    train_carrier = mixer.compose_uniform_carrier(result["atoms_train"])
    validation_carrier = mixer.compose_uniform_carrier(result["atoms_validation"])
    fit_count = len(official_train_indices) + len(p1_indices)
    if not np.array_equal(train_carrier[:fit_count], setup.fit_carrier.astype(np.float32)):
        raise AssertionError("Track N arm changed the shared no-dropout Official/P1 carrier")
    if not np.array_equal(validation_carrier, setup.evaluation_carrier.astype(np.float32)):
        raise AssertionError("Track N arm changed the shared no-dropout evaluation carrier")
    carrier_output_digest = hashlib.sha256(
        np.ascontiguousarray(train_carrier[:fit_count]).tobytes()
        + np.ascontiguousarray(validation_carrier).tobytes()
    ).hexdigest()
    mask_sha = _mask_stream_sha256(
        len(np.concatenate((official_train_indices, p1_indices, p2_indices))),
        tuple(result["fold_report"]["backbones"]),
        epochs=epochs,
        head_seed=setup.head_seed,
        mask_seed=setup.mask_seed,
    )
    model = result["model"]
    model.eval()
    validation_atoms = {
        name: torch.as_tensor(value, device=device, dtype=torch.float32)
        for name, value in result["atoms_validation"].atoms_by_backbone.items()
    }
    with torch.inference_mode():
        single_logits, _single_embedding, single_carrier = model(
            {name: value[:1] for name, value in validation_atoms.items()},
            operator_fn=torch_operator,
            return_carrier=True,
        )
    single_passage_diff = float(
        np.max(np.abs(result["logits"][0].astype(np.float64) - single_logits[0].cpu().numpy().astype(np.float64)))
    )
    if single_passage_diff > 1e-6:
        raise AssertionError(f"Single-passage inference differs by {single_passage_diff} > 1e-6")
    validation_carrier = mixer.compose_uniform_carrier(result["atoms_validation"])
    expected_operator_carrier = torch_operator(
        torch.as_tensor(validation_carrier[:1], device=device, dtype=torch.float32)
    )
    operator_carrier_diff = float(
        torch.max(torch.abs(single_carrier - expected_operator_carrier)).detach().cpu()
    )
    if operator_carrier_diff > 1e-6:
        raise AssertionError(f"Single-passage operator differs from the shared carrier by {operator_carrier_diff}")
    result.update(
        {
            "arm": arm,
            "arm_name": ARM_NAMES[arm],
            "operator": operator,
            "operator_fn": torch_operator,
            "scatter": setup.scatter,
            "geometry": setup.geometry[arm],
            "geometry_by_arm": setup.geometry,
            "fit_indices": np.concatenate((np.asarray(official_train_indices), np.asarray(p1_indices))),
            "carrier_fit_sha256": carrier_sha,
            "carrier_output_sha256": carrier_output_digest,
            "mask_stream_sha256": mask_sha,
            "single_passage_max_abs_diff": single_passage_diff,
        }
    )
    report = dict(result["fold_report"])
    report.update(
        {
            "n_arm": arm,
            "n_arm_name": ARM_NAMES[arm],
            "mechanism_active": operator.mechanism_active,
            "operator_rank": operator.rank,
            "carrier_fit_sha256": carrier_sha,
            "carrier_output_sha256": carrier_output_digest,
            "mask_stream_sha256": mask_sha,
            "geometry": setup.geometry[arm],
            "dual_channel_torch_parity_max_abs": (
                torch_operator.verify_parity(probe) if operator.dual_channel else 0.0
            ),
            "single_passage_inference_parity_max_abs": single_passage_diff,
        }
    )
    result["fold_report"] = report
    return result


def _resolve_seeds(
    *,
    seed: int,
    fold: int | None,
    pair_code: int | None,
    prep_seed: int | None,
    head_seed: int | None,
    mask_seed: int | None,
) -> tuple[int, int, int]:
    code = int(pair_code if pair_code is not None else (fold if fold is not None else 0))
    resolved_prep = int(seed + code) if prep_seed is None else int(prep_seed)
    resolved_head = int(seed + 10 * code) if head_seed is None else int(head_seed)
    resolved_mask = resolved_head if mask_seed is None else int(mask_seed)
    return resolved_prep, resolved_head, resolved_mask


def _check_fit_boundary(
    contention_monitor: Any | None,
    stop_check: Callable[..., Any] | None,
    boundary: str,
) -> None:
    """Run optional device-contention and budget-stop hooks at a fit boundary."""
    if contention_monitor is not None:
        check = getattr(contention_monitor, "fit_boundary", None)
        if not callable(check):
            check = getattr(contention_monitor, "check", None)
        if not callable(check):
            raise TypeError("contention_monitor must provide fit_boundary() or check()")
        check()
    if stop_check is None:
        return
    if not callable(stop_check):
        raise TypeError("stop_check must be callable")
    try:
        parameters = inspect.signature(stop_check).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "boundary" in parameters:
        outcome = stop_check(boundary=boundary)
    elif any(
        parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default is parameter.empty
        for parameter in parameters.values()
    ):
        outcome = stop_check(boundary)
    else:
        outcome = stop_check()
    if isinstance(outcome, Mapping):
        should_stop = bool(outcome.get("stop", outcome.get("should_stop", False)))
    else:
        should_stop = isinstance(outcome, (bool, np.bool_)) and bool(outcome)
    if should_stop:
        raise InterruptedError(f"stop_check requested a stop at {boundary}")


def _mixer_guard_kwargs(
    contention_monitor: Any | None,
    stop_check: Callable[..., Any] | None,
) -> dict[str, Any]:
    """Forward guard hooks only when the installed mixer API accepts them."""
    try:
        parameters = inspect.signature(mixer.fit_predict_mixer_split).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_kwargs = any(
        parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    kwargs: dict[str, Any] = {}
    if contention_monitor is not None and (
        "contention_monitor" in parameters or accepts_kwargs
    ):
        kwargs["contention_monitor"] = contention_monitor
    if stop_check is not None and ("stop_check" in parameters or accepts_kwargs):
        kwargs["stop_check"] = stop_check
    return kwargs


def _ensure_bounded_artifact_dir(
    artifact_dir: str | pathlib.Path,
    *,
    project_root: str | pathlib.Path,
) -> pathlib.Path:
    """Safely create an artifact leaf below the contract's R08 run root."""
    raw_value = os.fspath(artifact_dir)
    if contracts._raw_contains_traversal(raw_value):
        raise ValueError(f"Path traversal is forbidden: {artifact_dir}")
    root = pathlib.Path(project_root).expanduser().resolve(strict=True)
    raw_path = pathlib.Path(artifact_dir).expanduser()
    candidate = pathlib.Path(os.path.abspath(raw_path if raw_path.is_absolute() else root / raw_path))
    allowed_root = root / "runs" / "NTL-R08"
    try:
        relative = candidate.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(f"Bounded artifacts must be inside {allowed_root}") from exc
    if contracts._is_forbidden_path(candidate, raw_value):
        raise ValueError(f"Protected artifact path is forbidden: {artifact_dir}")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    current_fd: int | None = None
    try:
        current_fd = os.open(root, flags)
        # The contract root itself must pre-exist; only descendants are created.
        for component in allowed_root.relative_to(root).parts:
            next_fd = os.open(component, flags, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        for component in relative.parts:
            if component in {"", ".", ".."}:
                raise ValueError(f"Invalid bounded artifact directory component: {component!r}")
            try:
                next_fd = os.open(component, flags, dir_fd=current_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(component, mode=0o755, dir_fd=current_fd)
                except FileExistsError:
                    pass
                next_fd = os.open(component, flags, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
    except OSError as exc:
        raise ValueError(f"Unsafe or unavailable bounded artifact directory: {candidate}") from exc
    finally:
        if current_fd is not None:
            os.close(current_fd)

    # Reuse the artifact contract for full role, suffix, traversal, and
    # no-symlink checks before either atomic writer is called.
    contracts._validate_artifact_path(
        candidate / ".bounded_path_validation.npz",
        "r08_fit_npz",
        project_root=root,
        require_exists=False,
    )
    contracts._validate_artifact_path(
        candidate / ".bounded_path_validation.json",
        "r08_report_json",
        project_root=root,
        require_exists=False,
    )
    return candidate


def fit_predict_bounded_split(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    arm: str | int = "12",
    backbones: Sequence[str] | None = None,
    seed: int = 20261207,
    fold: int | None = None,
    pair_code: int | None = None,
    prep_seed: int | None = None,
    head_seed: int | None = None,
    mask_seed: int | None = None,
    eta_source: float = 0.0,
    epochs: int = 45,
    device: str | torch.device = "cpu",
    artifact_dir: str | pathlib.Path | None = None,
    project_root: str | pathlib.Path = ".",
    contention_monitor: Any | None = None,
    stop_check: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fit one Track N arm through the shared Row 08 uniform mixer runner.

    Outer-fold seeds resolve to ``s+k`` and ``s+10k``.  Inner-fold seeds
    resolve to ``s+b`` and ``s+10b`` by passing ``pair_code=b``.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")
    arm_key = _arm_id(arm)
    resolved_prep, resolved_head, resolved_mask = _resolve_seeds(
        seed=seed, fold=fold, pair_code=pair_code, prep_seed=prep_seed,
        head_seed=head_seed, mask_seed=mask_seed,
    )
    setup = _prepare_bounded_split(
        raw_by_backbone, labels, prompt_keys,
        official_train_indices=official_train_indices, p1_indices=p1_indices,
        p2_indices=p2_indices, validation_indices=validation_indices,
        excluded_fold_indices=excluded_fold_indices, row_pools=row_pools,
        prep_seed=resolved_prep, head_seed=resolved_head, mask_seed=resolved_mask,
        eta_source=eta_source, backbones=backbones,
        contention_monitor=contention_monitor, stop_check=stop_check,
    )
    result = _run_prepared_arm(
        setup, arm_key, raw_by_backbone, labels, prompt_keys, source_groups,
        official_train_indices=official_train_indices, p1_indices=p1_indices,
        p2_indices=p2_indices, validation_indices=validation_indices,
        excluded_fold_indices=excluded_fold_indices, row_pools=row_pools,
        backbones=backbones, epochs=epochs, device=device, fold=fold,
        contention_monitor=contention_monitor, stop_check=stop_check,
    )
    result["fold_report"].update({"prep_seed": resolved_prep, "head_seed": resolved_head, "mask_seed": resolved_mask})
    if artifact_dir is not None:
        _check_fit_boundary(contention_monitor, stop_check, "artifact_persist:start")
        result["artifact_sha256"] = _persist_bounded_artifacts(
            result, artifact_dir, project_root=project_root
        )
    return result


def run_track_n_matrix(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    backbones: Sequence[str] | None = None,
    arms: Sequence[str | int] = ("08", "10", "11", "12"),
    seed: int = 20261207,
    fold: int | None = None,
    pair_code: int | None = None,
    prep_seed: int | None = None,
    head_seed: int | None = None,
    mask_seed: int | None = None,
    eta_source: float = 0.0,
    epochs: int = 45,
    device: str | torch.device = "cpu",
    artifact_dir: str | pathlib.Path | None = None,
    project_root: str | pathlib.Path = ".",
    contention_monitor: Any | None = None,
    stop_check: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run matched N arms with one scatter fit, carrier, seed, and mask stream."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    normalized_arms = tuple(_arm_id(value) for value in arms)
    if not normalized_arms or len(set(normalized_arms)) != len(normalized_arms):
        raise ValueError("arms must be non-empty and unique")
    resolved_prep, resolved_head, resolved_mask = _resolve_seeds(
        seed=seed, fold=fold, pair_code=pair_code, prep_seed=prep_seed,
        head_seed=head_seed, mask_seed=mask_seed,
    )
    setup = _prepare_bounded_split(
        raw_by_backbone, labels, prompt_keys,
        official_train_indices=official_train_indices, p1_indices=p1_indices,
        p2_indices=p2_indices, validation_indices=validation_indices,
        excluded_fold_indices=excluded_fold_indices, row_pools=row_pools,
        prep_seed=resolved_prep, head_seed=resolved_head, mask_seed=resolved_mask,
        eta_source=eta_source, backbones=backbones,
        contention_monitor=contention_monitor, stop_check=stop_check,
    )
    results: dict[str, Any] = {}
    for arm in normalized_arms:
        result = _run_prepared_arm(
            setup, arm, raw_by_backbone, labels, prompt_keys, source_groups,
            official_train_indices=official_train_indices, p1_indices=p1_indices,
            p2_indices=p2_indices, validation_indices=validation_indices,
            excluded_fold_indices=excluded_fold_indices, row_pools=row_pools,
            backbones=backbones, epochs=epochs, device=device, fold=fold,
            contention_monitor=contention_monitor, stop_check=stop_check,
        )
        result["fold_report"].update(
            {"prep_seed": resolved_prep, "head_seed": resolved_head, "mask_seed": resolved_mask}
        )
        if artifact_dir is not None:
            _check_fit_boundary(contention_monitor, stop_check, f"arm_{arm}_artifact_persist:start")
            result["artifact_sha256"] = _persist_bounded_artifacts(
                result, artifact_dir, project_root=project_root
            )
        results[arm] = result
    carrier_hashes = {result["carrier_fit_sha256"] for result in results.values()}
    carrier_output_hashes = {result["carrier_output_sha256"] for result in results.values()}
    mask_hashes = {result["mask_stream_sha256"] for result in results.values()}
    if len(carrier_hashes) != 1 or len(carrier_output_hashes) != 1 or len(mask_hashes) != 1:
        raise AssertionError("N arms failed to share the exact carrier or atom-mask stream")
    return {
        "arms": results,
        "scatter": setup.scatter,
        "operators": {arm: setup.operators[arm] for arm in normalized_arms},
        "heldout_geometry": {arm: setup.geometry[arm] for arm in normalized_arms},
        "shared": {
            "carrier_fit_sha256": setup.carrier_sha256,
            "carrier_output_sha256": next(iter(carrier_output_hashes)),
            "mask_stream_sha256": next(iter(mask_hashes)),
            "prep_seed": resolved_prep,
            "head_seed": resolved_head,
            "mask_seed": resolved_mask,
            "fit_row_indices": setup.fit_indices.copy(),
            "validation_indices": setup.validation_indices.copy(),
            "carrier_fit_excludes_p2": not bool(set(setup.carrier.fit_row_indices) & set(np.asarray(p2_indices, dtype=np.int64))),
            "scatter_excludes_p2": True,
            "d2_policy_shared": True,
        },
    }


__all__ = [
    "ARM_NAMES",
    "BoundedLinearOperatorTorch",
    "BoundedOperator",
    "BoundedScatter",
    "build_complete_prompt_tensor",
    "compute_heldout_geometry_ratios",
    "fit_bounded_operator",
    "fit_bounded_scatter",
    "fit_predict_bounded_split",
    "fit_track_n_operators",
    "run_track_n_matrix",
]
