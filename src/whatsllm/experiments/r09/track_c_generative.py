"""R09 Track C: fold-local marginal Gaussian and Student-t style models.

The carrier is the frozen R08 uniform four-backbone mixer.  All covariance
estimation and scoring below use FP64 arrays and independent single-passage
scores.  Prompt identifiers are used only while fitting complete training
groups; they never enter a prediction feature or a batch statistic.
"""

from __future__ import annotations

import itertools
import hashlib
import json
import math
import pathlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from whatsllm.experiments.r08 import mixer as r08_mixer
from whatsllm.experiments.r09 import contracts
from whatsllm.experiments.r09 import track_d_convergence as track_d


NUM_CLASSES = contracts.NUM_CLASSES
DEFAULT_DIMENSION = 48
DEFAULT_SEED = 20261207
STUDENT_DF = 8.0
CONFIGS = ("R09-C01", "R09-C02", "R09-C03", "R09-C04", "R09-C05")
OUTPUT_CONFIGS = (*CONFIGS, "R09-C04-1COMP", "R09-C04-RANDOM")
_CLASS_LOOKUP = dict(contracts.LABEL_TO_IDX)
_FAMILY_NAMES = tuple(dict.fromkeys(contracts.FAMILY_MAP[label] for label in contracts.LABELS))
_FAMILY_CLASSES = {
    family: tuple(index for index, label in enumerate(contracts.LABELS) if contracts.FAMILY_MAP[label] == family)
    for family in _FAMILY_NAMES
}


@dataclass
class TrackCProjection:
    """R08 carrier and fold-only, unwhitened Track C projection."""

    projected: np.ndarray
    carrier: r08_mixer.MixerCarrier
    pca: PCA
    official_train_indices: np.ndarray
    p1_indices: np.ndarray
    p2_indices: np.ndarray
    excluded_fold_indices: np.ndarray
    complete_row_indices: np.ndarray
    prep_seed: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class RandomEffectsMoments:
    """Raw and regularized weighted prompt moments for one split."""

    class_means: np.ndarray
    P0: np.ndarray
    W0: np.ndarray
    E_raw: np.ndarray
    E_adjusted: np.ndarray
    P: np.ndarray
    W_star: np.ndarray
    sigma_c02: np.ndarray
    h: float
    n_eff: float
    denominator: float
    group_weights: np.ndarray
    group_sources: tuple[str, ...]
    group_prompt_ids: tuple[str, ...]
    group_values: np.ndarray
    group_mean_values: np.ndarray
    group_residual_values: np.ndarray
    complete_row_indices: np.ndarray
    mean_row_indices: np.ndarray
    p2_support: np.ndarray
    p2_rho: np.ndarray
    class_support: np.ndarray
    pairing_broken: bool = False
    pairing_seed: int | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class C05Covariances:
    """Astra C05 covariance matrices and shrinkage diagnostics."""

    sigma: np.ndarray
    brackets: np.ndarray
    L: np.ndarray
    directions: np.ndarray
    y_class: np.ndarray
    y_family: np.ndarray
    tau_family_sq: np.ndarray
    tau_class_sq: np.ndarray
    variance_family: np.ndarray
    variance_class: np.ndarray
    supported_rank: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class MixtureClass:
    """Per-class guarded two-component Student-t fit."""

    centers: np.ndarray
    weights: np.ndarray
    supported: bool
    reason: str
    component_counts: np.ndarray
    component_effective_sizes: np.ndarray
    component_source_counts: np.ndarray
    separation: float


@dataclass
class TrackCModel:
    """Fitted Track C arm with diagnostics and optional mixture controls."""

    config: str
    moments: RandomEffectsMoments
    covariances: np.ndarray
    c05: C05Covariances | None = None
    mixtures: tuple[MixtureClass, ...] = ()
    random_mixtures: tuple[MixtureClass, ...] = ()
    mixture_supported_classes: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackCSplitResult:
    """One canonical held-out slice, including controls and fit diagnostics."""

    oof: dict[str, pd.DataFrame]
    models: dict[str, TrackCModel]
    diagnostics: dict[str, Any]
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    fit_artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    provenance_dags: dict[str, track_d.ProvenanceDAG] = field(default_factory=dict)


@dataclass
class TrackCCVResult:
    """Outer OOF tables and optional pair-excluded inner tables."""

    outer_oof: dict[str, pd.DataFrame]
    inner_oof: dict[int, dict[str, pd.DataFrame]]
    diagnostics: dict[str, Any]
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    g_candidate_bundles: dict[str, dict[str, Any]] = field(default_factory=dict)


def _as_indices(values: Sequence[int] | np.ndarray | None, *, name: str, size: int) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=np.int64)
    array = np.asarray(values)
    if array.ndim == 1 and len(array) == 0:
        return np.empty(0, dtype=np.int64)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer index sequence")
    array = array.astype(np.int64, copy=False)
    if np.any(array < 0) or np.any(array >= size):
        raise ValueError(f"{name} has an out-of-range index")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} has duplicate indices")
    return array


def _frame_values(frame: pd.DataFrame, names: Sequence[str], *, required: bool = True) -> np.ndarray | None:
    for name in names:
        if name in frame.columns:
            return frame[name].to_numpy()
    if required:
        raise ValueError(f"Rows require one of these columns: {tuple(names)}")
    return None


def _source_roles(frame: pd.DataFrame) -> np.ndarray:
    values = _frame_values(frame, ("source_group", "row_pool", "source"))
    assert values is not None
    result: list[str] = []
    for value in values:
        text = str(value).strip().casefold().replace("-", "_")
        if text in {"official", "official_dev", "official_train", "dev", "train"}:
            result.append("official")
        elif text in {"p1", "p2"}:
            result.append(text)
        else:
            raise ValueError(f"Unknown Track C source role: {value!r}")
    return np.asarray(result, dtype=object)


def _class_indices(frame: pd.DataFrame) -> np.ndarray:
    values = _frame_values(frame, ("label", "model", "class", "y_true"))
    assert values is not None
    result = np.empty(len(values), dtype=np.int64)
    for index, value in enumerate(values):
        if isinstance(value, (int, np.integer)) and 0 <= int(value) < NUM_CLASSES:
            result[index] = int(value)
            continue
        text = str(value)
        if text not in _CLASS_LOOKUP:
            raise ValueError(f"Unknown Track C class label: {value!r}")
        result[index] = _CLASS_LOOKUP[text]
    return result


def _ids(frame: pd.DataFrame) -> np.ndarray:
    values = _frame_values(frame, ("id", "canonical_id"))
    assert values is not None
    result = np.asarray(["" if pd.isna(value) else str(value) for value in values], dtype=object)
    if any(not value or value.casefold() == "nan" for value in result) or len(set(result)) != len(result):
        raise ValueError("Track C rows require non-empty unique canonical IDs")
    return result


def _prompt_ids(frame: pd.DataFrame) -> np.ndarray:
    values = _frame_values(frame, ("prompt_id", "prompt_key"))
    assert values is not None
    result = np.asarray(["" if pd.isna(value) else str(value) for value in values], dtype=object)
    if any(not value or value.casefold() == "nan" for value in result):
        raise ValueError("Track C prompt IDs must be non-empty")
    return result


def _validate_numeric_rows(values: np.ndarray, *, name: str, n_rows: int | None = None) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] < 1 or (n_rows is not None and array.shape[0] != n_rows):
        raise ValueError(f"{name} must be a two-dimensional row-aligned array")
    if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must use a numeric dtype")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def _validated_complete_groups(
    rows: pd.DataFrame,
    complete_row_indices: Sequence[int] | np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[str, str], ...],
    np.ndarray,
]:
    if not isinstance(rows, pd.DataFrame) or rows.columns.duplicated().any():
        raise ValueError("Track C metadata must be a DataFrame with unique columns")
    size = len(rows)
    selected = _as_indices(complete_row_indices, name="complete_row_indices", size=size)
    if len(selected) == 0:
        raise ValueError("At least one complete Official/P1 prompt is required")
    roles = _source_roles(rows)
    labels = _class_indices(rows)
    prompts = _prompt_ids(rows)
    ids = _ids(rows)
    bad_roles = [int(index) for index in selected if roles[index] not in {"official", "p1"}]
    if bad_roles:
        raise ValueError("P2 or an unknown source entered complete-prompt moments")
    grouped: dict[tuple[str, str], list[int]] = {}
    for index in selected:
        grouped.setdefault((str(roles[index]), str(prompts[index])), []).append(int(index))
    group_keys = tuple(
        sorted(grouped, key=lambda key: (key[0], min(str(ids[index]) for index in grouped[key])))
    )
    values = np.empty((len(group_keys), NUM_CLASSES), dtype=np.int64)
    for group_index, key in enumerate(group_keys):
        members = grouped[key]
        class_values = labels[members]
        counts = np.bincount(class_values, minlength=NUM_CLASSES)
        if len(members) != NUM_CLASSES or not np.array_equal(counts, np.ones(NUM_CLASSES, dtype=np.int64)):
            raise ValueError(
                f"Malformed complete prompt {key}: expected 18 distinct classes exactly once"
            )
        order = np.argsort(class_values, kind="stable")
        values[group_index] = np.asarray(members, dtype=np.int64)[order]
    return selected, roles, labels, prompts, ids, group_keys, values


def _stable_fit_order(indices: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return indices[np.argsort(ids[indices].astype(str), kind="stable")]


def _uniform_carrier_fp64(
    carrier: r08_mixer.MixerCarrier,
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
) -> np.ndarray:
    """Apply the frozen R08 carrier arithmetic without an FP32 round trip."""
    outputs: list[np.ndarray] = []
    n_rows: int | None = None
    for backbone in carrier.backbones:
        blocks, count = r08_mixer._extract_backbone_blocks(
            raw_by_backbone[backbone], backbone, representation=carrier.representation
        )
        if n_rows is None:
            n_rows = count
        elif n_rows != count:
            raise ValueError("R08 carrier inputs do not share one row order")
        fitted = carrier.per_backbone[backbone]
        atoms: list[np.ndarray] = []
        for key in fitted.block_keys:
            section = fitted.block_slices[key]
            scaled = (blocks[key] - fitted.scaler.mean_[section]) / fitted.scaler.scale_[section]
            centered = scaled - fitted.pca.mean_[section]
            loading = fitted.pca.components_[:, section].T
            projected = centered @ loading
            projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
            atoms.append(projected)
        for high, low, pool in fitted.active_differences:
            diff = blocks[(high, pool)] - blocks[(low, pool)]
            diff_fit = fitted.diff_scalers[(high, low, pool)]
            scaled_diff = (diff - diff_fit.mean_) / diff_fit.scale_
            section = fitted.block_slices[(high, pool)]
            projected = scaled_diff @ fitted.pca.components_[:, section].T
            projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
            atoms.append(projected)
        atom_matrix = np.stack(atoms, axis=1)
        atom_matrix /= np.maximum(np.linalg.norm(atom_matrix, axis=2, keepdims=True), 1e-8)
        mean = atom_matrix.mean(axis=1)
        mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-8)
        outputs.append(mean)
    result = np.concatenate(outputs, axis=1).astype(np.float64, copy=False)
    if result.shape != (int(n_rows or 0), 1024) or not np.isfinite(result).all():
        raise FloatingPointError("R08 uniform carrier output is malformed")
    return result


def fit_track_c_projection(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    rows: pd.DataFrame,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    d: int = DEFAULT_DIMENSION,
    prep_seed: int = DEFAULT_SEED,
    representation: str = "all_depths_diffs",
) -> TrackCProjection:
    """Fit the R08 carrier and centered, unwhitened Track C PCA on one fold."""
    if not isinstance(rows, pd.DataFrame) or rows.columns.duplicated().any():
        raise ValueError("rows must be a DataFrame with unique columns")
    if int(d) < 1:
        raise ValueError("d must be positive")
    size = len(rows)
    official = _as_indices(official_train_indices, name="official_train_indices", size=size)
    p1 = _as_indices(p1_indices, name="p1_indices", size=size)
    p2 = _as_indices(p2_indices, name="p2_indices", size=size)
    excluded = _as_indices(excluded_fold_indices, name="excluded_fold_indices", size=size)
    partitions = (set(official), set(p1), set(p2), set(excluded))
    if any(partitions[left] & partitions[right] for left in range(4) for right in range(left + 1, 4)):
        raise ValueError("Official, P1, P2, and excluded fold partitions must be disjoint")
    roles = _source_roles(rows)
    for indices, expected, name in (
        (official, "official", "official_train_indices"),
        (p1, "p1", "p1_indices"),
        (p2, "p2", "p2_indices"),
        (excluded, "official", "excluded_fold_indices"),
    ):
        if any(roles[index] != expected for index in indices):
            raise ValueError(f"{name} contains a row from the wrong source")
    complete_indices = np.concatenate((official, p1)).astype(np.int64, copy=False)
    _validated_complete_groups(rows, complete_indices)
    row_ids = _ids(rows)
    fit_order = _stable_fit_order(official, row_ids)
    p1_order = _stable_fit_order(p1, row_ids)
    p2_order = _stable_fit_order(p2, row_ids)
    excluded_order = _stable_fit_order(excluded, row_ids)
    pools = np.asarray(["official" if role == "official" else role for role in roles], dtype=object)
    carrier = r08_mixer.fit_mixer_carrier(
        raw_by_backbone,
        fit_order,
        p1_order,
        p2_indices=p2_order,
        excluded_fold_indices=excluded_order,
        row_pools=pools,
        backbones=contracts.BACKBONE_ORDER,
        representation=representation,
        prep_seed=int(prep_seed),
    )
    carrier_rows = _uniform_carrier_fp64(carrier, raw_by_backbone)
    pca = PCA(
        n_components=int(d),
        whiten=False,
        svd_solver="randomized",
        random_state=int(prep_seed),
    )
    pca.fit(carrier_rows[_stable_fit_order(complete_indices, row_ids)])
    projected = np.asarray(pca.transform(carrier_rows), dtype=np.float64)
    if pca.whiten or projected.shape != (size, int(d)) or not np.isfinite(projected).all():
        raise AssertionError("Track C PCA must be finite, fold-only, and unwhitened")
    return TrackCProjection(
        projected=projected,
        carrier=carrier,
        pca=pca,
        official_train_indices=fit_order.copy(),
        p1_indices=p1_order.copy(),
        p2_indices=p2_order.copy(),
        excluded_fold_indices=excluded_order.copy(),
        complete_row_indices=_stable_fit_order(complete_indices, row_ids),
        prep_seed=int(prep_seed),
        diagnostics={
            "pca_dimension": int(d),
            "pca_whiten": False,
            "pca_fit_rows": int(len(complete_indices)),
            "pca_fit_ids_sha256": hashlib.sha256(
                "\n".join(str(row_ids[index]) for index in _stable_fit_order(complete_indices, row_ids)).encode("utf-8")
            ).hexdigest(),
            "sklearn_version": sklearn.__version__,
            "carrier_fit_rows": int(len(official) + len(p1)),
            "carrier_excludes_p2": not bool(set(carrier.fit_row_indices) & set(p2)),
            "carrier_excludes_fold": not bool(set(carrier.fit_row_indices) & set(excluded)),
        },
    )


def _weighted_covariance(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or weights.shape != (len(values),) or len(values) < 2:
        raise ValueError("Weighted covariance requires at least two aligned groups")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise ValueError("Weighted covariance inputs must be finite with positive weights")
    total = float(weights.sum())
    normalized = weights / total
    n_eff = float(1.0 / np.dot(normalized, normalized))
    denominator = float(total - np.dot(weights, weights) / total)
    if denominator <= 0.0 or n_eff <= 1.0:
        raise ValueError("Weighted covariance has no positive finite-sample degrees of freedom")
    center = normalized @ values
    centered = values - center
    covariance = (centered.T * weights) @ centered / denominator
    return _symmetrize(covariance), n_eff, denominator


def _source_cross_class_diagnostics(
    group_values: np.ndarray,
    group_sources: Sequence[str],
) -> dict[str, Any]:
    """Measure cross-class residual covariance after source/class centering."""
    sources = np.asarray(group_sources, dtype=object)
    result: dict[str, Any] = {}
    for source in ("official", "p1"):
        selected = np.flatnonzero(sources == source)
        values = np.asarray(group_values[selected], dtype=np.float64)
        count = len(values)
        if count < 2:
            result[source] = {"groups": int(count), "same_family_mean_frobenius": None, "cross_family_mean_frobenius": None}
            continue
        centered = values - values.mean(axis=0, keepdims=True, dtype=np.float64)
        denominator = float(count - 1)
        same: list[float] = []
        cross: list[float] = []
        for left in range(NUM_CLASSES):
            for right in range(left + 1, NUM_CLASSES):
                covariance = centered[:, left, :].T @ centered[:, right, :] / denominator
                symmetric = (covariance + covariance.T) * 0.5
                norm = float(np.linalg.norm(symmetric, ord="fro"))
                left_family = contracts.FAMILY_MAP[contracts.LABELS[left]]
                right_family = contracts.FAMILY_MAP[contracts.LABELS[right]]
                (same if left_family == right_family else cross).append(norm)
        result[source] = {
            "groups": int(count),
            "same_family_mean_frobenius": float(np.mean(same)) if same else 0.0,
            "cross_family_mean_frobenius": float(np.mean(cross)) if cross else 0.0,
            "same_family_pair_count": int(len(same)),
            "cross_family_pair_count": int(len(cross)),
        }
    return result


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    return (value + value.T) * 0.5


def _psd_clip(matrix: np.ndarray, lower: float, upper: float) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = _symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.clip(eigenvalues, float(lower), float(upper))
    result = _symmetrize((eigenvectors * clipped) @ eigenvectors.T)
    return result, {
        "eigenvalues_before": eigenvalues,
        "eigenvalues_after": clipped,
        "clipped_low": int(np.count_nonzero(eigenvalues < lower)),
        "clipped_high": int(np.count_nonzero(eigenvalues > upper)),
        "rank": int(np.count_nonzero(clipped > 0.0)),
    }


def _prompt_group_data(
    projected: np.ndarray,
    rows: pd.DataFrame,
    complete_row_indices: np.ndarray,
    *,
    break_pairing: bool,
    pairing_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], np.ndarray]:
    selected, roles, labels, prompts, ids, group_keys, group_members = _validated_complete_groups(
        rows, complete_row_indices
    )
    del selected
    prompt_values = np.empty((len(group_keys), NUM_CLASSES, projected.shape[1]), dtype=np.float64)
    for group_index, members in enumerate(group_members):
        prompt_values[group_index] = projected[members]
    sources = tuple(key[0] for key in group_keys)
    prompt_ids = tuple(key[1] for key in group_keys)
    group_weights = np.asarray([2.0 if source == "official" else 1.0 for source in sources], dtype=np.float64)
    group_weights /= group_weights.sum()
    if not break_pairing:
        return prompt_values, group_weights, np.asarray([roles[members[0]] for members in group_members], dtype=object), sources, prompt_ids, group_members
    paired = prompt_values.copy()
    rng_states: dict[str, list[int]] = {}
    for source in ("official", "p1"):
        source_positions = np.asarray([i for i, item in enumerate(sources) if item == source], dtype=np.int64)
        if len(source_positions) == 0:
            continue
        if len(source_positions) < NUM_CLASSES:
            raise ValueError("C03 needs at least 18 complete prompts within each included source")
        domain = f"R09-C03|{int(pairing_seed)}|{source}".encode("utf-8")
        source_seed = int.from_bytes(hashlib.sha256(domain).digest()[:8], "little")
        rng = np.random.Generator(np.random.PCG64(source_seed))
        permutation = rng.permutation(len(source_positions))
        rng_states[source] = permutation.astype(int).tolist()
        original = prompt_values[source_positions].copy()
        count = len(source_positions)
        for class_index in range(NUM_CLASSES):
            shifted = (np.arange(count, dtype=np.int64) + class_index) % count
            paired[source_positions, class_index] = original[permutation[shifted], class_index]
    return paired, group_weights, np.asarray([roles[members[0]] for members in group_members], dtype=object), sources, prompt_ids, group_members


def _p2_rows_by_class(
    rows: pd.DataFrame,
    p2_indices: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    roles = _source_roles(rows)
    labels = _class_indices(rows)
    prompts = _prompt_ids(rows)
    ids = _ids(rows)
    if any(roles[index] != "p2" for index in p2_indices):
        raise ValueError("p2_indices contains a row that is not P2")
    chosen: list[list[int]] = [[] for _ in range(NUM_CLASSES)]
    seen: dict[tuple[int, str], int] = {}
    for index in p2_indices:
        key = (int(labels[index]), str(prompts[index]))
        prior = seen.get(key)
        if prior is None or str(ids[index]) < str(ids[prior]):
            seen[key] = int(index)
    for (class_index, _prompt), index in sorted(seen.items()):
        chosen[class_index].append(index)
    return labels, tuple(np.asarray(items, dtype=np.int64) for items in chosen)


def _class_d2_means(
    projected: np.ndarray,
    rows: pd.DataFrame,
    mean_indices: np.ndarray,
    *,
    row_weights: np.ndarray | None,
) -> np.ndarray:
    labels = _class_indices(rows)
    roles = _source_roles(rows)
    if any(roles[index] not in {"official", "p1", "p2"} for index in mean_indices):
        raise ValueError("Class means may use only Official, P1, and authorized P2 rows")
    if row_weights is None:
        local = contracts.compute_d2_class_weights(
            [str(rows.iloc[index].get("label", rows.iloc[index].get("model", contracts.LABELS[labels[index]]))) for index in mean_indices],
            ["official" if roles[index] == "official" else str(roles[index]) for index in mean_indices],
        )
    else:
        all_weights = np.asarray(row_weights, dtype=np.float64)
        if all_weights.shape == (len(rows),):
            local = all_weights[mean_indices]
        elif all_weights.shape == (len(mean_indices),):
            local = all_weights
        else:
            raise ValueError("row_weights must align with all rows or mean_row_indices")
    if not np.isfinite(local).all() or np.any(local < 0.0):
        raise ValueError("D2 class weights must be finite and nonnegative")
    means = np.empty((NUM_CLASSES, projected.shape[1]), dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        mask = labels[mean_indices] == class_index
        weights = local[mask]
        if not np.any(mask) or float(weights.sum()) <= 0.0:
            raise ValueError(f"Class {class_index} has no positive-weight rows for its mean")
        means[class_index] = np.average(projected[mean_indices[mask]], axis=0, weights=weights)
    return means


def estimate_random_effects_moments(
    projected: np.ndarray,
    rows: pd.DataFrame,
    *,
    complete_row_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray = (),
    mean_row_indices: Sequence[int] | np.ndarray | None = None,
    row_weights: np.ndarray | None = None,
    break_pairing: bool = False,
    pairing_seed: int = DEFAULT_SEED,
) -> RandomEffectsMoments:
    """Estimate the unbiased weighted P/W/E moments and authorized P2 update."""
    matrix = _validate_numeric_rows(projected, name="projected", n_rows=len(rows))
    complete = _as_indices(complete_row_indices, name="complete_row_indices", size=len(rows))
    p2 = _as_indices(p2_indices, name="p2_indices", size=len(rows))
    if set(complete) & set(p2):
        raise ValueError("P2 rows must be separate from complete prompt rows")
    if mean_row_indices is None:
        mean_indices = np.unique(np.concatenate((complete, p2))).astype(np.int64)
    else:
        mean_indices = _as_indices(mean_row_indices, name="mean_row_indices", size=len(rows))
        if not set(complete).issubset(set(mean_indices)) or not set(p2).issubset(set(mean_indices)):
            raise ValueError("Mean rows must contain the complete Official/P1 and declared P2 rows")
    mean_indices = _stable_fit_order(mean_indices, _ids(rows))
    prompt_values, weights, _group_roles, sources, prompt_ids, group_members = _prompt_group_data(
        matrix,
        rows,
        complete,
        break_pairing=bool(break_pairing),
        pairing_seed=int(pairing_seed),
    )
    group_mean = prompt_values.mean(axis=1, dtype=np.float64)
    residuals = prompt_values - group_mean[:, None, :]
    sm, n_eff, denominator = _weighted_covariance(group_mean, weights)
    residual_covariances = np.empty((NUM_CLASSES, matrix.shape[1], matrix.shape[1]), dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        residual_covariances[class_index] = _weighted_covariance(residuals[:, class_index, :], weights)[0]
    w0 = residual_covariances.mean(axis=0, dtype=np.float64) / (1.0 - 1.0 / NUM_CLASSES)
    p0 = _symmetrize(sm - w0 / NUM_CLASSES)
    e_raw = np.empty_like(residual_covariances)
    for class_index in range(NUM_CLASSES):
        e_raw[class_index] = _symmetrize(
            (residual_covariances[class_index] - w0 / NUM_CLASSES) / (1.0 - 2.0 / NUM_CLASSES)
        )
    psd_smw, _ = _psd_clip(sm + w0, 0.0, np.inf)
    h = max(1e-8, float(np.trace(psd_smw)) / matrix.shape[1])
    p, p_clip = _psd_clip(p0, 0.0, 20.0 * h)
    w_star, w_clip = _psd_clip(w0, 0.01 * h, 20.0 * h)

    labels, p2_by_class = _p2_rows_by_class(rows, p2)
    p2_support = np.asarray([len(indices) for indices in p2_by_class], dtype=np.int64)
    rho = np.asarray([0.25 * count / (count + 20.0) if count >= 8 else 0.0 for count in p2_support])
    e_adjusted = e_raw.copy()
    p2_covariance_diagonal = np.full((NUM_CLASSES, matrix.shape[1]), np.nan, dtype=np.float64)
    p2_covariance = np.full_like(e_raw, np.nan)
    for class_index, indices in enumerate(p2_by_class):
        if len(indices) < 8:
            continue
        observations = matrix[indices]
        covariance = np.cov(observations, rowvar=False, ddof=1)
        covariance = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
        if covariance.shape != (matrix.shape[1], matrix.shape[1]) or not np.isfinite(covariance).all():
            raise FloatingPointError("P2 class covariance is malformed")
        p2_covariance[class_index] = _symmetrize(covariance)
        p2_covariance_diagonal[class_index] = np.diag(covariance)
        target_diagonal = np.diag(covariance - p0)
        current_diagonal = np.diag(e_adjusted[class_index]).copy()
        blended = (1.0 - rho[class_index]) * current_diagonal + rho[class_index] * target_diagonal
        e_adjusted[class_index].flat[:: matrix.shape[1] + 1] = blended
    sigma_c02 = np.empty_like(e_raw)
    class_diagonals = np.diagonal(e_adjusted, axis1=1, axis2=2).copy()
    for class_index, label in enumerate(contracts.LABELS):
        family = contracts.FAMILY_MAP[label]
        family_indices = _FAMILY_CLASSES[family]
        family_diagonal = class_diagonals[list(family_indices)].mean(axis=0)
        h_diagonal = np.clip(
            0.5 * class_diagonals[class_index] + 0.5 * family_diagonal,
            0.01 * h,
            20.0 * h,
        )
        sigma_c02[class_index] = _symmetrize(0.75 * w_star + 0.25 * np.diag(h_diagonal))
    means = _class_d2_means(matrix, rows, mean_indices, row_weights=row_weights)
    class_support = np.bincount(_class_indices(rows)[mean_indices], minlength=NUM_CLASSES).astype(np.int64)
    prompt_ids_all = _prompt_ids(rows)
    return RandomEffectsMoments(
        class_means=means,
        P0=p0,
        W0=_symmetrize(w0),
        E_raw=e_raw,
        E_adjusted=e_adjusted,
        P=p,
        W_star=w_star,
        sigma_c02=sigma_c02,
        h=float(h),
        n_eff=float(n_eff),
        denominator=float(denominator),
        group_weights=weights.copy(),
        group_sources=sources,
        group_prompt_ids=prompt_ids,
        group_values=prompt_values,
        group_mean_values=group_mean,
        group_residual_values=residuals,
        complete_row_indices=complete.copy(),
        mean_row_indices=mean_indices.copy(),
        p2_support=p2_support,
        p2_rho=rho,
        class_support=class_support,
        pairing_broken=bool(break_pairing),
        pairing_seed=int(pairing_seed) if break_pairing else None,
        diagnostics={
            "effective_prompt_count": float(n_eff),
            "weighted_covariance_denominator": float(denominator),
            "unweighted_group_count": int(len(weights)),
            "source_group_counts": {source: int(sources.count(source)) for source in ("official", "p1")},
            "P_clip": p_clip,
            "W_clip": w_clip,
            "P2_support": p2_support.copy(),
            "P2_rho": rho.copy(),
            "P2_covariance_diagonal": p2_covariance_diagonal,
            "P2_covariance": p2_covariance,
            "P2_values_by_class": tuple(matrix[indices].copy() for indices in p2_by_class),
            "P2_prompt_ids_by_class": tuple(
                tuple(str(prompt_ids_all[index]) for index in indices) for indices in p2_by_class
            ),
            "P2_indices_by_class": tuple(indices.copy() for indices in p2_by_class),
            "source_stratified": {
                source: {
                    "groups": int(sources.count(source)),
                    "mean_weight": float(np.mean([weight for weight, group_source in zip(weights, sources, strict=True) if group_source == source])),
                }
                for source in ("official", "p1")
                if source in sources
            },
            "source_cross_class_covariance": _source_cross_class_diagnostics(prompt_values, sources),
        },
    )


def _solve_cholesky(covariance: np.ndarray, residuals: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    cov = _symmetrize(covariance)
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise FloatingPointError("Track C covariance is not positive definite") from exc
    diagonal = np.diag(factor)
    if np.any(diagonal <= 0.0) or not np.isfinite(diagonal).all():
        raise FloatingPointError("Track C Cholesky factor has a nonpositive diagonal")
    solved = solve_triangular(
        factor,
        np.asarray(residuals, dtype=np.float64).T,
        lower=True,
        check_finite=False,
    )
    logdet = 2.0 * float(np.log(diagonal).sum())
    quadratic = np.einsum("ij,ij->j", solved, solved, optimize=True)
    return logdet, quadratic, factor


def gaussian_log_density(
    values: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
) -> np.ndarray:
    """Return FP64 Gaussian log densities using Cholesky triangular solves."""
    points = _validate_numeric_rows(values, name="values")
    center = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    if center.shape != (points.shape[1],) or cov.shape != (points.shape[1], points.shape[1]):
        raise ValueError("Gaussian mean/covariance shapes do not match the points")
    logdet, quadratic, _factor = _solve_cholesky(cov, points - center)
    dimension = points.shape[1]
    result = -0.5 * (dimension * math.log(2.0 * math.pi) + logdet + quadratic)
    if not np.isfinite(result).all():
        raise FloatingPointError("Gaussian log density is nonfinite")
    return result


def student_t_scale_from_covariance(covariance: np.ndarray, nu: float = STUDENT_DF) -> np.ndarray:
    """Convert finite Student-t covariance V to its scale matrix S."""
    if not np.isfinite(nu) or float(nu) <= 2.0:
        raise ValueError("nu must exceed 2 for a finite Student-t covariance")
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        raise ValueError("Student-t covariance must be a finite square matrix")
    return _symmetrize(cov * ((float(nu) - 2.0) / float(nu)))


def student_t_log_density(
    values: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    nu: float = STUDENT_DF,
) -> np.ndarray:
    """Return FP64 multivariate Student-t log densities from a scale matrix."""
    if not np.isfinite(nu) or float(nu) <= 0.0:
        raise ValueError("nu must be finite and positive")
    points = _validate_numeric_rows(values, name="values")
    center = np.asarray(mean, dtype=np.float64)
    covariance = np.asarray(scale, dtype=np.float64)
    if center.shape != (points.shape[1],) or covariance.shape != (points.shape[1], points.shape[1]):
        raise ValueError("Student-t mean/scale shapes do not match the points")
    logdet, quadratic, _factor = _solve_cholesky(covariance, points - center)
    d = points.shape[1]
    normalizer = math.lgamma((float(nu) + d) / 2.0) - math.lgamma(float(nu) / 2.0)
    normalizer -= 0.5 * (d * math.log(float(nu) * math.pi) + logdet)
    result = normalizer - 0.5 * (float(nu) + d) * np.log1p(quadratic / float(nu))
    if not np.isfinite(result).all():
        raise FloatingPointError("Student-t log density is nonfinite")
    return result


def gaussian_logits(
    values: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
) -> np.ndarray:
    """Score each passage independently under class Gaussian densities."""
    points = _validate_numeric_rows(values, name="values")
    centers = np.asarray(means, dtype=np.float64)
    covs = np.asarray(covariances, dtype=np.float64)
    if centers.shape != (NUM_CLASSES, points.shape[1]) or covs.shape != (NUM_CLASSES, points.shape[1], points.shape[1]):
        raise ValueError("Gaussian class means/covariances have an invalid shape")
    scores = np.stack(
        [gaussian_log_density(points, centers[class_index], covs[class_index]) for class_index in range(NUM_CLASSES)],
        axis=1,
    )
    if not np.isfinite(scores).all():
        raise FloatingPointError("Gaussian logits are nonfinite")
    return scores


def student_t_logits(
    values: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    *,
    nu: float = STUDENT_DF,
) -> np.ndarray:
    """Score under Student-t distributions whose finite covariances are V_g."""
    scales = np.stack([student_t_scale_from_covariance(value, nu) for value in np.asarray(covariances)], axis=0)
    points = _validate_numeric_rows(values, name="values")
    centers = np.asarray(means, dtype=np.float64)
    scores = np.stack(
        [student_t_log_density(points, centers[class_index], scales[class_index], nu) for class_index in range(NUM_CLASSES)],
        axis=1,
    )
    if not np.isfinite(scores).all():
        raise FloatingPointError("Student-t logits are nonfinite")
    return scores


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    """Normalize finite row logits with stable log-sum-exp."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES or not np.isfinite(values).all():
        raise ValueError("logits must be a finite N×18 matrix")
    normalizer = logsumexp(values, axis=1, keepdims=True)
    probabilities = np.exp(values - normalizer)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-14):
        raise FloatingPointError("Stable softmax normalization failed")
    return probabilities


def _jackknife_variance(values: np.ndarray, group_sources: Sequence[str]) -> np.ndarray:
    estimates = np.asarray(values, dtype=np.float64)
    if estimates.ndim < 1 or estimates.shape[0] != len(group_sources):
        raise ValueError("Jackknife estimates are not aligned with complete groups")
    result = np.zeros(estimates.shape[1:], dtype=np.float64)
    sources = np.asarray(group_sources, dtype=object)
    for source in ("official", "p1"):
        selected = np.flatnonzero(sources == source)
        count = len(selected)
        if count < 2:
            continue
        source_values = estimates[selected]
        source_mean = source_values.mean(axis=0, dtype=np.float64)
        result += ((count - 1.0) / count) * np.square(source_values - source_mean).sum(axis=0, dtype=np.float64)
    return result


def _directional_stats(
    group_means: np.ndarray,
    group_residuals: np.ndarray,
    weights: np.ndarray,
    directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute projected raw P and E moments without matrix eigensolves."""
    means_proj = group_means @ directions
    residual_proj = np.einsum("pgd,dk->pgk", group_residuals, directions, optimize=True)
    total = float(weights.sum())
    denom = float(total - np.dot(weights, weights) / total)
    normalized = weights / total
    center_m = normalized @ means_proj
    sm = np.sum(weights[:, None] * np.square(means_proj - center_m), axis=0) / denom
    residual_center = np.sum(weights[:, None, None] * residual_proj, axis=0) / total
    centered = residual_proj - residual_center[None, :, :]
    rg = np.sum(weights[:, None, None] * np.square(centered), axis=0) / denom
    w0 = rg.mean(axis=0) / (1.0 - 1.0 / NUM_CLASSES)
    p0 = sm - w0 / NUM_CLASSES
    e = (rg - w0[None, :] / NUM_CLASSES) / (1.0 - 2.0 / NUM_CLASSES)
    return p0, w0, e


def _directional_stats_deleted(
    group_means: np.ndarray,
    group_residuals: np.ndarray,
    weights: np.ndarray,
    directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return all delete-one scalar moments from projected sufficient stats."""
    mean_projection = group_means @ directions
    residual_projection = np.einsum("pgd,dk->pgk", group_residuals, directions, optimize=True)
    total = float(weights.sum())
    sum_weights_squared = float(np.dot(weights, weights))
    sum_mean = np.einsum("p,pk->k", weights, mean_projection, optimize=True)
    square_mean = np.einsum("p,pk->k", weights, np.square(mean_projection), optimize=True)
    sum_residual = np.einsum("p,pgk->gk", weights, residual_projection, optimize=True)
    square_residual = np.einsum("p,pgk->gk", weights, np.square(residual_projection), optimize=True)
    remaining_weight = total - weights
    remaining_weight_squared = sum_weights_squared - np.square(weights)
    denominator = remaining_weight - remaining_weight_squared / remaining_weight
    if np.any(denominator <= 0.0):
        raise ValueError("Delete-one prompt covariance has no effective degrees of freedom")
    delete_mean_sum = sum_mean[None, :] - weights[:, None] * mean_projection
    delete_mean_square = square_mean[None, :] - weights[:, None] * np.square(mean_projection)
    sm = (delete_mean_square - np.square(delete_mean_sum) / remaining_weight[:, None]) / denominator[:, None]
    delete_residual_sum = sum_residual[None, :, :] - weights[:, None, None] * residual_projection
    delete_residual_square = square_residual[None, :, :] - weights[:, None, None] * np.square(residual_projection)
    rg = (delete_residual_square - np.square(delete_residual_sum) / remaining_weight[:, None, None]) / denominator[:, None, None]
    w0 = rg.mean(axis=1) / (1.0 - 1.0 / NUM_CLASSES)
    p0 = sm - w0 / NUM_CLASSES
    e = (rg - w0[:, None, :] / NUM_CLASSES) / (1.0 - 2.0 / NUM_CLASSES)
    return p0, w0, e


def _p2_adjusted_directional(
    e_directional: np.ndarray,
    p0_diagonal: np.ndarray,
    e_diagonal: np.ndarray,
    p2_diagonal: np.ndarray,
    rho: np.ndarray,
    direction_diagonal_weights: np.ndarray,
) -> np.ndarray:
    base = np.asarray(e_directional, dtype=np.float64).copy()
    for class_index in range(NUM_CLASSES):
        diagonal_delta = p2_diagonal[class_index] - p0_diagonal - e_diagonal[class_index]
        base[class_index] += rho[class_index] * (direction_diagonal_weights @ diagonal_delta)
    return base


def _compute_c05_jackknife(
    moments: RandomEffectsMoments,
    rows: pd.DataFrame,
    *,
    max_shared_directions: int = 4,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]:
    d = moments.W_star.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(moments.W_star))
    if np.any(eigenvalues <= 0.0):
        raise FloatingPointError("C05 requires a positive-definite W_star")
    for column in range(eigenvectors.shape[1]):
        pivot = int(np.argmax(np.abs(eigenvectors[:, column])))
        if eigenvectors[pivot, column] < 0.0:
            eigenvectors[:, column] *= -1.0
    L = eigenvectors * np.sqrt(eigenvalues)[None, :]
    L_inv = np.linalg.solve(L, np.eye(d, dtype=np.float64))
    whitened_means = moments.class_means @ L_inv.T
    centered_means = whitened_means - whitened_means.mean(axis=0, dtype=np.float64)
    between = _symmetrize(centered_means.T @ centered_means / NUM_CLASSES)
    between_values, between_vectors = np.linalg.eigh(between)
    tolerance = max(1e-12, 1e-10 * float(max(0.0, between_values[-1])))
    supported = int(np.count_nonzero(between_values > tolerance))
    rank = min(int(max_shared_directions), supported, d)
    if rank:
        order = np.argsort(between_values, kind="stable")[::-1][:rank]
        U = between_vectors[:, order].copy()
        for column in range(U.shape[1]):
            pivot = int(np.argmax(np.abs(U[:, column])))
            if U[pivot, column] < 0.0:
                U[:, column] *= -1.0
    else:
        U = np.empty((d, 0), dtype=np.float64)
    directions = np.concatenate((np.eye(d, dtype=np.float64), U), axis=1)
    # q = L^{-T}v for whitened directions.  The remaining coordinate axes
    # recover the original-basis diagonals needed by the P2 replacement.
    Q = np.concatenate((L_inv.T @ directions, np.eye(d, dtype=np.float64)), axis=1)
    diagonal_weights = np.square(Q[:, : d + rank].T)
    p0_delete, _w0_delete, e_delete = _directional_stats_deleted(
        moments.group_mean_values,
        moments.group_residual_values,
        moments.group_weights,
        Q,
    )
    p2_diag = np.asarray(moments.diagnostics["P2_covariance_diagonal"], dtype=np.float64)
    if p2_diag.shape != (NUM_CLASSES, d):
        p2_diag = np.full((NUM_CLASSES, d), np.nan, dtype=np.float64)
    e_delete_diagonal = e_delete[:, :, d + rank :]
    p0_delete_diagonal = p0_delete[:, d + rank :]
    y_delete = e_delete[:, :, : d + rank].copy()
    for class_index in range(NUM_CLASSES):
        if moments.p2_rho[class_index] > 0.0 and np.isfinite(p2_diag[class_index]).all():
            diagonal_delta = (
                p2_diag[class_index][None, :]
                - p0_delete_diagonal
                - e_delete_diagonal[:, class_index, :]
            )
            y_delete[:, class_index, :] += moments.p2_rho[class_index] * (diagonal_delta @ diagonal_weights.T)
    y_observed = np.empty((NUM_CLASSES, d + rank), dtype=np.float64)
    p0_obs, _w0_obs, e_obs = _directional_stats(
        moments.group_mean_values,
        moments.group_residual_values,
        moments.group_weights,
        Q,
    )
    e_diag_obs = e_obs[:, d + rank :]
    p0_diag_obs = p0_obs[d + rank :]
    p2_diag_obs = np.asarray(moments.diagnostics["P2_covariance_diagonal"], dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        y_observed[class_index] = e_obs[class_index, : d + rank]
        if moments.p2_rho[class_index] > 0.0 and np.isfinite(p2_diag_obs[class_index]).all():
            delta = p2_diag_obs[class_index] - p0_diag_obs - e_diag_obs[class_index]
            y_observed[class_index] += moments.p2_rho[class_index] * (diagonal_weights @ delta)
    y_family = np.stack(
        [y_observed[list(indices)].mean(axis=0, dtype=np.float64) for indices in _FAMILY_CLASSES.values()],
        axis=0,
    )
    y_family_delete = np.stack(
        [y_delete[:, list(indices), :].mean(axis=1, dtype=np.float64) for indices in _FAMILY_CLASSES.values()],
        axis=1,
    )
    class_delta_delete = y_delete - y_family_delete[:, np.asarray([
        _FAMILY_NAMES.index(contracts.FAMILY_MAP[label]) for label in contracts.LABELS
    ]), :]
    family_delta_delete = y_family_delete - 1.0
    variance_class = _jackknife_variance(class_delta_delete, moments.group_sources)
    variance_family = _jackknife_variance(family_delta_delete, moments.group_sources)

    p2_values = tuple(
        np.asarray(value, dtype=np.float64)
        for value in moments.diagnostics.get("P2_values_by_class", ())
    )
    p2_prompt_ids = tuple(
        tuple(str(prompt) for prompt in value)
        for value in moments.diagnostics.get("P2_prompt_ids_by_class", ())
    )
    if len(p2_values) != NUM_CLASSES or len(p2_prompt_ids) != NUM_CLASSES:
        p2_values = tuple(np.empty((0, d), dtype=np.float64) for _ in range(NUM_CLASSES))
        p2_prompt_ids = tuple(() for _ in range(NUM_CLASSES))
    all_p2_prompts = tuple(sorted({prompt for class_prompts in p2_prompt_ids for prompt in class_prompts}))
    p2_prompt_count = len(all_p2_prompts)
    p2_variance_class = np.zeros_like(variance_class)
    p2_variance_family = np.zeros_like(variance_family)
    if p2_prompt_count >= 2:
        p2_delete_values = np.broadcast_to(
            e_obs[:, None, : d + rank].transpose(1, 0, 2),
            (p2_prompt_count, NUM_CLASSES, d + rank),
        ).copy()
        p0_diagonal = p0_obs[d + rank :]
        for class_index in range(NUM_CLASSES):
            values = p2_values[class_index]
            prompt_ids = np.asarray(p2_prompt_ids[class_index], dtype=object)
            count = len(values)
            if count == 0:
                continue
            class_e_diagonal = e_obs[class_index, d + rank :]
            for prompt_position, deleted_prompt in enumerate(all_p2_prompts):
                keep = prompt_ids != deleted_prompt
                remaining = values[keep]
                remaining_count = len(remaining)
                if remaining_count >= 2:
                    centered_sum = remaining.sum(axis=0, dtype=np.float64)
                    centered_square_sum = np.square(remaining).sum(axis=0, dtype=np.float64)
                    covariance_diagonal = (
                        centered_square_sum - np.square(centered_sum) / remaining_count
                    ) / (remaining_count - 1)
                else:
                    covariance_diagonal = np.zeros(d, dtype=np.float64)
                rho_delete = (
                    0.25 * remaining_count / (remaining_count + 20.0)
                    if remaining_count >= 8
                    else 0.0
                )
                delta = covariance_diagonal - p0_diagonal - class_e_diagonal
                p2_delete_values[prompt_position, class_index] += rho_delete * (
                    diagonal_weights @ delta
                )
        p2_family_delete = np.stack(
            [
                p2_delete_values[:, list(class_indices), :].mean(axis=1, dtype=np.float64)
                for class_indices in _FAMILY_CLASSES.values()
            ],
            axis=1,
        )
        family_lookup = np.asarray(
            [_FAMILY_NAMES.index(contracts.FAMILY_MAP[label]) for label in contracts.LABELS],
            dtype=np.int64,
        )
        p2_class_delta = p2_delete_values - p2_family_delete[:, family_lookup, :]
        p2_family_delta = p2_family_delete - 1.0
        p2_factor = (p2_prompt_count - 1.0) / p2_prompt_count
        p2_variance_class = p2_factor * np.square(
            p2_class_delta - p2_class_delta.mean(axis=0, dtype=np.float64)[None, :, :]
        ).sum(axis=0, dtype=np.float64)
        p2_variance_family = p2_factor * np.square(
            p2_family_delta - p2_family_delta.mean(axis=0, dtype=np.float64)[None, :, :]
        ).sum(axis=0, dtype=np.float64)
        variance_class += p2_variance_class
        variance_family += p2_variance_family
    return (
        L,
        U,
        directions,
        y_observed,
        y_family,
        variance_class,
        variance_family,
        p2_variance_class,
        p2_variance_family,
        rank,
        p2_prompt_count,
    )


def fit_c05_covariances(
    moments: RandomEffectsMoments,
    rows: pd.DataFrame,
    *,
    max_shared_directions: int = 4,
) -> C05Covariances:
    """Fit Astra's stratified jackknife empirical-Bayes class covariances."""
    if not 0 <= int(max_shared_directions) <= 4:
        raise ValueError("C05 supports at most four shared directions")
    (
        L,
        U,
        directions,
        y_class,
        y_family,
        variance_class,
        variance_family,
        p2_variance_class,
        p2_variance_family,
        rank,
        p2_prompt_count,
    ) = _compute_c05_jackknife(moments, rows, max_shared_directions=int(max_shared_directions))
    family_index_by_class = np.asarray(
        [_FAMILY_NAMES.index(contracts.FAMILY_MAP[label]) for label in contracts.LABELS], dtype=np.int64
    )
    tau_family = np.maximum(0.0, np.mean(np.square(y_family - 1.0) - variance_family, axis=0))
    numerical_floor = (
        32.0
        * np.finfo(np.float64).eps
        * max(1.0, float(np.max(np.abs(y_class))), float(np.max(np.abs(y_family))))
    ) ** 2
    tau_family[tau_family <= numerical_floor] = 0.0
    tau_class = np.empty(y_class.shape[1], dtype=np.float64)
    for direction in range(y_class.shape[1]):
        deltas: list[float] = []
        variances: list[float] = []
        for class_index, label in enumerate(contracts.LABELS):
            if len(_FAMILY_CLASSES[contracts.FAMILY_MAP[label]]) <= 1:
                continue
            family_index = family_index_by_class[class_index]
            deltas.append(float(y_class[class_index, direction] - y_family[family_index, direction]))
            variances.append(float(variance_class[class_index, direction]))
        tau_class[direction] = max(
            0.0,
            float(np.mean(np.square(deltas) - np.asarray(variances, dtype=np.float64))) if deltas else 0.0,
        )
    tau_class[tau_class <= numerical_floor] = 0.0
    k_family = np.zeros_like(y_family)
    valid_family = (tau_family[None, :] + variance_family) > 0.0
    np.divide(tau_family[None, :], tau_family[None, :] + variance_family, out=k_family, where=valid_family)
    k_class = np.zeros_like(y_class)
    class_denominator = tau_class[None, :] + variance_class
    np.divide(tau_class[None, :], class_denominator, out=k_class, where=class_denominator > 0.0)
    deviations = np.empty_like(y_class)
    for class_index, label in enumerate(contracts.LABELS):
        family_index = family_index_by_class[class_index]
        within = y_class[class_index] - y_family[family_index]
        if len(_FAMILY_CLASSES[contracts.FAMILY_MAP[label]]) == 1:
            within = np.zeros_like(within)
            k_class[class_index] = 0.0
        deviations[class_index] = np.clip(
            1.0
            + k_family[family_index] * (y_family[family_index] - 1.0)
            + k_class[class_index] * within,
            0.25,
            4.0,
        )
    d = moments.W_star.shape[0]
    sigma = np.empty_like(moments.E_adjusted)
    brackets = np.empty_like(sigma)
    for class_index in range(NUM_CLASSES):
        diagonal = deviations[class_index, :d]
        b = deviations[class_index, d:] - 1.0
        bracket = np.diag((diagonal + 1.0) * 0.5)
        if rank:
            bracket += (U * b) @ U.T * 0.5
        bracket = _symmetrize(bracket)
        eigen = np.linalg.eigvalsh(bracket)
        if eigen[0] < 0.25 - 1e-12 or eigen[-1] > 4.0 + 1e-12:
            raise FloatingPointError("C05 bracket eigenvalues escaped the frozen [0.25, 4] bounds")
        brackets[class_index] = bracket
        if np.array_equal(diagonal, np.ones(d)) and np.array_equal(b, np.zeros(rank)):
            sigma[class_index] = moments.W_star.copy()
        else:
            sigma[class_index] = _symmetrize(L @ bracket @ L.T)
    diagnostics = {
        "supported_shared_rank": int(rank),
        "directions": directions,
        "tau_family_squared": tau_family,
        "tau_class_squared": tau_class,
        "class_shrinkage": k_class,
        "family_shrinkage": k_family,
        "adjusted_directional_variances": deviations,
        "bracket_eigenvalues": np.linalg.eigvalsh(brackets),
        "identity_recovery_classes": int(sum(np.array_equal(value, np.eye(d)) for value in brackets)),
        "P2_prompt_jackknife_prompt_count": int(p2_prompt_count),
        "P2_prompt_jackknife_variance_class": p2_variance_class,
        "P2_prompt_jackknife_variance_family": p2_variance_family,
    }
    return C05Covariances(
        sigma=sigma,
        brackets=brackets,
        L=L,
        directions=directions,
        y_class=y_class,
        y_family=y_family,
        tau_family_sq=tau_family,
        tau_class_sq=tau_class,
        variance_family=variance_family,
        variance_class=variance_class,
        supported_rank=rank,
        diagnostics=diagnostics,
    )


def _effective_size(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64)
    total = float(values.sum())
    return float(total * total / np.dot(values, values)) if total > 0.0 else 0.0


def _component_summary(
    labels: np.ndarray,
    source_values: np.ndarray,
    group_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.asarray([int(np.count_nonzero(labels == component)) for component in range(2)], dtype=np.int64)
    weighted_mass = np.asarray([float(group_weights[labels == component].sum()) for component in range(2)], dtype=np.float64)
    effective = np.asarray([_effective_size(group_weights[labels == component]) for component in range(2)], dtype=np.float64)
    source_counts = np.asarray(
        [
            [int(np.count_nonzero((labels == component) & (source_values == source))) for source in ("official", "p1")]
            for component in range(2)
        ],
        dtype=np.int64,
    )
    return counts, weighted_mass, effective, source_counts


def _fit_mixture_class(
    observations: np.ndarray,
    source_values: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int,
    covariance: np.ndarray,
    random_assignment: bool = False,
    labels_override: np.ndarray | None = None,
) -> MixtureClass:
    group_count, dimension = observations.shape
    empty_centers = np.zeros((2, dimension), dtype=np.float64)
    empty_weights = np.asarray([1.0, 0.0], dtype=np.float64)
    if group_count < 40:
        return MixtureClass(empty_centers, empty_weights, False, "class_support_below_40", np.zeros(2, dtype=np.int64), np.zeros(2), np.zeros((2, 2), dtype=np.int64), 0.0)
    scaled_weights = weights * (group_count / float(weights.sum()))
    try:
        if labels_override is not None:
            component_labels = np.asarray(labels_override, dtype=np.int64).copy()
        else:
            fitted = KMeans(n_clusters=2, n_init=5, random_state=int(seed), algorithm="lloyd").fit(
                observations, sample_weight=scaled_weights
            )
            component_labels = np.asarray(fitted.labels_, dtype=np.int64)
        if random_assignment:
            component_labels = component_labels.copy()
            for source in ("official", "p1"):
                selected = np.flatnonzero(source_values == source)
                domain = f"R09-C04-RANDOM|{int(seed)}|{source}".encode("utf-8")
                source_seed = int.from_bytes(hashlib.sha256(domain).digest()[:8], "little")
                rng = np.random.Generator(np.random.PCG64(source_seed))
                component_labels[selected] = rng.permutation(component_labels[selected])
    except Exception:
        return MixtureClass(empty_centers, empty_weights, False, "cluster_fit_failed", np.zeros(2, dtype=np.int64), np.zeros(2), np.zeros((2, 2), dtype=np.int64), 0.0)
    if component_labels.shape != (group_count,) or set(np.unique(component_labels)) != {0, 1}:
        return MixtureClass(empty_centers, empty_weights, False, "empty_or_degenerate_component", np.bincount(component_labels, minlength=2), np.zeros(2), np.zeros((2, 2), dtype=np.int64), 0.0)
    counts, masses, effective, source_counts = _component_summary(component_labels, source_values, scaled_weights)
    occupancy = masses / float(masses.sum())
    if np.any(counts < 20):
        reason = "component_distinct_prompt_support_below_20"
    elif np.any(effective < 16.0):
        reason = "component_effective_support_below_16"
    elif np.any(source_counts < 5):
        reason = "component_source_support_below_5"
    elif np.any((occupancy < 0.20) | (occupancy > 0.80)):
        reason = "component_weighted_occupancy_outside_bounds"
    else:
        reason = "supported"
    if reason != "supported":
        return MixtureClass(empty_centers, empty_weights, False, reason, counts, effective, source_counts, 0.0)
    masses = np.asarray([scaled_weights[component_labels == component].sum() for component in range(2)], dtype=np.float64)
    weights_out = (masses + 15.0) / (masses.sum() + 30.0)
    centers = np.stack(
        [np.average(observations[component_labels == component], axis=0, weights=scaled_weights[component_labels == component]) for component in range(2)],
        axis=0,
    )
    shrunken = centers * (masses / (masses + 30.0))[:, None]
    shrunken -= np.average(shrunken, axis=0, weights=weights_out)[None, :]
    if np.linalg.norm(shrunken[0] - shrunken[1]) <= 1e-12:
        return MixtureClass(empty_centers, empty_weights, False, "coincident_component_centers", counts, effective, source_counts, 0.0)
    try:
        factor = np.linalg.cholesky(_symmetrize(covariance))
        solved = solve_triangular(factor, shrunken.T, lower=True, check_finite=False)
        norms = np.sqrt(np.einsum("ij,ij->j", solved, solved, optimize=True))
    except np.linalg.LinAlgError:
        return MixtureClass(empty_centers, empty_weights, False, "pooled_covariance_not_spd", counts, effective, source_counts, 0.0)
    largest = float(np.max(norms))
    if largest > 1.0:
        shrunken *= 1.0 / largest
    difference = solve_triangular(
        factor,
        shrunken[0] - shrunken[1],
        lower=True,
        check_finite=False,
    )
    mahalanobis_separation = float(np.linalg.norm(difference))
    separation = float(np.sqrt(weights_out[0] * weights_out[1]) * mahalanobis_separation)
    return MixtureClass(shrunken, weights_out, True, "supported", counts, effective, source_counts, separation)


def _fit_mixtures(moments: RandomEffectsMoments, *, seed: int) -> tuple[tuple[MixtureClass, ...], tuple[MixtureClass, ...]]:
    sources = np.asarray(moments.group_sources, dtype=object)
    results: list[MixtureClass] = []
    random_results: list[MixtureClass] = []
    for class_index in range(NUM_CLASSES):
        centered = moments.group_residual_values[:, class_index, :]
        class_center = np.average(centered, axis=0, weights=moments.group_weights)
        observations = centered - class_center
        class_seed = int(seed) + 17 * class_index
        covariance = moments.sigma_c02[class_index] + moments.P
        if len(observations) < 40:
            mixture = _fit_mixture_class(
                observations,
                sources,
                moments.group_weights,
                seed=class_seed,
                covariance=covariance,
            )
            random_fit = MixtureClass(
                mixture.centers.copy(), mixture.weights.copy(), False, mixture.reason,
                mixture.component_counts.copy(), mixture.component_effective_sizes.copy(),
                mixture.component_source_counts.copy(), mixture.separation,
            )
        else:
            scaled_weights = moments.group_weights * (len(observations) / moments.group_weights.sum())
            try:
                fitted = KMeans(
                    n_clusters=2,
                    n_init=5,
                    random_state=class_seed,
                    algorithm="lloyd",
                ).fit(observations, sample_weight=scaled_weights)
                fitted_labels = np.asarray(fitted.labels_, dtype=np.int64)
                mixture = _fit_mixture_class(
                    observations,
                    sources,
                    moments.group_weights,
                    seed=class_seed,
                    covariance=covariance,
                    labels_override=fitted_labels,
                )
                random_fit = _fit_mixture_class(
                    observations,
                    sources,
                    moments.group_weights,
                    seed=class_seed,
                    covariance=covariance,
                    random_assignment=True,
                    labels_override=fitted_labels,
                )
            except Exception:
                empty = _fit_mixture_class(
                    observations[:0],
                    sources[:0],
                    moments.group_weights[:0],
                    seed=class_seed,
                    covariance=covariance,
                )
                mixture = MixtureClass(
                    empty.centers, empty.weights, False, "cluster_fit_failed",
                    empty.component_counts, empty.component_effective_sizes,
                    empty.component_source_counts, 0.0,
                )
                random_fit = MixtureClass(
                    mixture.centers.copy(), mixture.weights.copy(), False, mixture.reason,
                    mixture.component_counts.copy(), mixture.component_effective_sizes.copy(),
                    mixture.component_source_counts.copy(), mixture.separation,
                )
        results.append(mixture)
        random_results.append(random_fit)
    return tuple(results), tuple(random_results)


def _mixture_logits(
    values: np.ndarray,
    moments: RandomEffectsMoments,
    covariances: np.ndarray,
    mixtures: Sequence[MixtureClass],
    *,
    nu: float = STUDENT_DF,
) -> np.ndarray:
    """Score C04 with Student-t scale from each full marginal ``Sigma + P``."""
    points = _validate_numeric_rows(values, name="values")
    scores = np.empty((len(points), NUM_CLASSES), dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        covariance = covariances[class_index] + moments.P
        scale = student_t_scale_from_covariance(covariance, nu)
        mixture = mixtures[class_index]
        if not mixture.supported:
            scores[:, class_index] = student_t_log_density(
                points, moments.class_means[class_index], scale, nu
            )
            continue
        component_scores = np.stack(
            [
                math.log(float(mixture.weights[component]))
                + student_t_log_density(
                    points,
                    moments.class_means[class_index] + mixture.centers[component],
                    scale,
                    nu,
                )
                for component in range(2)
            ],
            axis=1,
        )
        scores[:, class_index] = logsumexp(component_scores, axis=1)
    if not np.isfinite(scores).all():
        raise FloatingPointError("C04 mixture logits are nonfinite")
    return scores


def fit_track_c_model(
    moments: RandomEffectsMoments,
    *,
    config: str,
    seed: int = DEFAULT_SEED,
    c05_rows: pd.DataFrame | None = None,
) -> TrackCModel:
    """Fit one frozen Track C covariance arm from shared split moments."""
    if config not in CONFIGS:
        raise ValueError(f"Unknown Track C config: {config!r}")
    if config == "R09-C01":
        covariances = np.repeat(moments.W_star[None, :, :], NUM_CLASSES, axis=0)
        model = TrackCModel(config, moments, covariances)
    elif config in {"R09-C02", "R09-C03"}:
        covariances = moments.sigma_c02.copy()
        model = TrackCModel(config, moments, covariances)
    elif config == "R09-C04":
        covariances = moments.sigma_c02.copy()
        mixtures, random_mixtures = _fit_mixtures(moments, seed=int(seed))
        model = TrackCModel(
            config,
            moments,
            covariances,
            mixtures=mixtures,
            random_mixtures=random_mixtures,
            mixture_supported_classes=sum(item.supported for item in mixtures),
        )
    else:
        if c05_rows is None:
            raise ValueError("C05 fitting requires metadata for the stratified prompt jackknife")
        c05 = fit_c05_covariances(moments, c05_rows)
        model = TrackCModel(config, moments, c05.sigma.copy(), c05=c05)
    marginal = model.covariances + moments.P[None, :, :]
    signs_and_logdet = [np.linalg.slogdet(_symmetrize(value)) for value in marginal]
    if any(sign <= 0.0 or not np.isfinite(value) for sign, value in signs_and_logdet):
        raise FloatingPointError("Track C marginal covariance has an invalid log determinant")
    logdet_values = np.asarray([value for _sign, value in signs_and_logdet], dtype=np.float64)
    if config == "R09-C05":
        logdet_lower = marginal.shape[2] * math.log(0.0025 * moments.h)
        logdet_upper = marginal.shape[2] * math.log(100.0 * moments.h)
    else:
        logdet_lower = marginal.shape[2] * math.log(0.01 * moments.h)
        logdet_upper = marginal.shape[2] * math.log(40.0 * moments.h)
    if np.any(logdet_values < logdet_lower - 1e-9) or np.any(logdet_values > logdet_upper + 1e-9):
        raise FloatingPointError("Track C marginal log determinant escaped the frozen spectral bounds")
    adjusted_diagonal = np.diagonal(moments.E_adjusted, axis1=1, axis2=2)
    diagonal_scale = np.maximum(np.abs(adjusted_diagonal.mean(axis=0)), 1e-12)
    model.diagnostics.update(
        {
            "config": config,
            "effective_prompt_count": float(moments.n_eff),
            "P_spectrum": np.linalg.eigvalsh(moments.P),
            "W_spectrum": np.linalg.eigvalsh(moments.W_star),
            "sigma_spectra": np.stack([np.linalg.eigvalsh(value) for value in model.covariances]),
            "marginal_log_determinants": logdet_values,
            "marginal_log_determinant_bounds": (float(logdet_lower), float(logdet_upper)),
            "P_rank": int(np.count_nonzero(np.linalg.eigvalsh(moments.P) > 1e-12 * max(1.0, moments.h))),
            "W_rank": int(np.count_nonzero(np.linalg.eigvalsh(moments.W_star) > 0.0)),
            "active_clipping": {
                "P_low": int(moments.diagnostics["P_clip"]["clipped_low"]),
                "P_high": int(moments.diagnostics["P_clip"]["clipped_high"]),
                "W_low": int(moments.diagnostics["W_clip"]["clipped_low"]),
                "W_high": int(moments.diagnostics["W_clip"]["clipped_high"]),
            },
            "variance_heterogeneity": {
                "class_diagonal_cv_mean": float(np.mean(adjusted_diagonal.std(axis=0) / diagonal_scale)),
                "class_diagonal_max_range": float(np.max(np.ptp(adjusted_diagonal, axis=0))),
            },
            "class_support": moments.class_support.copy(),
            "p2_support": moments.p2_support.copy(),
        }
    )
    if config == "R09-C04":
        model.diagnostics["mixture_fallback_classes"] = [
            int(index) for index, value in enumerate(model.mixtures) if not value.supported
        ]
        model.diagnostics["mixture_fallback_reasons"] = [
            value.reason for value in model.mixtures if not value.supported
        ]
        model.diagnostics["mixture_weighted_center_separation"] = np.asarray(
            [value.separation for value in model.mixtures], dtype=np.float64
        )
        model.diagnostics["random_assignment_weighted_center_separation"] = np.asarray(
            [value.separation for value in model.random_mixtures], dtype=np.float64
        )
    return model


def predict_track_c_model(
    model: TrackCModel,
    values: np.ndarray,
    *,
    include_c04_controls: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return logits/probabilities for one fitted arm and its registered controls."""
    points = _validate_numeric_rows(values, name="values")
    if model.config in {"R09-C01", "R09-C02", "R09-C03", "R09-C05"}:
        logits = gaussian_logits(points, model.moments.class_means, model.covariances + model.moments.P[None, :, :])
        probabilities = probabilities_from_logits(logits)
        return {model.config: (logits, probabilities)}
    if model.config == "R09-C04":
        if not model.mixtures or not model.random_mixtures:
            raise ValueError("C04 model is missing its fitted mixtures")
        main_logits = _mixture_logits(points, model.moments, model.covariances, model.mixtures)
        marginal_covariances = model.covariances + model.moments.P[None, :, :]
        one_logits = student_t_logits(points, model.moments.class_means, marginal_covariances)
        result = {
            "R09-C04": (main_logits, probabilities_from_logits(main_logits)),
            "R09-C04-1COMP": (one_logits, probabilities_from_logits(one_logits)),
        }
        if include_c04_controls:
            random_logits = _mixture_logits(points, model.moments, model.covariances, model.random_mixtures)
            result["R09-C04-RANDOM"] = (random_logits, probabilities_from_logits(random_logits))
        return result
    raise ValueError(f"Unsupported model config: {model.config!r}")


def _canonical_oof(
    rows: pd.DataFrame,
    indices: np.ndarray,
    fold: int,
    y_true: np.ndarray,
    logits: np.ndarray,
    probabilities: np.ndarray,
    *,
    pair_code: int | None = None,
) -> pd.DataFrame:
    ids = _ids(rows)
    prompts = _prompt_ids(rows)
    if pair_code is None:
        target_folds = np.full(len(indices), int(fold), dtype=np.int64)
    else:
        fold_column = "fold" if "fold" in rows.columns else "r06_dev_fold"
        if fold_column not in rows.columns:
            raise ValueError("Pair predictions require each target row's frozen Dev fold")
        all_folds = pd.to_numeric(rows[fold_column], errors="raise").to_numpy(dtype=np.int64)
        target_folds = all_folds[indices]
        if np.any((target_folds < 0) | (target_folds > 4)):
            raise ValueError("Inner pair predictions must retain the actual target Dev fold")
    frame = pd.DataFrame(
        {
            "id": ids[indices].astype(str),
            "prompt_id": prompts[indices].astype(str),
            "fold": target_folds,
            "y_true": y_true.astype(np.int64),
        }
    )
    if pair_code is not None:
        frame["pair_code"] = np.full(len(indices), int(pair_code), dtype=np.int64)
    for class_index in range(NUM_CLASSES):
        frame[f"prob_{class_index}"] = probabilities[:, class_index]
    for class_index, label in enumerate(contracts.LABELS):
        frame[f"prob_{label}"] = probabilities[:, class_index]
    for class_index in range(NUM_CLASSES):
        frame[f"logit_{class_index}"] = logits[:, class_index]
    frame["scope_tag"] = contracts.SCOPE_TAG
    frame["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
    return frame.sort_values("id", kind="stable").reset_index(drop=True)


def fit_predict_track_c_split(
    projection: TrackCProjection | np.ndarray,
    rows: pd.DataFrame,
    *,
    eval_indices: Sequence[int] | np.ndarray,
    fold: int,
    pair_code: int | None = None,
    config: str | None = None,
    complete_row_indices: Sequence[int] | np.ndarray | None = None,
    p2_indices: Sequence[int] | np.ndarray = (),
    mean_row_indices: Sequence[int] | np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
    row_weights: np.ndarray | None = None,
    include_c04_controls: bool = True,
) -> TrackCSplitResult:
    """Fit moments and score one held-out slice as independent passages."""
    if isinstance(projection, TrackCProjection):
        projected = projection.projected
        complete = projection.complete_row_indices if complete_row_indices is None else complete_row_indices
        p2_rows = projection.p2_indices if len(np.asarray(p2_indices)) == 0 else p2_indices
        mean_rows = None if mean_row_indices is None else mean_row_indices
    else:
        projected = np.asarray(projection, dtype=np.float64)
        if complete_row_indices is None:
            raise ValueError("complete_row_indices is required when projected rows are passed directly")
        complete = complete_row_indices
        p2_rows = p2_indices
        mean_rows = mean_row_indices
    points = _validate_numeric_rows(projected, name="projected", n_rows=len(rows))
    eval_rows = _as_indices(eval_indices, name="eval_indices", size=len(rows))
    labels = _class_indices(rows)
    eval_roles = _source_roles(rows)
    if any(eval_roles[index] != "official" for index in eval_rows):
        raise ValueError("Track C OOF scoring is restricted to Official rows")
    if len(set(eval_rows) & set(complete)) or len(set(eval_rows) & set(p2_rows)):
        raise ValueError("Scored rows must be excluded from all fitting partitions")
    requested = CONFIGS if config is None else (str(config),)
    if any(name not in CONFIGS for name in requested):
        raise ValueError("Unknown Track C configuration requested")
    oof: dict[str, pd.DataFrame] = {}
    models: dict[str, TrackCModel] = {}
    fit_artifacts: dict[str, dict[str, str]] = {}
    provenance_dags: dict[str, track_d.ProvenanceDAG] = {}
    diagnostics: dict[str, Any] = {"fold": int(fold), "evaluated_rows": int(len(eval_rows)), "configs": {}}
    for name in requested:
        moments = estimate_random_effects_moments(
            points,
            rows,
            complete_row_indices=complete,
            p2_indices=p2_rows,
            mean_row_indices=mean_rows,
            row_weights=row_weights,
            break_pairing=name == "R09-C03",
            pairing_seed=int(seed),
        )
        model = fit_track_c_model(
            moments,
            config=name,
            seed=int(seed),
            c05_rows=rows if name == "R09-C05" else None,
        )
        predictions = predict_track_c_model(model, points[eval_rows], include_c04_controls=include_c04_controls)
        for output_name, (logits, probabilities) in predictions.items():
            oof[output_name] = _canonical_oof(
                rows,
                eval_rows,
                int(fold),
                labels[eval_rows],
                logits,
                probabilities,
                pair_code=pair_code,
            )
        if isinstance(projection, TrackCProjection) and name in {"R09-C02", "R09-C04"}:
            fit_artifacts[name], provenance_dags[name] = _split_fit_lineage(
                projection,
                rows,
                eval_rows,
                fold=int(fold),
                pair_code=pair_code,
                seed=int(seed),
                voter=name,
                model=model,
                logits=predictions[name][0],
            )
        models[name] = model
        diagnostics["configs"][name] = {
            "effective_degrees_of_freedom": float(moments.n_eff - 1.0),
            "covariance_spectra": model.diagnostics["sigma_spectra"],
            "per_class_support": model.diagnostics["class_support"],
            "mixture_supported_classes": int(model.mixture_supported_classes),
            "c05": None if model.c05 is None else model.c05.diagnostics,
        }
    return TrackCSplitResult(
        oof=oof,
        models=models,
        diagnostics=diagnostics,
        fit_artifacts=fit_artifacts,
        provenance_dags=provenance_dags,
    )


def _row_pool_indices(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    roles = _source_roles(rows)
    if "fold" in rows.columns:
        folds = pd.to_numeric(rows["fold"], errors="raise").to_numpy(dtype=np.int64)
    elif "r06_dev_fold" in rows.columns:
        folds = pd.to_numeric(rows["r06_dev_fold"], errors="raise").to_numpy(dtype=np.int64)
    else:
        raise ValueError("run_track_c_cv requires a fold or r06_dev_fold column")
    official = np.flatnonzero(roles == "official").astype(np.int64)
    p1 = np.flatnonzero(roles == "p1").astype(np.int64)
    p2 = np.flatnonzero(roles == "p2").astype(np.int64)
    return official, p1, p2, folds


def _pair_code(left: int, right: int) -> int:
    a, b = sorted((int(left), int(right)))
    if a == b:
        raise ValueError("Inner pair folds must be distinct")
    return 5 * a + b + 1


def _combine_oof(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    result = pd.concat(parts, ignore_index=True)
    if result["id"].duplicated().any():
        raise ValueError("OOF assembly found duplicate canonical IDs")
    return result.sort_values("id", kind="stable").reset_index(drop=True)


def _publish_split_artifacts(
    oof: Mapping[str, pd.DataFrame],
    diagnostics: Mapping[str, Any],
    *,
    artifact_dir: str | pathlib.Path,
    project_root: str | pathlib.Path,
) -> dict[str, str]:
    root = pathlib.Path(artifact_dir)
    hashes: dict[str, str] = {}
    for name, frame in oof.items():
        safe_name = name.casefold().replace("-", "_")
        hashes[f"oof:{name}"] = contracts.write_immutable_parquet(
            root / f"{safe_name}.parquet", frame, "r09_oof_parquet", project_root=project_root
        )
    hashes["diagnostics"] = contracts.write_immutable_json(
        root / "diagnostics.json", _json_safe(diagnostics), "r09_report_json", project_root=project_root
    )
    return hashes


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _parameter_sha256(value: Any) -> str:
    """Hash fitted parameters with stable, typed FP64 array bytes."""
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"array\0")
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(repr(tuple(array.shape)).encode("ascii"))
            if array.dtype.hasobject:
                for element in array.flat:
                    visit(element)
            else:
                digest.update(array.tobytes(order="C"))
        elif isinstance(item, np.generic):
            visit(item.item())
        elif isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda value: str(value)):
                visit(str(key))
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(b"sequence\0")
            digest.update(str(len(item)).encode("ascii"))
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(b"scalar\0")
            digest.update(json.dumps(item, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8"))
        else:
            raise TypeError(f"Unsupported fitted parameter type for hashing: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


def _scaler_parameters(scaler: Any) -> dict[str, Any]:
    return {
        "mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scale": np.asarray(scaler.scale_, dtype=np.float64),
        "var": np.asarray(scaler.var_, dtype=np.float64),
        "n_samples_seen": np.asarray(scaler.n_samples_seen_),
    }


def _pca_parameters(pca: PCA) -> dict[str, Any]:
    return {
        "components": np.asarray(pca.components_, dtype=np.float64),
        "mean": np.asarray(pca.mean_, dtype=np.float64),
        "explained_variance": np.asarray(pca.explained_variance_, dtype=np.float64),
        "explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "singular_values": np.asarray(pca.singular_values_, dtype=np.float64),
        "noise_variance": float(pca.noise_variance_),
        "n_components": int(pca.n_components_),
        "whiten": bool(pca.whiten),
    }


def _carrier_parameter_sha256(projection: TrackCProjection) -> str:
    carrier = projection.carrier
    backbones: dict[str, Any] = {}
    for backbone in carrier.backbones:
        fitted = carrier.per_backbone[backbone]
        backbones[backbone] = {
            "width": int(fitted.width),
            "block_keys": tuple(tuple(map(int, key)) for key in fitted.block_keys),
            "block_slices": {
                str(key): (int(section.start), int(section.stop))
                for key, section in fitted.block_slices.items()
            },
            "scaler": _scaler_parameters(fitted.scaler),
            "pca": _pca_parameters(fitted.pca),
            "difference_scalers": {
                str(key): _scaler_parameters(scaler)
                for key, scaler in fitted.diff_scalers.items()
            },
            "active_differences": tuple(tuple(map(int, value)) for value in fitted.active_differences),
        }
    return _parameter_sha256({
        "component": "r09.track_c_generative.fold_carrier_and_pca",
        "backbones": tuple(carrier.backbones),
        "widths": tuple(map(int, carrier.widths)),
        "representation": str(carrier.representation),
        "prep_seed": int(carrier.prep_seed),
        "backbone_fits": backbones,
        "track_c_pca": _pca_parameters(projection.pca),
    })


def _mixture_parameters(mixture: MixtureClass) -> dict[str, Any]:
    return {
        "centers": np.asarray(mixture.centers, dtype=np.float64),
        "weights": np.asarray(mixture.weights, dtype=np.float64),
        "supported": bool(mixture.supported),
        "reason": str(mixture.reason),
        "component_counts": np.asarray(mixture.component_counts, dtype=np.int64),
        "component_effective_sizes": np.asarray(mixture.component_effective_sizes, dtype=np.float64),
        "component_source_counts": np.asarray(mixture.component_source_counts, dtype=np.int64),
        "separation": float(mixture.separation),
    }


def _model_parameter_sha256(model: TrackCModel) -> str:
    moments = model.moments
    payload: dict[str, Any] = {
        "component": "r09.track_c_generative.class_conditional_density",
        "config": model.config,
        "student_df": STUDENT_DF,
        "class_means": np.asarray(moments.class_means, dtype=np.float64),
        "prompt_covariance_P": np.asarray(moments.P, dtype=np.float64),
        "within_covariance_W_star": np.asarray(moments.W_star, dtype=np.float64),
        "class_covariances": np.asarray(model.covariances, dtype=np.float64),
        "effective_prompt_count": float(moments.n_eff),
        "shrinkage_scale_h": float(moments.h),
    }
    if model.mixtures:
        payload["mixtures"] = tuple(_mixture_parameters(value) for value in model.mixtures)
        payload["random_assignment_mixtures"] = tuple(
            _mixture_parameters(value) for value in model.random_mixtures
        )
    if model.c05 is not None:
        payload["c05"] = {
            "L": np.asarray(model.c05.L, dtype=np.float64),
            "U": np.asarray(model.c05.U, dtype=np.float64),
            "shrinkage": np.asarray(model.c05.shrinkage, dtype=np.float64),
            "brackets": np.asarray(model.c05.brackets, dtype=np.float64),
        }
    return _parameter_sha256(payload)


def _split_fit_lineage(
    projection: TrackCProjection,
    rows: pd.DataFrame,
    eval_indices: np.ndarray,
    *,
    fold: int,
    pair_code: int | None,
    seed: int,
    voter: str,
    model: TrackCModel,
    logits: np.ndarray,
) -> tuple[dict[str, str], track_d.ProvenanceDAG]:
    """Attach parameter digests and a split DAG to the actual fitted arm."""
    row_ids = _ids(rows).astype(str)
    prompt_ids = _prompt_ids(rows).astype(str)
    roles = _source_roles(rows)
    fold_column = "fold" if "fold" in rows.columns else "r06_dev_fold"
    if fold_column not in rows.columns:
        raise ValueError("Fitter provenance requires frozen Dev fold metadata")
    folds = pd.to_numeric(rows[fold_column], errors="raise").to_numpy(dtype=np.int64)
    if pair_code is None:
        excluded = [int(fold)]
        if set(folds[eval_indices]) != {int(fold)}:
            raise ValueError("Outer fitter predictions do not match the declared target fold")
    else:
        excluded = sorted(set(map(int, folds[eval_indices])))
        if len(excluded) != 2 or track_d.exclusion_pair_code(*excluded) != int(pair_code):
            raise ValueError("Inner fitter predictions do not match the symmetric pair code")

    carrier_indices = np.concatenate((projection.official_train_indices, projection.p1_indices))
    model_indices = np.concatenate((carrier_indices, projection.p2_indices))
    carrier_fit_ids = sorted(row_ids[carrier_indices].tolist())
    model_fit_ids = sorted(row_ids[model_indices].tolist())
    carrier_fit_prompts = sorted(set(prompt_ids[carrier_indices].tolist()))
    model_fit_prompts = sorted(set(prompt_ids[model_indices].tolist()))
    p1_fit_ids = sorted(row_ids[projection.p1_indices].tolist())
    external_model_ids = sorted(row_ids[model_indices[roles[model_indices] != "official"]].tolist())
    producer = f"r09.track_c_generative.{voter}"
    fit_artifacts = {
        "carrier_sha256": _carrier_parameter_sha256(projection),
        "model_sha256": _model_parameter_sha256(model),
        "producer": producer,
    }
    dag = track_d.ProvenanceDAG()
    carrier_node = track_d._add_provenance_node(
        dag,
        voter=voter,
        scope="carrier_fit",
        excluded=excluded,
        target=None,
        fit_ids=carrier_fit_ids,
        fit_prompts=carrier_fit_prompts,
        pred_ids=[],
        pred_prompts=[],
        seed=seed,
        parents=[],
        payload={"actual_carrier_parameters_sha256": fit_artifacts["carrier_sha256"]},
        metadata={"fit_artifact_sha256": fit_artifacts["carrier_sha256"],
                  "fit_producer": producer, "expected_external_ids": p1_fit_ids},
    )
    is_inner = pair_code is not None
    fit_scope = "inner_pair_fit" if is_inner else "outer_fit"
    fit_metadata: dict[str, Any] = {
        "fit_artifact_sha256": fit_artifacts["model_sha256"],
        "fit_producer": producer,
        "expected_external_ids": external_model_ids,
    }
    if is_inner:
        fit_metadata["pair_code"] = int(pair_code)
    else:
        fit_metadata["outer_fold"] = int(fold)
    fit_node = track_d._add_provenance_node(
        dag,
        voter=voter,
        scope=fit_scope,
        excluded=excluded,
        target=None,
        fit_ids=model_fit_ids,
        fit_prompts=model_fit_prompts,
        pred_ids=[],
        pred_prompts=[],
        seed=seed,
        parents=[carrier_node["artifact_sha256"]],
        payload={"actual_model_parameters_sha256": fit_artifacts["model_sha256"]},
        metadata=fit_metadata,
    )

    if is_inner:
        for target in excluded:
            target_indices = eval_indices[folds[eval_indices] == target]
            target_indices = target_indices[np.argsort(row_ids[target_indices], kind="stable")]
            local_lookup = {int(value): index for index, value in enumerate(eval_indices)}
            local_indices = np.asarray([local_lookup[int(value)] for value in target_indices], dtype=np.int64)
            z_target = np.ascontiguousarray(logits[local_indices], dtype=np.float64)
            target_ids = row_ids[target_indices].tolist()
            outer_fold = next(value for value in excluded if value != int(target))
            logit_digest = track_d.nested.canonical_logits_sha256(z_target)
            node = track_d._add_provenance_node(
                dag,
                voter=voter,
                scope="directed_inner_slice",
                excluded=excluded,
                target=int(target),
                fit_ids=model_fit_ids,
                fit_prompts=model_fit_prompts,
                pred_ids=target_ids,
                pred_prompts=prompt_ids[target_indices].tolist(),
                seed=seed,
                parents=[fit_node["artifact_sha256"]],
                payload={"logits_sha256": logit_digest},
                metadata={
                    "outer_fold": int(outer_fold),
                    "pair_code": int(pair_code),
                    "logits_sha256": logit_digest,
                    "fit_set_sha256": track_d._array_sha256(np.asarray(model_fit_ids, dtype="U")),
                    "expected_external_ids": external_model_ids,
                },
            )
            dag.add_directed_slice(
                outer_fold=int(outer_fold),
                target_fold=int(target),
                ids=target_ids,
                prediction_digests={voter: node["artifact_sha256"]},
                pair_code=int(pair_code),
            )
    else:
        target_indices = eval_indices[np.argsort(row_ids[eval_indices], kind="stable")]
        local_lookup = {int(value): index for index, value in enumerate(eval_indices)}
        local_indices = np.asarray([local_lookup[int(value)] for value in target_indices], dtype=np.int64)
        z_target = np.ascontiguousarray(logits[local_indices], dtype=np.float64)
        logit_digest = track_d.nested.canonical_logits_sha256(z_target)
        track_d._add_provenance_node(
            dag,
            voter=voter,
            scope="outer_prediction",
            excluded=excluded,
            target=int(fold),
            fit_ids=model_fit_ids,
            fit_prompts=model_fit_prompts,
            pred_ids=row_ids[target_indices].tolist(),
            pred_prompts=prompt_ids[target_indices].tolist(),
            seed=seed,
            parents=[fit_node["artifact_sha256"]],
            payload={"logits_sha256": logit_digest},
            metadata={"outer_fold": int(fold), "logits_sha256": logit_digest,
                      "expected_external_ids": external_model_ids},
        )
    return fit_artifacts, dag


def _candidate_prediction_bundle(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values("id", kind="stable").reset_index(drop=True)
    labels = ordered["y_true"].to_numpy(dtype=np.int64)
    return {
        "ids": ordered["id"].astype(str).tolist(),
        "y": labels.copy(),
        "labels": labels.copy(),
        "logits": ordered[[f"logit_{index}" for index in range(NUM_CLASSES)]].to_numpy(dtype=np.float64),
    }


def run_track_c_cv(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    rows: pd.DataFrame,
    *,
    d: int = DEFAULT_DIMENSION,
    seed: int = DEFAULT_SEED,
    representation: str = "all_depths_diffs",
    include_inner_pairs: bool = False,
    artifact_dir: str | pathlib.Path | None = None,
    project_root: str | pathlib.Path = ".",
) -> TrackCCVResult:
    """Run five outer folds and optionally all pair-excluded inner fits."""
    if not isinstance(rows, pd.DataFrame) or rows.columns.duplicated().any():
        raise ValueError("rows must be a DataFrame with unique columns")
    official, p1, p2, fold_values = _row_pool_indices(rows)
    if set(np.unique(fold_values[official])) != set(range(5)):
        raise ValueError("Official rows must have the frozen five-fold roster")
    _validated_complete_groups(rows, official)
    labels = _class_indices(rows)
    prompts = _prompt_ids(rows)
    for prompt in sorted(set(prompts[official])):
        members = official[prompts[official] == prompt]
        if len(np.unique(fold_values[members])) != 1:
            raise ValueError(f"Official prompt {prompt!r} crosses frozen folds")
    official_prompt_count = len(set(prompts[official]))
    if official_prompt_count != 50:
        raise ValueError(f"Official OOF roster must contain 50 prompts, got {official_prompt_count}")
    for fold in range(5):
        held = official[fold_values[official] == fold]
        if len(held) != 180 or not np.array_equal(
            np.bincount(labels[held], minlength=NUM_CLASSES), np.full(NUM_CLASSES, 10, dtype=np.int64)
        ):
            raise ValueError(f"Official fold {fold} must contain 10 complete prompts and 180 rows")
    outer_parts: dict[str, list[pd.DataFrame]] = {name: [] for name in OUTPUT_CONFIGS}
    diagnostics: dict[str, Any] = {"outer": {}, "inner_pair_codes": []}
    panel_candidates = ("R09-C02", "R09-C04")
    candidate_dags = {name: track_d.ProvenanceDAG() for name in panel_candidates}
    candidate_fit_artifacts: dict[str, dict[str, dict[str, str]]] = {
        name: {} for name in panel_candidates
    }
    candidate_inner_parts: dict[str, dict[int, list[pd.DataFrame]]] = {
        name: {fold: [] for fold in range(5)} for name in panel_candidates
    }
    for fold in range(5):
        eval_indices = official[fold_values[official] == fold]
        train_indices = official[fold_values[official] != fold]
        projection = fit_track_c_projection(
            raw_by_backbone,
            rows,
            official_train_indices=train_indices,
            p1_indices=p1,
            p2_indices=p2,
            excluded_fold_indices=eval_indices,
            d=d,
            prep_seed=int(seed) + fold,
            representation=representation,
        )
        split = fit_predict_track_c_split(
            projection,
            rows,
            eval_indices=eval_indices,
            fold=fold,
            seed=int(seed) + fold,
        )
        for name in OUTPUT_CONFIGS:
            if name in split.oof:
                outer_parts[name].append(split.oof[name])
        for name in panel_candidates:
            if name in split.provenance_dags:
                local_dag = split.provenance_dags[name]
                candidate_dags[name].nodes.extend(local_dag.nodes)
                candidate_dags[name].directed_slices.extend(local_dag.directed_slices)
                candidate_fit_artifacts[name][f"outer_fold:{fold}"] = split.fit_artifacts[name]
        diagnostics["outer"][str(fold)] = {
            "projection": projection.diagnostics,
            "split": split.diagnostics,
        }
    outer_oof = {name: _combine_oof(parts) for name, parts in outer_parts.items() if parts}
    inner_oof: dict[int, dict[str, pd.DataFrame]] = {}
    if include_inner_pairs:
        for left, right in itertools.combinations(range(5), 2):
            code = _pair_code(left, right)
            excluded = official[np.isin(fold_values[official], (left, right))]
            train = official[~np.isin(fold_values[official], (left, right))]
            projection = fit_track_c_projection(
                raw_by_backbone,
                rows,
                official_train_indices=train,
                p1_indices=p1,
                p2_indices=p2,
                excluded_fold_indices=excluded,
                d=d,
                prep_seed=int(seed) + code,
                representation=representation,
            )
            split = fit_predict_track_c_split(
                projection,
                rows,
                eval_indices=excluded,
                fold=code,
                pair_code=code,
                seed=int(seed) + code,
            )
            inner_oof[code] = split.oof
            for name in panel_candidates:
                if name not in split.provenance_dags:
                    continue
                local_dag = split.provenance_dags[name]
                candidate_dags[name].nodes.extend(local_dag.nodes)
                candidate_dags[name].directed_slices.extend(local_dag.directed_slices)
                candidate_fit_artifacts[name][f"inner_pair:{code}"] = split.fit_artifacts[name]
                pair_frame = split.oof[name]
                for target in (left, right):
                    other = right if target == left else left
                    candidate_inner_parts[name][other].append(
                        pair_frame.loc[pair_frame["fold"].eq(target)].copy()
                    )
            diagnostics["inner_pair_codes"].append(code)
    hashes: dict[str, str] = {}
    if artifact_dir is not None:
        hashes.update(
            _publish_split_artifacts(
                outer_oof,
                diagnostics,
                artifact_dir=artifact_dir,
                project_root=project_root,
            )
        )
        for code, tables in inner_oof.items():
            hashes.update(
                _publish_split_artifacts(
                    tables,
                    {"pair_code": code, "diagnostics": diagnostics},
                    artifact_dir=pathlib.Path(artifact_dir) / f"inner-{code}",
                    project_root=project_root,
                )
            )
    g_candidate_bundles: dict[str, dict[str, Any]] = {}
    if include_inner_pairs:
        for name in panel_candidates:
            if len(candidate_fit_artifacts[name]) != 15:
                raise ValueError(f"{name} is missing one or more actual inner/outer fit artifacts")
            inner_bundles = {
                outer_fold: _candidate_prediction_bundle(_combine_oof(candidate_inner_parts[name][outer_fold]))
                for outer_fold in range(5)
            }
            outer_bundles = {
                outer_fold: _candidate_prediction_bundle(
                    outer_oof[name].loc[outer_oof[name]["fold"].eq(outer_fold)].copy()
                )
                for outer_fold in range(5)
            }
            g_candidate_bundles[name] = {
                "track": "C",
                "registry_id": name,
                "provenance_voter": name,
                "fit_artifacts": dict(candidate_fit_artifacts[name]),
                "provenance_dag": candidate_dags[name].to_dict(),
                "inner": inner_bundles,
                "outer": outer_bundles,
            }
    return TrackCCVResult(outer_oof, inner_oof, diagnostics, hashes, g_candidate_bundles)


__all__ = [
    "CONFIGS",
    "DEFAULT_DIMENSION",
    "DEFAULT_SEED",
    "OUTPUT_CONFIGS",
    "STUDENT_DF",
    "C05Covariances",
    "MixtureClass",
    "RandomEffectsMoments",
    "TrackCCVResult",
    "TrackCModel",
    "TrackCProjection",
    "TrackCSplitResult",
    "estimate_random_effects_moments",
    "fit_c05_covariances",
    "fit_predict_track_c_split",
    "fit_track_c_model",
    "fit_track_c_projection",
    "gaussian_logits",
    "gaussian_log_density",
    "probabilities_from_logits",
    "predict_track_c_model",
    "run_track_c_cv",
    "student_t_log_density",
    "student_t_logits",
    "student_t_scale_from_covariance",
]
