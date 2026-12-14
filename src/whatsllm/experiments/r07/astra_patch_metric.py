"""R07-NP: bounded Soft-NAP neural patch prototypes.

The cache loader consumes only the frozen row-local R07 patch-cache contract.  All
learned transformations and prototype banks are rebuilt inside each outer fold.
The module deliberately exposes the small NumPy/PyTorch primitives used by the
unit tests so no project data is needed for local verification.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from whatsllm.experiments.r07.common import (
    FAMILY_MAP,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    load_baseline_7group_oof,
    logpool_probs,
    paired_prompt_cluster_bootstrap,
    save_oof_and_manifest,
    scope_metadata,
    sha256_bytes,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


ARM_NAMES = (
    "NP_real_patches",
    "NP_ctrl_whole_only",
    "NP_ctrl_scrambled_spans",
)
CACHE_FEATURE_KEYS = (
    "whole",
    "sent_pairs",
    "clauses",
    "sent_pairs_scrambled",
    "clauses_scrambled",
    "sent_counts",
    "clause_counts",
)
CACHE_NPZ_KEYS = CACHE_FEATURE_KEYS + (
    "proj_Q",
)
EXPECTED_CACHE_ROWS = 4_133
PRIMARY_EPOCHS = 12
PRIMARY_K = 3
PRIMARY_N_INIT = 5
PRIMARY_TEMPERATURE = 0.08


@dataclass(frozen=True)
class CacheBundle:
    row_index: pd.DataFrame
    features: Mapping[str, np.ndarray]
    manifests: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class SoftNAPResult:
    A: np.ndarray
    mu: np.ndarray
    S_p: np.ndarray
    S_w: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    complete_prompt_keys: tuple[str, ...]
    diagnostics: Mapping[str, Any]


@dataclass(frozen=True)
class PrototypeBank:
    labels: tuple[str, ...]
    centers: Mapping[str, np.ndarray]
    kish_ess: Mapping[str, np.ndarray]
    support_ids: tuple[str, ...]
    support_prompt_keys: tuple[str, ...]
    center_prompt_keys: Mapping[str, Mapping[str, tuple[tuple[str, ...], ...]]]
    source_mass_by_class: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class BackboneState:
    A: np.ndarray
    mu: np.ndarray
    L: np.ndarray
    v_whole: np.ndarray
    v_sent: np.ndarray
    v_clause: np.ndarray


@dataclass(frozen=True)
class FoldState:
    fold: int
    seed: int
    arm: str
    no_soft_nap: bool
    labels: tuple[str, ...]
    mb: BackboneState
    deb: BackboneState


def _as_str_array(values: Iterable[Any]) -> np.ndarray:
    return np.asarray([str(x) for x in values], dtype=str)


def _complete_prompt_keys(rows: pd.DataFrame) -> tuple[str, ...]:
    """Return complete 18-class official/P1 prompts, never P2 prompts."""
    required = {"prompt_key", "model", "source_group"}
    missing = required.difference(rows.columns)
    if missing:
        raise KeyError(f"rows missing required columns: {sorted(missing)}")
    eligible = rows[rows["source_group"].astype(str).isin(("official", "p1"))]
    complete: list[str] = []
    for key, group in eligible.groupby(eligible["prompt_key"].astype(str), sort=True):
        labels = group["model"].astype(str)
        if len(group) == NUM_CLASSES and labels.nunique() == NUM_CLASSES and set(labels) == set(LABELS):
            complete.append(str(key))
    return tuple(complete)


def fit_bounded_soft_nap(
    whole: np.ndarray,
    rows: pd.DataFrame,
    *,
    rank_cap: int = 32,
    attenuation: float = 0.75,
    no_soft_nap: bool = False,
    expected_complete_groups: int | None = None,
    epsilon: float = 1e-6,
) -> SoftNAPResult:
    """Fit the bounded prompt operator using complete official/P1 prompts only.

    Each complete prompt mean receives weight 2 for official and 1 for P1.  The
    within-prompt covariance uses the same prompt weights, with P2 excluded from
    both covariance estimates and from the grand mean.
    """
    x = np.asarray(whole, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != len(rows) or x.shape[1] == 0:
        raise ValueError("whole must have shape (len(rows), feature_dim)")
    if not np.isfinite(x).all():
        raise ValueError("whole contains non-finite values")
    if rank_cap <= 0 or not 0.0 <= attenuation <= 0.75:
        raise ValueError("rank_cap must be positive and attenuation in [0, .75]")

    complete_keys = _complete_prompt_keys(rows)
    if expected_complete_groups is not None and len(complete_keys) != expected_complete_groups:
        raise ValueError(
            f"expected {expected_complete_groups} complete official/P1 prompts, got {len(complete_keys)}"
        )
    if not complete_keys:
        raise ValueError("no complete official/P1 prompts available for Soft-NAP")

    key_col = rows["prompt_key"].astype(str).to_numpy()
    source_col = rows["source_group"].astype(str).to_numpy()
    label_col = rows["model"].astype(str).to_numpy()
    prompt_means: list[np.ndarray] = []
    prompt_weights: list[float] = []
    residual_blocks: list[tuple[np.ndarray, float]] = []
    for key in complete_keys:
        mask = key_col == key
        ids = np.flatnonzero(mask)
        sources = set(source_col[ids].tolist())
        if len(sources) != 1 or not set(label_col[ids]) == set(LABELS):
            raise ValueError(f"complete prompt {key!r} has inconsistent source or labels")
        src = source_col[ids[0]]
        weight = 2.0 if src == "official" else 1.0
        prompt_mean = x[ids].mean(axis=0)
        prompt_means.append(prompt_mean)
        prompt_weights.append(weight)
        residual_blocks.append((x[ids] - prompt_mean, weight))

    means = np.stack(prompt_means)
    p_w = np.asarray(prompt_weights, dtype=np.float64)
    p_w_sum = float(p_w.sum())
    mu = np.average(means, axis=0, weights=p_w)
    centered_means = means - mu
    S_p = (centered_means * p_w[:, None]).T @ centered_means / p_w_sum
    S_w_num = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    S_w_denom = 0.0
    for residuals, weight in residual_blocks:
        S_w_num += weight * (residuals.T @ residuals)
        S_w_denom += weight * len(residuals)
    S_w = S_w_num / max(S_w_denom, np.finfo(np.float64).tiny)
    S_p = (S_p + S_p.T) * 0.5
    S_w = (S_w + S_w.T) * 0.5

    vals, vecs = np.linalg.eigh(S_p)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    vecs = vecs[:, order]
    rank_tol = max(float(vals[0]) * 1e-10 if len(vals) else 0.0, 1e-12)
    rank = int(np.count_nonzero(vals > rank_tol))
    r = min(rank_cap, rank)
    top_vals = vals[:r]
    top_vecs = vecs[:, :r]
    if r:
        within_variance = np.einsum("ij,ij->j", top_vecs, S_w @ top_vecs)
        gains = 1.0 - attenuation * top_vals / (top_vals + within_variance + epsilon)
        A = np.eye(x.shape[1], dtype=np.float64) - (top_vecs * (1.0 - gains)[None, :]) @ top_vecs.T
    else:
        within_variance = np.zeros(0, dtype=np.float64)
        gains = np.ones(0, dtype=np.float64)
        A = np.eye(x.shape[1], dtype=np.float64)
    if no_soft_nap:
        A = np.eye(x.shape[1], dtype=np.float64)
    A = (A + A.T) * 0.5
    eig_A = np.linalg.eigvalsh(A)
    if np.any(eig_A < 0.25 - 1e-6) or np.any(eig_A > 1.0 + 1e-6):
        raise AssertionError(f"Soft-NAP eigenvalue bounds failed: [{eig_A.min()}, {eig_A.max()}]")
    if r:
        projector = top_vecs @ top_vecs.T
        off_subspace_error = float(np.linalg.norm((np.eye(x.shape[1]) - projector) @ (np.eye(x.shape[1]) - A), ord=2))
    else:
        off_subspace_error = 0.0
    if off_subspace_error > 1e-10:
        raise AssertionError(f"Soft-NAP changed an orthogonal direction: {off_subspace_error}")

    return SoftNAPResult(
        A=A.astype(np.float32),
        mu=mu.astype(np.float32),
        S_p=S_p.astype(np.float32),
        S_w=S_w.astype(np.float32),
        eigenvalues=top_vals.astype(np.float32),
        eigenvectors=top_vecs.astype(np.float32),
        complete_prompt_keys=complete_keys,
        diagnostics={
            "n_complete_prompts": len(complete_keys),
            "complete_official_prompts": int(sum(source_col[np.flatnonzero(key_col == k)[0]] == "official" for k in complete_keys)),
            "complete_p1_prompts": int(sum(source_col[np.flatnonzero(key_col == k)[0]] == "p1" for k in complete_keys)),
            "rank": rank,
            "r": r,
            "eigenvalues_top_r": top_vals.tolist(),
            "within_variance_top_r": within_variance.tolist(),
            "gains_top_r": (np.ones_like(gains) if no_soft_nap else gains).tolist(),
            "eigenvalue_A_min": float(eig_A.min()),
            "eigenvalue_A_max": float(eig_A.max()),
            "off_subspace_operator_error": off_subspace_error,
            "no_soft_nap": bool(no_soft_nap),
            "p2_prompt_count_in_fit": 0,
        },
    )


def split_prompt_halves(rows: pd.DataFrame, *, seed: int, fold: int) -> tuple[frozenset[str], frozenset[str]]:
    """Deterministic source-stratified split of prompt keys into disjoint halves."""
    if "prompt_key" not in rows or "source_group" not in rows:
        raise KeyError("rows must contain prompt_key and source_group")
    prompt_source = rows[["prompt_key", "source_group"]].astype(str).drop_duplicates()
    if prompt_source["prompt_key"].duplicated().any():
        raise ValueError("a prompt_key appears under multiple source groups")
    halves: list[set[str]] = [set(), set()]
    for source_index, (source, group) in enumerate(prompt_source.groupby("source_group", sort=True)):
        keys = np.asarray(sorted(group["prompt_key"].astype(str).tolist()), dtype=str)
        rng = np.random.default_rng(int(seed) + int(fold) + source_index * 1_000_003)
        order = rng.permutation(len(keys))
        for j, ix in enumerate(order):
            halves[j % 2].add(str(keys[ix]))
    if halves[0].intersection(halves[1]):
        raise AssertionError("prompt split is not disjoint")
    if halves[0].union(halves[1]) != set(prompt_source["prompt_key"].astype(str)):
        raise AssertionError("prompt split failed to cover all prompts")
    return frozenset(halves[0]), frozenset(halves[1])


def alternating_support_query(
    rows: pd.DataFrame, *, seed: int, fold: int, epoch: int
) -> tuple[np.ndarray, np.ndarray, frozenset[str], frozenset[str]]:
    """Return row indices for alternating prompt-disjoint support/query halves."""
    h0, h1 = split_prompt_halves(rows, seed=seed, fold=fold)
    support_keys, query_keys = (h0, h1) if epoch % 2 == 0 else (h1, h0)
    keys = rows["prompt_key"].astype(str).to_numpy()
    support = np.flatnonzero(np.isin(keys, list(support_keys)))
    query = np.flatnonzero(np.isin(keys, list(query_keys)))
    if set(keys[support]).intersection(set(keys[query])):
        raise AssertionError("support and query prompts overlap")
    return support, query, support_keys, query_keys


def complete_prompt_mask(rows: pd.DataFrame) -> np.ndarray:
    """Boolean mask for rows in complete official/P1 prompt groups."""
    keys = set(_complete_prompt_keys(rows))
    return rows["prompt_key"].astype(str).isin(keys).to_numpy()


def passage_level_weights(
    rows: pd.DataFrame,
    *,
    eligible_mask: np.ndarray | None = None,
    require_both_sources: bool = False,
) -> np.ndarray:
    """One weight per eligible passage, with exact per-class official:P1 2:1 mass."""
    n = len(rows)
    if eligible_mask is None:
        eligible_mask = complete_prompt_mask(rows)
    mask = np.asarray(eligible_mask, dtype=bool).copy()
    if mask.shape != (n,):
        raise ValueError("eligible_mask shape must match rows")
    mask &= rows["source_group"].astype(str).isin(("official", "p1")).to_numpy()
    out = np.zeros(n, dtype=np.float64)
    models = rows["model"].astype(str).to_numpy()
    sources = rows["source_group"].astype(str).to_numpy()
    for label in sorted(set(models[mask]), key=lambda value: LABEL_TO_IDX.get(value, 10_000)):
        class_mask = mask & (models == label)
        off = np.flatnonzero(class_mask & (sources == "official"))
        p1 = np.flatnonzero(class_mask & (sources == "p1"))
        if require_both_sources and (not len(off) or not len(p1)):
            raise ValueError(f"class {label} requires both official and P1 support passages")
        if len(off) and len(p1):
            out[off] = (2.0 / 3.0) / len(off)
            out[p1] = (1.0 / 3.0) / len(p1)
        elif len(off):
            out[off] = 1.0 / len(off)
        elif len(p1):
            out[p1] = 1.0 / len(p1)
    return out


def expand_passage_weights(
    rows: pd.DataFrame,
    counts: Sequence[int],
    *,
    eligible_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand passage weights over view spans while conserving every passage mass.

    Returns passage row indices, span indices, span weights and passage-index IDs.
    P2 and incomplete prompts receive no support weight.
    """
    counts_arr = np.asarray(counts, dtype=np.int64)
    if counts_arr.shape != (len(rows),) or np.any(counts_arr < 0):
        raise ValueError("counts must be a nonnegative vector aligned to rows")
    passage_weights = passage_level_weights(rows, eligible_mask=eligible_mask)
    row_ids: list[int] = []
    span_ids: list[int] = []
    weights: list[float] = []
    passage_ids: list[int] = []
    next_pid = 0
    for i, count in enumerate(counts_arr):
        if passage_weights[i] <= 0 or count <= 0:
            continue
        for span_index in range(int(count)):
            row_ids.append(i)
            span_ids.append(span_index)
            weights.append(float(passage_weights[i] / count))
            passage_ids.append(next_pid)
        next_pid += 1
    return (
        np.asarray(row_ids, dtype=np.int64),
        np.asarray(span_ids, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        np.asarray(passage_ids, dtype=np.int64),
    )


def kish_effective_n(passage_weights: Sequence[float]) -> float:
    w = np.asarray(passage_weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0)]
    if not len(w):
        return 0.0
    return float(w.sum() ** 2 / np.square(w).sum())


def shrink_cluster_center(
    cluster_mean: np.ndarray | None,
    class_mean: np.ndarray,
    n_effective: float,
    *,
    shrinkage: float = 8.0,
) -> np.ndarray:
    """Kish-ESS center shrinkage; empty clusters return the exact unit class mean."""
    class_unit = _unit_np(np.asarray(class_mean, dtype=np.float64))
    if cluster_mean is None or n_effective <= 0:
        return class_unit.astype(np.float32)
    cluster_unit = _unit_np(np.asarray(cluster_mean, dtype=np.float64))
    return _unit_np(n_effective * cluster_unit + shrinkage * class_unit).astype(np.float32)


def _unit_np(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=axis, keepdims=True), eps)


def weighted_spherical_kmeans(
    x: np.ndarray,
    weights: np.ndarray,
    passage_ids: np.ndarray,
    *,
    k: int = PRIMARY_K,
    n_init: int = PRIMARY_N_INIT,
    seed: int = 20261207,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic weighted spherical K-means with five seeded initializations."""
    x = _unit_np(np.asarray(x, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    pids = np.asarray(passage_ids, dtype=np.int64)
    if x.ndim != 2 or w.shape != (len(x),) or pids.shape != (len(x),):
        raise ValueError("x, weights and passage_ids are misaligned")
    if not len(x) or np.any(w < 0) or not np.isfinite(x).all():
        raise ValueError("weighted_spherical_kmeans needs finite nonempty features and nonnegative weights")
    if k <= 0 or n_init <= 0 or max_iter <= 0:
        raise ValueError("k, n_init and max_iter must be positive")
    positive = w > 0
    x, w, pids = x[positive], w[positive], pids[positive]
    if not len(x):
        raise ValueError("weighted_spherical_kmeans has zero total weight")
    w = w / w.sum()
    n_passages = int(pids.max()) + 1

    best_score = -np.inf
    best_centers = np.zeros((k, x.shape[1]), dtype=np.float64)
    best_assign = np.zeros(len(x), dtype=np.int64)
    for init in range(n_init):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), init]))
        chosen: list[int] = [int(rng.choice(len(x), p=w))]
        while len(chosen) < min(k, len(x)):
            sim = x @ x[chosen].T
            distance = np.maximum(1.0 - np.max(sim, axis=1), 0.0)
            mass = w * np.square(distance)
            if mass.sum() <= 1e-15:
                candidates = [i for i in range(len(x)) if i not in chosen]
                if not candidates:
                    break
                chosen.append(candidates[0])
            else:
                chosen.append(int(rng.choice(len(x), p=mass / mass.sum())))
        centers = np.zeros((k, x.shape[1]), dtype=np.float64)
        centers[: len(chosen)] = x[chosen]
        assign = np.zeros(len(x), dtype=np.int64)
        for _ in range(max_iter):
            similarity = x @ centers.T
            new_assign = np.argmax(similarity, axis=1)
            new_centers = centers.copy()
            for cluster in range(k):
                in_cluster = new_assign == cluster
                if in_cluster.any():
                    resultant = (x[in_cluster] * w[in_cluster, None]).sum(axis=0)
                    if np.linalg.norm(resultant) > 1e-12:
                        new_centers[cluster] = _unit_np(resultant)
            stable = np.array_equal(assign, new_assign)
            assign, centers = new_assign, new_centers
            if stable:
                break
        similarity = x @ centers.T
        assign = np.argmax(similarity, axis=1)
        score = float(np.dot(w, similarity[np.arange(len(x)), assign]))
        if score > best_score + 1e-12:
            best_score = score
            best_centers = centers.copy()
            best_assign = assign.copy()

    cluster_means = np.zeros_like(best_centers)
    ess = np.zeros(k, dtype=np.float64)
    for cluster in range(k):
        in_cluster = best_assign == cluster
        if not in_cluster.any():
            continue
        resultant = (x[in_cluster] * w[in_cluster, None]).sum(axis=0)
        if np.linalg.norm(resultant) > 1e-12:
            cluster_means[cluster] = _unit_np(resultant)
        per_passage = np.bincount(pids[in_cluster], weights=w[in_cluster], minlength=n_passages)
        ess[cluster] = kish_effective_n(per_passage)
    return cluster_means.astype(np.float32), best_assign, ess.astype(np.float32)


def build_support_bank(
    rows: pd.DataFrame,
    views: Mapping[str, np.ndarray],
    counts: Mapping[str, np.ndarray],
    *,
    k: int = PRIMARY_K,
    n_init: int = PRIMARY_N_INIT,
    seed: int = 20261207,
    shrinkage: float = 8.0,
    max_iter: int = 30,
) -> PrototypeBank:
    """Build passage-balanced, complete Official+P1 prototypes for each view."""
    complete = complete_prompt_mask(rows)
    eligible = complete & rows["source_group"].astype(str).isin(("official", "p1")).to_numpy()
    support_indices = np.flatnonzero(eligible)
    if not len(support_indices):
        raise ValueError("support bank has no complete official/P1 passages")
    support_rows = rows.iloc[support_indices].reset_index(drop=True)
    passage_weights = passage_level_weights(support_rows, eligible_mask=np.ones(len(support_rows), dtype=bool), require_both_sources=True)
    labels = tuple(LABELS)
    n_classes = len(labels)
    source_mass: dict[str, dict[str, float]] = {}
    for c, label in enumerate(labels):
        cm = support_rows["model"].astype(str).to_numpy() == label
        source_mass[label] = {
            "official": float(passage_weights[cm & (support_rows["source_group"].astype(str).to_numpy() == "official")].sum()),
            "p1": float(passage_weights[cm & (support_rows["source_group"].astype(str).to_numpy() == "p1")].sum()),
        }
        if not np.isclose(source_mass[label]["official"], 2.0 / 3.0, atol=1e-10) or not np.isclose(source_mass[label]["p1"], 1.0 / 3.0, atol=1e-10):
            raise ValueError(f"class {label} prototype source mass is not exactly D2 2:1: {source_mass[label]}")

    centers_by_view: dict[str, np.ndarray] = {}
    ess_by_view: dict[str, np.ndarray] = {}
    prompt_support_by_view: dict[str, Mapping[str, tuple[tuple[str, ...], ...]]] = {}
    sources = support_rows["source_group"].astype(str).to_numpy()
    models = support_rows["model"].astype(str).to_numpy()
    passage_id_values = support_rows["id"].astype(str).to_numpy() if "id" in support_rows else np.asarray([str(i) for i in range(len(support_rows))])
    view_names = tuple(views)
    for view_index, view_name in enumerate(view_names):
        matrix = np.asarray(views[view_name], dtype=np.float32)[support_indices]
        view_counts = np.asarray(counts[view_name], dtype=np.int64)[support_indices]
        if matrix.ndim == 2:
            matrix = matrix[:, None, :]
            view_counts = np.ones(len(matrix), dtype=np.int64)
        if matrix.ndim != 3 or len(matrix) != len(support_indices) or view_counts.shape != (len(matrix),):
            raise ValueError(f"invalid support feature/count shape for {view_name}")
        out_centers = np.zeros((n_classes, k, matrix.shape[-1]), dtype=np.float32)
        out_ess = np.zeros((n_classes, k), dtype=np.float32)
        view_center_prompts: dict[str, tuple[tuple[str, ...], ...]] = {}
        for c, label in enumerate(labels):
            row_mask = models == label
            class_rows = np.flatnonzero(row_mask)
            if not len(class_rows):
                raise ValueError(f"complete support bank is missing class {label}")
            # Passage-level unit means define the class anchor, independent of patch count.
            passage_vectors: list[np.ndarray] = []
            class_passage_weights: list[float] = []
            for ri in class_rows:
                n_valid = min(int(view_counts[ri]), matrix.shape[1])
                if n_valid <= 0:
                    continue
                patch_vectors = _unit_np(matrix[ri, :n_valid])
                passage_vectors.append(_unit_np(patch_vectors.mean(axis=0)))
                class_passage_weights.append(float(passage_weights[ri]))
            class_mean = _unit_np(np.average(np.stack(passage_vectors), axis=0, weights=class_passage_weights))

            class_rows_frame = support_rows.iloc[class_rows].reset_index(drop=True)
            sample_rows, sample_spans, local_w, local_pid = expand_passage_weights(
                class_rows_frame,
                view_counts[class_rows],
                eligible_mask=np.ones(len(class_rows_frame), dtype=bool),
            )
            local_x = _unit_np(matrix[class_rows[sample_rows], sample_spans])
            cluster_means, assignments, ess = weighted_spherical_kmeans(
                local_x,
                local_w,
                local_pid,
                k=k,
                n_init=n_init,
                seed=seed + c * 1009 + view_index * 9176,
                max_iter=max_iter,
            )
            for j in range(k):
                if ess[j] <= 0 or np.linalg.norm(cluster_means[j]) <= 1e-12:
                    out_centers[c, j] = class_mean.astype(np.float32)
                else:
                    out_centers[c, j] = shrink_cluster_center(cluster_means[j], class_mean, float(ess[j]), shrinkage=shrinkage)
            local_prompt_keys = class_rows_frame["prompt_key"].astype(str).to_numpy()
            class_cluster_keys: list[tuple[str, ...]] = []
            for j in range(k):
                assigned_passages = np.unique(local_pid[assignments == j])
                class_cluster_keys.append(tuple(sorted(set(local_prompt_keys[assigned_passages].tolist()))))
            view_center_prompts[label] = tuple(class_cluster_keys)
            out_ess[c] = ess
        centers_by_view[view_name] = out_centers
        ess_by_view[view_name] = out_ess
        prompt_support_by_view[view_name] = view_center_prompts

    return PrototypeBank(
        labels=labels,
        centers=centers_by_view,
        kish_ess=ess_by_view,
        support_ids=tuple(passage_id_values.tolist()),
        support_prompt_keys=tuple(sorted(support_rows["prompt_key"].astype(str).unique().tolist())),
        center_prompt_keys=prompt_support_by_view,
        source_mass_by_class=source_mass,
    )


def balanced_ce_indices_and_weights(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return complete Official/P1 row indices, canonical targets and D2 weights."""
    mask = complete_prompt_mask(rows) & rows["source_group"].astype(str).isin(("official", "p1")).to_numpy()
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("18-way CE has no complete Official/P1 query rows")
    models = rows.iloc[indices]["model"].astype(str).to_numpy()
    sources = rows.iloc[indices]["source_group"].astype(str).to_numpy()
    weights = compute_d2_class_weights(models, sources)
    if weights.sum() <= 0:
        raise ValueError("18-way CE D2 weights sum to zero")
    weights = weights / weights.sum()
    targets = np.asarray([LABEL_TO_IDX[label] for label in models], dtype=np.int64)
    return indices, targets, weights.astype(np.float32)


@dataclass(frozen=True)
class PairExamples:
    row_a: np.ndarray
    row_b: np.ndarray
    class_a: np.ndarray
    class_b: np.ndarray
    weights: np.ndarray
    prompt_keys: tuple[str, ...]
    source_groups: tuple[str, ...]


def build_present_pair_examples(rows: pd.DataFrame) -> PairExamples:
    """Build only observed within-prompt class pairs, balanced by pair and source."""
    needed = {"prompt_key", "model", "source_group"}
    if needed.difference(rows.columns):
        raise KeyError(f"rows missing pair columns: {sorted(needed.difference(rows.columns))}")
    rows = rows.reset_index(drop=True)
    pair_records: dict[tuple[int, int], list[tuple[int, int, str, str]]] = {}
    for prompt_key, group in rows.groupby(rows["prompt_key"].astype(str), sort=True):
        labels = group["model"].astype(str).to_numpy()
        sources = group["source_group"].astype(str).to_numpy()
        if len(set(sources.tolist())) != 1:
            raise ValueError(f"prompt {prompt_key} contains multiple source groups")
        if len(set(labels.tolist())) != len(labels):
            raise ValueError(f"prompt {prompt_key} has repeated class rows")
        indices = group.index.to_numpy(dtype=np.int64)
        class_idx = [LABEL_TO_IDX[label] for label in labels]
        for i, j in itertools.combinations(range(len(indices)), 2):
            a, b = sorted((class_idx[i], class_idx[j]))
            pair_records.setdefault((a, b), []).append((int(indices[i]), int(indices[j]), str(prompt_key), str(sources[0])))

    total_pairs = len(pair_records)
    out_a: list[int] = []
    out_b: list[int] = []
    out_ca: list[int] = []
    out_cb: list[int] = []
    out_weights: list[float] = []
    out_prompts: list[str] = []
    out_sources: list[str] = []
    for (ca, cb), records in sorted(pair_records.items()):
        by_source: dict[str, list[tuple[int, int, str, str]]] = {}
        for record in records:
            by_source.setdefault(record[3], []).append(record)
        have_off = "official" in by_source
        have_ext = any(s != "official" for s in by_source)
        if have_off and have_ext:
            source_masses = {"official": 2.0 / 3.0}
            ext_sources = sorted(s for s in by_source if s != "official")
            for source in ext_sources:
                source_masses[source] = (1.0 / 3.0) / len(ext_sources)
        elif have_off:
            source_masses = {"official": 1.0}
        else:
            source_names = sorted(by_source)
            source_masses = {s: 1.0 / len(source_names) for s in source_names}
        for source, source_records in by_source.items():
            each_weight = source_masses[source] / len(source_records) / total_pairs
            for row1, row2, prompt, source_group in source_records:
                label1 = LABEL_TO_IDX[str(rows.loc[row1, "model"])]
                label2 = LABEL_TO_IDX[str(rows.loc[row2, "model"])]
                # Keep row/class coordinates paired even if input order is reversed.
                if label1 == ca:
                    ra, rb = row1, row2
                else:
                    ra, rb = row2, row1
                out_a.append(ra)
                out_b.append(rb)
                out_ca.append(ca)
                out_cb.append(cb)
                out_weights.append(each_weight)
                out_prompts.append(prompt)
                out_sources.append(source_group)
    return PairExamples(
        row_a=np.asarray(out_a, dtype=np.int64),
        row_b=np.asarray(out_b, dtype=np.int64),
        class_a=np.asarray(out_ca, dtype=np.int64),
        class_b=np.asarray(out_cb, dtype=np.int64),
        weights=np.asarray(out_weights, dtype=np.float32),
        prompt_keys=tuple(out_prompts),
        source_groups=tuple(out_sources),
    )


def _orthogonal_linear_init(input_dim: int, output_dim: int, seed: int) -> np.ndarray:
    if input_dim < output_dim:
        raise ValueError("input_dim must be >= output_dim for an orthogonal projection")
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.standard_normal((input_dim, output_dim)), mode="reduced")
    signs = np.where(np.diag(r) < 0, -1.0, 1.0)
    return (q * signs[None, :]).T.astype(np.float32)


def _choose_arm_features(features: Mapping[str, np.ndarray], arm: str) -> dict[str, np.ndarray]:
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm: {arm}")
    whole = np.asarray(features["whole"], dtype=np.float32)
    sent = np.asarray(features["sent_pairs"], dtype=np.float32)
    clauses = np.asarray(features["clauses"], dtype=np.float32)
    if arm == "NP_ctrl_whole_only":
        sent = np.repeat(whole[:, None, :], sent.shape[1], axis=1)
        clauses = np.repeat(whole[:, None, :], clauses.shape[1], axis=1)
    elif arm == "NP_ctrl_scrambled_spans":
        sent = np.asarray(features["sent_pairs_scrambled"], dtype=np.float32)
        clauses = np.asarray(features["clauses_scrambled"], dtype=np.float32)
    return {
        "whole": whole,
        "sent_pairs": sent,
        "clauses": clauses,
        "sent_counts": np.asarray(features["sent_counts"], dtype=np.int64),
        "clause_counts": np.asarray(features["clause_counts"], dtype=np.int64),
    }


def _apply_soft_nap(features: Mapping[str, np.ndarray], A: np.ndarray, mu: np.ndarray) -> dict[str, np.ndarray]:
    transformed: dict[str, np.ndarray] = {}
    for name in ("whole", "sent_pairs", "clauses"):
        x = np.asarray(features[name], dtype=np.float32)
        transformed[name] = ((x - mu) @ A.T).astype(np.float32)
    transformed["sent_counts"] = np.asarray(features["sent_counts"], dtype=np.int64)
    transformed["clause_counts"] = np.asarray(features["clause_counts"], dtype=np.int64)
    return transformed


def _torch_encode(
    features: Mapping[str, torch.Tensor], L: torch.Tensor
) -> dict[str, torch.Tensor]:
    whole = F.normalize(F.linear(features["whole"], L), p=2, dim=-1, eps=1e-12)
    sent = F.normalize(F.linear(features["sent_pairs"], L), p=2, dim=-1, eps=1e-12)
    clauses = F.normalize(F.linear(features["clauses"], L), p=2, dim=-1, eps=1e-12)
    return {"whole": whole, "sent_pairs": sent, "clauses": clauses}


def _encode_numpy(features: Mapping[str, np.ndarray], L: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "whole": _unit_np(np.asarray(features["whole"]) @ L.T).astype(np.float32),
        "sent_pairs": _unit_np(np.asarray(features["sent_pairs"]) @ L.T).astype(np.float32),
        "clauses": _unit_np(np.asarray(features["clauses"]) @ L.T).astype(np.float32),
    }


def score_encoded_torch(
    encoded: Mapping[str, torch.Tensor],
    counts: Mapping[str, torch.Tensor],
    centers: Mapping[str, torch.Tensor],
    *,
    temperature: float = PRIMARY_TEMPERATURE,
) -> torch.Tensor:
    """Differentiable passage logits with hard MaxSim across each prototype bank."""
    whole_sim = torch.einsum("nd,ckd->nck", encoded["whole"], centers["whole"]).amax(dim=-1)
    sent_sim = torch.einsum("nsd,ckd->nsck", encoded["sent_pairs"], centers["sent_pairs"]).amax(dim=-1)
    clause_sim = torch.einsum("nsd,ckd->nsck", encoded["clauses"], centers["clauses"]).amax(dim=-1)
    sent_count = counts["sent"].clamp(min=1).to(sent_sim.dtype)
    clause_count = counts["clause"].clamp(min=1).to(clause_sim.dtype)
    sent_mask = torch.arange(sent_sim.shape[1], device=sent_sim.device)[None, :] < sent_count[:, None]
    clause_mask = torch.arange(clause_sim.shape[1], device=clause_sim.device)[None, :] < clause_count[:, None]
    sent_mean = (sent_sim * sent_mask[:, :, None]).sum(dim=1) / sent_count[:, None]
    clause_mean = (clause_sim * clause_mask[:, :, None]).sum(dim=1) / clause_count[:, None]
    return (0.5 * whole_sim + 0.25 * sent_mean + 0.25 * clause_mean) / float(temperature)


def balanced_ce_loss(logits: torch.Tensor, rows: pd.DataFrame) -> torch.Tensor:
    indices, targets, weights = balanced_ce_indices_and_weights(rows)
    ids = torch.as_tensor(indices, dtype=torch.long, device=logits.device)
    y = torch.as_tensor(targets, dtype=torch.long, device=logits.device)
    w = torch.as_tensor(weights, dtype=logits.dtype, device=logits.device)
    return torch.sum(F.cross_entropy(logits[ids], y, reduction="none") * w)


def pair_balanced_logistic_loss(logits: torch.Tensor, rows: pd.DataFrame) -> torch.Tensor:
    pairs = build_present_pair_examples(rows)
    if not len(pairs.weights):
        return logits.sum() * 0.0
    ra = torch.as_tensor(pairs.row_a, dtype=torch.long, device=logits.device)
    rb = torch.as_tensor(pairs.row_b, dtype=torch.long, device=logits.device)
    ca = torch.as_tensor(pairs.class_a, dtype=torch.long, device=logits.device)
    cb = torch.as_tensor(pairs.class_b, dtype=torch.long, device=logits.device)
    weights = torch.as_tensor(pairs.weights, dtype=logits.dtype, device=logits.device)
    margin_a = logits[ra, ca] - logits[ra, cb]
    margin_b = logits[rb, ca] - logits[rb, cb]
    return torch.sum(F.softplus(-(margin_a - margin_b)) * weights)


def _bank_for_training(
    rows: pd.DataFrame,
    features: Mapping[str, np.ndarray],
    L: torch.Tensor,
    *,
    k: int,
    n_init: int,
    seed: int,
    device: torch.device,
) -> PrototypeBank:
    with torch.no_grad():
        tensors = {key: torch.as_tensor(features[key], dtype=torch.float32, device=device) for key in ("whole", "sent_pairs", "clauses")}
        encoded = _torch_encode(tensors, L).copy()
        encoded_np = {key: value.detach().cpu().numpy() for key, value in encoded.items()}
    views = {"whole": encoded_np["whole"], "sent": encoded_np["sent_pairs"], "clause": encoded_np["clauses"]}
    counts = {"whole": np.ones(len(rows), dtype=np.int64), "sent": features["sent_counts"], "clause": features["clause_counts"]}
    return build_support_bank(rows, views, counts, k=k, n_init=n_init, seed=seed)


def _bank_centers_torch(bank: PrototypeBank, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "whole": torch.as_tensor(bank.centers["whole"], dtype=dtype, device=device),
        "sent_pairs": torch.as_tensor(bank.centers["sent"], dtype=dtype, device=device),
        "clauses": torch.as_tensor(bank.centers["clause"], dtype=dtype, device=device),
    }


def _make_torch_features(features: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "whole": torch.as_tensor(features["whole"], dtype=torch.float32, device=device),
        "sent_pairs": torch.as_tensor(features["sent_pairs"], dtype=torch.float32, device=device),
        "clauses": torch.as_tensor(features["clauses"], dtype=torch.float32, device=device),
    }


def _fit_single_head(
    rows: pd.DataFrame,
    features_mb: Mapping[str, np.ndarray],
    features_deb: Mapping[str, np.ndarray],
    nap_mb: SoftNAPResult,
    nap_deb: SoftNAPResult,
    *,
    fold: int,
    arm: str,
    seed: int,
    epochs: int,
    output_dim: int,
    k: int,
    n_init: int,
    device: str | torch.device,
) -> tuple[FoldState, dict[str, Any]]:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    raw_mb = _apply_soft_nap(_choose_arm_features(features_mb, arm), nap_mb.A, nap_mb.mu)
    raw_deb = _apply_soft_nap(_choose_arm_features(features_deb, arm), nap_deb.A, nap_deb.mu)
    if raw_mb["whole"].shape != raw_deb["whole"].shape or raw_mb["whole"].shape[0] != len(rows):
        raise ValueError("backbone features do not align to training rows")
    input_dim = raw_mb["whole"].shape[-1]
    if raw_deb["whole"].shape[-1] != input_dim or input_dim < output_dim:
        raise ValueError("both backbone feature dimensions must match and be >= output_dim")
    if output_dim > input_dim:
        raise ValueError("output_dim must not exceed the cache feature dimension")

    L_mb = torch.nn.Parameter(torch.as_tensor(_orthogonal_linear_init(input_dim, output_dim, seed + 17 * fold + 101), device=dev))
    L_deb = torch.nn.Parameter(torch.as_tensor(_orthogonal_linear_init(input_dim, output_dim, seed + 17 * fold + 211), device=dev))
    optimizer = torch.optim.AdamW([L_mb, L_deb], lr=1e-3, weight_decay=1e-2)
    torch_mb = _make_torch_features(raw_mb, dev)
    torch_deb = _make_torch_features(raw_deb, dev)
    all_counts_mb = {
        "sent": torch.tensor(raw_mb["sent_counts"], dtype=torch.long, device=dev),
        "clause": torch.tensor(raw_mb["clause_counts"], dtype=torch.long, device=dev),
    }
    all_counts_deb = {
        "sent": torch.tensor(raw_deb["sent_counts"], dtype=torch.long, device=dev),
        "clause": torch.tensor(raw_deb["clause_counts"], dtype=torch.long, device=dev),
    }
    history: list[dict[str, float | int]] = []
    support_query_checks: list[dict[str, int]] = []
    for epoch in range(epochs):
        support_idx, query_idx, support_keys, query_keys = alternating_support_query(rows, seed=seed, fold=fold, epoch=epoch)
        if support_keys.intersection(query_keys):
            raise AssertionError("support/query prompt overlap")
        support_rows = rows.iloc[support_idx].reset_index(drop=True)
        # Reindex each view to the support-row order. Banks are detached constants
        # during the query update, as required by the alternating objective.
        sup_mb = {key: value[support_idx] for key, value in raw_mb.items()}
        sup_deb = {key: value[support_idx] for key, value in raw_deb.items()}
        bank_mb = _bank_for_training(support_rows, sup_mb, L_mb, k=k, n_init=n_init, seed=seed + epoch * 10007, device=dev)
        bank_deb = _bank_for_training(support_rows, sup_deb, L_deb, k=k, n_init=n_init, seed=seed + epoch * 10007 + 1, device=dev)
        query_rows = rows.iloc[query_idx].reset_index(drop=True)
        q_counts_mb = {"sent": all_counts_mb["sent"][query_idx], "clause": all_counts_mb["clause"][query_idx]}
        q_counts_deb = {"sent": all_counts_deb["sent"][query_idx], "clause": all_counts_deb["clause"][query_idx]}
        z_mb = _torch_encode({key: value[query_idx] for key, value in torch_mb.items()}, L_mb)
        z_deb = _torch_encode({key: value[query_idx] for key, value in torch_deb.items()}, L_deb)
        logits_mb = score_encoded_torch(z_mb, q_counts_mb, _bank_centers_torch(bank_mb, dev, z_mb["whole"].dtype))
        logits_deb = score_encoded_torch(z_deb, q_counts_deb, _bank_centers_torch(bank_deb, dev, z_deb["whole"].dtype))
        logits = 0.5 * (logits_mb + logits_deb)
        ce = balanced_ce_loss(logits, query_rows)
        pair = pair_balanced_logistic_loss(logits, query_rows)
        loss = 0.5 * ce + 0.5 * pair
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "ce": float(ce.detach().cpu()), "pair": float(pair.detach().cpu()), "loss": float(loss.detach().cpu())})
        support_query_checks.append({"epoch": epoch, "support_prompts": len(support_keys), "query_prompts": len(query_keys), "overlap": 0})

    # Final banks use every complete official/P1 outer-train passage.
    all_rows = rows.reset_index(drop=True)
    final_mb = _bank_for_training(all_rows, raw_mb, L_mb, k=k, n_init=n_init, seed=seed + 710_003, device=dev)
    final_deb = _bank_for_training(all_rows, raw_deb, L_deb, k=k, n_init=n_init, seed=seed + 710_009, device=dev)
    mb_state = BackboneState(
        A=nap_mb.A.astype(np.float32),
        mu=nap_mb.mu.astype(np.float32),
        L=L_mb.detach().cpu().numpy().astype(np.float32),
        v_whole=final_mb.centers["whole"],
        v_sent=final_mb.centers["sent"],
        v_clause=final_mb.centers["clause"],
    )
    deb_state = BackboneState(
        A=nap_deb.A.astype(np.float32),
        mu=nap_deb.mu.astype(np.float32),
        L=L_deb.detach().cpu().numpy().astype(np.float32),
        v_whole=final_deb.centers["whole"],
        v_sent=final_deb.centers["sent"],
        v_clause=final_deb.centers["clause"],
    )
    state = FoldState(fold=int(fold), seed=int(seed), arm=arm, no_soft_nap=bool(nap_mb.diagnostics["no_soft_nap"]), labels=tuple(LABELS), mb=mb_state, deb=deb_state)
    diagnostic = {
        "history": history,
        "support_query_checks": support_query_checks,
        "final_support": {
            "mb": _bank_diagnostic(final_mb),
            "deb": _bank_diagnostic(final_deb),
        },
        "soft_nap": {"mb": dict(nap_mb.diagnostics), "deb": dict(nap_deb.diagnostics)},
        "epochs": epochs,
        "learning_rate": 1e-3,
        "weight_decay": 1e-2,
        "temperature": PRIMARY_TEMPERATURE,
    }
    return state, diagnostic


def _bank_diagnostic(bank: PrototypeBank) -> dict[str, Any]:
    return {
        "support_passages": len(bank.support_ids),
        "support_prompt_keys": list(bank.support_prompt_keys),
        "class_order": list(bank.labels),
        "center_prompt_keys": {
            view: {label: [list(keys) for keys in clusters] for label, clusters in by_class.items()}
            for view, by_class in bank.center_prompt_keys.items()
        },
        "source_mass_by_class": {k: dict(v) for k, v in bank.source_mass_by_class.items()},
        "kish_ess": {view: values.tolist() for view, values in bank.kish_ess.items()},
    }


def train_metric_head(
    rows: pd.DataFrame,
    features_mb: Mapping[str, np.ndarray],
    features_deb: Mapping[str, np.ndarray],
    *,
    fold: int = 0,
    arm: str = "NP_real_patches",
    seed: int = 20261207,
    epochs: int = PRIMARY_EPOCHS,
    output_dim: int = 128,
    k: int = PRIMARY_K,
    n_init: int = PRIMARY_N_INIT,
    no_soft_nap: bool = False,
    device: str | torch.device = "cpu",
    expected_complete_groups: int | None = None,
) -> tuple[FoldState, dict[str, Any]]:
    """Fit one arm in one fold; CPU is intended only for tiny synthetic unit tests."""
    if epochs != PRIMARY_EPOCHS:
        # The helper remains configurable for tiny tests, while production CLI pins 12.
        if epochs <= 0:
            raise ValueError("epochs must be positive")
    nap_mb = fit_bounded_soft_nap(
        np.asarray(features_mb["whole"]), rows, no_soft_nap=no_soft_nap,
        expected_complete_groups=expected_complete_groups,
    )
    nap_deb = fit_bounded_soft_nap(
        np.asarray(features_deb["whole"]), rows, no_soft_nap=no_soft_nap,
        expected_complete_groups=expected_complete_groups,
    )
    return _fit_single_head(
        rows, features_mb, features_deb, nap_mb, nap_deb,
        fold=fold, arm=arm, seed=seed, epochs=epochs, output_dim=output_dim,
        k=k, n_init=n_init, device=device,
    )


def _state_to_arrays(state: FoldState) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "fold": np.asarray(state.fold, dtype=np.int32),
        "seed": np.asarray(state.seed, dtype=np.int64),
        "arm": np.asarray(state.arm, dtype=f"U{max(len(state.arm), 1)}"),
        "no_soft_nap": np.asarray(state.no_soft_nap, dtype=np.bool_),
        "labels": np.asarray(state.labels, dtype=f"U{max(map(len, state.labels), default=1)}"),
    }
    for prefix, backbone in (("mb", state.mb), ("deb", state.deb)):
        for name in ("A", "mu", "L", "v_whole", "v_sent", "v_clause"):
            value = np.asarray(getattr(backbone, name), dtype=np.float32)
            if value.dtype == object or not np.isfinite(value).all():
                raise ValueError(f"invalid {prefix}.{name} state array")
            arrays[f"{prefix}_{name}"] = value
    return arrays


def save_fold_state(state: FoldState, path: pathlib.Path) -> str:
    """Persist only numeric/Unicode arrays in an NPZ and return its SHA-256."""
    path = pathlib.Path(path)
    if path.suffix != ".npz":
        raise ValueError("fold state path must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **_state_to_arrays(state))
    return sha256_file(path)


def load_fold_state(path: pathlib.Path) -> FoldState:
    """Cold reload a fold state with pickle disabled and a strict field schema."""
    required = {"fold", "seed", "arm", "no_soft_nap", "labels"}
    required.update(f"{p}_{name}" for p in ("mb", "deb") for name in ("A", "mu", "L", "v_whole", "v_sent", "v_clause"))
    with np.load(path, allow_pickle=False) as npz:
        if set(npz.files) != required:
            raise ValueError(f"unexpected NPZ state fields: {sorted(set(npz.files) ^ required)}")
        data = {key: npz[key].copy() for key in required}
    labels = tuple(str(x) for x in data["labels"].tolist())
    if labels != tuple(LABELS):
        raise ValueError("fold state class order does not match canonical R07 class order")
    backbones: dict[str, BackboneState] = {}
    for prefix in ("mb", "deb"):
        vals = {name: data[f"{prefix}_{name}"] for name in ("A", "mu", "L", "v_whole", "v_sent", "v_clause")}
        if vals["A"].ndim != 2 or vals["A"].shape[0] != vals["A"].shape[1]:
            raise ValueError(f"invalid {prefix} A shape")
        if vals["mu"].shape != (vals["A"].shape[0],) or vals["L"].ndim != 2 or vals["L"].shape[1] != len(vals["mu"]):
            raise ValueError(f"invalid {prefix} centering/projection shape")
        for name in ("v_whole", "v_sent", "v_clause"):
            if vals[name].ndim != 3 or vals[name].shape[0] != NUM_CLASSES:
                raise ValueError(f"invalid {prefix} {name} prototype shape")
        backbones[prefix] = BackboneState(**vals)
    return FoldState(
        fold=int(data["fold"]), seed=int(data["seed"]), arm=str(data["arm"]),
        no_soft_nap=bool(data["no_soft_nap"]), labels=labels,
        mb=backbones["mb"], deb=backbones["deb"],
    )


def _single_feature_dict(features: Mapping[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in ("whole", "sent_pairs", "clauses", "sent_pairs_scrambled", "clauses_scrambled"):
        arr = np.asarray(features[key], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        out[key] = arr
    for key in ("sent_counts", "clause_counts"):
        value = np.asarray(features[key]).reshape(-1)
        out[key] = value[:1].astype(np.int64)
    if out["whole"].ndim == 2 and out["whole"].shape[0] == 1:
        out["whole"] = out["whole"][0]
    if out["whole"].ndim != 1 or out["sent_pairs"].ndim != 2 or out["clauses"].ndim != 2:
        raise ValueError("single-passage features must contain whole (D), spans (S,D), and counts")
    return out


def _single_logits(state: BackboneState, features: Mapping[str, Any], arm: str) -> np.ndarray:
    feat = _single_feature_dict(features)
    if arm == "NP_ctrl_whole_only":
        feat["sent_pairs"] = np.repeat(feat["whole"][None, :], feat["sent_pairs"].shape[0], axis=0)
        feat["clauses"] = np.repeat(feat["whole"][None, :], feat["clauses"].shape[0], axis=0)
    elif arm == "NP_ctrl_scrambled_spans":
        feat["sent_pairs"] = feat["sent_pairs_scrambled"]
        feat["clauses"] = feat["clauses_scrambled"]
    transformed = {
        name: (feat[name] - state.mu) @ state.A.T
        for name in ("whole", "sent_pairs", "clauses")
    }
    z = {name: _unit_np(values @ state.L.T) for name, values in transformed.items()}
    def view_max(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
        sims = values @ centers.reshape(-1, centers.shape[-1]).T
        return sims.reshape(len(values), NUM_CLASSES, -1).max(axis=2)
    whole_score = view_max(z["whole"][None, :], state.v_whole)[0]
    sent_score = view_max(z["sent_pairs"], state.v_sent)
    clause_score = view_max(z["clauses"], state.v_clause)
    ns = max(1, min(int(feat["sent_counts"][0]), len(sent_score)))
    nc = max(1, min(int(feat["clause_counts"][0]), len(clause_score)))
    logits = (0.5 * whole_score + 0.25 * sent_score[:ns].mean(axis=0) + 0.25 * clause_score[:nc].mean(axis=0)) / PRIMARY_TEMPERATURE
    return np.asarray(logits, dtype=np.float64)


def predict_single_passage(
    state: FoldState,
    features_mb: Mapping[str, Any],
    features_deb: Mapping[str, Any],
    *,
    return_logits: bool = False,
) -> np.ndarray:
    """Predict one passage using only cached passage-local vectors and fold state."""
    logits = 0.5 * (_single_logits(state.mb, features_mb, state.arm) + _single_logits(state.deb, features_deb, state.arm))
    if return_logits:
        return logits
    logits -= logits.max()
    probs = np.exp(logits)
    return probs / probs.sum()


def _row_features(features: Mapping[str, np.ndarray], index: int) -> dict[str, np.ndarray]:
    return {key: np.asarray(value[index]) for key, value in features.items()}


def predict_rowwise(
    state: FoldState,
    features_mb: Mapping[str, np.ndarray],
    features_deb: Mapping[str, np.ndarray],
    indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Single-passage-only prediction loop; never batches context across passages."""
    if indices is None:
        indices = range(len(features_mb["whole"]))
    return np.stack([
        predict_single_passage(state, _row_features(features_mb, int(i)), _row_features(features_deb, int(i)))
        for i in indices
    ])


def verify_cold_reload_parity(
    state: FoldState,
    reloaded: FoldState,
    features_mb: Mapping[str, np.ndarray],
    features_deb: Mapping[str, np.ndarray],
    *,
    indices: Sequence[int],
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Check repeat, cold-reload, and input-order parity on single passages."""
    indices = [int(i) for i in indices]
    if not indices:
        raise ValueError("at least one parity row is required")
    live = predict_rowwise(state, features_mb, features_deb, indices)
    cold = predict_rowwise(reloaded, features_mb, features_deb, indices)
    reverse = predict_rowwise(reloaded, features_mb, features_deb, list(reversed(indices)))[::-1]
    repeat = predict_rowwise(reloaded, features_mb, features_deb, indices)
    diffs = [float(np.max(np.abs(live - cold))), float(np.max(np.abs(cold - reverse))), float(np.max(np.abs(cold - repeat)))]
    mismatches = int(np.count_nonzero(live.argmax(axis=1) != cold.argmax(axis=1)))
    max_diff = max(diffs)
    result = {"n_passages": len(indices), "max_abs_diff": max_diff, "argmax_mismatches": mismatches, "tolerance": tolerance}
    if max_diff > tolerance or mismatches != 0:
        raise RuntimeError(f"cold-reload single-passage parity failed: {result}")
    return result


def _verify_cache(path: pathlib.Path, expected_backbone: str | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    path = pathlib.Path(path)
    manifest_path = path / "cache_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "ntl_r07_astra_patch_cache_v1":
        raise ValueError(f"unsupported patch cache manifest format in {manifest_path}")
    if expected_backbone is not None and manifest.get("backbone") != expected_backbone:
        raise ValueError(f"cache backbone {manifest.get('backbone')!r} != {expected_backbone!r}")
    records = manifest.get("files")
    if not isinstance(records, list):
        raise ValueError("cache manifest files must be a list")
    verified: set[str] = set()
    for record in records:
        rel = pathlib.PurePosixPath(str(record.get("path", "")))
        if rel.is_absolute() or len(rel.parts) != 1 or rel.name in ("", ".", ".."):
            raise ValueError(f"unsafe cache manifest path: {rel}")
        file_path = path / rel.name
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        if file_path.stat().st_size != int(record.get("size_bytes", -1)):
            raise ValueError(f"cache size mismatch for {file_path.name}")
        actual = sha256_file(file_path)
        if actual != str(record.get("sha256", "")):
            raise ValueError(f"cache SHA-256 mismatch for {file_path.name}")
        verified.add(rel.name)
    required = {"row_index.parquet", "patch_features.npz", "proj_Q.npy"}
    if not required.issubset(verified):
        raise ValueError(f"cache manifest missing required files: {sorted(required - verified)}")
    row_index = pd.read_parquet(path / "row_index.parquet")
    needed_columns = {"id", "source_group", "text_sha256", "n_visible_tokens", "is_truncated", "sent_count", "clause_count"}
    if needed_columns.difference(row_index.columns):
        raise ValueError(f"row_index schema missing {sorted(needed_columns.difference(row_index.columns))}")
    row_index = row_index.copy()
    row_index["id"] = row_index["id"].astype(str)
    if row_index["id"].duplicated().any():
        raise ValueError("duplicate ids in cache row_index")
    if int(manifest.get("n_rows", -1)) != len(row_index):
        raise ValueError("cache manifest row count differs from row_index")
    if int(manifest.get("proj_dim", -1)) != 256 or int(manifest.get("max_spans", -1)) != 8:
        raise ValueError("R07-NP requires 256-d projections and an eight-span cache")
    arrays: dict[str, np.ndarray] = {}
    with np.load(path / "patch_features.npz", allow_pickle=False) as npz:
        if set(npz.files) != set(CACHE_NPZ_KEYS):
            raise ValueError(f"unexpected patch_features.npz fields: {sorted(set(npz.files) ^ set(CACHE_NPZ_KEYS))}")
        arrays = {key: npz[key].copy() for key in CACHE_NPZ_KEYS}
    projection_file = np.load(path / "proj_Q.npy", allow_pickle=False)
    if arrays["proj_Q"].shape != projection_file.shape or not np.array_equal(arrays["proj_Q"], projection_file):
        raise ValueError("proj_Q.npy differs from the projection stored in patch_features.npz")
    if arrays["proj_Q"].dtype == object or not np.isfinite(arrays["proj_Q"]).all():
        raise ValueError("invalid projection in patch cache")
    if arrays["proj_Q"].ndim != 2 or arrays["proj_Q"].shape[1] != 256:
        raise ValueError("cache proj_Q must have shape (hidden_dim, 256)")
    n = len(row_index)
    if arrays["whole"].ndim != 2 or arrays["whole"].shape[0] != n:
        raise ValueError("whole array does not align with row_index")
    if arrays["whole"].shape[1] != 256:
        raise ValueError(f"expected 256-d cache embeddings, got {arrays['whole'].shape[1]}")
    for key in ("sent_pairs", "clauses", "sent_pairs_scrambled", "clauses_scrambled"):
        if arrays[key].ndim != 3 or arrays[key].shape[0] != n or arrays[key].shape[2] != 256:
            raise ValueError(f"invalid {key} shape")
        if arrays[key].shape[1] != 8:
            raise ValueError(f"{key} cache must contain exactly eight span slots")
    for key in ("sent_counts", "clause_counts"):
        if arrays[key].shape != (n,):
            raise ValueError(f"invalid {key} shape")
    if np.any(arrays["sent_counts"] < 1) or np.any(arrays["sent_counts"] > arrays["sent_pairs"].shape[1]):
        raise ValueError("sent_counts exceed the cached sentence span range")
    if np.any(arrays["clause_counts"] < 1) or np.any(arrays["clause_counts"] > arrays["clauses"].shape[1]):
        raise ValueError("clause_counts exceed the cached clause span range")
    for key in CACHE_FEATURE_KEYS:
        if arrays[key].dtype == object:
            raise ValueError(f"object array forbidden in cache field {key}")
        if np.issubdtype(arrays[key].dtype, np.number) and not np.isfinite(arrays[key]).all():
            raise ValueError(f"non-finite cache feature values in {key}")
    for col, arr in (("sent_count", arrays["sent_counts"]), ("clause_count", arrays["clause_counts"])):
        if not np.array_equal(row_index[col].to_numpy(dtype=np.int64), arr.astype(np.int64)):
            raise ValueError(f"row_index {col} differs from patch feature counts")
    return row_index, arrays, manifest


def load_two_backbone_caches(
    modernbert_cache: pathlib.Path,
    deberta_cache: pathlib.Path,
    *,
    expected_rows: int = EXPECTED_CACHE_ROWS,
) -> CacheBundle:
    """Verify both SHA manifests and align every array strictly by passage ID."""
    mb_index, mb_arrays, mb_manifest = _verify_cache(modernbert_cache, "modernbert-large")
    deb_index, deb_arrays, deb_manifest = _verify_cache(deberta_cache, "deberta-v3-large")
    if len(mb_index) != expected_rows or len(deb_index) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows in each cache; got {len(mb_index)}, {len(deb_index)}")
    mb_index = mb_index.set_index("id", drop=False)
    deb_index = deb_index.set_index("id", drop=False)
    mb_ids = set(mb_index.index.astype(str))
    deb_ids = set(deb_index.index.astype(str))
    if mb_ids != deb_ids:
        raise ValueError(f"backbone cache ID sets differ: mb_only={len(mb_ids-deb_ids)}, deb_only={len(deb_ids-mb_ids)}")
    ordered_ids = sorted(mb_ids)
    mb_rows = mb_index.loc[ordered_ids]
    deb_rows = deb_index.loc[ordered_ids]
    if not np.array_equal(mb_rows["text_sha256"].astype(str).to_numpy(), deb_rows["text_sha256"].astype(str).to_numpy()):
        raise ValueError("backbone text_sha256 mismatch for one or more IDs")
    if not np.array_equal(mb_rows["source_group"].astype(str).to_numpy(), deb_rows["source_group"].astype(str).to_numpy()):
        raise ValueError("backbone source_group mismatch for one or more IDs")
    mb_pos = {row_id: i for i, row_id in enumerate(mb_index.index.astype(str))}
    deb_pos = {row_id: i for i, row_id in enumerate(deb_index.index.astype(str))}
    mb_order = np.asarray([mb_pos[row_id] for row_id in ordered_ids], dtype=np.int64)
    deb_order = np.asarray([deb_pos[row_id] for row_id in ordered_ids], dtype=np.int64)
    aligned: dict[str, np.ndarray] = {}
    for key in CACHE_FEATURE_KEYS:
        aligned[f"mb_{key}"] = mb_arrays[key][mb_order]
        aligned[f"deb_{key}"] = deb_arrays[key][deb_order]
    row_index = mb_rows.reset_index(drop=True)
    row_index["id"] = row_index["id"].astype(str)
    for col in ("sent_count", "clause_count", "is_truncated", "n_visible_tokens"):
        row_index[f"deb_{col}"] = deb_rows[col].to_numpy()
    return CacheBundle(row_index=row_index, features=aligned, manifests={"modernbert": mb_manifest, "deberta": deb_manifest})


def _features_for_ids(bundle: CacheBundle, rows: pd.DataFrame, backbone: str) -> dict[str, np.ndarray]:
    ids = rows["id"].astype(str).to_numpy()
    if len(set(ids)) != len(ids):
        raise ValueError("rows contain duplicate passage IDs")
    index_ids = bundle.row_index["id"].astype(str).to_numpy()
    pos = {row_id: i for i, row_id in enumerate(index_ids)}
    missing = set(ids).difference(pos)
    if missing:
        raise ValueError(f"cache missing {len(missing)} requested IDs")
    order = np.asarray([pos[row_id] for row_id in ids], dtype=np.int64)
    return {key: bundle.features[f"{backbone}_{key}"][order] for key in CACHE_FEATURE_KEYS}


def _attach_and_verify_metadata(datasets: Mapping[str, pd.DataFrame], bundle: CacheBundle) -> tuple[pd.DataFrame, pd.DataFrame]:
    corpus = pd.concat([datasets["dev"], datasets["p1"], datasets["p2"]], ignore_index=True)
    corpus["id"] = corpus["id"].astype(str)
    if len(corpus) != EXPECTED_CACHE_ROWS or corpus["id"].nunique() != EXPECTED_CACHE_ROWS:
        raise ValueError("authorized R07 corpus must contain 4,133 unique passage IDs")
    index = bundle.row_index[["id", "source_group", "text_sha256", "sent_count", "clause_count", "is_truncated", "n_visible_tokens"]]
    joined = corpus.merge(index, on="id", how="left", validate="one_to_one", suffixes=("", "_cache"), indicator=True)
    if not (joined["_merge"] == "both").all():
        raise ValueError("cache is missing one or more authorized corpus IDs")
    joined = joined.drop(columns="_merge")
    if (joined["source_group"].astype(str) != joined["source_group_cache"].astype(str)).any():
        raise ValueError("cache source_group differs from authorized corpus source")
    actual_hashes = [sha256_bytes(str(text).encode("utf-8")) for text in joined["text"].tolist()]
    if not np.array_equal(np.asarray(actual_hashes), joined["text_sha256"].astype(str).to_numpy()):
        raise ValueError("cache text SHA-256 differs from authorized passage text")
    joined = joined.drop(columns=["source_group_cache"])
    joined = joined.rename(columns={"text_sha256": "cache_text_sha256"})
    return joined, datasets["dev"].sort_values("id").reset_index(drop=True)


def _load_oof(path: pathlib.Path, dev: pd.DataFrame) -> np.ndarray:
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest_path = path.parent / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"OOF artifact manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {str(r["path"]): r for r in manifest.get("files", [])}
    record = records.get(path.name)
    if record is None:
        raise ValueError(f"OOF artifact is not listed in its manifest: {path}")
    if path.stat().st_size != int(record["size_bytes"]) or sha256_file(path) != record["sha256"]:
        raise ValueError(f"OOF artifact fails manifest check: {path}")
    frame = pd.read_parquet(path)
    frame["id"] = frame["id"].astype(str)
    target = dev[["id", "model"]].copy()
    target["id"] = target["id"].astype(str)
    merged = target.merge(frame, on="id", how="left", validate="one_to_one", suffixes=("_target", "_oof"), indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"OOF IDs do not cover Dev-50: {path}")
    model_col = "model_oof" if "model_oof" in merged else "model"
    if (merged[model_col].astype(str) != merged["model_target"].astype(str)).any():
        raise ValueError(f"OOF labels mismatch Dev-50: {path}")
    if all(f"prob_{label}" in merged for label in LABELS):
        cols = [f"prob_{label}" for label in LABELS]
    elif all(label in merged for label in LABELS):
        cols = list(LABELS)
    else:
        raise ValueError(f"OOF probability columns do not match canonical classes: {path}")
    p = merged[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f"invalid OOF probabilities in {path}")
    return p / p.sum(axis=1, keepdims=True)


def _error_state(pred: int, truth: int) -> int:
    if pred == truth:
        return 0
    p_lbl, y_lbl = LABELS[pred], LABELS[truth]
    return 1 if FAMILY_MAP[p_lbl] == FAMILY_MAP[y_lbl] else 2


def transition_table(dev: pd.DataFrame, probs_a: np.ndarray, probs_b: np.ndarray) -> dict[str, Any]:
    y = np.asarray([LABEL_TO_IDX[str(label)] for label in dev["model"]], dtype=np.int64)
    pa, pb = np.asarray(probs_a).argmax(axis=1), np.asarray(probs_b).argmax(axis=1)
    table = np.zeros((3, 3), dtype=np.int64)
    for truth, pred_a, pred_b in zip(y, pa, pb):
        table[_error_state(int(pred_a), int(truth)), _error_state(int(pred_b), int(truth))] += 1
    return {"row_states": ["correct", "within_family_error", "cross_family_error"], "column_states": ["correct", "within_family_error", "cross_family_error"], "counts": table.tolist(), "n_rows": int(table.sum())}


def _slice_metrics(dev: pd.DataFrame, probs: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {"n": 0, "hits": 0, "balanced_accuracy": None}
    pred = np.asarray(probs)[mask].argmax(axis=1)
    y = np.asarray([LABEL_TO_IDX[str(x)] for x in dev.loc[mask, "model"]], dtype=np.int64)
    hits = int((pred == y).sum())
    return {"n": int(mask.sum()), "hits": hits, "balanced_accuracy": float(hits / mask.sum())}


def _write_overall_manifest(out_dir: pathlib.Path, *, excluded: Sequence[str] = ()) -> dict[str, Any]:
    excluded_set = set(excluded) | {"artifact_manifest.json"}
    files: list[dict[str, Any]] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.relative_to(out_dir).as_posix() in excluded_set:
            continue
        rel = path.relative_to(out_dir).as_posix()
        files.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "format": "ntl_r07_astra_patch_metric_manifest_v1",
        **scope_metadata(),
        "files": files,
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """Run the registered three-arm, five-fold NP panel on the authorized remote GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("production R07-NP training requires the authorized remote CUDA GPU")
    out_dir = pathlib.Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {out_dir}")
    datasets = verify_r06_split_and_load_datasets(pathlib.Path(args.root))
    bundle = load_two_backbone_caches(args.modernbert_cache, args.deberta_cache)
    corpus, dev = _attach_and_verify_metadata(datasets, bundle)
    # Load incumbents and verify exact row identity before any expensive fitting.
    p7, g7 = load_baseline_7group_oof(pathlib.Path(args.root))
    c2_path = pathlib.Path(args.root) / "runs/NTL-R07/C/C2_patch_multiprototype_shrinkage/oof.parquet"
    p_c2 = _load_oof(c2_path, dev)
    g7_list = [g7[name] for name in sorted(g7)]
    p_b8 = logpool_probs(g7_list + [p_c2])
    if len(dev) != 900 or p7.shape[0] != 900:
        raise ValueError("fixed incumbent comparison requires all 900 Dev-50 rows")

    out_dir.mkdir(parents=True, exist_ok=True)
    arm_probs = {arm: np.full((len(dev), NUM_CLASSES), np.nan, dtype=np.float64) for arm in ARM_NAMES}
    diagnostics: dict[str, Any] = {"folds": {}, "cache_manifests": {k: dict(v) for k, v in bundle.manifests.items()}}
    dev_id_to_pos = {str(row_id): i for i, row_id in enumerate(dev["id"].astype(str))}

    for fold in range(5):
        train_df, val_df = build_outer_fold_splits(datasets["dev"], datasets["p1"], datasets["p2"], fold)
        train_df["id"] = train_df["id"].astype(str)
        val_df["id"] = val_df["id"].astype(str)
        train_df = train_df.merge(corpus[["id", "sent_count", "clause_count", "is_truncated", "n_visible_tokens"]], on="id", how="left", validate="one_to_one")
        val_df = val_df.merge(corpus[["id", "sent_count", "clause_count", "is_truncated", "n_visible_tokens"]], on="id", how="left", validate="one_to_one")
        if train_df[["sent_count", "clause_count", "is_truncated"]].isna().any().any():
            raise ValueError("cache metadata missing for training rows")
        train_mb = _features_for_ids(bundle, train_df, "mb")
        train_deb = _features_for_ids(bundle, train_df, "deb")
        val_mb = _features_for_ids(bundle, val_df, "mb")
        val_deb = _features_for_ids(bundle, val_df, "deb")
        expected_complete = 177
        fold_diag: dict[str, Any] = {"complete_prompt_keys": list(_complete_prompt_keys(train_df))}
        if len(fold_diag["complete_prompt_keys"]) != expected_complete:
            raise ValueError(f"outer fold {fold} has {len(fold_diag['complete_prompt_keys'])} complete prompts, expected 177")
        for arm in ARM_NAMES:
            started = time.perf_counter()
            state, diag = train_metric_head(
                train_df.reset_index(drop=True), train_mb, train_deb,
                fold=fold, arm=arm, seed=args.seed, epochs=PRIMARY_EPOCHS,
                output_dim=128, k=PRIMARY_K, n_init=PRIMARY_N_INIT,
                no_soft_nap=args.no_soft_nap, device=args.device,
                expected_complete_groups=expected_complete,
            )
            arm_dir = out_dir / "folds" / f"fold_{fold}" / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            state_path = arm_dir / "fold_state.npz"
            save_fold_state(state, state_path)
            cold = load_fold_state(state_path)
            parity_indices = list(range(min(8, len(val_df))))
            parity = verify_cold_reload_parity(state, cold, val_mb, val_deb, indices=parity_indices, tolerance=1e-4)
            val_probs = predict_rowwise(cold, val_mb, val_deb)
            for local_i, row_id in enumerate(val_df["id"].astype(str)):
                arm_probs[arm][dev_id_to_pos[row_id]] = val_probs[local_i]
            diag["cold_reload_parity"] = parity
            diag["elapsed_sec"] = time.perf_counter() - started
            (arm_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            fold_diag[arm] = {"elapsed_sec": diag["elapsed_sec"], "parity": parity, "support": diag["final_support"]}
        diagnostics["folds"][str(fold)] = fold_diag

    if any(not np.isfinite(probs).all() for probs in arm_probs.values()):
        raise RuntimeError("OOF prediction assembly left missing rows")
    report: dict[str, Any] = {
        "format": "ntl_r07_astra_patch_metric_report_v1",
        "seed": int(args.seed),
        "folds": 5,
        "arms": {},
        "scope_metadata": scope_metadata(),
        "cache_rows": len(bundle.row_index),
        "complete_prompt_count_per_fold": 177,
    }
    for arm in ARM_NAMES:
        p_np = arm_probs[arm]
        p_7g_np = logpool_probs(g7_list + [p_np])
        p_b8_np = logpool_probs(g7_list + [p_c2, p_np])
        arm_predictions = {
            "standalone": p_np,
            "plus_7g_8_voter": p_7g_np,
            "plus_B8_9_voter": p_b8_np,
        }
        arm_results: dict[str, Any] = {
            "fold_metrics": {},
            "metrics": {},
            "paired_bootstrap": {},
            "transitions": {},
            "slices": {},
        }
        for name, probs in arm_predictions.items():
            metrics = evaluate_oof_probabilities(dev, probs, name=f"{arm}_{name}")
            arm_results["metrics"][name] = metrics
            pred_dir = out_dir / "oof" / arm / name
            save_oof_and_manifest(pred_dir, dev, probs, experiment_id=f"R07_NP_{arm}_{name}", metrics=metrics, extra_meta={"arm": arm, "prediction": name})
        for prediction_name, prediction_probs in arm_predictions.items():
            arm_results["fold_metrics"][prediction_name] = {}
            for fold_id in range(5):
                fold_mask = dev["r06_dev_fold"].astype(int).to_numpy() == fold_id
                arm_results["fold_metrics"][prediction_name][str(fold_id)] = evaluate_oof_probabilities(
                    dev.loc[fold_mask].reset_index(drop=True), prediction_probs[fold_mask],
                    name=f"{arm}_{prediction_name}_fold_{fold_id}",
                )

        reference_probs = {
            "7g": p7,
            "B8": p_b8,
            "control_whole_only": arm_probs["NP_ctrl_whole_only"],
            "control_scrambled_spans": arm_probs["NP_ctrl_scrambled_spans"],
        }
        control_7g = logpool_probs(g7_list + [arm_probs["NP_ctrl_whole_only"]])
        control_b8 = logpool_probs(g7_list + [p_c2, arm_probs["NP_ctrl_whole_only"]])
        scrambled_7g = logpool_probs(g7_list + [arm_probs["NP_ctrl_scrambled_spans"]])
        scrambled_b8 = logpool_probs(g7_list + [p_c2, arm_probs["NP_ctrl_scrambled_spans"]])
        matched_blend_refs = {
            "standalone": reference_probs,
            "plus_7g_8_voter": {"7g": p7, "B8": p_b8, "control_whole_only": control_7g, "control_scrambled_spans": scrambled_7g},
            "plus_B8_9_voter": {"7g": p7, "B8": p_b8, "control_whole_only": control_b8, "control_scrambled_spans": scrambled_b8},
        }
        for prediction_name, prediction_probs in arm_predictions.items():
            arm_results["paired_bootstrap"][prediction_name] = {}
            arm_results["transitions"][prediction_name] = {}
            for reference, probs_ref in matched_blend_refs[prediction_name].items():
                arm_results["paired_bootstrap"][prediction_name][reference] = paired_prompt_cluster_bootstrap(
                    dev, prediction_probs, probs_ref, n_draws=2000, seed=20261207,
                )
                arm_results["transitions"][prediction_name][reference] = transition_table(dev, probs_ref, prediction_probs)

        cache_meta = bundle.row_index.set_index("id").reindex(dev["id"].astype(str))
        arm_results["slices"] = {}
        for prediction_name, prediction_probs in arm_predictions.items():
            arm_results["slices"][prediction_name] = {}
            for backbone, sent_col, clause_col, trunc_col in (
                ("modernbert", "sent_count", "clause_count", "is_truncated"),
                ("deberta", "deb_sent_count", "deb_clause_count", "deb_is_truncated"),
            ):
                single_mask = (cache_meta[sent_col].to_numpy(dtype=np.int64) == 1) & (cache_meta[clause_col].to_numpy(dtype=np.int64) == 1)
                trunc_mask = cache_meta[trunc_col].to_numpy(dtype=bool)
                arm_results["slices"][prediction_name][backbone] = {
                    "single_window": _slice_metrics(dev, prediction_probs, single_mask),
                    "multi_window": _slice_metrics(dev, prediction_probs, ~single_mask),
                    "truncated": _slice_metrics(dev, prediction_probs, trunc_mask),
                    "not_truncated": _slice_metrics(dev, prediction_probs, ~trunc_mask),
                }
        report["arms"][arm] = arm_results
    report["fixed_incumbents"] = {
        "7g": evaluate_oof_probabilities(dev, p7, name="7g"),
        "B8": evaluate_oof_probabilities(dev, p_b8, name="B8"),
    }
    report["paired_control_comparisons"] = {
        arm: {
            "vs_whole_only": paired_prompt_cluster_bootstrap(dev, arm_probs[arm], arm_probs["NP_ctrl_whole_only"], n_draws=2000, seed=20261207),
            "vs_scrambled_spans": paired_prompt_cluster_bootstrap(dev, arm_probs[arm], arm_probs["NP_ctrl_scrambled_spans"], n_draws=2000, seed=20261207),
        }
        for arm in ARM_NAMES
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "run_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_overall_manifest(out_dir)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--modernbert-cache", type=pathlib.Path, required=True)
    parser.add_argument("--deberta-cache", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-soft-nap", action="store_true", help="fixed-geometry inner diagnostic with A=I")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not str(args.device).startswith("cuda"):
        raise SystemExit("production folds must run on an authorized remote CUDA GPU")
    report = run_experiment(args)
    print(json.dumps({"out_dir": str(args.out_dir), "arms": sorted(report["arms"]), "folds": 5, "scope_metadata": scope_metadata()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
