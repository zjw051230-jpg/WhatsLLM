"""Track G: inner-calibrated, true nested three-voter fusion.

All fitted preprocessing and voters are scoped to their declared folds. Outputs
use the R08 Parquet/JSON contract and avoid executable serialization formats.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from whatsllm.experiments.r07 import common as r07_common
from whatsllm.experiments.r07 import track_c_style_and_proto as r07_c2
from whatsllm.experiments.r07.prompt_deconfound import fit_prompt_nuisance_whitener
from whatsllm.experiments.r08 import bounded, contracts, mixer

VOTERS = ("C2", "r08_06_f1_f2_no14b_learned", "r08_12_n_discriminative_dual")
POOLING_RULES = ("G_equal_raw", "G_equal_temp", "G_reliability_gated")
NUM_CLASSES = 18
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def exclusion_pair_code(k: int, j: int) -> int:
    """Return the symmetric exclusion code for distinct folds in 0..4."""
    if isinstance(k, bool) or isinstance(j, bool) or not isinstance(k, (int, np.integer)) or not isinstance(j, (int, np.integer)):
        raise ValueError("k and j must be integer folds")
    k, j = int(k), int(j)
    if k not in range(5) or j not in range(5) or k == j:
        raise ValueError("k and j must be distinct folds in {0, 1, 2, 3, 4}")
    low, high = sorted((k, j))
    return 5 * low + high + 1


def _pair_code_table() -> dict[tuple[int, int], int]:
    codes = {(k, j): exclusion_pair_code(k, j) for k in range(5) for j in range(k + 1, 5)}
    if len(set(codes.values())) != 10:
        raise AssertionError("The ten symmetric exclusion pairs must have distinct codes")
    return codes


_PAIR_CODES = _pair_code_table()


def nested_seed_schedule(seed: int, code: int) -> dict[str, Any]:
    """Return frozen preprocessing, MLP-head, and C2 class seed values."""
    if isinstance(code, bool) or not isinstance(code, (int, np.integer)) or int(code) < 0:
        raise ValueError("code must be a non-negative integer")
    seed, code = int(seed), int(code)
    return {
        "preprocessing": seed + code,
        "neural_head": seed + 10 * code,
        "c2_kmeans_by_class": [seed + 17 * code + c for c in range(NUM_CLASSES)],
    }


def _as_logits(logits: Any, *, voters: int | None = None) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    expected = (voters, NUM_CLASSES) if voters is not None else (NUM_CLASSES,)
    if values.ndim != (3 if voters is not None else 2) or values.shape[1:] != expected:
        raise ValueError(f"logits must have shape (N, {', '.join(map(str, expected))})")
    if values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("logits must be non-empty and finite")
    return values


def _as_labels(y_true: Any, n_rows: int) -> np.ndarray:
    labels = np.asarray(y_true)
    if labels.ndim != 1 or len(labels) != n_rows:
        raise ValueError("y_true must be aligned class indices or canonical labels")
    if np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int64, copy=False)
    else:
        labels = _encode_labels(labels)
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise ValueError("y_true class indices must be in 0..17")
    return labels


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    return values - logsumexp(values, axis=-1, keepdims=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(np.asarray(logits, dtype=np.float64)))


def _temperature_derivative(logits: np.ndarray, labels: np.ndarray, u: float) -> float:
    q = _softmax(float(u) * logits)
    expected = np.sum(q * logits, axis=1, dtype=np.float64)
    correct = logits[np.arange(len(labels)), labels]
    return float(np.mean(expected - correct, dtype=np.float64))


def fit_inverse_temperature(
    logits: Any, y_true: Any, u_min: float = 0.2, u_max: float = 4.0, steps: int = 80
) -> float:
    """Minimize mean NLL of softmax(u*z) using the monotone derivative."""
    values = _as_logits(logits)
    labels = _as_labels(y_true, len(values))
    u_min, u_max = float(u_min), float(u_max)
    if not (math.isfinite(u_min) and math.isfinite(u_max) and 0.0 < u_min < u_max):
        raise ValueError("Require finite bounds 0 < u_min < u_max")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 1:
        raise ValueError("steps must be a positive integer")
    if float(np.max(np.max(values, axis=1) - np.min(values, axis=1))) <= 1e-12:
        return 1.0
    g_lo = _temperature_derivative(values, labels, u_min)
    g_hi = _temperature_derivative(values, labels, u_max)
    if abs(g_lo) <= 1e-15 and abs(g_hi) <= 1e-15:
        return 1.0
    if g_lo >= 0.0:
        return u_min
    if g_hi <= 0.0:
        return u_max
    lo, hi = u_min, u_max
    for _ in range(int(steps)):
        mid = 0.5 * (lo + hi)
        if _temperature_derivative(values, labels, mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _validate_inverse_temperatures(values: Any) -> np.ndarray:
    temperatures = np.asarray(values, dtype=np.float64)
    if temperatures.shape != (3,) or not np.isfinite(temperatures).all() or np.any(temperatures <= 0):
        raise ValueError("inverse_temperatures must contain three positive finite values")
    return temperatures


def _pool_log_components(logits: Any, inverse_temperatures: Any, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = _as_logits(logits, voters=3)
    temperatures = _validate_inverse_temperatures(inverse_temperatures)
    beta = float(beta)
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative")
    log_q = _log_softmax(values * temperatures[None, :, None])
    q = np.exp(log_q)
    top_two = np.partition(q, kth=NUM_CLASSES - 2, axis=2)[:, :, -2:]
    reliability = top_two[:, :, 1] - top_two[:, :, 0]
    if beta == 0.0:
        # This branch makes the beta-zero identity bit-for-bit exact.
        weights = np.full((len(values), 3), 1.0 / 3.0, dtype=np.float64)
        pooled_log = np.mean(log_q, axis=1, dtype=np.float64)
    else:
        gate_logits = beta * reliability
        gate = np.exp(gate_logits - logsumexp(gate_logits, axis=1, keepdims=True))
        weights = 0.5 / 3.0 + 0.5 * gate
        pooled_log = np.sum(weights[:, :, None] * log_q, axis=1, dtype=np.float64)
    pooled_log -= logsumexp(pooled_log, axis=1, keepdims=True)
    return pooled_log, weights, reliability


def _pool_components(logits: Any, inverse_temperatures: Any, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pooled_log, weights, reliability = _pool_log_components(logits, inverse_temperatures, beta)
    return np.exp(pooled_log), weights, reliability


def pool_three_voters(
    logits: Any,
    inverse_temperatures: Any = (1.0, 1.0, 1.0),
    beta: float = 0.0,
    *,
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Pool three voters by equal log pooling or single-passage reliability."""
    pooled, weights, _ = _pool_components(logits, inverse_temperatures, beta)
    return (pooled, weights) if return_weights else pooled


def fit_reliability_beta(
    logits: Any,
    y_true: Any,
    inverse_temperatures: Any = (1.0, 1.0, 1.0),
    *,
    return_scores: bool = False,
) -> float | dict[str, Any]:
    """Choose beta on 0.00..2.00 by 0.05 grid with the frozen ridge penalty."""
    values = _as_logits(logits, voters=3)
    labels = _as_labels(y_true, len(values))
    temperatures = _validate_inverse_temperatures(inverse_temperatures)
    scores: list[dict[str, float]] = []
    best_beta, best_objective = 0.0, math.inf
    for index in range(41):
        beta = round(0.05 * index, 2)
        pooled_log, _, _ = _pool_log_components(values, temperatures, beta)
        nll = float(-np.mean(pooled_log[np.arange(len(labels)), labels], dtype=np.float64))
        objective = nll + 0.01 * beta * beta
        scores.append({"beta": beta, "mean_nll": nll, "objective": objective})
        if objective < best_objective - 1e-12:
            best_beta, best_objective = beta, objective
        # Grid order and the strict 1e-12 comparison give ties to smaller beta.
    if return_scores:
        return {"beta": best_beta, "objective": best_objective, "grid_scores": scores}
    return best_beta


def _encode_labels(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    result = []
    for value in np.asarray(values, dtype=object).tolist():
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            index = int(value)
        else:
            try:
                index = contracts.LABEL_TO_IDX[str(value)]
            except KeyError as exc:
                raise ValueError(f"Unknown canonical class label {value!r}") from exc
        if index not in range(NUM_CLASSES):
            raise ValueError(f"Class index out of range: {value!r}")
        result.append(index)
    return np.asarray(result, dtype=np.int64)


@dataclass
class C2State:
    """Fold-local R07 C2 preprocessing and D2-weighted prototypes."""
    raw_svd: Any
    style_svd: Any
    stylometry_scaler: StandardScaler
    multiview_whitener: Any
    prototypes: np.ndarray
    fit_indices: np.ndarray
    seed: int
    code: int
    svd_dim: int
    n_prototypes: int
    kmeans_n_init: int
    temperature: float
    fit_ids: tuple[str, ...] = ()


def fit_c2_split(
    texts: Sequence[Any],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    fit_indices: Sequence[int] | np.ndarray,
    *,
    seed: int = 20261207,
    code: int = 0,
    svd_dim: int = 320,
    n_prototypes: int = 3,
    kmeans_n_init: int = 5,
    temperature: float = 0.08,
    row_ids: Sequence[Any] | np.ndarray | None = None,
) -> C2State:
    """Fit R07 raw/style/dense views, whitener, and class prototypes on fit rows."""
    text_values = np.asarray(texts, dtype=object)
    label_values = np.asarray(labels, dtype=object)
    prompts = np.asarray(prompt_keys, dtype=object)
    sources = np.asarray(source_groups, dtype=object)
    n_rows = len(text_values)
    if text_values.ndim != 1 or any(v.ndim != 1 or len(v) != n_rows for v in (label_values, prompts, sources)):
        raise ValueError("texts, labels, prompt_keys, and source_groups must be aligned vectors")
    indices = np.asarray(fit_indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("fit_indices must be a one-dimensional integer vector")
    indices = indices.astype(np.int64, copy=False)
    if len(indices) == 0 or len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= n_rows):
        raise ValueError("fit_indices must be non-empty, unique, and in range")
    if isinstance(svd_dim, bool) or int(svd_dim) < 1 or isinstance(n_prototypes, bool) or int(n_prototypes) < 1:
        raise ValueError("svd_dim and n_prototypes must be positive")
    if isinstance(kmeans_n_init, bool) or int(kmeans_n_init) < 1 or not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("kmeans_n_init and temperature must be positive")
    fit_texts = [str(text_values[i]) for i in indices]
    y_train = _encode_labels(label_values[indices])
    prompt_train = [str(v) for v in prompts[indices]]
    source_train = [str(v) for v in sources[indices]]
    if row_ids is None:
        fit_ids = tuple(str(i) for i in indices)
    else:
        ids = np.asarray(row_ids, dtype=object)
        if ids.ndim != 1 or len(ids) != n_rows:
            raise ValueError("row_ids must align with texts")
        fit_ids = tuple(str(ids[i]) for i in indices)
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("fit row IDs must be unique")

    schedule = nested_seed_schedule(seed, code)
    style_train = [r07_common.transform_decontented_style_view(text) for text in fit_texts]
    Xraw, _, raw_state = r07_c2._fit_tfidf_svd(
        fit_texts, fit_texts, svd_dim=int(svd_dim), seed=schedule["preprocessing"], is_style_tokens=False
    )
    Xstyle, _, style_state = r07_c2._fit_tfidf_svd(
        style_train, style_train, svd_dim=int(svd_dim), seed=schedule["preprocessing"], is_style_tokens=True
    )
    dense, _columns = r07_common.extract_stylometry_matrix(fit_texts)
    stylometry_scaler = StandardScaler()
    Xdense = stylometry_scaler.fit_transform(dense)
    Xdense /= np.maximum(np.linalg.norm(Xdense, axis=1, keepdims=True), 1e-8)
    Xmv = np.hstack((Xraw, Xstyle, Xdense))
    whitener = fit_prompt_nuisance_whitener(
        Xmv, prompt_train, y_train, source_train, num_classes=NUM_CLASSES,
        lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True,
    )
    Z = whitener.transform(Xmv)
    class_names = [contracts.LABELS[c] for c in y_train]
    d2_weights = r07_common.compute_d2_class_weights(class_names, source_train)
    prototypes = np.empty((NUM_CLASSES, int(n_prototypes), Z.shape[1]), dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        mask = y_train == class_index
        if int(mask.sum()) < int(n_prototypes):
            raise ValueError(f"C2 class {class_index} has fewer rows than n_prototypes")
        km = KMeans(
            n_clusters=int(n_prototypes), n_init=int(kmeans_n_init),
            random_state=schedule["c2_kmeans_by_class"][class_index],
        )
        km.fit(Z[mask], sample_weight=d2_weights[mask])
        centers = km.cluster_centers_
        prototypes[class_index] = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    return C2State(
        raw_svd=raw_state, style_svd=style_state, stylometry_scaler=stylometry_scaler,
        multiview_whitener=whitener, prototypes=prototypes, fit_indices=indices.copy(),
        seed=int(seed), code=int(code), svd_dim=int(svd_dim), n_prototypes=int(n_prototypes),
        kmeans_n_init=int(kmeans_n_init), temperature=float(temperature), fit_ids=fit_ids,
    )


def score_c2_passages(c2_state: C2State, passages: Sequence[Any]) -> np.ndarray:
    """Independently score each passage by R07 full MaxSim and two-sentence windows."""
    if not isinstance(c2_state, C2State):
        raise ValueError("c2_state must be a C2State from fit_c2_split")
    texts = [str(text) for text in passages]
    output = np.empty((len(texts), NUM_CLASSES), dtype=np.float64)
    for row, text in enumerate(texts):
        patches = r07_c2._split_passage_patches(text)
        raw_full = r07_c2._transform_tfidf_svd([text], c2_state.raw_svd, is_style_tokens=False)
        style_full = r07_c2._transform_tfidf_svd(
            [r07_common.transform_decontented_style_view(text)], c2_state.style_svd, is_style_tokens=True
        )
        dense_full = c2_state.stylometry_scaler.transform(r07_common.extract_stylometry_matrix([text])[0])
        dense_full /= np.maximum(np.linalg.norm(dense_full, axis=1, keepdims=True), 1e-8)
        z_full = c2_state.multiview_whitener.transform(np.hstack((raw_full, style_full, dense_full)))[0]
        raw_patch = r07_c2._transform_tfidf_svd(patches, c2_state.raw_svd, is_style_tokens=False)
        style_patch_texts = [r07_common.transform_decontented_style_view(p) for p in patches]
        style_patch = r07_c2._transform_tfidf_svd(style_patch_texts, c2_state.style_svd, is_style_tokens=True)
        dense_patch = c2_state.stylometry_scaler.transform(r07_common.extract_stylometry_matrix(patches)[0])
        dense_patch /= np.maximum(np.linalg.norm(dense_patch, axis=1, keepdims=True), 1e-8)
        z_patches = c2_state.multiview_whitener.transform(np.hstack((raw_patch, style_patch, dense_patch)))
        similarities = np.einsum("pd,ckd->pck", z_patches, c2_state.prototypes)
        patch_maxsim = similarities.max(axis=2)
        full_maxsim = np.einsum("d,ckd->ck", z_full, c2_state.prototypes).max(axis=1)
        output[row] = (0.5 * full_maxsim + 0.5 * patch_maxsim.mean(axis=0)) / c2_state.temperature
    return output


def fit_predict_c2_split(
    texts: Sequence[Any], labels: Sequence[Any] | np.ndarray, prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray, fit_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray, *, seed: int = 20261207, code: int = 0,
    svd_dim: int = 320, n_prototypes: int = 3, kmeans_n_init: int = 5,
    temperature: float = 0.08, row_ids: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit C2 and return validation pre-softmax logits plus probabilities."""
    state = fit_c2_split(
        texts, labels, prompt_keys, source_groups, fit_indices, seed=seed, code=code,
        svd_dim=svd_dim, n_prototypes=n_prototypes, kmeans_n_init=kmeans_n_init,
        temperature=temperature, row_ids=row_ids,
    )
    val = np.asarray(validation_indices)
    text_values = np.asarray(texts, dtype=object)
    if val.ndim != 1 or not np.issubdtype(val.dtype, np.integer):
        raise ValueError("validation_indices must be a one-dimensional integer vector")
    val = val.astype(np.int64, copy=False)
    fit = np.asarray(fit_indices, dtype=np.int64)
    if (
        len(val) == 0 or len(np.unique(val)) != len(val)
        or np.any(val < 0) or np.any(val >= len(text_values))
        or set(val.tolist()) & set(fit.tolist())
    ):
        raise ValueError("validation_indices must be non-empty and in range")
    logits = score_c2_passages(state, [text_values[i] for i in val])
    return {"state": state, "logits": logits, "probabilities": _softmax(logits), "validation_indices": val.copy()}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash_value(value: Any) -> str:
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"array\0" + str(array.dtype).encode("ascii") + _canonical_json(list(array.shape)))
            digest.update(_canonical_json(array.tolist()) if array.dtype.hasobject else array.view(np.uint8))
        elif isinstance(item, (bytes, bytearray, memoryview)):
            digest.update(b"bytes\0" + bytes(item))
        elif isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda value: str(value)):
                visit(str(key))
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"sequence\0")
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(b"scalar\0" + _canonical_json(item))
        else:
            digest.update(b"repr\0" + str(type(item).__qualname__).encode() + str(item).encode("utf-8"))

    visit(value)
    return digest.hexdigest()


def canonical_logits_sha256(logits: Any) -> str:
    """Hash logits after canonical FP64, C-contiguous conversion."""
    canonical = np.ascontiguousarray(np.asarray(logits, dtype=np.float64))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _hash_ids(values: Sequence[Any], *, unique: bool = False) -> str:
    normalized = [str(value) for value in values]
    normalized = sorted(set(normalized)) if unique else sorted(normalized)
    return hashlib.sha256(_canonical_json(normalized)).hexdigest()


def _artifact_key(voter: str, scope_kind: str, excluded_folds: Sequence[int], target_fold: int | None) -> str:
    excluded = ",".join(str(int(value)) for value in sorted(excluded_folds))
    target = "none" if target_fold is None else str(int(target_fold))
    return f"{voter}|{scope_kind}|excluded=[{excluded}]|target={target}"


def _outer_prediction_sha256(artifact_key: str, logits: Any, probabilities: Any) -> str:
    return _hash_value({
        "artifact_key": artifact_key,
        "payload": {
            "logits_sha256": canonical_logits_sha256(logits),
            "probabilities": np.asarray(probabilities, dtype=np.float64),
        },
    })


@dataclass
class ProvenanceDAG:
    """Inspectable provenance graph for each Track G fit and prediction."""
    nodes: list[dict[str, Any]] = field(default_factory=list)
    directed_slices: list[dict[str, Any]] = field(default_factory=list)

    def add_node(
        self,
        *,
        voter: str,
        scope_kind: str,
        excluded_folds: Sequence[int],
        target_fold: int | None,
        fit_ids: Sequence[Any],
        fit_prompts: Sequence[Any],
        pred_ids: Sequence[Any],
        pred_prompts: Sequence[Any],
        fit_folds: Sequence[int],
        seed: int,
        parent_digests: Sequence[str],
        artifact_payload: Any,
        artifact_sha256: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        excluded = sorted(int(value) for value in excluded_folds)
        if len(excluded) not in (1, 2) or len(set(excluded)) != len(excluded) or any(v not in range(5) for v in excluded):
            raise ValueError("Every artifact requires an explicit one-fold or two-fold exclusion scope")
        target = None if target_fold is None else int(target_fold)
        key = _artifact_key(voter, scope_kind, excluded, target)
        if any(node.get("artifact_key") == key for node in self.nodes):
            raise ValueError(f"Duplicate provenance artifact key: {key}")
        fit_ids_list = sorted(str(value) for value in fit_ids)
        pred_ids_list = sorted(str(value) for value in pred_ids)
        if len(fit_ids_list) != len(set(fit_ids_list)) or len(pred_ids_list) != len(set(pred_ids_list)):
            raise ValueError("Artifact fit IDs and prediction IDs must be unique")
        fit_prompts_list = sorted(set(str(value) for value in fit_prompts))
        pred_prompts_list = sorted(set(str(value) for value in pred_prompts))
        digest = artifact_sha256 or _hash_value({"artifact_key": key, "payload": artifact_payload})
        if not _HASH_RE.fullmatch(str(digest)):
            raise ValueError("artifact_sha256 must be a lowercase SHA-256 digest")
        node = {
            "artifact_key": key,
            "artifact_sha256": str(digest),
            "fit_ids_sha256": _hash_ids(fit_ids_list),
            "fit_prompts_sha256": _hash_ids(fit_prompts_list, unique=True),
            "pred_ids_sha256": _hash_ids(pred_ids_list),
            "pred_prompts_sha256": _hash_ids(pred_prompts_list, unique=True),
            "fit_folds": sorted(int(value) for value in fit_folds),
            "excluded_folds": excluded,
            "seed": int(seed),
            "parent_digests": sorted(str(value) for value in parent_digests),
            "voter": str(voter),
            "scope_kind": str(scope_kind),
            "target_fold": target,
            "fit_ids": fit_ids_list,
            "fit_prompts": fit_prompts_list,
            "pred_ids": pred_ids_list,
            "pred_prompts": pred_prompts_list,
            "metadata": dict(metadata or {}),
        }
        self.nodes.append(node)
        return node

    def add_directed_slice(
        self, *, outer_fold: int, target_fold: int, ids: Sequence[Any],
        prediction_digests: Mapping[str, str], pair_code: int,
    ) -> None:
        self.directed_slices.append({
            "outer_fold": int(outer_fold), "target_fold": int(target_fold),
            "ids": sorted(str(value) for value in ids),
            "prediction_digests": {str(k): str(v) for k, v in sorted(prediction_digests.items())},
            "pair_code": int(pair_code),
        })

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": "ntl_r08_nested_provenance_v1", "nodes": self.nodes, "directed_slices": self.directed_slices}


def verify_nested_provenance_dag(
    dag: ProvenanceDAG | Mapping[str, Any],
    outer_fold_ids_by_fold: Mapping[int, Sequence[Any]],
) -> bool:
    """Fail closed on contaminated ancestry, missing parents, keys, or IDs."""
    graph = dag.to_dict() if isinstance(dag, ProvenanceDAG) else dict(dag)
    nodes, slices = graph.get("nodes"), graph.get("directed_slices")
    if not isinstance(nodes, list) or not isinstance(slices, list):
        raise ValueError("DAG requires nodes and directed_slices lists")
    if not isinstance(outer_fold_ids_by_fold, Mapping):
        raise ValueError("outer_fold_ids_by_fold must be a fold-to-ID mapping")
    try:
        supplied_folds = set(int(key) for key in outer_fold_ids_by_fold)
    except (TypeError, ValueError) as exc:
        raise ValueError("outer_fold_ids_by_fold has invalid fold keys") from exc
    if supplied_folds != set(range(5)):
        raise ValueError("outer_fold_ids_by_fold must include folds 0..4")
    fold_ids: dict[int, list[str]] = {}
    for key, values in outer_fold_ids_by_fold.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
            raise ValueError(f"Outer fold {key} must map to an ID sequence")
        fold_ids[int(key)] = [str(value) for value in values]
    if any(len(values) != len(set(values)) for values in fold_ids.values()):
        raise ValueError("Outer-fold ID lists contain duplicates")
    all_ids = [value for values in fold_ids.values() for value in values]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Outer-fold ID lists overlap")

    allowed_scopes = {
        "inner_pair_fit", "directed_inner_slice", "outer_fit", "outer_prediction",
        "calibration_fit", "pooled_outer_prediction",
    }
    by_digest: dict[str, dict[str, Any]] = {}
    by_key: dict[str, dict[str, Any]] = {}
    required = {
        "artifact_key", "artifact_sha256", "fit_ids_sha256", "fit_prompts_sha256",
        "pred_ids_sha256", "pred_prompts_sha256", "fit_folds", "excluded_folds",
        "seed", "parent_digests", "voter", "scope_kind", "target_fold",
        "fit_ids", "fit_prompts", "pred_ids", "pred_prompts", "metadata",
    }
    for raw in nodes:
        if not isinstance(raw, Mapping):
            raise ValueError("Provenance nodes must be mappings")
        node = dict(raw)
        if required - set(node):
            raise ValueError(f"Node misses required fields: {sorted(required - set(node))}")
        for name in ("fit_ids", "fit_prompts", "pred_ids", "pred_prompts", "fit_folds", "excluded_folds", "parent_digests"):
            if not isinstance(node[name], list):
                raise ValueError(f"{name} must be a list in provenance nodes")
        if not isinstance(node["metadata"], Mapping):
            raise ValueError("Provenance node metadata must be a mapping")
        if any(not isinstance(parent, str) for parent in node["parent_digests"]):
            raise ValueError("parent_digests entries must be SHA-256 strings")
        scope = str(node["scope_kind"])
        if scope not in allowed_scopes:
            raise ValueError(f"Unknown artifact role: {scope}")
        excluded = node["excluded_folds"]
        if not isinstance(excluded, list) or len(excluded) not in (1, 2) or excluded != sorted(set(excluded)) or any(v not in range(5) for v in excluded):
            raise ValueError("Artifact key is missing a valid excluded-fold scope")
        pair_scopes = {"inner_pair_fit", "directed_inner_slice"}
        if (scope in pair_scopes) != (len(excluded) == 2):
            raise ValueError(f"Artifact has the wrong exclusion width for role {scope}")
        target = node["target_fold"]
        if target is not None and target not in range(5):
            raise ValueError("Invalid target fold")
        if (scope in {"inner_pair_fit", "outer_fit", "calibration_fit"}) != (target is None):
            raise ValueError(f"Artifact has an invalid target-fold scope for role {scope}")
        if scope in {"directed_inner_slice", "outer_prediction", "pooled_outer_prediction"} and target is None:
            raise ValueError(f"Prediction role {scope} requires a target fold")
        key = str(node["artifact_key"])
        if key != _artifact_key(str(node["voter"]), scope, excluded, target) or key in by_key:
            raise ValueError("Artifact key collision or incomplete scope key")
        digest = str(node["artifact_sha256"])
        if not _HASH_RE.fullmatch(digest) or digest in by_digest:
            raise ValueError("Invalid or colliding artifact SHA-256")
        if not isinstance(node["parent_digests"], list):
            raise ValueError("parent_digests must be present as a list")
        checks = (
            ("fit_ids_sha256", "fit_ids", False), ("fit_prompts_sha256", "fit_prompts", True),
            ("pred_ids_sha256", "pred_ids", False), ("pred_prompts_sha256", "pred_prompts", True),
        )
        for digest_key, values_key, unique in checks:
            if values_key == "fit_ids":
                canonical_fit_ids = [str(value) for value in node[values_key]]
                if node[values_key] != canonical_fit_ids or canonical_fit_ids != sorted(canonical_fit_ids):
                    raise ValueError(f"fit_ids must be persisted as a canonical sorted string list in {key}")
            if values_key.endswith("_ids") and len(node[values_key]) != len(set(str(value) for value in node[values_key])):
                raise ValueError(f"Duplicate canonical IDs in {key}")
            if node[digest_key] != _hash_ids(node[values_key], unique=unique):
                raise ValueError(f"Identity digest mismatch for {key}")
        fits = node["fit_folds"]
        if not isinstance(fits, list) or fits != sorted(set(fits)) or any(v not in range(5) for v in fits):
            raise ValueError(f"Invalid fit_folds for {key}")
        if fits != sorted(set(range(5)) - set(excluded)):
            raise ValueError(f"fit_folds contradict excluded_folds for {key}")
        by_key[key] = node
        by_digest[digest] = node

    for node in nodes:
        for parent in node["parent_digests"]:
            if str(parent) not in by_digest:
                raise ValueError(f"Missing or dangling parent digest {parent!r}")

    visiting: set[str] = set()
    ancestor_cache: dict[str, list[dict[str, Any]]] = {}

    def ancestors(digest: str) -> list[dict[str, Any]]:
        if digest in visiting:
            raise ValueError("Provenance graph contains a cycle")
        if digest in ancestor_cache:
            return ancestor_cache[digest]
        visiting.add(digest)
        result: list[dict[str, Any]] = []
        for parent in by_digest[digest]["parent_digests"]:
            parent_node = by_digest[str(parent)]
            result.append(parent_node)
            result.extend(ancestors(str(parent)))
        visiting.remove(digest)
        ancestor_cache[digest] = result
        return result

    for digest in by_digest:
        ancestors(digest)

    # Fold declarations are bookkeeping only: excluded-ID isolation is checked
    # against the authoritative outer-fold IDs for each node and its ancestry.
    for raw in nodes:
        node = by_digest[str(raw["artifact_sha256"])]
        excluded_ids = {
            row_id
            for fold in node["excluded_folds"]
            for row_id in fold_ids[int(fold)]
        }
        lineage = [node, *ancestors(str(node["artifact_sha256"]))]
        for ancestor in lineage:
            overlap = excluded_ids.intersection(str(value) for value in ancestor["fit_ids"])
            if overlap:
                raise ValueError(
                    f"Artifact {node['artifact_key']} has excluded Official IDs in its fit ancestry: "
                    f"{sorted(overlap)[:3]}"
                )

    directed: dict[tuple[int, int, str], dict[str, Any]] = {}
    for node in nodes:
        if node["scope_kind"] != "directed_inner_slice":
            continue
        meta = node["metadata"]
        if not isinstance(meta, Mapping) or "outer_fold" not in meta or "pair_code" not in meta:
            raise ValueError("Directed slice is missing outer_fold/pair_code metadata")
        outer, target = int(meta["outer_fold"]), int(node["target_fold"])
        if outer not in range(5) or target not in range(5) or target == outer:
            raise ValueError("Directed slice has invalid folds")
        if node["excluded_folds"] != sorted((outer, target)) or int(meta["pair_code"]) != exclusion_pair_code(outer, target):
            raise ValueError("Directed slice has inconsistent pair exclusion")
        if not node["parent_digests"]:
            raise ValueError("Directed slice is missing fitted-voter ancestry")
        for ancestor in ancestors(str(node["artifact_sha256"])):
            scope = str(ancestor["scope_kind"]).casefold()
            if "global_oof" in scope or "outer_oof" in scope or scope == "outer_prediction":
                raise ValueError("Global/outer-only OOF cannot be sliced into an inner prediction")
            if set(ancestor["fit_folds"]) & {outer, target}:
                raise ValueError("Contaminated transitive ancestor intersects an excluded fold")
        key = (outer, target, str(node["voter"]))
        if key in directed:
            raise ValueError("Duplicate voter directed-slice artifact")
        directed[key] = dict(node)

    expected_nodes = {(k, j, voter) for k in range(5) for j in range(5) if k != j for voter in VOTERS}
    if set(directed) != expected_nodes:
        raise ValueError("Expected all 20 directed slices for each of the three voters")
    if len(slices) != 20:
        raise ValueError("Expected exactly 20 directed slice records")

    pair_fits: dict[tuple[int, int, str], str] = {}
    for (outer, target, voter), node in directed.items():
        pair_nodes = [by_digest[str(parent)] for parent in node["parent_digests"]
                      if by_digest[str(parent)]["scope_kind"] == "inner_pair_fit"]
        if len(pair_nodes) != 1:
            raise ValueError("Directed slice must have exactly one symmetric pair-fit parent")
        fit_node = pair_nodes[0]
        if fit_node["voter"] != voter or fit_node["excluded_folds"] != sorted((outer, target)):
            raise ValueError("Directed slice has mismatched pair-fit parent")
        pair_key = (min(outer, target), max(outer, target), voter)
        prior = pair_fits.setdefault(pair_key, fit_node["artifact_sha256"])
        if prior != fit_node["artifact_sha256"]:
            raise ValueError("Symmetric exclusion fit was not reused in both directions")
    if len(pair_fits) != 30:
        raise ValueError("Expected ten symmetric pair fits per voter")
    expected_scope_counts = {
        "inner_pair_fit": 30,
        "directed_inner_slice": 60,
        "outer_fit": 15,
        "outer_prediction": 15,
        "calibration_fit": 5,
        "pooled_outer_prediction": 15,
    }
    actual_scope_counts = {
        scope: sum(node["scope_kind"] == scope for node in nodes)
        for scope in expected_scope_counts
    }
    if actual_scope_counts != expected_scope_counts:
        raise ValueError("Provenance DAG is missing or duplicating a fit/prediction artifact scope")

    calibration_nodes = [dict(node) for node in nodes if node["scope_kind"] == "calibration_fit"]
    if len(calibration_nodes) != 5:
        raise ValueError("The DAG must contain one inner calibration fit per outer fold")
    for outer in range(5):
        matches = [node for node in calibration_nodes if node["excluded_folds"] == [outer]]
        if len(matches) != 1:
            raise ValueError(f"Missing or duplicate calibration fit for outer fold {outer}")
        calibration_node = matches[0]
        expected_calibration_ids = {
            row_id for fold, values in fold_ids.items() if fold != outer for row_id in values
        }
        if (
            calibration_node["voter"] != "G_meta"
            or calibration_node["target_fold"] is not None
            or set(calibration_node["fit_ids"]) != expected_calibration_ids
            or len(calibration_node["fit_ids"]) != len(expected_calibration_ids)
            or calibration_node["pred_ids"]
        ):
            raise ValueError("Calibration fit IDs must equal the exact outer-training IDs once")
        expected_parents = {
            directed[(outer, target, voter)]["artifact_sha256"]
            for target in range(5) if target != outer for voter in VOTERS
        }
        if set(calibration_node["parent_digests"]) != expected_parents:
            raise ValueError("Calibration fit ancestry does not include exactly the four directed slices")

    outer_fit_nodes: dict[tuple[int, str], dict[str, Any]] = {}
    outer_prediction_nodes: dict[tuple[int, str], dict[str, Any]] = {}
    for node in nodes:
        if node["scope_kind"] == "outer_fit":
            outer = int(node["metadata"].get("outer_fold", -1))
            key = (outer, str(node["voter"]))
            if outer not in range(5) or node["voter"] not in VOTERS or key in outer_fit_nodes:
                raise ValueError("Invalid or duplicate outer fit provenance")
            expected_ids = {row_id for fold, values in fold_ids.items() if fold != outer for row_id in values}
            if (
                node["excluded_folds"] != [outer] or node["target_fold"] is not None
                or set(node["fit_ids"]) & set(all_ids) != expected_ids
                or node["parent_digests"]
            ):
                raise ValueError("Outer voter fit has incorrect IDs, scope, or ancestry")
            outer_fit_nodes[key] = dict(node)
        elif node["scope_kind"] == "outer_prediction":
            outer = int(node["metadata"].get("outer_fold", -1))
            key = (outer, str(node["voter"]))
            if outer not in range(5) or node["voter"] not in VOTERS or key in outer_prediction_nodes:
                raise ValueError("Invalid or duplicate outer voter prediction provenance")
            if node["target_fold"] != outer or node["excluded_folds"] != [outer] or set(node["pred_ids"]) != set(fold_ids[outer]):
                raise ValueError("Outer voter prediction does not score the exact excluded fold")
            outer_prediction_nodes[key] = dict(node)
    expected_outer_keys = {(fold, voter) for fold in range(5) for voter in VOTERS}
    if set(outer_fit_nodes) != expected_outer_keys or set(outer_prediction_nodes) != expected_outer_keys:
        raise ValueError("The DAG must contain all five outer fits and predictions for each fixed voter")
    for key in expected_outer_keys:
        fit_node, prediction_node = outer_fit_nodes[key], outer_prediction_nodes[key]
        if (
            prediction_node["parent_digests"] != [fit_node["artifact_sha256"]]
            or prediction_node["fit_ids"] != fit_node["fit_ids"]
            or prediction_node["fit_folds"] != fit_node["fit_folds"]
        ):
            raise ValueError("Outer prediction ancestry does not match its exact fitted voter")

    pooled_nodes = [dict(node) for node in nodes if node["scope_kind"] == "pooled_outer_prediction"]
    if len(pooled_nodes) != 15:
        raise ValueError("The DAG must contain three pooled predictions per outer fold")
    for node in pooled_nodes:
        rule = str(node["voter"])
        outer = int(node["metadata"].get("outer_fold", -1))
        if rule not in POOLING_RULES or outer not in range(5) or node["target_fold"] != outer:
            raise ValueError("Invalid pooled outer prediction scope")
        if node["excluded_folds"] != [outer] or set(node["pred_ids"]) != set(fold_ids[outer]):
            raise ValueError("Pooled prediction IDs do not match the outer fold")
        expected_ids = {row_id for fold, values in fold_ids.items() if fold != outer for row_id in values}
        if set(node["fit_ids"]) & set(all_ids) != expected_ids:
            raise ValueError("Pooled prediction training IDs do not match outer training")
        expected_parents = {
            outer_prediction_nodes[(outer, voter)]["artifact_sha256"] for voter in VOTERS
        }
        if rule != "G_equal_raw":
            expected_parents.add(next(
                calibration["artifact_sha256"] for calibration in calibration_nodes
                if calibration["excluded_folds"] == [outer]
            ))
        if set(node["parent_digests"]) != expected_parents:
            raise ValueError("Pooled outer prediction is missing a same-fold voter or calibration ancestor")

    records: dict[tuple[int, int], Mapping[str, Any]] = {}
    for record in slices:
        if not isinstance(record, Mapping):
            raise ValueError("Directed slice records must be mappings")
        outer, target = int(record.get("outer_fold", -1)), int(record.get("target_fold", -1))
        pair = (outer, target)
        if outer not in range(5) or target not in range(5) or outer == target or pair in records:
            raise ValueError("Duplicate or invalid directed-slice record")
        expected_ids = set(fold_ids[target])
        ids = record.get("ids")
        if not isinstance(ids, list) or len(ids) != len(set(str(value) for value in ids)) or set(str(value) for value in ids) != expected_ids:
            raise ValueError("Directed slice has wrong, duplicate, or missing prediction IDs")
        if set(str(value) for value in ids) & set(fold_ids[outer]):
            raise ValueError("Directed prediction IDs overlap the outer fold")
        if int(record.get("pair_code", -1)) != exclusion_pair_code(outer, target):
            raise ValueError("Directed slice record has the wrong pair code")
        digests = record.get("prediction_digests")
        if not isinstance(digests, Mapping) or set(digests) != set(VOTERS):
            raise ValueError("Directed slice must link predictions for all fixed voters")
        for voter in VOTERS:
            node = directed[(outer, target, voter)]
            if str(digests[voter]) != node["artifact_sha256"] or set(node["pred_ids"]) != expected_ids:
                raise ValueError("Directed slice voter IDs do not match target fold")
        records[pair] = record
    if set(records) != {(k, j) for k in range(5) for j in range(5) if k != j}:
        raise ValueError("Directed-slice records are incomplete")
    for outer in range(5):
        observed = [str(row_id) for target in range(5) if target != outer for row_id in records[(outer, target)]["ids"]]
        expected = {row_id for fold, values in fold_ids.items() if fold != outer for row_id in values}
        if len(observed) != len(set(observed)) or set(observed) != expected:
            raise ValueError("Four inner slices must cover outer-training IDs exactly once")
        if set(observed) & set(fold_ids[outer]):
            raise ValueError("Inner calibration IDs overlap the outer fold")
    return True


def _indices(values: Sequence[int] | np.ndarray, *, name: str, n_rows: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer index vector")
    array = array.astype(np.int64, copy=False)
    if len(np.unique(array)) != len(array) or np.any(array < 0) or np.any(array >= n_rows):
        raise ValueError(f"{name} must contain unique in-range indices")
    return array


def _row_pool_role(value: Any) -> str:
    value = str(value).strip().casefold()
    if value in {"official", "official_train", "official-train", "dev"}:
        return "official"
    if value in {"p1", "p2"}:
        return value
    raise ValueError(f"Unknown row pool {value!r}")


def _validate_prediction(logits: Any, probabilities: Any, n_rows: int, voter: str) -> tuple[np.ndarray, np.ndarray]:
    z, p = np.asarray(logits, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)
    if z.shape != (n_rows, NUM_CLASSES) or p.shape != (n_rows, NUM_CLASSES):
        raise ValueError(f"{voter} must return N x 18 logits and probabilities")
    if not np.isfinite(z).all() or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError(f"{voter} returned non-finite logits/probabilities")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError(f"{voter} probabilities do not sum to one")
    return z, p


def _score_mixer_result(
    result: Mapping[str, Any], raw_by_backbone: Mapping[str, Any], indices: np.ndarray,
    *, device: str | torch.device, bounded_operator: bool,
) -> tuple[np.ndarray, np.ndarray]:
    callback = result.get("_nested_score_indices")
    if callable(callback):
        z, p = callback(indices.copy())
        return _validate_prediction(z, p, len(indices), "test scorer")
    atoms = mixer.transform_mixer_atoms(result["carrier"], raw_by_backbone, indices)
    tensors = mixer._to_tensors(atoms, torch.device(device))
    model = result["model"]
    model.eval()
    op = result.get("operator_fn") if bounded_operator else None
    with torch.inference_mode():
        logits, _ = model(tensors, operator_fn=op)
        z = logits.detach().cpu().numpy().astype(np.float32)
        p = torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float64)
    return _validate_prediction(z, p, len(indices), "Row 12" if bounded_operator else "Row 06")


def _model_payload(voter: str, result: Mapping[str, Any]) -> Any:
    if voter == "C2":
        state = result["state"]
        def svd_state(raw: Any) -> Any:
            vecs, svd, scaler = raw
            return {
                "vocabs": [sorted((str(k), int(v)) for k, v in vec.vocabulary_.items()) for vec in vecs],
                "idf": [vec.idf_ for vec in vecs], "components": svd.components_,
                "mean": scaler.mean_, "scale": scaler.scale_,
            }
        whitener = state.multiview_whitener
        return {
            "raw_svd": svd_state(state.raw_svd), "style_svd": svd_state(state.style_svd),
            "style_scaler": [state.stylometry_scaler.mean_, state.stylometry_scaler.scale_],
            "whitener": [whitener.mean, whitener.transform_matrix], "prototypes": state.prototypes,
            "fit_indices": state.fit_indices, "seed": state.seed, "code": state.code,
        }
    if "_nested_fit_payload" in result:
        return result["_nested_fit_payload"]
    payload: dict[str, Any] = {}
    if hasattr(result.get("model"), "state_dict"):
        payload["model"] = result["model"].state_dict()
    if result.get("carrier") is not None:
        payload["carrier"] = mixer._carrier_arrays(result["carrier"])
    if result.get("operator") is not None:
        op = result["operator"]
        payload["operator"] = {key: getattr(op, key) for key in ("mu", "A", "Q", "U", "a", "head_seed")}
    return payload or {key: result[key] for key in ("fit_state", "model_state") if key in result}


def _add_fit_node(
    dag: ProvenanceDAG, voter: str, result: Mapping[str, Any], *, scope: str,
    excluded: Sequence[int], fits: Sequence[int], target: int | None,
    fit_indices: np.ndarray, ids: np.ndarray, prompts: np.ndarray,
    seed_schedule: Mapping[str, Any], metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return dag.add_node(
        voter=voter, scope_kind=scope, excluded_folds=excluded, target_fold=target,
        fit_ids=[ids[i] for i in fit_indices], fit_prompts=[prompts[i] for i in fit_indices],
        pred_ids=[], pred_prompts=[], fit_folds=fits, seed=seed_schedule["preprocessing"],
        parent_digests=[], artifact_payload={"model": _model_payload(voter, result), "seed_schedule": seed_schedule},
        metadata={**dict(metadata), "seed_schedule": dict(seed_schedule)},
    )


def _add_prediction_node(
    dag: ProvenanceDAG, voter: str, *, scope: str, excluded: Sequence[int],
    fits: Sequence[int], target: int, outer: int, fit_node: Mapping[str, Any],
    fit_indices: np.ndarray, pred_indices: np.ndarray, ids: np.ndarray, prompts: np.ndarray,
    logits: np.ndarray, probabilities: np.ndarray, seed: int, metadata: Mapping[str, Any],
) -> dict[str, Any]:
    node_metadata = {**dict(metadata), "outer_fold": int(outer)}
    artifact_sha256 = None
    if scope == "outer_prediction":
        key = _artifact_key(voter, scope, excluded, target)
        node_metadata["logits_sha256"] = canonical_logits_sha256(logits)
        artifact_sha256 = _outer_prediction_sha256(key, logits, probabilities)
    return dag.add_node(
        voter=voter, scope_kind=scope, excluded_folds=excluded, target_fold=target,
        fit_ids=[ids[i] for i in fit_indices], fit_prompts=[prompts[i] for i in fit_indices],
        pred_ids=[ids[i] for i in pred_indices], pred_prompts=[prompts[i] for i in pred_indices],
        fit_folds=fits, seed=seed, parent_digests=[fit_node["artifact_sha256"]],
        artifact_payload={"logits": logits, "probabilities": probabilities},
        artifact_sha256=artifact_sha256, metadata=node_metadata,
    )


def _check_fit_start(contention_monitor: Any | None, stop_check: Callable[[], Any] | None) -> None:
    if contention_monitor is not None:
        check = getattr(contention_monitor, "check", None)
        if not callable(check):
            raise TypeError("contention_monitor must provide a callable check method")
        check(force=True)
    if stop_check is not None:
        if not callable(stop_check):
            raise TypeError("stop_check must be callable")
        if bool(stop_check()):
            raise InterruptedError("Track G fit stopped by stop_check")


def _fit_voter(
    voter: str, *, texts: np.ndarray, labels: np.ndarray, prompts: np.ndarray,
    sources: np.ndarray, pools: np.ndarray, raw: Mapping[str, Any], ids: np.ndarray,
    fit_indices: np.ndarray, score_indices: np.ndarray, excluded_indices: np.ndarray,
    seed: int, code: int, outer_fold: int | None, svd_dim: int,
    n_prototypes: int, kmeans_n_init: int, epochs: int, device: str | torch.device,
    contention_monitor: Any | None = None, stop_check: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    _check_fit_start(contention_monitor, stop_check)
    schedule = nested_seed_schedule(seed, code)
    official_fit = fit_indices[np.asarray([_row_pool_role(pools[i]) == "official" for i in fit_indices])]
    p1_fit = fit_indices[np.asarray([_row_pool_role(pools[i]) == "p1" for i in fit_indices])]
    p2_fit = fit_indices[np.asarray([_row_pool_role(pools[i]) == "p2" for i in fit_indices])]
    if voter == "C2":
        return fit_predict_c2_split(
            texts, labels, prompts, sources, fit_indices, score_indices,
            seed=seed, code=code, svd_dim=svd_dim, n_prototypes=n_prototypes,
            kmeans_n_init=kmeans_n_init, row_ids=ids,
        )
    shared = {
        "official_train_indices": official_fit, "p1_indices": p1_fit, "p2_indices": p2_fit,
        "validation_indices": score_indices, "excluded_fold_indices": excluded_indices,
        "row_pools": pools, "prep_seed": schedule["preprocessing"],
        "head_seed": schedule["neural_head"], "mask_seed": schedule["neural_head"],
        "epochs": int(epochs), "device": device, "fold": outer_fold,
        "contention_monitor": contention_monitor, "stop_check": stop_check,
    }
    if voter == VOTERS[1]:
        result = mixer.fit_predict_mixer_split(
            raw, labels, prompts, sources, **shared, backbones=contracts.BACKBONE_ORDER[:3],
            representation="all_depths_diffs", gate_mode="learned",
        )
    elif voter == VOTERS[2]:
        result = bounded.fit_predict_bounded_split(
            raw, labels, prompts, sources, **shared, arm="12", backbones=contracts.BACKBONE_ORDER,
            seed=int(seed), pair_code=None if outer_fold is not None else int(code),
        )
    else:
        raise ValueError(f"Unknown voter {voter!r}")
    result = dict(result)
    z, p = _validate_prediction(result.get("logits"), result.get("probabilities"), len(score_indices), voter)
    returned = np.asarray(result.get("validation_indices", score_indices))
    if returned.shape != score_indices.shape or not np.array_equal(returned, score_indices):
        raise ValueError(f"{voter} returned unexpected validation IDs")
    result["logits"], result["probabilities"] = z, p
    return result


def _oof_frame(
    indices: np.ndarray, ids: np.ndarray, prompts: np.ndarray, prompt_ids: np.ndarray, folds: np.ndarray,
    labels: np.ndarray, logits: np.ndarray, voter_probs: np.ndarray, pooled: np.ndarray,
) -> pd.DataFrame:
    cols: dict[str, Any] = {
        "id": [str(ids[i]) for i in indices],
        "prompt_key": [str(prompts[i]) for i in indices],
        "prompt_id": [str(prompt_ids[i]) for i in indices],
        "fold": folds[indices].astype(np.int64),
        "y_true": labels[indices].astype(np.int64),
    }
    for voter_index, voter in enumerate(VOTERS):
        short = ("C2", "row06", "row12")[voter_index]
        for c in range(NUM_CLASSES):
            cols[f"logit_{short}_{c:02d}"] = logits[:, voter_index, c].astype(np.float64)
            cols[f"voter_prob_{short}_{c:02d}"] = voter_probs[:, voter_index, c].astype(np.float64)
    for c in range(NUM_CLASSES):
        cols[f"prob_{c:02d}"] = pooled[:, c].astype(np.float64)
    return pd.DataFrame(cols)


def run_track_g_nested(
    raw_by_backbone: Mapping[str, Any],
    texts: Sequence[Any],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray,
    folds: Sequence[int] | np.ndarray,
    row_ids: Sequence[Any] | np.ndarray,
    *,
    prompt_ids: Sequence[Any] | np.ndarray | None = None,
    p1_indices: Sequence[int] | np.ndarray | None = None,
    p2_indices: Sequence[int] | np.ndarray | None = None,
    reuse_outer_fits: Mapping[int, Mapping[str, Mapping[str, Any]]] | None = None,
    contention_monitor: Any | None = None,
    stop_check: Callable[[], Any] | None = None,
    seed: int = 20261207,
    svd_dim: int = 320,
    n_prototypes: int = 3,
    kmeans_n_init: int = 5,
    epochs: int = 45,
    device: str | torch.device = "cpu",
    output_dir: str | pathlib.Path = "runs/NTL-R08/G",
    project_root: str | pathlib.Path = ".",
) -> dict[str, Any]:
    """Run symmetric inner fits, four-slice calibration, outer fits, and G OOFs.

    All vectors and feature arrays share one row index. Official rows use folds
    0..4; external P1/P2 rows use -1. By default output files are written under
    runs/NTL-R08/G through the R08 contracts writers. Verified Row 06/12 outer
    fit bundles from a prior call may be supplied for exact reuse; C2 is refit.
    """
    if int(epochs) < 1:
        raise ValueError("epochs must be positive")
    if not isinstance(raw_by_backbone, Mapping) or not raw_by_backbone:
        raise ValueError("raw_by_backbone must be a non-empty mapping")
    vectors = [
        np.asarray(texts, dtype=object), np.asarray(labels, dtype=object),
        np.asarray(prompt_keys, dtype=object), np.asarray(source_groups, dtype=object),
        np.asarray(row_pools, dtype=object), np.asarray(folds), np.asarray(row_ids, dtype=object),
    ]
    n_rows = len(vectors[0])
    if n_rows < 1 or any(values.ndim != 1 or len(values) != n_rows for values in vectors):
        raise ValueError("All input vectors must be non-empty, one-dimensional, and aligned")
    text_values, label_values, prompts, sources, pools, fold_values, ids = vectors
    if set(raw_by_backbone) != set(contracts.BACKBONE_ORDER):
        raise ValueError("The frozen Row 06/12 voters require the full four-backbone cache")
    if prompt_ids is None:
        canonical_prompt_ids = np.asarray([
            str(value)[len("dev::"):] if str(value).startswith("dev::") else str(value)
            for value in prompts
        ], dtype=object)
    else:
        canonical_prompt_ids = np.asarray(prompt_ids, dtype=object)
        if canonical_prompt_ids.ndim != 1 or len(canonical_prompt_ids) != n_rows:
            raise ValueError("prompt_ids must be a one-dimensional vector aligned with all rows")
        canonical_prompt_ids = np.asarray([str(value) for value in canonical_prompt_ids], dtype=object)
        if any(value.startswith("dev::") for value in canonical_prompt_ids):
            raise ValueError("prompt_ids must contain canonical unprefixed IDs")
    for backbone, raw_values in raw_by_backbone.items():
        candidates = list(raw_values.values()) if isinstance(raw_values, Mapping) else [raw_values]
        if not candidates or any(np.asarray(value).ndim != 2 or np.asarray(value).shape[0] != n_rows for value in candidates):
            raise ValueError(f"Raw feature rows for {backbone} are not aligned with the row metadata")
    if not np.issubdtype(fold_values.dtype, np.integer):
        raise ValueError("folds must be integer 0..4 for Official and -1 for P1/P2")
    fold_values = fold_values.astype(np.int64, copy=False)
    ids = np.asarray([str(value) for value in ids], dtype=object)
    if len(set(ids.tolist())) != n_rows:
        raise ValueError("row_ids must be unique")
    pool_roles = np.asarray([_row_pool_role(value) for value in pools], dtype=object)
    official = np.flatnonzero(pool_roles == "official").astype(np.int64)
    p1_all = np.flatnonzero(pool_roles == "p1").astype(np.int64)
    p2_all = np.flatnonzero(pool_roles == "p2").astype(np.int64)
    p1 = p1_all if p1_indices is None else _indices(p1_indices, name="p1_indices", n_rows=n_rows)
    p2 = p2_all if p2_indices is None else _indices(p2_indices, name="p2_indices", n_rows=n_rows)
    if set(p1) != set(p1_all) or set(p2) != set(p2_all):
        raise ValueError("P1/P2 indices must exactly match their row_pools")
    if np.any(fold_values[official] < 0) or np.any(fold_values[official] > 4):
        raise ValueError("Official rows must have fold IDs 0..4")
    if np.any(fold_values[p1] != -1) or np.any(fold_values[p2] != -1):
        raise ValueError("P1/P2 rows must use fold -1")
    if set(fold_values[official].tolist()) != set(range(5)):
        raise ValueError("Official rows must contain all five folds")
    if reuse_outer_fits is not None:
        if not isinstance(reuse_outer_fits, Mapping):
            raise ValueError("reuse_outer_fits must map outer folds to voter bundles")
        if any(int(fold) not in range(5) for fold in reuse_outer_fits):
            raise ValueError("reuse_outer_fits contains an invalid outer fold")
        for voter_map in reuse_outer_fits.values():
            if not isinstance(voter_map, Mapping) or set(voter_map) - set(VOTERS):
                raise ValueError("reuse_outer_fits contains an unknown voter")
    encoded = _encode_labels(label_values)
    outer_indices = {
        fold: np.flatnonzero((pool_roles == "official") & (fold_values == fold)).astype(np.int64)
        for fold in range(5)
    }
    if any(len(outer_indices[fold]) == 0 for fold in range(5)):
        raise ValueError("Each Official fold must have at least one prediction row")
    outer_ids = {fold: [str(ids[index]) for index in outer_indices[fold]] for fold in range(5)}

    dag = ProvenanceDAG()
    pair_cache: dict[int, dict[str, Any]] = {}
    pair_fit_counts = {voter: 0 for voter in VOTERS}
    inner_logits_by_outer = {fold: {voter: {} for voter in VOTERS} for fold in range(5)}
    inner_probabilities_by_outer = {fold: {voter: {} for voter in VOTERS} for fold in range(5)}
    inner_digest_by_slice: dict[tuple[int, int, str], str] = {}

    # Fit each unordered pair once and score both excluded folds from that state.
    for outer in range(5):
        for target in range(5):
            if target == outer:
                continue
            code = exclusion_pair_code(outer, target)
            if code in pair_cache:
                entry = pair_cache[code]
                for voter in VOTERS:
                    z, p = entry["predictions"][target][voter]
                    for index, z_row, p_row in zip(outer_indices[target], z, p, strict=True):
                        row_id = str(ids[index])
                        inner_logits_by_outer[outer][voter][row_id] = z_row.copy()
                        inner_probabilities_by_outer[outer][voter][row_id] = p_row.copy()
                    inner_digest_by_slice[(outer, target, voter)] = entry["prediction_nodes"][target][voter]["artifact_sha256"]
                continue

            excluded_folds = sorted((outer, target))
            excluded_indices = np.flatnonzero((pool_roles == "official") & np.isin(fold_values, excluded_folds)).astype(np.int64)
            official_fit = np.flatnonzero((pool_roles == "official") & ~np.isin(fold_values, excluded_folds)).astype(np.int64)
            fit_indices = np.concatenate((official_fit, p1, p2)).astype(np.int64)
            fit_folds = sorted(set(int(fold) for fold in fold_values[official_fit]))
            schedule = nested_seed_schedule(seed, code)
            entry: dict[str, Any] = {
                "fit_indices": fit_indices,
                "predictions": {},
                "prediction_nodes": {target: {}, outer: {}},
            }
            score_indices = {target: outer_indices[target], outer: outer_indices[outer]}

            for voter in VOTERS:
                result = _fit_voter(
                    voter, texts=text_values, labels=label_values, prompts=prompts, sources=sources,
                    pools=pools, raw=raw_by_backbone, ids=ids, fit_indices=fit_indices,
                    score_indices=score_indices[target], excluded_indices=excluded_indices,
                    seed=int(seed), code=code, outer_fold=None, svd_dim=svd_dim,
                    n_prototypes=n_prototypes, kmeans_n_init=kmeans_n_init,
                    epochs=epochs, device=device, contention_monitor=contention_monitor,
                    stop_check=stop_check,
                )
                first_z, first_p = _validate_prediction(result.get("logits"), result.get("probabilities"), len(score_indices[target]), voter)
                returned = np.asarray(result.get("validation_indices", score_indices[target]))
                if returned.shape != score_indices[target].shape or not np.array_equal(returned, score_indices[target]):
                    raise ValueError(f"{voter} returned incorrect inner validation IDs")
                fit_node = _add_fit_node(
                    dag, voter, result, scope="inner_pair_fit", excluded=excluded_folds, fits=fit_folds,
                    target=None, fit_indices=fit_indices, ids=ids, prompts=prompts,
                    seed_schedule=schedule, metadata={"pair_code": code, "fit_rows": len(fit_indices)},
                )
                pair_fit_counts[voter] += 1
                predictions: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
                for directed_target in (target, outer):
                    pred_indices = score_indices[directed_target]
                    if directed_target == target:
                        z, p = first_z, first_p
                    elif voter == "C2":
                        z = score_c2_passages(result["state"], [text_values[index] for index in pred_indices])
                        p = _softmax(z)
                    else:
                        z, p = _score_mixer_result(
                            result, raw_by_backbone, pred_indices, device=device,
                            bounded_operator=(voter == VOTERS[2]),
                        )
                    z, p = _validate_prediction(z, p, len(pred_indices), voter)
                    predictions[directed_target] = {voter: (z, p)}
                    directed_outer = outer if directed_target == target else target
                    node = _add_prediction_node(
                        dag, voter, scope="directed_inner_slice", excluded=excluded_folds,
                        fits=fit_folds, target=directed_target, outer=directed_outer,
                        fit_node=fit_node, fit_indices=fit_indices, pred_indices=pred_indices,
                        ids=ids, prompts=prompts, logits=z, probabilities=p,
                        seed=schedule["preprocessing"],
                        metadata={"pair_code": code, "direction": [directed_outer, directed_target]},
                    )
                    entry["prediction_nodes"].setdefault(directed_target, {})[voter] = node
                    inner_digest_by_slice[(directed_outer, directed_target, voter)] = node["artifact_sha256"]
                    for index, z_row, p_row in zip(pred_indices, z, p, strict=True):
                        row_id = str(ids[index])
                        inner_logits_by_outer[directed_outer][voter][row_id] = z_row.copy()
                        inner_probabilities_by_outer[directed_outer][voter][row_id] = p_row.copy()
                entry["predictions"].setdefault(target, {}).update(predictions[target])
                entry["predictions"].setdefault(outer, {}).update(predictions[outer])
            pair_cache[code] = entry
    if len(pair_cache) != 10 or any(value != 10 for value in pair_fit_counts.values()):
        raise AssertionError("Exactly ten symmetric exclusion fits are required per voter")

    calibration: dict[int, dict[str, Any]] = {}
    calibration_nodes: dict[int, dict[str, Any]] = {}
    inner_logits: dict[int, np.ndarray] = {}
    inner_probabilities: dict[int, np.ndarray] = {}
    for outer in range(5):
        ordered_ids = [str(ids[index]) for index in official if fold_values[index] != outer]
        expected_ids = {row_id for fold, values in outer_ids.items() if fold != outer for row_id in values}
        if len(ordered_ids) != len(set(ordered_ids)) or set(ordered_ids) != expected_ids:
            raise ValueError("Outer-training IDs are duplicated or incomplete")
        for voter in VOTERS:
            if set(inner_logits_by_outer[outer][voter]) != expected_ids or set(inner_probabilities_by_outer[outer][voter]) != expected_ids:
                raise ValueError(f"{voter} has wrong, duplicate, or missing inner calibration IDs")
        z = np.stack([
            np.stack([inner_logits_by_outer[outer][voter][row_id] for voter in VOTERS], axis=0)
            for row_id in ordered_ids
        ])
        p = np.stack([
            np.stack([inner_probabilities_by_outer[outer][voter][row_id] for voter in VOTERS], axis=0)
            for row_id in ordered_ids
        ])
        id_to_index = {str(ids[index]): int(index) for index in official}
        y = np.asarray([encoded[id_to_index[row_id]] for row_id in ordered_ids], dtype=np.int64)
        if z.shape != (len(expected_ids), 3, NUM_CLASSES) or p.shape != z.shape:
            raise AssertionError("Inner OOF tables must align into one three-voter matrix")
        temperatures = [fit_inverse_temperature(z[:, index, :], y) for index in range(3)]
        beta_fit = fit_reliability_beta(z, y, temperatures, return_scores=True)
        beta = float(beta_fit["beta"])
        calibration[outer] = {
            "outer_fold": outer,
            "temperatures_inverse": [float(value) for value in temperatures],
            "beta": beta,
            "inner_rows": len(ordered_ids),
            "inner_ids_sha256": _hash_ids(ordered_ids),
            "beta_objective": float(beta_fit["objective"]),
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
        inner_logits[outer], inner_probabilities[outer] = z, p
        parents = [
            inner_digest_by_slice[(outer, target, voter)]
            for target in range(5) if target != outer for voter in VOTERS
        ]
        calibration_nodes[outer] = dag.add_node(
            voter="G_meta", scope_kind="calibration_fit", excluded_folds=[outer], target_fold=None,
            fit_ids=ordered_ids, fit_prompts=[prompts[id_to_index[row_id]] for row_id in ordered_ids],
            pred_ids=[], pred_prompts=[], fit_folds=sorted(set(range(5)) - {outer}), seed=int(seed),
            parent_digests=parents, artifact_payload={"u": temperatures, "beta": beta, "logits": z, "labels": y},
            metadata={"outer_fold": outer, "inner_rows": len(ordered_ids), "beta_grid_points": 41},
        )

    outer_logits: dict[int, np.ndarray] = {}
    outer_probabilities: dict[int, np.ndarray] = {}
    outer_prediction_nodes: dict[int, dict[str, dict[str, Any]]] = {}
    outer_fit_counts = {voter: 0 for voter in VOTERS}
    outer_fits_run = {voter: 0 for voter in VOTERS}
    outer_fits_reused = {voter: 0 for voter in VOTERS}
    outer_fit_artifacts: dict[int, dict[str, dict[str, Any]]] = {}
    for outer in range(5):
        excluded_indices = outer_indices[outer]
        official_fit = np.flatnonzero((pool_roles == "official") & (fold_values != outer)).astype(np.int64)
        fit_indices = np.concatenate((official_fit, p1, p2)).astype(np.int64)
        fit_folds = sorted(set(int(value) for value in fold_values[official_fit]))
        schedule = nested_seed_schedule(seed, outer)
        z_rows, p_rows = [], []
        outer_prediction_nodes[outer] = {}
        outer_fit_artifacts[outer] = {}
        for voter in VOTERS:
            package = None if voter == "C2" or reuse_outer_fits is None else reuse_outer_fits.get(outer, {}).get(voter)
            if package is not None:
                if not isinstance(package, Mapping) or not {"result", "fit_node", "prediction_node"} <= set(package):
                    raise ValueError("Reused outer bundles require result, fit_node, and prediction_node")
                result = package["result"]
                fit_node, prediction_node = dict(package["fit_node"]), dict(package["prediction_node"])
                z, p = _validate_prediction(
                    package.get("logits", result.get("logits")),
                    package.get("probabilities", result.get("probabilities")),
                    len(excluded_indices), voter,
                )
                returned = np.asarray(package.get("validation_indices", result.get("validation_indices", [])))
                expected_fit_ids = sorted(str(ids[index]) for index in fit_indices)
                expected_fit_prompts = sorted(set(str(prompts[index]) for index in fit_indices))
                expected_pred_ids = sorted(str(ids[index]) for index in excluded_indices)
                fit_key = _artifact_key(voter, "outer_fit", [outer], None)
                pred_key = _artifact_key(voter, "outer_prediction", [outer], outer)
                fit_payload = {"model": _model_payload(voter, result), "seed_schedule": schedule}
                fit_digest = _hash_value({"artifact_key": fit_key, "payload": fit_payload})
                canonical_logit_digest = canonical_logits_sha256(z)
                pred_digest = _outer_prediction_sha256(pred_key, z, p)
                if (
                    fit_node.get("artifact_key") != fit_key or fit_node.get("artifact_sha256") != fit_digest
                    or fit_node.get("voter") != voter or fit_node.get("target_fold") is not None
                    or fit_node.get("scope_kind") != "outer_fit" or fit_node.get("excluded_folds") != [outer]
                    or fit_node.get("fit_folds") != fit_folds or fit_node.get("fit_ids") != expected_fit_ids
                    or fit_node.get("fit_prompts") != expected_fit_prompts
                    or fit_node.get("seed") != schedule["preprocessing"]
                    or fit_node.get("metadata", {}).get("seed_schedule") != schedule
                    or prediction_node.get("artifact_key") != pred_key or prediction_node.get("artifact_sha256") != pred_digest
                    or prediction_node.get("voter") != voter
                    or prediction_node.get("scope_kind") != "outer_prediction"
                    or prediction_node.get("excluded_folds") != [outer] or prediction_node.get("target_fold") != outer
                    or prediction_node.get("fit_folds") != fit_folds
                    or prediction_node.get("fit_ids") != expected_fit_ids
                    or prediction_node.get("fit_prompts") != expected_fit_prompts
                    or prediction_node.get("pred_ids") != expected_pred_ids
                    or prediction_node.get("pred_prompts") != sorted(set(str(prompts[index]) for index in excluded_indices))
                    or prediction_node.get("seed") != schedule["preprocessing"]
                    or prediction_node.get("parent_digests") != [fit_digest]
                    or prediction_node.get("metadata", {}).get("outer_fold") != outer
                    or prediction_node.get("metadata", {}).get("logits_sha256") != canonical_logit_digest
                    or not np.array_equal(returned, excluded_indices)
                ):
                    raise ValueError("Reused outer fit provenance or prediction IDs do not match this split")
                if fit_node.get("parent_digests") not in ([], None):
                    raise ValueError("Reused outer fit has unverified upstream ancestry")
                if any(node.get("artifact_key") in {fit_key, pred_key} for node in dag.nodes):
                    raise ValueError("Reused outer artifact key collides with this DAG")
                dag.nodes.extend((fit_node, prediction_node))
                outer_fits_reused[voter] += 1
            else:
                result = _fit_voter(
                    voter, texts=text_values, labels=label_values, prompts=prompts, sources=sources,
                    pools=pools, raw=raw_by_backbone, ids=ids, fit_indices=fit_indices,
                    score_indices=excluded_indices, excluded_indices=excluded_indices,
                    seed=int(seed), code=outer, outer_fold=outer, svd_dim=svd_dim,
                    n_prototypes=n_prototypes, kmeans_n_init=kmeans_n_init,
                    epochs=epochs, device=device, contention_monitor=contention_monitor,
                    stop_check=stop_check,
                )
                z, p = _validate_prediction(result.get("logits"), result.get("probabilities"), len(excluded_indices), voter)
                fit_node = _add_fit_node(
                    dag, voter, result, scope="outer_fit", excluded=[outer], fits=fit_folds,
                    target=None, fit_indices=fit_indices, ids=ids, prompts=prompts,
                    seed_schedule=schedule, metadata={"outer_fold": outer, "fit_rows": len(fit_indices)},
                )
                prediction_node = _add_prediction_node(
                    dag, voter, scope="outer_prediction", excluded=[outer], fits=fit_folds,
                    target=outer, outer=outer, fit_node=fit_node, fit_indices=fit_indices,
                    pred_indices=excluded_indices, ids=ids, prompts=prompts,
                    logits=z, probabilities=p, seed=schedule["preprocessing"], metadata={"outer_fold": outer},
                )
                outer_fits_run[voter] += 1
            outer_prediction_nodes[outer][voter] = {"fit": fit_node, "prediction": prediction_node}
            outer_fit_artifacts[outer][voter] = {
                "result": result, "fit_node": fit_node, "prediction_node": prediction_node,
                "logits": z.copy(), "probabilities": p.copy(), "validation_indices": excluded_indices.copy(),
            }
            z_rows.append(z)
            p_rows.append(p)
            outer_fit_counts[voter] += 1
        outer_logits[outer] = np.stack(z_rows, axis=1)
        outer_probabilities[outer] = np.stack(p_rows, axis=1)
    if any(value != 5 for value in outer_fit_counts.values()):
        raise AssertionError("Exactly five outer fits are required per voter")

    pooled_by_rule: dict[str, dict[int, np.ndarray]] = {rule: {} for rule in POOLING_RULES}
    oof_frames: dict[str, pd.DataFrame] = {}
    for rule in POOLING_RULES:
        row_logits: dict[int, np.ndarray] = {}
        row_probs: dict[int, np.ndarray] = {}
        row_pooled: dict[int, np.ndarray] = {}
        pool_params: dict[int, tuple[np.ndarray, float]] = {}
        for outer in range(5):
            if rule == "G_equal_raw":
                u, beta = np.ones(3, dtype=np.float64), 0.0
            elif rule == "G_equal_temp":
                u = np.asarray(calibration[outer]["temperatures_inverse"], dtype=np.float64)
                beta = 0.0
            else:
                u = np.asarray(calibration[outer]["temperatures_inverse"], dtype=np.float64)
                beta = float(calibration[outer]["beta"])
            pooled = pool_three_voters(outer_logits[outer], u, beta)
            pool_params[outer] = (u.copy(), float(beta))
            pooled_by_rule[rule][outer] = pooled
            for local, index in enumerate(outer_indices[outer]):
                row_logits[int(index)] = outer_logits[outer][local]
                row_probs[int(index)] = outer_probabilities[outer][local]
                row_pooled[int(index)] = pooled[local]
        ordered = np.sort(official)
        z_oof = np.stack([row_logits[int(index)] for index in ordered])
        p_oof = np.stack([row_probs[int(index)] for index in ordered])
        q_oof = np.stack([row_pooled[int(index)] for index in ordered])
        oof_frames[rule] = _oof_frame(
            ordered, ids, prompts, canonical_prompt_ids, fold_values, encoded, z_oof, p_oof, q_oof
        )
        for outer in range(5):
            u, beta = pool_params[outer]
            parents = [outer_prediction_nodes[outer][voter]["prediction"]["artifact_sha256"] for voter in VOTERS]
            if rule != "G_equal_raw":
                parents.append(calibration_nodes[outer]["artifact_sha256"])
            fit_indices = np.concatenate((
                np.flatnonzero((pool_roles == "official") & (fold_values != outer)), p1, p2
            )).astype(np.int64)
            indices = outer_indices[outer]
            dag.add_node(
                voter=rule, scope_kind="pooled_outer_prediction", excluded_folds=[outer], target_fold=outer,
                fit_ids=[ids[i] for i in fit_indices], fit_prompts=[prompts[i] for i in fit_indices],
                pred_ids=[ids[i] for i in indices], pred_prompts=[prompts[i] for i in indices],
                fit_folds=sorted(set(range(5)) - {outer}), seed=int(seed), parent_digests=parents,
                artifact_payload={"pooled": pooled_by_rule[rule][outer], "rule": rule, "u": u, "beta": beta},
                metadata={"outer_fold": outer, "scope_tag": contracts.SCOPE_TAG,
                          "submission_clearance": contracts.SUBMISSION_CLEARANCE},
            )

    for outer in range(5):
        for target in range(5):
            if target == outer:
                continue
            dag.add_directed_slice(
                outer_fold=outer, target_fold=target, ids=outer_ids[target],
                prediction_digests={
                    voter: inner_digest_by_slice[(outer, target, voter)] for voter in VOTERS
                },
                pair_code=exclusion_pair_code(outer, target),
            )
    verify_nested_provenance_dag(dag, outer_ids)

    root = pathlib.Path(project_root).expanduser().resolve()
    output = pathlib.Path(output_dir).expanduser()
    if not output.is_absolute():
        output = root / output
    allowed_output_root = (root / "runs/NTL-R08").resolve()
    resolved_output = output.resolve(strict=False)
    try:
        resolved_output.relative_to(allowed_output_root)
    except ValueError as exc:
        raise ValueError("Track G output_dir must stay under runs/NTL-R08") from exc
    output.mkdir(parents=True, exist_ok=True)
    expected_outputs = [output / f"{rule}.parquet" for rule in POOLING_RULES]
    expected_outputs += [output / "provenance_dag.json", output / "calibration_summary.json"]
    existing = [str(path) for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing Track G artifacts: {existing}")
    artifact_hashes: dict[str, str] = {}
    for rule, frame in oof_frames.items():
        path = output / f"{rule}.parquet"
        artifact_hashes[path.name] = contracts.write_atomic_parquet(
            path, frame, "r08_oof_parquet", project_root=root
        )
    provenance_path = output / "provenance_dag.json"
    artifact_hashes[provenance_path.name] = contracts.write_atomic_json(
        provenance_path, dag.to_dict(), "r08_report_json", project_root=root
    )
    calibration_path = output / "calibration_summary.json"
    summary = {
        "schema_version": "ntl_r08_nested_calibration_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "voters": list(VOTERS),
        "pooling_rules": list(POOLING_RULES),
        "seed": int(seed),
        "folds": {str(fold): calibration[fold] for fold in range(5)},
        "pair_codes": {f"{low},{high}": code for (low, high), code in sorted(_PAIR_CODES.items())},
        "fit_counts": {
            "symmetric_pairs_per_voter": pair_fit_counts, "outer_fits_per_voter": outer_fit_counts,
            "outer_fits_run": outer_fits_run, "outer_fits_reused": outer_fits_reused,
        },
        "oof_sha256": {name: digest for name, digest in artifact_hashes.items() if name.endswith(".parquet")},
    }
    artifact_hashes[calibration_path.name] = contracts.write_atomic_json(
        calibration_path, summary, "r08_report_json", project_root=root
    )
    return {
        "oof": oof_frames,
        "oof_paths": {rule: str(output / f"{rule}.parquet") for rule in POOLING_RULES},
        "calibration": calibration,
        "inner_logits": inner_logits,
        "inner_probabilities": inner_probabilities,
        "outer_logits": outer_logits,
        "outer_probabilities": outer_probabilities,
        "outer_fit_artifacts": outer_fit_artifacts,
        "pooled_probabilities": pooled_by_rule,
        "pair_codes": dict(_PAIR_CODES),
        "fit_counts": {
            "symmetric_pairs_per_voter": pair_fit_counts, "outer_fits_per_voter": outer_fit_counts,
            "outer_fits_run": outer_fits_run, "outer_fits_reused": outer_fits_reused,
        },
        "provenance_dag": dag,
        "provenance_dag_path": str(provenance_path),
        "calibration_summary_path": str(calibration_path),
        "artifact_sha256": artifact_hashes,
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }


__all__ = [
    "C2State", "POOLING_RULES", "ProvenanceDAG", "VOTERS", "exclusion_pair_code",
    "canonical_logits_sha256", "fit_c2_split", "fit_inverse_temperature", "fit_predict_c2_split", "fit_reliability_beta",
    "nested_seed_schedule", "pool_three_voters", "run_track_g_nested", "score_c2_passages",
    "verify_nested_provenance_dag",
]
