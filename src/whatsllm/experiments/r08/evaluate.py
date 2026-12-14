"""Frozen, complete-only evaluation and aggregate reporting for NTL-R08.

The evaluator consumes passage-aligned OOF tables, canonicalizes every
probability matrix once in FP64, and only writes prompt/fold/class aggregates.
It never serializes row-level labels, predictions, prompt keys, or passage text.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r08 import contracts

NUM_CLASSES = 18
PROB_FLOOR = 1e-12
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 2000
_PROBABILITY_COLUMN_CANDIDATES = (
    tuple(f"prob_{index}" for index in range(NUM_CLASSES)),
    tuple(f"prob_{index:02d}" for index in range(NUM_CLASSES)),
    tuple(f"prob_{label}" for label in contracts.LABELS),
    tuple(contracts.LABELS),
)
_F0_SEEDS = (20261207, 20261208)
_FROZEN_REGISTRY_SHA256 = "a3e16d1b69078a09e0e0b45c196ddb1f5df42d01d35fc6c9b9df415dab140d7c"
_FROZEN_REGISTRY_CANONICAL_SHA256 = "18cea1c54590e25187902e2184ec1cd5e639f1dff7b0fa883c3c3f230b2fd4ce"


@dataclass
class PredictorStats:
    """Cached OOF aggregate statistics; arrays are one value per prompt."""

    name: str
    config_id: str
    status: str
    n_rows: int = 0
    n_prompts: int = 0
    prompt_ids: tuple[str, ...] = ()
    prompt_hits: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    prompt_ll: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    y_pred: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    ba: float | None = None
    hits: int | None = None
    macro_f1: float | None = None
    ll: float | None = None
    within_family_errors: int | None = None
    cross_family_errors: int | None = None
    family_hits: int | None = None
    per_fold_ba: dict[int, float] = field(default_factory=dict)
    per_fold_hits: dict[int, int] = field(default_factory=dict)
    per_fold_ll: dict[int, float] = field(default_factory=dict)
    per_class_recall: dict[str, float] = field(default_factory=dict)
    confusion_18x18: np.ndarray = field(default_factory=lambda: np.zeros((18, 18), dtype=np.int64))
    per_class_hits: np.ndarray = field(default_factory=lambda: np.zeros(18, dtype=np.int64))
    per_class_rows: np.ndarray = field(default_factory=lambda: np.zeros(18, dtype=np.int64))
    probabilities: np.ndarray = field(default_factory=lambda: np.empty((0, 18), dtype=np.float64), repr=False)
    reason: str | None = None
    identity: object = field(default_factory=object, repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.status == "COMPLETE"


def canonicalize_probability_matrix(
    probs: Any, *, prob_floor: float = PROB_FLOOR
) -> np.ndarray:
    """Canonical R07 FP64 probability normalization with the frozen floor."""
    floor = float(prob_floor)
    if not math.isfinite(floor) or floor <= 0.0 or floor >= 1.0 / NUM_CLASSES:
        raise ValueError("prob_floor must be finite, positive, and less than 1/18")
    values = np.asarray(probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES:
        raise ValueError(f"probabilities must have shape (N, {NUM_CLASSES}), got {values.shape}")
    if values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("probabilities must be non-empty and finite")
    row_sums = values.sum(axis=1, dtype=np.float64)
    if not np.isfinite(row_sums).all() or np.any(row_sums <= 0.0):
        raise ValueError("probability rows must have positive finite sums")
    clipped = np.clip(values, floor, 1.0)
    normalized = clipped / clipped.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(normalized).all():
        raise ValueError("canonical probability matrix is non-finite after normalization")
    # Normalizing an exact clipped floor can move it a few FP64 ulps below
    # ``floor``. Keep the R07 clip-then-normalize result for ordinary entries,
    # and move only those roundoff-affected values back to the floor while
    # compensating in the row's largest entry. This preserves the archived
    # convention to machine precision and guarantees the promised lower bound.
    below_floor = normalized < floor
    if below_floor.any():
        for row_index in np.flatnonzero(below_floor.any(axis=1)):
            row = normalized[row_index]
            row[below_floor[row_index]] = floor
            pivot = int(np.argmax(row))
            row[pivot] = 1.0 - float(np.delete(row, pivot).sum(dtype=np.float64))
            if row[pivot] < floor:
                raise ValueError("canonical probability row cannot satisfy the configured floor")
    if np.any(normalized < floor) or not np.isfinite(normalized).all():
        raise ValueError("canonical probability matrix violates finite/floor invariant")
    return np.asarray(normalized, dtype=np.float64)


def build_b8_overlay(
    b8_voter_probs: Sequence[Any],
    arm_probs: Any,
    *,
    prob_floor: float = PROB_FLOOR,
) -> np.ndarray:
    """Build logpool(g1..g7, C2, arm), using nine equal FP64 weights."""
    voters = list(b8_voter_probs)
    if len(voters) != 8:
        raise ValueError(f"B8 overlay requires exactly eight voters; got {len(voters)}")
    arm = canonicalize_probability_matrix(arm_probs, prob_floor=prob_floor)
    aligned = [canonicalize_probability_matrix(value, prob_floor=prob_floor) for value in voters]
    return _b8_overlay_from_canonical(aligned, arm, prob_floor=prob_floor)


def _b8_overlay_from_canonical(
    aligned: Sequence[np.ndarray], arm: np.ndarray, *, prob_floor: float
) -> np.ndarray:
    if any(value.shape != arm.shape for value in aligned):
        raise ValueError("B8 voters and overlay arm must have identical aligned shapes")
    log_pool = np.zeros_like(arm, dtype=np.float64)
    weight = np.float64(1.0 / 9.0)
    for value in (*aligned, arm):
        log_pool += weight * np.log(np.clip(value, prob_floor, 1.0))
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool)
    pooled /= pooled.sum(axis=1, keepdims=True, dtype=np.float64)
    return np.asarray(pooled, dtype=np.float64)


def fixed_prompt_bootstrap_draws(
    n_prompts: int,
    *,
    num_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    if isinstance(n_prompts, bool) or int(n_prompts) < 1:
        raise ValueError("n_prompts must be positive")
    if isinstance(num_draws, bool) or int(num_draws) < 1:
        raise ValueError("num_draws must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    return rng.integers(0, int(n_prompts), size=(int(num_draws), int(n_prompts)), dtype=np.int64)


def _encode_label(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        result = int(value)
        if result in range(NUM_CLASSES):
            return result
        raise ValueError(f"canonical class index out of range: {value!r}")
    try:
        return int(contracts.LABEL_TO_IDX[str(value)])
    except KeyError as exc:
        raise ValueError(f"unknown canonical class label: {value!r}") from exc


def _labels_from_frame(frame: pd.DataFrame) -> np.ndarray:
    for key in ("y_true", "model", "label"):
        if key in frame.columns:
            return np.asarray([_encode_label(value) for value in frame[key].tolist()], dtype=np.int64)
    raise ValueError("OOF table must contain y_true, model, or label")


def _probabilities_from_frame(frame: pd.DataFrame) -> np.ndarray:
    for columns in _PROBABILITY_COLUMN_CANDIDATES:
        if all(column in frame.columns for column in columns):
            return frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
    raise ValueError("OOF table must contain canonical 18-way probability columns")


def _incomplete(name: str, config_id: str, reason: str, metadata: Mapping[str, Any] | None = None) -> PredictorStats:
    return PredictorStats(
        name=name,
        config_id=config_id,
        status="INCOMPLETE",
        reason=str(reason),
        metadata=dict(metadata or {}),
    )


def _backend_profile(stats: PredictorStats) -> tuple[str, ...]:
    archived_profile = stats.metadata.get("backend_profile")
    if archived_profile is not None:
        if isinstance(archived_profile, (tuple, list)):
            return tuple(str(value) for value in archived_profile)
        return (str(archived_profile),)
    raw = stats.metadata.get("backend_by_fold")
    if isinstance(raw, Mapping):
        def order_key(value: Any) -> tuple[int, Any]:
            text = str(value)
            return (0, int(text)) if text.isdigit() else (1, text)
        profile = tuple(str(raw[key]) for key in sorted(raw, key=order_key))
        if profile and len(set(profile)) == 1:
            return (profile[0],)
        return profile
    single = stats.metadata.get("backend")
    return (str(single),) if single is not None else ("UNKNOWN",)


def _validate_reference(reference: pd.DataFrame, *, expected_n: int) -> pd.DataFrame:
    if not isinstance(reference, pd.DataFrame):
        raise TypeError("reference must be a pandas DataFrame")
    frame = reference.copy()
    if "id" not in frame.columns:
        raise ValueError("reference OOF requires id")
    if not any(key in frame.columns for key in ("y_true", "model", "label")):
        raise ValueError("reference OOF requires canonical labels")
    if "prompt_id" not in frame.columns:
        raise ValueError("reference OOF requires prompt_id")
    frame["id"] = frame["id"].astype(str)
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    if frame["id"].duplicated().any():
        raise ValueError("duplicate IDs in reference OOF")
    if len(frame) != int(expected_n):
        raise ValueError(f"reference row count {len(frame)} != expected {expected_n}")
    labels = _labels_from_frame(frame)
    if len(np.unique(labels)) != NUM_CLASSES:
        raise ValueError("reference OOF is missing one or more canonical classes")
    prompt_ids = frame["prompt_id"].to_numpy(dtype=object)
    if len(set(prompt_ids.tolist())) != int(expected_n) // NUM_CLASSES:
        raise ValueError("reference prompt count does not match complete 18-class groups")
    for prompt in sorted(set(prompt_ids.tolist())):
        rows = np.flatnonzero(prompt_ids == prompt)
        if len(rows) != NUM_CLASSES or set(labels[rows].tolist()) != set(range(NUM_CLASSES)):
            raise ValueError(f"reference prompt {prompt!r} is missing or duplicates canonical classes")
    if "fold" not in frame.columns:
        for candidate in ("r06_dev_fold", "dev_fold"):
            if candidate in frame.columns:
                frame["fold"] = frame[candidate]
                break
    return frame


def compute_predictor_stats(
    reference: pd.DataFrame,
    probabilities: Any,
    *,
    name: str = "predictor",
    config_id: str | None = None,
    folds: Sequence[int] | np.ndarray | None = None,
    expected_n: int | None = None,
    prob_floor: float = PROB_FLOOR,
    identity: object | None = None,
) -> PredictorStats:
    """Align one numeric OOF matrix to the reference and cache all aggregates."""
    n_rows = len(reference) if expected_n is None else int(expected_n)
    ref = _validate_reference(reference, expected_n=n_rows)
    p_raw = np.asarray(probabilities, dtype=np.float64)
    if p_raw.ndim != 2 or p_raw.shape != (len(ref), NUM_CLASSES):
        raise ValueError(f"probabilities must align with reference shape ({len(ref)}, 18)")
    p = canonicalize_probability_matrix(p_raw, prob_floor=prob_floor)
    y = _labels_from_frame(ref)
    y_pred = p.argmax(axis=1).astype(np.int64)
    prompt_values = ref["prompt_id"].astype(str).to_numpy()
    prompt_ids = tuple(sorted(set(prompt_values.tolist())))
    prompt_hits = np.empty(len(prompt_ids), dtype=np.int64)
    prompt_ll = np.empty(len(prompt_ids), dtype=np.float64)
    for index, prompt_id in enumerate(prompt_ids):
        rows = np.flatnonzero(prompt_values == prompt_id)
        prompt_hits[index] = int(np.count_nonzero(y_pred[rows] == y[rows]))
        prompt_ll[index] = float(-np.log(p[rows, y[rows]]).mean(dtype=np.float64))

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y, y_pred), 1)
    class_rows = confusion.sum(axis=1)
    class_hits = np.diag(confusion).copy()
    class_recall = np.divide(class_hits, class_rows, out=np.zeros(NUM_CLASSES, dtype=np.float64), where=class_rows > 0)
    f1_values = np.zeros(NUM_CLASSES, dtype=np.float64)
    for class_index in range(NUM_CLASSES):
        tp = int(confusion[class_index, class_index])
        fp = int(confusion[:, class_index].sum()) - tp
        fn = int(class_rows[class_index]) - tp
        denom = 2 * tp + fp + fn
        f1_values[class_index] = 0.0 if denom == 0 else (2.0 * tp) / denom
    pred_family = np.asarray([contracts.FAMILY_MAP[contracts.LABELS[i]] for i in y_pred], dtype=object)
    true_family = np.asarray([contracts.FAMILY_MAP[contracts.LABELS[i]] for i in y], dtype=object)
    family_equal = pred_family == true_family
    hits = int(np.count_nonzero(y_pred == y))
    fam_hits = int(np.count_nonzero(family_equal))
    fold_col = "fold" if "fold" in ref.columns else None
    fold_values = np.asarray(folds if folds is not None else (ref[fold_col] if fold_col else []))
    if fold_values.size:
        if fold_values.ndim != 1 or len(fold_values) != len(ref) or not np.issubdtype(fold_values.dtype, np.integer):
            raise ValueError("folds must be an aligned integer vector")
        fold_values = fold_values.astype(np.int64, copy=False)
        if np.any((fold_values < 0) | (fold_values > 4)):
            raise ValueError("folds must be in 0..4")
    fold_ba: dict[int, float] = {}
    fold_hits: dict[int, int] = {}
    fold_ll: dict[int, float] = {}
    if fold_values.size:
        for fold in sorted(np.unique(fold_values).tolist()):
            rows = np.flatnonzero(fold_values == fold)
            if not len(rows):
                continue
            # Frozen folds are prompt-complete; synthetic data can have fewer prompts.
            local_classes = np.bincount(y[rows], minlength=NUM_CLASSES)
            if np.any(local_classes == 0):
                raise ValueError(f"fold {fold} is missing one or more classes")
            local_confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
            np.add.at(local_confusion, (y[rows], y_pred[rows]), 1)
            local_recall = np.diag(local_confusion) / local_confusion.sum(axis=1)
            fold_hits[int(fold)] = int(np.count_nonzero(y_pred[rows] == y[rows]))
            fold_ba[int(fold)] = float(np.mean(local_recall, dtype=np.float64))
            fold_ll[int(fold)] = float(-np.log(p[rows, y[rows]]).mean(dtype=np.float64))
    return PredictorStats(
        name=str(name),
        config_id=str(config_id or name),
        status="COMPLETE",
        n_rows=len(ref),
        n_prompts=len(prompt_ids),
        prompt_ids=prompt_ids,
        prompt_hits=prompt_hits,
        prompt_ll=prompt_ll,
        y_pred=y_pred,
        ba=float(np.mean(prompt_hits / NUM_CLASSES, dtype=np.float64)),
        hits=hits,
        macro_f1=float(f1_values.mean(dtype=np.float64)),
        ll=float(prompt_ll.mean(dtype=np.float64)),
        within_family_errors=int(fam_hits - hits),
        cross_family_errors=int(len(y) - fam_hits),
        family_hits=fam_hits,
        per_fold_ba=fold_ba,
        per_fold_hits=fold_hits,
        per_fold_ll=fold_ll,
        per_class_recall={contracts.LABELS[i]: float(class_recall[i]) for i in range(NUM_CLASSES)},
        confusion_18x18=confusion,
        per_class_hits=class_hits,
        per_class_rows=class_rows,
        probabilities=p,
        identity=identity if identity is not None else object(),
    )


def compare_predictors_bootstrap(
    name_a: str | PredictorStats,
    stats_a: PredictorStats | None = None,
    name_b: str | PredictorStats | None = None,
    stats_b: PredictorStats | None = None,
    *,
    draws: np.ndarray | None = None,
    num_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare cached per-prompt aggregates using fixed paired prompt draws.

    Accepted forms are ``compare_predictors_bootstrap("a", a, "b", b)`` and
    the convenient ``compare_predictors_bootstrap(a, b)`` shorthand.
    """
    if isinstance(name_a, PredictorStats):
        if not isinstance(stats_a, PredictorStats) or name_b is not None or stats_b is not None:
            raise TypeError("stats shorthand is compare_predictors_bootstrap(stats_a, stats_b)")
        a, b = name_a, stats_a
        label_a, label_b = a.name, b.name
    elif isinstance(name_a, str) and isinstance(stats_a, str) and isinstance(name_b, PredictorStats) and isinstance(stats_b, PredictorStats):
        # Also accept (name_a, name_b, stats_a, stats_b).
        label_a, label_b, a, b = name_a, stats_a, name_b, stats_b
    else:
        if not isinstance(stats_a, PredictorStats) or not isinstance(name_b, str) or not isinstance(stats_b, PredictorStats):
            raise TypeError("expected (name_a, stats_a, name_b, stats_b)")
        label_a, label_b, a, b = str(name_a), str(name_b), stats_a, stats_b
    if not a.complete or not b.complete:
        return {
            "name_a": label_a, "name_b": label_b, "status": "INCOMPLETE",
            "reason": "one or both predictors have incomplete OOF fits",
        }
    if a.n_prompts != b.n_prompts or a.prompt_ids != b.prompt_ids:
        raise ValueError("paired predictors must share aligned prompt statistics")
    # The zero-roundoff correction is valid only for the same cached object.
    # Display labels (and reusable identity tokens) can be shared by distinct
    # candidate matrices and must never suppress their measured difference.
    self_comparison = a is b
    if self_comparison:
        return {
            "name_a": label_a, "name_b": label_b, "status": "COMPLETE",
            "delta_ba": 0.0, "delta_hits": 0.0, "delta_ll": 0.0,
            "ci_low": 0.0, "ci_high": 0.0,
            "ci_ba_low": 0.0, "ci_ba_high": 0.0,
            "ci_hits_low": 0.0, "ci_hits_high": 0.0,
            "ci_ll_low": 0.0, "ci_ll_high": 0.0,
            "frac_pos": 0.0, "frac_neg": 0.0, "frac_ll_neg": 0.0,
            "n_prompts": a.n_prompts, "n_draws": int(num_draws), "seed": int(seed),
            "self_comparison": True,
        }
    if draws is None:
        draws = fixed_prompt_bootstrap_draws(a.n_prompts, num_draws=num_draws, seed=seed)
    draw_array = np.asarray(draws, dtype=np.int64)
    if draw_array.ndim != 2 or draw_array.shape[1] != a.n_prompts:
        raise ValueError("bootstrap draws must have shape (draws, n_prompts)")
    if np.any(draw_array < 0) or np.any(draw_array >= a.n_prompts):
        raise ValueError("bootstrap draw index is out of range")
    hit_delta_int = a.prompt_hits.astype(np.int64) - b.prompt_hits.astype(np.int64)
    ll_delta = a.prompt_ll.astype(np.float64) - b.prompt_ll.astype(np.float64)
    draw_hits_int = hit_delta_int[draw_array].sum(axis=1, dtype=np.int64)
    denom_rows = float(a.n_prompts * NUM_CLASSES)
    draw_hits = draw_hits_int.astype(np.float64)
    draw_ba = draw_hits / denom_rows
    draw_ll = ll_delta[draw_array].mean(axis=1, dtype=np.float64)
    quantile = lambda values, q: float(np.quantile(values, q))
    backend_a, backend_b = _backend_profile(a), _backend_profile(b)
    internally_mixed = len(set(backend_a)) > 1 or len(set(backend_b)) > 1
    archived_reference = "ARCHIVED_R07_FROZEN" in backend_a or "ARCHIVED_R07_FROZEN" in backend_b
    backend_mixed = internally_mixed or (backend_a != backend_b and not archived_reference)
    obs_hits_int = int(hit_delta_int.sum(dtype=np.int64))
    return {
        "name_a": label_a, "name_b": label_b, "status": "COMPLETE",
        "delta_ba": float(obs_hits_int) / denom_rows,
        "delta_hits": float(obs_hits_int),
        "delta_ll": float(ll_delta.mean(dtype=np.float64)),
        "ci_low": quantile(draw_ba, 0.025), "ci_high": quantile(draw_ba, 0.975),
        "ci_ba_low": quantile(draw_ba, 0.025), "ci_ba_high": quantile(draw_ba, 0.975),
        "ci_hits_low": quantile(draw_hits, 0.025), "ci_hits_high": quantile(draw_hits, 0.975),
        "ci_ll_low": quantile(draw_ll, 0.025), "ci_ll_high": quantile(draw_ll, 0.975),
        "frac_pos": float(np.mean(draw_hits_int > 0)),
        "frac_neg": float(np.mean(draw_hits_int < 0)),
        "frac_ll_neg": float(np.mean(draw_ll < 0.0)),
        "n_prompts": a.n_prompts, "n_draws": int(len(draw_array)), "seed": int(seed),
        "self_comparison": False,
        "backend_mixed": bool(backend_mixed),
        "backend_profile_a": list(backend_a), "backend_profile_b": list(backend_b),
        **({"status": "BACKEND_MIXED", "reason": "paired predictors use different or mixed backends"} if backend_mixed else {}),
    }


def _registry_payload(
    project_root: pathlib.Path,
    registry: Mapping[str, Any] | tuple[Mapping[str, Any], str] | None,
) -> tuple[Mapping[str, Any], str]:
    if registry is None:
        payload, digest = contracts.load_frozen_registry(project_root=project_root)
        if digest != _FROZEN_REGISTRY_SHA256:
            raise ValueError(f"frozen R08 registry SHA-256 mismatch: {digest}")
        return payload, digest
    if isinstance(registry, tuple):
        payload, digest = registry
    else:
        payload, digest = registry, ""
    if not isinstance(payload, Mapping):
        raise ValueError("injected frozen registry must be a mapping")
    # Reuse the frozen schema verification from contracts. It is deliberately
    # run before any prediction artifact is opened.
    contracts._verify_registry_contract(payload)  # type: ignore[attr-defined]
    if not isinstance(payload.get("frozen_base_configs"), Sequence) or not isinstance(payload.get("archived_references"), Sequence):
        raise ValueError("frozen registry is missing predictor definitions")
    canonical = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    canonical_digest = hashlib.sha256(canonical).hexdigest()
    if canonical_digest != _FROZEN_REGISTRY_CANONICAL_SHA256:
        raise ValueError("injected R08 registry differs from the frozen experiment registry")
    if digest and str(digest) not in {_FROZEN_REGISTRY_SHA256, "INJECTED"}:
        raise ValueError(f"injected R08 registry SHA-256 mismatch: {digest}")
    return payload, str(digest or _FROZEN_REGISTRY_SHA256)


def registered_predictor_ids(registry: Mapping[str, Any]) -> set[str]:
    result = {str(item["id"]) for item in registry.get("archived_references", [])}
    result.update(str(item["config_id"]) for item in registry.get("frozen_base_configs", []))
    result.update(str(item) for item in registry.get("nested_panel_G", {}).get("pooling_rules", []))
    result.add("C2_outer")
    return result


def _parse_registered_name(name: str, registry: Mapping[str, Any]) -> tuple[str, int | None, bool]:
    raw = str(name)
    overlay = raw.endswith("__B8_overlay")
    base = raw[:-len("__B8_overlay")] if overlay else raw
    seed: int | None = None
    if "@seed-" in base:
        base, seed_text = base.rsplit("@seed-", 1)
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(f"invalid registered seed suffix in predictor ID {name!r}") from exc
    registered = registered_predictor_ids(registry)
    if base not in registered:
        raise ValueError(f"unregistered R08 predictor/config ID: {name!r}")
    config = next((item for item in registry.get("frozen_base_configs", []) if item.get("config_id") == base), None)
    if seed is not None and (config is None or seed not in [int(value) for value in config.get("seeds", [])]):
        raise ValueError(f"seed {seed} is not frozen for predictor {base}")
    if overlay and config is None:
        raise ValueError("only frozen neural rows have B8 overlay predictors")
    return base, seed, overlay


def _source_frame(
    source: Any,
    *,
    project_root: pathlib.Path,
    expected_n: int,
) -> tuple[pd.DataFrame | None, dict[str, Any], str | None]:
    metadata: dict[str, Any] = {}
    if source is None:
        return None, metadata, "missing OOF table"
    if isinstance(source, Mapping) and str(source.get("status", "")).upper() == "INCOMPLETE":
        metadata = {str(key): value for key, value in source.items() if key not in {"reason", "oof", "probabilities"}}
        return None, metadata, "missing or incomplete fits"
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
        metadata = {key: frame.attrs[key] for key in ("backend", "backend_by_fold") if key in frame.attrs}
    elif isinstance(source, Mapping) and isinstance(source.get("oof"), pd.DataFrame):
        frame = source["oof"].copy()
        metadata = {key: value for key, value in source.items() if key != "oof" and key != "probabilities"}
        metadata.update({key: frame.attrs[key] for key in ("backend", "backend_by_fold") if key in frame.attrs})
    elif isinstance(source, Mapping) and "probabilities" in source:
        return None, dict(source), "probability arrays require an aligned OOF frame"
    else:
        path = pathlib.Path(os.fspath(source)).expanduser()
        if not path.is_absolute():
            path = project_root / path
        # This path-only check must run before loader/hash spies can fire.
        validated = contracts.validate_artifact_path(
            path, "r08_oof_parquet", project_root=project_root
        )
        frame = contracts.load_validated_parquet(
            validated, "r08_oof_parquet", project_root=project_root
        )
        metadata["artifact_sha256"] = contracts.sha256_file(
            validated, "r08_oof_parquet", project_root=project_root
        )
    if "id" not in frame.columns:
        raise ValueError("OOF table requires id")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError("duplicate IDs in predictor OOF table")
    if len(frame) != int(expected_n):
        return None, metadata, f"INCOMPLETE OOF row count: {len(frame)} != {expected_n}"
    return frame, metadata, None


def _aligned_frame(reference: pd.DataFrame, candidate: pd.DataFrame, *, source: str) -> pd.DataFrame:
    if "id" not in candidate or "prompt_id" not in candidate:
        raise ValueError(f"{source} OOF requires id and prompt_id")
    if not any(key in candidate.columns for key in ("y_true", "model", "label")):
        raise ValueError(f"{source} OOF requires canonical labels")
    other = candidate.copy()
    other["id"] = other["id"].astype(str)
    other["prompt_id"] = other["prompt_id"].astype(str)
    ref_ids = reference["id"].astype(str).tolist()
    if other["id"].duplicated().any():
        raise ValueError(f"duplicate IDs in {source} OOF")
    if set(other["id"]) != set(ref_ids):
        raise ValueError(f"{source} IDs do not exactly match canonical OOF IDs")
    other = other.set_index("id", drop=False).loc[ref_ids].reset_index(drop=True)
    if not np.array_equal(other["prompt_id"].to_numpy(), reference["prompt_id"].astype(str).to_numpy()):
        raise ValueError(f"{source} prompt IDs do not align by passage ID")
    if any(column in other.columns for column in ("y_true", "model", "label")):
        if not np.array_equal(_labels_from_frame(other), _labels_from_frame(reference)):
            raise ValueError(f"{source} labels do not align by passage ID")
    if "fold" in reference.columns:
        candidate_fold = next((column for column in ("fold", "r06_dev_fold", "dev_fold") if column in other.columns), None)
        if candidate_fold is not None:
            expected_fold = pd.to_numeric(reference["fold"], errors="raise").to_numpy(dtype=np.int64)
            observed_raw = pd.to_numeric(other[candidate_fold], errors="raise").to_numpy()
            if not np.isfinite(observed_raw).all() or np.any(observed_raw != np.floor(observed_raw)):
                raise ValueError(f"{source} fold IDs must be finite integers")
            if not np.array_equal(observed_raw.astype(np.int64), expected_fold):
                raise ValueError(f"{source} fold IDs do not align by passage ID")
    return other


def _make_stats(
    name: str,
    config_id: str,
    source: Any,
    reference: pd.DataFrame,
    *,
    project_root: pathlib.Path,
    expected_n: int,
    prob_floor: float,
) -> PredictorStats:
    frame, metadata, issue = _source_frame(source, project_root=project_root, expected_n=expected_n)
    if issue or frame is None:
        return _incomplete(name, config_id, issue or "missing OOF table", metadata)
    aligned = _aligned_frame(reference, frame, source=name)
    if "fold" not in aligned.columns:
        for candidate in ("r06_dev_fold", "dev_fold"):
            if candidate in aligned.columns:
                aligned["fold"] = aligned[candidate]
                break
    folds_seen: set[int] = set()
    if "fold" in aligned.columns:
        raw_folds = pd.to_numeric(aligned["fold"], errors="raise").to_numpy()
        if not np.isfinite(raw_folds).all() or np.any(raw_folds != np.floor(raw_folds)):
            raise ValueError(f"{name} fold IDs must be finite integers")
        aligned["fold"] = raw_folds.astype(np.int64)
        folds_seen = set(aligned["fold"].tolist())
    p = _probabilities_from_frame(aligned)
    if p.shape != (expected_n, NUM_CLASSES):
        raise ValueError(f"{name} probability matrix has malformed shape {p.shape}")
    # Validate all numerical invariants before canonicalization.
    if not np.isfinite(p).all():
        raise ValueError(f"{name} probabilities contain NaN or Inf")
    sums = p.sum(axis=1, dtype=np.float64)
    if not np.isfinite(sums).all() or np.any(sums <= 0.0):
        raise ValueError(f"{name} probability rows must have positive finite sums")
    if "fold" not in aligned.columns or not set(range(5)).issubset(folds_seen):
        missing = sorted(set(range(5)) - folds_seen)
        return _incomplete(name, config_id, f"missing/incomplete folds: {missing or 'fold column'}", metadata)
    stats = compute_predictor_stats(
        reference, p, name=name, config_id=config_id, folds=aligned["fold"].to_numpy(),
        expected_n=expected_n, prob_floor=prob_floor,
    )
    stats.metadata.update(metadata)
    return stats


def _status_record(name: str, stats: PredictorStats) -> dict[str, Any]:
    if not stats.complete:
        return {
            "name": name, "config_id": stats.config_id, "status": "INCOMPLETE",
            "reason": stats.reason, "backend_profile": list(_backend_profile(stats)),
        }
    return {
        "name": name, "config_id": stats.config_id, "status": "COMPLETE",
        "backend_profile": list(_backend_profile(stats)),
        "n_rows": stats.n_rows, "n_prompts": stats.n_prompts,
        "balanced_accuracy_18": stats.ba, "hits": stats.hits, "macro_f1": stats.macro_f1,
        "multi_class_log_loss": stats.ll, "family_hits": stats.family_hits,
        "within_family_errors": stats.within_family_errors,
        "cross_family_errors": stats.cross_family_errors,
        "per_fold_ba": stats.per_fold_ba, "per_fold_hits": stats.per_fold_hits,
        "per_fold_ll": stats.per_fold_ll,
    }


def _comparison_if_ready(
    a_name: str,
    b_name: str,
    stats: Mapping[str, PredictorStats],
    draws: np.ndarray,
) -> dict[str, Any]:
    a, b = stats.get(a_name), stats.get(b_name)
    if a is None or b is None or not a.complete or not b.complete:
        return {"name_a": a_name, "name_b": b_name, "status": "INCOMPLETE", "reason": "one or both OOFs are incomplete"}
    return compare_predictors_bootstrap(a_name, a, b_name, b, draws=draws)


def _verdict(point_pass: bool | None, ci_pass: bool | None, *, available: bool = True) -> str:
    if not available or point_pass is None or ci_pass is None:
        return "INCOMPLETE"
    if not point_pass:
        return "POINT_MISS"
    if not ci_pass:
        return "IMPRECISE_CI"
    return "PASS"


def _combine_verdicts(parts: Sequence[str]) -> str:
    if not parts or any(value == "INCOMPLETE" for value in parts):
        return "INCOMPLETE"
    if any(value == "POINT_MISS" for value in parts):
        return "POINT_MISS"
    if any(value == "IMPRECISE_CI" for value in parts):
        return "IMPRECISE_CI"
    return "PASS"


def _h1_verdicts(
    stats: Mapping[str, PredictorStats],
    comparisons: Mapping[tuple[str, str], Mapping[str, Any]],
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    thresholds = dict(thresholds or {})
    def comp(a: str, b: str) -> Mapping[str, Any]:
        return comparisons.get((a, b), {"status": "INCOMPLETE"})

    row09_08 = comp("r08_09_f2_learned", "r08_08_f2_uniform_n_raw")
    row08_05 = comp("r08_08_f2_uniform_n_raw", "r08_05_f1_l100_uniform")
    row06_09 = comp("r08_06_f1_f2_no14b_learned", "r08_09_f2_learned")
    row06b8_c9 = comp("r08_06_f1_f2_no14b_learned__B8_overlay", "ref_C9")
    def evaluate(comp_value: Mapping[str, Any], *, min_hits: float, min_ba_ci: float | None = None, max_ll: float, strict_ba: bool = False) -> dict[str, Any]:
        if comp_value.get("status") != "COMPLETE":
            return {"status": "INCOMPLETE", "comparison": dict(comp_value)}
        point = float(comp_value["delta_hits"]) >= min_hits and float(comp_value["delta_ll"]) <= max_ll
        ci = True if min_ba_ci is None else (
            float(comp_value["ci_ba_low"]) > min_ba_ci if strict_ba
            else float(comp_value["ci_ba_low"]) >= min_ba_ci
        )
        status = _verdict(point, ci)
        return {"status": status, "comparison": dict(comp_value)}
    components = {
        "row09_vs_row08": evaluate(
            row09_08,
            min_hits=float(thresholds.get("full_mixer_vs_uniform_min_hits", 9)),
            min_ba_ci=0.0 if bool(thresholds.get("full_mixer_vs_uniform_positive_lower_ci", True)) else None,
            max_ll=float(thresholds.get("full_mixer_vs_uniform_max_delta_ll", 0.01)),
            strict_ba=bool(thresholds.get("full_mixer_vs_uniform_positive_lower_ci", True)),
        ),
        "row08_vs_row05": evaluate(
            row08_05, min_hits=float(thresholds.get("uniform_vs_l100_min_hits", 5)), max_ll=math.inf
        ),
        "row06_vs_row09_noninferiority": evaluate(
            row06_09,
            min_hits=-float(thresholds.get("no14b_vs_full_max_hit_loss", 5)),
            min_ba_ci=float(thresholds.get("no14b_vs_full_min_ba_lower_ci", -0.01)),
            max_ll=float(thresholds.get("no14b_vs_full_max_delta_ll", 0.02)),
        ),
        "row06_b8_vs_archived_c9_noninferiority": evaluate(
            row06b8_c9,
            min_hits=-float(thresholds.get("no14b_vs_full_max_hit_loss", 5)),
            min_ba_ci=float(thresholds.get("no14b_vs_full_min_ba_lower_ci", -0.01)),
            max_ll=float(thresholds.get("no14b_vs_full_max_delta_ll", 0.02)),
        ),
        "row07_encoder_only": _status_record("r08_07_f1_encoders_learned", stats.get("r08_07_f1_encoders_learned", _incomplete("r08_07_f1_encoders_learned", "r08_07_f1_encoders_learned", "not supplied"))),
    }
    return {"status": _combine_verdicts([value["status"] for key, value in components.items() if key != "row07_encoder_only"]), "components": components}


def _h2_verdicts(
    stats: Mapping[str, PredictorStats],
    comparisons: Mapping[tuple[str, str], Mapping[str, Any]],
    geometry: Mapping[str, Any] | None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    thresholds = dict(thresholds or {})
    geometry = dict(geometry or {})
    row12_geometry = geometry.get("r08_12_n_discriminative_dual", geometry.get("12", {}))
    if isinstance(row12_geometry, Sequence) and not isinstance(row12_geometry, (str, bytes, Mapping)):
        entries = list(row12_geometry)
        row12_geometry = {
            key: float(np.mean([float(item[key]) for item in entries if isinstance(item, Mapping) and isinstance(item.get(key), (float, int))]))
            for key in ("prompt_trace_ratio", "between_class_trace_ratio")
            if any(isinstance(item, Mapping) and isinstance(item.get(key), (float, int)) for item in entries)
        }
    row12_geometry = row12_geometry if isinstance(row12_geometry, Mapping) else {}
    prompt_ratio = row12_geometry.get("prompt_trace_ratio")
    between_ratio = row12_geometry.get("between_class_trace_ratio")
    def finite_ratio(value: Any) -> bool:
        return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))
    geometry_status = _verdict(
        None if not finite_ratio(prompt_ratio) or not finite_ratio(between_ratio) else (
            float(prompt_ratio) <= 1.0 - float(thresholds.get("min_prompt_trace_reduction_pct", 10.0)) / 100.0
            and float(between_ratio) >= float(thresholds.get("min_between_class_trace_retention_pct", 90.0)) / 100.0
        ),
        True,
        available=finite_ratio(prompt_ratio) and finite_ratio(between_ratio),
    )
    def compare(a: str, b: str) -> Mapping[str, Any]:
        return comparisons.get((a, b), {"status": "INCOMPLETE"})
    c08 = compare("r08_12_n_discriminative_dual", "r08_08_f2_uniform_n_raw")
    c10 = compare("r08_12_n_discriminative_dual", "r08_10_n_whole_soft_nap")
    c11 = compare("r08_12_n_discriminative_dual", "r08_11_n_matched_random")
    c04a = compare("r08_12_n_discriminative_dual", "r08_04_f0_whitened_supcon@seed-20261207")
    def check(value: Mapping[str, Any], *, min_hits: float | None = None, require_ba: bool = False, max_ll: float | None = None) -> dict[str, Any]:
        if value.get("status") != "COMPLETE":
            return {"status": "INCOMPLETE", "comparison": dict(value)}
        point = True
        if min_hits is not None:
            point = point and float(value["delta_hits"]) >= min_hits
        if require_ba:
            point = point and float(value["delta_ba"]) > 0.0
        if max_ll is not None:
            point = point and float(value["delta_ll"]) <= max_ll
        return {"status": _verdict(point, True), "comparison": dict(value)}
    components = {
        "heldout_geometry": {"status": geometry_status, "prompt_trace_ratio": prompt_ratio, "between_class_trace_ratio": between_ratio},
        "row12_vs_row08": check(
            c08,
            min_hits=float(thresholds.get("row12_vs_row08_min_hits", 5)),
        ),
        "row12_vs_row10": check(
            c10, require_ba=bool(thresholds.get("row12_beats_row10_and_row11_ba", True)),
            max_ll=float(thresholds.get("row12_max_delta_ll_vs_each", 0.01)),
        ),
        "row12_vs_row11": check(
            c11, require_ba=bool(thresholds.get("row12_beats_row10_and_row11_ba", True)),
            max_ll=float(thresholds.get("row12_max_delta_ll_vs_each", 0.01)),
        ),
        "row12_vs_row04_complete_alternative": {"status": c04a.get("status", "INCOMPLETE"), "comparison": dict(c04a)},
    }
    return {"status": _combine_verdicts([components[key]["status"] for key in ("heldout_geometry", "row12_vs_row08", "row12_vs_row10", "row12_vs_row11")]), "components": components}


def _h3_verdicts(
    stats: Mapping[str, PredictorStats],
    comparisons: Mapping[tuple[str, str], Mapping[str, Any]],
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    thresholds = dict(thresholds or {})
    raw_name, temp_name, gate_name = "G_equal_raw", "G_equal_temp", "G_reliability_gated"
    raw = stats.get(raw_name)
    temp = stats.get(temp_name)
    gated = stats.get(gate_name)
    temp_comp = comparisons.get((temp_name, raw_name), {"status": "INCOMPLETE"})
    gate_comp = comparisons.get((gate_name, temp_name), {"status": "INCOMPLETE"})
    def criterion(
        value: Mapping[str, Any], *, max_delta_ll: float, max_hit_loss: float,
        require_negative_upper_ci: bool,
    ) -> str:
        if value.get("status") != "COMPLETE":
            return "INCOMPLETE"
        point = float(value["delta_ll"]) <= max_delta_ll and float(value["delta_hits"]) >= -max_hit_loss
        ci = (not require_negative_upper_ci) or float(value["ci_ll_high"]) < 0.0
        return _verdict(point, ci)
    temp_status = criterion(
        temp_comp,
        max_delta_ll=-float(thresholds.get("temp_vs_raw_min_ll_reduction", 0.02)),
        max_hit_loss=float(thresholds.get("temp_vs_raw_max_hit_loss", 5)),
        require_negative_upper_ci=bool(thresholds.get("temp_vs_raw_negative_upper_ci", True)),
    )
    # Gating is a second-stage selection and is eligible only after the
    # temperature model itself passes against raw. A strong gated-vs-temp
    # contrast cannot rescue a temperature miss.
    if temp_status == "PASS":
        gate_status = criterion(
            gate_comp,
            max_delta_ll=-float(thresholds.get("gated_vs_temp_min_ll_reduction", 0.01)),
            max_hit_loss=float(thresholds.get("gated_vs_temp_max_hit_loss", 5)),
            require_negative_upper_ci=bool(thresholds.get("gated_vs_temp_negative_upper_ci", True)),
        )
    else:
        gate_status = "NOT_EVALUATED"
    if temp_status == "PASS" and gated is not None and gated.complete and gate_status == "PASS":
        retained = gate_name
        retention = "GATED_PASSED"
    elif temp is not None and temp.complete and temp_status == "PASS":
        retained = temp_name
        retention = "FALLBACK_GATED_TO_TEMP"
    elif raw is not None and raw.complete:
        retained = raw_name
        retention = "FALLBACK_TO_RAW"
    else:
        retained = None
        retention = "NO_COMPLETE_G_RESULT"
    return {
        "status": _combine_verdicts([temp_status, gate_status]),
        "components": {
            "temperature_vs_raw": {"status": temp_status, "comparison": dict(temp_comp)},
            "gated_vs_temperature": {
                "status": gate_status,
                "comparison": dict(gate_comp) if temp_status == "PASS" else None,
                "reason": None if temp_status == "PASS" else "temperature_vs_raw did not pass",
            },
        },
        "retention": {"selected_predictor": retained, "rule_result": retention},
    }


def _f0_contrasts(
    stats: Mapping[str, PredictorStats],
    comparisons: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    by_seed: dict[str, Any] = {}
    row_ids = {
        "01": "r08_01_f0_raw_ce", "02": "r08_02_f0_raw_supcon",
        "03": "r08_03_f0_whitened_ce", "04": "r08_04_f0_whitened_supcon",
    }
    for seed in _F0_SEEDS:
        suffix = f"@seed-{seed}"
        def diff(left: str, right: str) -> dict[str, Any]:
            left_name, right_name = row_ids[left] + suffix, row_ids[right] + suffix
            a, b = stats.get(left_name), stats.get(right_name)
            if a is None or b is None or not a.complete or not b.complete:
                return {"status": "INCOMPLETE"}
            backend_check = comparisons.get((left_name, right_name))
            if backend_check is None or backend_check.get("status") != "COMPLETE":
                return {
                    "status": "INCOMPLETE",
                    "reason": "backend provenance is mixed or paired comparison is incomplete",
                    "backend_comparison_status": (backend_check or {}).get("status", "MISSING"),
                }
            return {
                "status": "COMPLETE",
                "delta_ba": float(a.ba - b.ba),
                "delta_hits": float(a.hits - b.hits),
                "delta_ll": float(a.ll - b.ll),
            }
        by_seed[str(seed)] = {
            "Z_minus_X": {"CE": diff("03", "01"), "SupCon": diff("04", "02")},
            "SupCon_minus_CE": {"raw_X": diff("02", "01"), "whitened_Z": diff("04", "03")},
        }
        z_x_ce = by_seed[str(seed)]["Z_minus_X"]["CE"]
        z_x_sup = by_seed[str(seed)]["Z_minus_X"]["SupCon"]
        sc_raw = by_seed[str(seed)]["SupCon_minus_CE"]["raw_X"]
        sc_white = by_seed[str(seed)]["SupCon_minus_CE"]["whitened_Z"]
        if all(value.get("status") == "COMPLETE" for value in (z_x_ce, z_x_sup, sc_raw, sc_white)):
            by_seed[str(seed)]["difference_in_differences"] = {
                key: float(sc_white[f"delta_{key}"] - sc_raw[f"delta_{key}"])
                for key in ("ba", "hits", "ll")
            }
        else:
            by_seed[str(seed)]["difference_in_differences"] = {"status": "INCOMPLETE"}
    means: dict[str, Any] = {}
    if all(by_seed[str(seed)]["difference_in_differences"].get("status") != "INCOMPLETE" for seed in _F0_SEEDS):
        for section in ("Z_minus_X", "SupCon_minus_CE"):
            means[section] = {}
            contrasts = ("CE", "SupCon") if section == "Z_minus_X" else ("raw_X", "whitened_Z")
            for contrast in contrasts:
                members = [by_seed[str(seed)][section][contrast] for seed in _F0_SEEDS]
                means[section][contrast] = {
                    f"delta_{key}": float(np.mean([member[f"delta_{key}"] for member in members]))
                    for key in ("ba", "hits", "ll")
                }
        means["difference_in_differences"] = {
            key: float(np.mean([by_seed[str(seed)]["difference_in_differences"][key] for seed in _F0_SEEDS]))
            for key in ("ba", "hits", "ll")
        }
    else:
        means["status"] = "INCOMPLETE"
    return {"by_seed": by_seed, "mean_contrast_no_seed_ensemble": means}


def _registered_contrast_pairs() -> list[tuple[str, str]]:
    return [
        ("r08_09_f2_learned", "r08_08_f2_uniform_n_raw"),
        ("r08_08_f2_uniform_n_raw", "r08_05_f1_l100_uniform"),
        ("r08_06_f1_f2_no14b_learned", "r08_09_f2_learned"),
        ("r08_06_f1_f2_no14b_learned__B8_overlay", "ref_C9"),
        ("r08_12_n_discriminative_dual", "r08_08_f2_uniform_n_raw"),
        ("r08_12_n_discriminative_dual", "r08_10_n_whole_soft_nap"),
        ("r08_12_n_discriminative_dual", "r08_11_n_matched_random"),
        ("r08_12_n_discriminative_dual", "r08_04_f0_whitened_supcon@seed-20261207"),
        ("G_equal_temp", "G_equal_raw"),
        ("G_reliability_gated", "G_equal_temp"),
    ]


def _json_safe(value: Any) -> Any:
    if isinstance(value, PredictorStats):
        return _status_record(value.name, value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "pyarrow", "scipy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _atomic_csv(path: pathlib.Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(_json_safe(value), ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else _json_safe(value) for key, value in row.items()})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        # Preserve failed temp artifacts for inspection; the R08 safety
        # contract forbids deletion, including cleanup of partial writes.
        raise


def _atomic_json(path: pathlib.Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        # Preserve failed temp artifacts for inspection; the R08 safety
        # contract forbids deletion, including cleanup of partial writes.
        raise


def emit_r08_aggregates(
    stats: Mapping[str, PredictorStats],
    comparisons: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    *,
    output_dir: str | pathlib.Path,
) -> dict[str, str]:
    """Write aggregate-only CSV/JSON files and return their SHA-256 digests."""
    target = pathlib.Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    metric_rows = [
        {
            **_status_record(name, stats[name]),
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
        for name in sorted(stats)
    ]
    metric_fields = (
        "name", "config_id", "status", "reason", "backend_profile", "n_rows", "n_prompts",
        "balanced_accuracy_18", "hits", "macro_f1", "multi_class_log_loss",
        "family_hits", "within_family_errors", "cross_family_errors",
        "per_fold_ba", "per_fold_hits", "per_fold_ll",
        "scope_tag", "submission_clearance",
    )
    paired_rows = [
        {
            **dict(item),
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
        for item in comparisons
    ]
    paired_fields = (
        "name_a", "name_b", "status", "reason", "delta_ba", "delta_hits", "delta_ll",
        "ci_low", "ci_high", "ci_ba_low", "ci_ba_high", "ci_hits_low", "ci_hits_high",
        "ci_ll_low", "ci_ll_high", "frac_pos", "frac_neg", "frac_ll_neg",
        "n_prompts", "n_draws", "seed", "self_comparison", "backend_mixed",
        "backend_profile_a", "backend_profile_b",
        "scope_tag", "submission_clearance",
    )
    per_class_rows: list[dict[str, Any]] = []
    confusion: dict[str, Any] = {
        "schema_version": "ntl_r08_aggregate_confusion_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "classes": list(contracts.LABELS),
        "predictors": {},
    }
    for name, predictor in sorted(stats.items()):
        if not predictor.complete:
            continue
        confusion["predictors"][name] = predictor.confusion_18x18.astype(int).tolist()
        for index, label in enumerate(contracts.LABELS):
            per_class_rows.append({
                "name": name, "class": label,
                "rows": int(predictor.per_class_rows[index]),
                "hits": int(predictor.per_class_hits[index]),
                "recall": float(predictor.per_class_recall[label]),
                "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE,
            })
    _atomic_csv(target / "metrics.csv", metric_rows, metric_fields)
    _atomic_csv(target / "paired_bootstrap.csv", paired_rows, paired_fields)
    _atomic_csv(
        target / "per_class.csv",
        per_class_rows,
        ("name", "class", "rows", "hits", "recall", "scope_tag", "submission_clearance"),
    )
    _atomic_json(target / "aggregate_confusion.json", confusion)
    output_report = dict(report)
    output_report["aggregate_only"] = True
    output_report["raw_text_emitted"] = False
    output_report["row_level_oof_or_labels_emitted"] = False
    output_report["checksum_note"] = "Each aggregate file digest is recorded here; report.json self-digest is recorded in run_manifest.json to avoid a self-referential hash."
    names = ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json")
    output_report["file_sha256"] = {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in names}
    _atomic_json(target / "report.json", output_report)
    return {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in (*names, "report.json")}


def evaluate_r08_run(
    predictors: Mapping[str, Any],
    *,
    project_root: str | pathlib.Path = ".",
    output_dir: str | pathlib.Path | None = None,
    registry: Mapping[str, Any] | tuple[Mapping[str, Any], str] | None = None,
    reference: pd.DataFrame | None = None,
    expected_n: int | None = None,
    archived_replay: Mapping[str, Any] | None = None,
    b8_voter_probs: Sequence[Any] | None = None,
    geometry: Mapping[str, Any] | None = None,
    fresh_row04_parity: Mapping[str, Any] | None = None,
    g_calibration: Mapping[str, Any] | None = None,
    provenance_dag_status: str | Mapping[str, Any] | None = None,
    cache_digests: Mapping[str, Any] | None = None,
    backend_log: Sequence[Mapping[str, Any]] | None = None,
    elapsed_seconds: float = 0.0,
    package_versions: Mapping[str, Any] | None = None,
    run_manifest_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Evaluate the registered R08 predictor matrix and optionally emit aggregates."""
    started = time.perf_counter()
    root = pathlib.Path(project_root).resolve()
    frozen, registry_sha = _registry_payload(root, registry)
    expected_n = int(expected_n if expected_n is not None else frozen["split_contract"]["dev_rows"])
    if expected_n < 18 or expected_n % NUM_CLASSES:
        raise ValueError("expected_n must be a positive multiple of 18")
    if reference is None:
        if expected_n != 900:
            raise ValueError("synthetic evaluations must provide an explicit reference table")
        datasets = contracts.verify_split_and_admission(root)
        reference = datasets["dev"].copy()
        if "model" not in reference.columns:
            reference["model"] = reference["label"].astype(str)
        if "prompt_id" not in reference:
            raise ValueError("verified Dev reference is missing prompt_id")
        if "fold" not in reference:
            reference["fold"] = reference["r06_dev_fold"]
    reference = _validate_reference(reference, expected_n=expected_n)
    registered = registered_predictor_ids(frozen)
    normalized_sources: dict[str, Any] = {}
    for name, source in predictors.items():
        base, seed, overlay = _parse_registered_name(str(name), frozen)
        normalized_sources[str(name)] = source

    # Archived replay arrays are generated only by the validated replay module.
    replay_probabilities: Mapping[str, Any] = {}
    replay_frame = None
    if archived_replay:
        replay_probabilities = archived_replay.get("probabilities", {})
        replay_frame = archived_replay.get("dev")
    aliases = {"ref_7g": "7g", "ref_B8": "B8", "ref_C9": "C9"}
    sources = dict(normalized_sources)
    for predictor_id, replay_key in aliases.items():
        if (predictor_id not in sources or (
            archived_replay and archived_replay.get("status") == "ARCHIVED_REPLAY_VERIFIED"
        )) and replay_key in replay_probabilities:
            if isinstance(replay_frame, pd.DataFrame):
                frame = replay_frame.copy()
                if "model" not in frame and "label" in frame:
                    frame["model"] = frame["label"]
                for class_index in range(NUM_CLASSES):
                    frame[f"prob_{class_index}"] = np.asarray(replay_probabilities[replay_key])[:, class_index]
                sources[predictor_id] = frame
            elif reference is not None:
                frame = reference.copy()
                for class_index in range(NUM_CLASSES):
                    frame[f"prob_{class_index}"] = np.asarray(replay_probabilities[replay_key])[:, class_index]
                sources[predictor_id] = frame

    # Every frozen predictor receives an explicit status record, including
    # absent fits. F0 outputs are separated by their frozen seed, never ensembled.
    multi_seed_ids = {
        str(config["config_id"])
        for config in frozen.get("frozen_base_configs", [])
        if len(config.get("seeds", [])) > 1
    }
    expected_names: list[str] = sorted(registered - multi_seed_ids)
    for config in frozen.get("frozen_base_configs", []):
        config_id = str(config["config_id"])
        if len(config.get("seeds", [])) > 1:
            for seed in config.get("seeds", []):
                expected_names.append(f"{config_id}@seed-{int(seed)}")
        if bool(config.get("overlay_with_B8")):
            if len(config.get("seeds", [])) > 1:
                expected_names.extend(f"{config_id}@seed-{int(seed)}__B8_overlay" for seed in config.get("seeds", []))
            else:
                expected_names.append(config_id + "__B8_overlay")
    expected_names = sorted(set(expected_names))
    stats: dict[str, PredictorStats] = {}
    source_lookup: dict[str, Any] = {}
    for name in expected_names:
        source = sources.get(name)
        if source is None and "@seed-" not in name:
            source = sources.get(name)
        try:
            stats[name] = _make_stats(
                name, name.split("@seed-", 1)[0], source, reference,
                project_root=root, expected_n=expected_n, prob_floor=PROB_FLOOR,
            )
        except ValueError as exc:
            # Invalid content (duplicate/misaligned IDs, non-finite values,
            # malformed classes) is rejected. Count/fold omissions are status.
            raise ValueError(f"invalid OOF predictor {name}: {exc}") from exc
        if name in aliases:
            stats[name].metadata["backend_profile"] = "ARCHIVED_R07_FROZEN"
        source_lookup[name] = source
    # Sources that name registered base IDs can describe F0 files with a seed
    # column. Split them into one validated table for each frozen seed.
    for config in frozen.get("frozen_base_configs", []):
        base = str(config["config_id"])
        raw = sources.get(base)
        if raw is not None and len(config.get("seeds", [])) > 1:
            if isinstance(raw, pd.DataFrame):
                frame, metadata, issue = raw.copy(), {}, None
            elif isinstance(raw, Mapping) and isinstance(raw.get("oof"), pd.DataFrame):
                frame, metadata, issue = raw["oof"].copy(), {key: value for key, value in raw.items() if key != "oof"}, None
            else:
                frame, metadata, issue = _source_frame(raw, project_root=root, expected_n=expected_n)
            if issue or frame is None:
                for seed in config["seeds"]:
                    stats[f"{base}@seed-{int(seed)}"] = _incomplete(f"{base}@seed-{int(seed)}", base, issue or "incomplete F0 seed")
            else:
                seed_column = next((col for col in ("seed", "head_seed") if col in frame.columns), None)
                if seed_column is None:
                    raise ValueError(f"F0 table {base} must identify its seed")
                for seed in config["seeds"]:
                    subset = frame.loc[pd.to_numeric(frame[seed_column], errors="raise").astype(int) == int(seed)].copy()
                    seed_name = f"{base}@seed-{int(seed)}"
                    stats[seed_name] = _make_stats(
                        seed_name, base, subset, reference, project_root=root,
                        expected_n=expected_n, prob_floor=PROB_FLOOR,
                    )
                    source_lookup[seed_name] = {"oof": subset, **metadata}
        elif base in stats and stats[base].complete and len(config.get("seeds", [])) == 1:
            stats[f"{base}@seed-{int(config['seeds'][0])}"] = stats[base]
        elif len(config.get("seeds", [])) == 1 and f"{base}@seed-{int(config['seeds'][0])}" not in stats:
            stats[f"{base}@seed-{int(config['seeds'][0])}"] = _incomplete(
                f"{base}@seed-{int(config['seeds'][0])}", base, "missing OOF table"
            )

    # B8 and candidate overlays use the fixed nine-voter pool, always 1/9 each.
    if b8_voter_probs is None and archived_replay is not None:
        b8_voter_probs = archived_replay.get("b8_voters")
    canonical_b8_voters: list[np.ndarray] | None = None
    if b8_voter_probs is not None:
        if len(b8_voter_probs) != 8:
            raise ValueError("B8 overlay requires exactly eight fixed voters")
        canonical_b8_voters = [canonicalize_probability_matrix(value) for value in b8_voter_probs]
    if archived_replay and archived_replay.get("status") == "ARCHIVED_REPLAY_VERIFIED":
        archived_probs = archived_replay.get("probabilities", {})
        replay_reference = archived_replay.get("dev")
        if canonical_b8_voters is None or not isinstance(replay_reference, pd.DataFrame):
            raise ValueError("verified archived replay must include its eight B8 voters and aligned Dev rows")
        required = {"7g": (371, 0.4122222222222222), "B8": (384, 0.4266666666666667), "C9": (406, 0.4511111111111112)}
        archived_stats_by_key: dict[str, PredictorStats] = {}
        for key, (expected_hits, expected_ba) in required.items():
            if key not in archived_probs:
                raise ValueError(f"verified archived replay is missing {key} probabilities")
            archived_stats = stats.get(f"ref_{key}")
            if archived_stats is None or not archived_stats.complete:
                raise ValueError(f"verified archived replay is missing complete {key} PredictorStats")
            archived_stats_by_key[key] = archived_stats
            if archived_stats.hits != expected_hits or not np.isclose(archived_stats.ba, expected_ba, atol=1e-12, rtol=0.0):
                raise ValueError(f"archived {key} replay metrics disagree with the frozen registry")
        if "A2" not in archived_probs or "C9" not in archived_probs:
            raise ValueError("verified archived replay is missing A2/C9 probability matrices")
        canonical_a2 = canonicalize_probability_matrix(archived_probs["A2"])
        # C9 and the fixed B8 voters above are already canonical cached FP64
        # matrices. Reuse these exact objects for parity instead of applying a
        # second normalization pass that can introduce roundoff.
        replay_overlay = _b8_overlay_from_canonical(
            canonical_b8_voters, canonical_a2, prob_floor=PROB_FLOOR
        )
        archived_c9 = archived_stats_by_key["C9"].probabilities
        if float(np.max(np.abs(replay_overlay - archived_c9))) > 1e-12:
            raise ValueError("fixed 1/9 B8 overlay failed archived C9 probability parity")
        replay_c9_stats = archived_stats_by_key["C9"]
        if replay_c9_stats.hits != 406 or not np.isclose(replay_c9_stats.ll, 1.6987145069241831, atol=1e-12, rtol=0.0):
            raise ValueError("fixed 1/9 B8 overlay failed archived C9 hit/log-loss parity")
    for config in frozen.get("frozen_base_configs", []):
        base = str(config["config_id"])
        if len(config.get("seeds", [])) > 1:
            overlay_names = [f"{base}@seed-{int(seed)}__B8_overlay" for seed in config.get("seeds", [])]
        else:
            overlay_names = [f"{base}__B8_overlay"]
        if not config.get("overlay_with_B8"):
            continue
        for overlay_name in overlay_names:
            if overlay_name in stats and stats[overlay_name].complete:
                standalone_name = overlay_name[:-len("__B8_overlay")]
                standalone = stats.get(standalone_name)
                if standalone is not None and standalone.complete:
                    stats[overlay_name].metadata = dict(standalone.metadata)
                continue
            standalone_name = overlay_name[:-len("__B8_overlay")]
            standalone = stats.get(standalone_name)
            if standalone is None or not standalone.complete or canonical_b8_voters is None:
                stats[overlay_name] = _incomplete(overlay_name, base, "B8 overlay or standalone OOF is incomplete")
                continue
            overlay_p = _b8_overlay_from_canonical(
                canonical_b8_voters, standalone.probabilities, prob_floor=PROB_FLOOR
            )
            stats[overlay_name] = compute_predictor_stats(
                reference, overlay_p, name=overlay_name, config_id=base,
                folds=reference["fold"].to_numpy() if "fold" in reference else None,
                expected_n=expected_n,
            )
            stats[overlay_name].metadata = dict(standalone.metadata)
    # Fixed draw array is created once and reused for every registered contrast.
    draws = fixed_prompt_bootstrap_draws(expected_n // NUM_CLASSES)
    comparison_map: dict[tuple[str, str], Mapping[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []
    for left, right in _registered_contrast_pairs():
        result = _comparison_if_ready(left, right, stats, draws)
        comparison_map[(left, right)] = result
        comparison_rows.append(result)
    # Include all F0 seed contrasts in bootstrap.csv while preserving seed identity.
    for seed in _F0_SEEDS:
        suffix = f"@seed-{seed}"
        for left, right in (
            ("r08_03_f0_whitened_ce", "r08_01_f0_raw_ce"),
            ("r08_04_f0_whitened_supcon", "r08_02_f0_raw_supcon"),
            ("r08_02_f0_raw_supcon", "r08_01_f0_raw_ce"),
            ("r08_04_f0_whitened_supcon", "r08_03_f0_whitened_ce"),
        ):
            a_name, b_name = left + suffix, right + suffix
            result = _comparison_if_ready(a_name, b_name, stats, draws)
            comparison_map[(a_name, b_name)] = result
            comparison_rows.append(result)

    f0 = _f0_contrasts(stats, comparison_map)
    hypothesis_thresholds = frozen.get("hypotheses", {})
    hypotheses = {
        "H1_layer_pool_specialization": _h1_verdicts(
            stats, comparison_map, hypothesis_thresholds.get("H1_layer_pool_specialization", {})
        ),
        "H2_bounded_style_separation": _h2_verdicts(
            stats, comparison_map, geometry, hypothesis_thresholds.get("H2_bounded_style_separation", {})
        ),
        "H3_inner_calibration_reliability": _h3_verdicts(
            stats, comparison_map, hypothesis_thresholds.get("H3_inner_calibration_reliability", {})
        ),
    }
    complete_claims = sorted(name for name, value in stats.items() if value.complete)
    incomplete_claims = {name: value.reason for name, value in stats.items() if not value.complete}
    result_report: dict[str, Any] = {
        "schema_version": "ntl_r08_evaluation_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "expected_rows": expected_n,
        "n_prompts": expected_n // NUM_CLASSES,
        "registry_sha256": registry_sha,
        "registered_predictors": sorted(registered),
        "complete_oof_claims": complete_claims,
        "incomplete_predictors": incomplete_claims,
        "predictor_metrics": {name: _status_record(name, value) for name, value in sorted(stats.items())},
        "paired_contrasts": comparison_rows,
        "archived_replay_parity": _json_safe((archived_replay or {}).get("parity", (archived_replay or {}).get("status", "NOT_PROVIDED"))),
        "archived_replay_metrics": _json_safe((archived_replay or {}).get("metrics", {})),
        "fresh_row04_parity": _json_safe(fresh_row04_parity or {"status": "NOT_PROVIDED"}),
        "f0_2x2": f0,
        "hypothesis_verdicts": hypotheses,
        "frozen_hypothesis_thresholds": _json_safe(hypothesis_thresholds),
        "n_geometry_trace_ratios": _json_safe(geometry or {}),
        "g_calibration_params": _json_safe(g_calibration or {}),
        "provenance_dag_status": _json_safe(provenance_dag_status or "NOT_PROVIDED"),
        "package_versions": _json_safe(package_versions or _package_versions()),
        "cache_digests": _json_safe(cache_digests or {}),
        "backend_log": _json_safe(backend_log or []),
        "elapsed_seconds": float(elapsed_seconds + (time.perf_counter() - started)),
        "bootstrap": {"rng": "numpy.random.PCG64", "seed": BOOTSTRAP_SEED, "num_draws": BOOTSTRAP_DRAWS, "n_prompts_per_draw": expected_n // NUM_CLASSES, "with_replacement": True},
    }
    file_digests: dict[str, str] = {}
    if output_dir is not None:
        file_digests = emit_r08_aggregates(stats, comparison_rows, result_report, output_dir=output_dir)
        result_report["file_sha256"] = file_digests
        # report.json already contains the peer digests; write a run manifest
        # after it so its own exact report digest is preserved.
        if run_manifest_path is None:
            run_manifest_path = pathlib.Path(output_dir) / "run_manifest.json"
        manifest = {
            "schema_version": "ntl_r08_run_manifest_v1",
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
            "registry_sha256": registry_sha,
            "package_versions": result_report["package_versions"],
            "backend_log": result_report["backend_log"],
            "elapsed_seconds": result_report["elapsed_seconds"],
            "file_sha256": file_digests,
        }
        manifest_path = pathlib.Path(run_manifest_path)
        _atomic_json(manifest_path, manifest)
        file_digests["run_manifest.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        result_report["file_sha256"] = dict(file_digests)
    return {"stats": stats, "comparisons": comparison_rows, "report": result_report, "file_sha256": file_digests}


__all__ = [
    "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED", "PROB_FLOOR", "PredictorStats",
    "build_b8_overlay", "canonicalize_probability_matrix", "compare_predictors_bootstrap",
    "compute_predictor_stats", "emit_r08_aggregates", "evaluate_r08_run",
    "fixed_prompt_bootstrap_draws", "registered_predictor_ids",
]
