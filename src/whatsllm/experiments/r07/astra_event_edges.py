"""Astra-1 R07-CT punctuation-conditioned likelihood edge residuals.

This module consumes only the frozen compact event cache. It never loads a
language model or official competition train/holdout files. Fold transforms,
pair heads, predictions, and safe numeric cold-reload parameters are all local
to the outer training fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.astra_event_cache import (
    EVENT_TYPE_NAMES,
    permutation_move_counts,
    permute_event_type_ids,
)
from whatsllm.experiments.r07.common import (
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    load_baseline_7group_oof,
    logpool_probs,
    normalize_probs,
    paired_prompt_cluster_bootstrap,
    scope_metadata,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


SEED = 20261207
BACKBONES: tuple[str, ...] = (
    "qwen3-1.7b-base",
    "qwen3-8b-base",
    "qwen3-14b-base",
    "smollm2-1.7b",
)
EVENT_TYPES: tuple[str, ...] = tuple(EVENT_TYPE_NAMES)
SIGNALS: tuple[str, ...] = ("K", "S", "D", "dH", "dR")
CURVATURE_LOG_SIZES = (math.log(1.7), math.log(8.0), math.log(14.0))
EDGE_REGULARIZATION = 0.05
RESIDUAL_SCALE = 0.35
_TANH_LIMIT = np.nextafter(np.float64(1.0), np.float64(0.0))
DEFAULT_C2_DIR = pathlib.Path("runs/NTL-R07/C/C2_patch_multiprototype_shrinkage")


def _canonical_edges() -> tuple[tuple[str, str], ...]:
    claude = tuple(label for label in LABELS if label.startswith("claude-"))
    openai = tuple(label for label in LABELS if label.startswith("gpt-"))
    glm = ("glm-5.3", "glm-5.3-flash")
    if len(claude) != 5 or len(openai) != 5 or not set(glm).issubset(LABEL_TO_IDX):
        raise ValueError("Canonical labels do not satisfy the frozen Astra-1 edge contract")
    edges = [(left, right) for left in glm for right in claude]
    edges.extend(("kimi-k3", right) for right in (*openai, *claude))
    edges.extend(
        (
            ("gemini-3.8-flash", "gemini-3.7-flash"),
            ("gpt-5.6-sol", "gpt-5.6-luna"),
            ("gpt-5.6-terra", "gpt-5.6-luna"),
            ("claude-opus-4-8", "claude-opus-4-6"),
        )
    )
    if len(edges) != 24 or len(set(edges)) != 24:
        raise AssertionError("Astra-1 requires exactly 24 unique oriented edges")
    return tuple(edges)


ORIENTED_EDGES: tuple[tuple[str, str], ...] = _canonical_edges()


@dataclass(frozen=True)
class ReducedFeatures:
    """Row-aligned raw features and label-free slice metadata."""

    ids: tuple[str, ...]
    X_nuis: np.ndarray
    X_cond: np.ndarray
    X_curv: np.ndarray
    nuisance_names: tuple[str, ...]
    conditional_names: tuple[str, ...]
    curvature_names: tuple[str, ...]
    common_event_count: np.ndarray
    prefix_coverage: np.ndarray
    permutation_moved: int = 0
    permutation_eligible: int = 0

    @property
    def X_full(self) -> np.ndarray:
        return np.concatenate((self.X_nuis, self.X_cond), axis=1)


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.mean):
            raise ValueError("Feature dimension does not match the fitted standardizer")
        filled = np.where(np.isfinite(x), x, self.mean[None, :])
        return (filled - self.mean[None, :]) / self.scale[None, :]


@dataclass(frozen=True)
class PairHead:
    weights: np.ndarray
    center: float
    objective: float
    n_pairs: int

    def predict_centered(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return x @ self.weights - float(self.center)


def curvature_from_log_sizes(
    u_17: Any,
    u_8: Any,
    u_14: Any,
    *,
    log_sizes: Sequence[float] = CURVATURE_LOG_SIZES,
) -> np.ndarray:
    """Return the frozen second divided difference across Qwen 1.7/8/14B."""
    l_17, l_8, l_14 = (float(x) for x in log_sizes)
    if not l_17 < l_8 < l_14:
        raise ValueError("Curvature model sizes must be strictly increasing")
    a, b, c = np.broadcast_arrays(
        np.asarray(u_17, dtype=np.float64),
        np.asarray(u_8, dtype=np.float64),
        np.asarray(u_14, dtype=np.float64),
    )
    return (2.0 / (l_14 - l_17)) * (
        (c - b) / (l_14 - l_8) - (b - a) / (l_8 - l_17)
    )


def slope_14_8(u_8: Any, u_14: Any) -> np.ndarray:
    return (np.asarray(u_14, dtype=np.float64) - np.asarray(u_8, dtype=np.float64)) / (
        CURVATURE_LOG_SIZES[2] - CURVATURE_LOG_SIZES[1]
    )


def conditional_event_signals(
    u_qwen17: Any,
    u_qwen8: Any,
    u_qwen14: Any,
    u_smol17: Any,
    H_qwen14: Any,
    H_smol17: Any,
    logr_qwen14: Any,
    logr_smol17: Any,
) -> dict[str, np.ndarray]:
    """Compute the five registered event signals for already aligned events."""
    return {
        "K": curvature_from_log_sizes(u_qwen17, u_qwen8, u_qwen14),
        "S": slope_14_8(u_qwen8, u_qwen14),
        "D": np.asarray(u_qwen17, dtype=np.float64) - np.asarray(u_smol17, dtype=np.float64),
        "dH": np.asarray(H_qwen14, dtype=np.float64) - np.asarray(H_smol17, dtype=np.float64),
        "dR": np.asarray(logr_qwen14, dtype=np.float64) - np.asarray(logr_smol17, dtype=np.float64),
    }


def _feature_names() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    nuisance = [f"event_count__{name}" for name in EVENT_TYPES]
    nuisance.extend(f"missing_bin__{name}" for name in EVENT_TYPES)
    nuisance.extend(("common_prefix_byte_coverage_ratio", "passage_total_event_count"))
    for backbone in BACKBONES:
        nuisance.extend(
            f"global__{backbone}__{stat}"
            for stat in ("global_u", "global_H_norm", "global_log_rank_norm")
        )
    conditional: list[str] = []
    for signal in SIGNALS:
        for event_type in EVENT_TYPES:
            for stat in ("mean", "median", "p90"):
                conditional.append(f"cond__{signal}__{event_type}__{stat}")
        for event_type in EVENT_TYPES[1:]:
            conditional.append(f"cond__{signal}__{event_type}__mean_minus_ordinary_mean")
    curvature = tuple(name for name in conditional if name.startswith("cond__K__"))
    return tuple(nuisance), tuple(conditional), curvature


NUISANCE_FEATURE_NAMES, CONDITIONAL_FEATURE_NAMES, CURVATURE_FEATURE_NAMES = _feature_names()


def _valid_event_mask(stats_by_backbone: Mapping[str, Mapping[str, np.ndarray]], n_events: int) -> np.ndarray:
    valid = np.ones(n_events, dtype=bool)
    for name in BACKBONES:
        stats = stats_by_backbone[name]
        cov = np.asarray(stats["event_cov_frac"], dtype=np.float64)
        if len(cov) != n_events:
            raise ValueError(f"{name} event coverage length does not match event map")
        valid &= np.isfinite(cov) & (cov > 0.0)
        for key in ("event_u", "event_H", "event_logr"):
            value = np.asarray(stats[key], dtype=np.float64)
            if len(value) != n_events:
                raise ValueError(f"{name} {key} length does not match event map")
            valid &= np.isfinite(value)
    return valid


def reduce_passage_event_features(
    record: Mapping[str, Any],
    stats_by_backbone: Mapping[str, Mapping[str, np.ndarray]],
    *,
    event_type_ids: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Reduce a passage's event arrays to nuisance, full-conditional, and K-only blocks.

    ``event_type_ids`` permits the frozen within-passage falsification control;
    all LM measurements remain attached to their original surface event.
    """
    events = list(record["event_spans"])
    n_events = len(events)
    tags = np.asarray(
        [int(event["event_type_id"]) for event in events]
        if event_type_ids is None
        else event_type_ids,
        dtype=np.int64,
    )
    if tags.shape != (n_events,) or np.any((tags < 0) | (tags >= len(EVENT_TYPES))):
        raise ValueError("Event tags must contain one valid type ID per cached event")
    if set(stats_by_backbone) != set(BACKBONES):
        raise ValueError("All four registered backbone statistics are required")
    valid = _valid_event_mask(stats_by_backbone, n_events)

    signals = conditional_event_signals(
        stats_by_backbone[BACKBONES[0]]["event_u"],
        stats_by_backbone[BACKBONES[1]]["event_u"],
        stats_by_backbone[BACKBONES[2]]["event_u"],
        stats_by_backbone[BACKBONES[3]]["event_u"],
        stats_by_backbone[BACKBONES[2]]["event_H"],
        stats_by_backbone[BACKBONES[3]]["event_H"],
        stats_by_backbone[BACKBONES[2]]["event_logr"],
        stats_by_backbone[BACKBONES[3]]["event_logr"],
    )
    nuisance_names, cond_names, curv_names = _feature_names()
    common_counts = record.get("common_event_counts", record.get("event_counts", {}))
    counts = [float(common_counts.get(name, 0)) for name in EVENT_TYPES]
    missing = [
        float(not np.any(valid & (tags == event_type_id)))
        for event_type_id in range(len(EVENT_TYPES))
    ]
    common_total = float(sum(counts))
    nuisance_values = counts + missing + [
        float(record.get("common_byte_coverage_ratio", 0.0)),
        common_total,
    ]
    for backbone in BACKBONES:
        global_values = np.asarray(stats_by_backbone[backbone]["global_stats"], dtype=np.float64).reshape(-1)
        if global_values.shape != (3,):
            raise ValueError(f"{backbone} global_stats must have exactly three values per passage")
        nuisance_values.extend(global_values.tolist())

    cond_values: list[float] = []
    curvature_values: list[float] = []
    signal_means: dict[str, list[float]] = {}
    for signal in SIGNALS:
        means: list[float] = []
        for event_type_id in range(len(EVENT_TYPES)):
            selected = np.asarray(signals[signal], dtype=np.float64)[valid & (tags == event_type_id)]
            if selected.size:
                mean = float(np.mean(selected, dtype=np.float64))
                median = float(np.median(selected))
                p90 = float(np.quantile(selected, 0.90))
            else:
                mean = median = p90 = float("nan")
            means.append(mean)
            cond_values.extend((mean, median, p90))
            if signal == "K":
                curvature_values.extend((mean, median, p90))
        signal_means[signal] = means
        ordinary_mean = means[0]
        for event_type_id in range(1, len(EVENT_TYPES)):
            value = means[event_type_id] - ordinary_mean
            cond_values.append(float(value))
            if signal == "K":
                curvature_values.append(float(value))

    if len(nuisance_values) != len(nuisance_names):
        raise AssertionError("Nuisance feature schema length drift")
    if len(cond_values) != len(cond_names) or len(curvature_values) != len(curv_names):
        raise AssertionError("Conditional feature schema length drift")
    return (
        np.asarray(nuisance_values, dtype=np.float64),
        np.asarray(cond_values, dtype=np.float64),
        np.asarray(curvature_values, dtype=np.float64),
        nuisance_names,
        cond_names,
        curv_names,
    )


def _check_sha(path: pathlib.Path, expected: Any, description: str) -> str:
    if not path.is_file():
        raise ValueError(f"Missing {description}: {path}")
    actual = sha256_file(path)
    if not isinstance(expected, str) or actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {description}: {actual} != {expected}")
    return actual


def _load_numeric_backbone(path: pathlib.Path, backbone: str, event_map_sha: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest_path = path.with_name("backbone_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "r07_astra_backbone_cache_v1":
        raise ValueError(f"Unexpected backbone manifest schema for {backbone}")
    _check_sha(path, manifest.get("file_sha256"), f"{backbone} events.npz")
    if manifest.get("backbone") != backbone:
        raise ValueError(f"Backbone manifest mismatch: expected {backbone}")
    if manifest.get("event_map_sha256") != event_map_sha:
        raise ValueError(f"{backbone} was extracted from a different event map")
    if not manifest.get("repeat_parity_pass", False):
        raise ValueError(f"{backbone} cache repeat-parity gate did not pass")
    required = {"event_u", "event_H", "event_logr", "event_cov_frac", "global_stats", "event_offsets"}
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != required:
            raise ValueError(f"{backbone} cache arrays do not match the frozen six-array schema")
        arrays = {key: np.asarray(saved[key]).copy() for key in sorted(required)}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError(f"Object/pickle array found in {backbone} cache")
    expected_dtypes = {
        "event_u": "float32", "event_H": "float32", "event_logr": "float32",
        "event_cov_frac": "float32", "global_stats": "float32", "event_offsets": "int64",
    }
    for key, value in arrays.items():
        if manifest.get("array_shapes", {}).get(key) != list(value.shape):
            raise ValueError(f"{backbone} manifest shape mismatch for {key}")
        if str(value.dtype) != expected_dtypes[key] or manifest.get("array_dtypes", {}).get(key) != str(value.dtype):
            raise ValueError(f"{backbone} manifest dtype mismatch for {key}")
    n_events = len(arrays["event_u"])
    if any(len(arrays[key]) != n_events for key in ("event_H", "event_logr", "event_cov_frac")):
        raise ValueError(f"{backbone} event measurement lengths disagree")
    if arrays["global_stats"].ndim != 2 or arrays["global_stats"].shape[1] != 3:
        raise ValueError(f"{backbone} global_stats schema mismatch")
    offsets = arrays["event_offsets"]
    if offsets.ndim != 1 or len(offsets) != len(arrays["global_stats"]) + 1:
        raise ValueError(f"{backbone} event_offsets schema mismatch")
    if len(offsets) == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != n_events:
        raise ValueError(f"{backbone} event_offsets do not bracket all events")
    if np.any(np.diff(offsets.astype(np.int64)) < 0):
        raise ValueError(f"{backbone} event_offsets are not monotone")
    return arrays, manifest


def load_and_reduce_event_cache(cache_dir: pathlib.Path) -> tuple[ReducedFeatures, dict[str, Any]]:
    """Load the exact Astra event-cache schema, verify digests, and reduce by ID."""
    cache_dir = pathlib.Path(cache_dir)
    event_path = cache_dir / "event_map.json"
    event_manifest_path = cache_dir / "event_map_manifest.json"
    gate_path = cache_dir / "pilot_gate_report.json"
    event_manifest = json.loads(event_manifest_path.read_text(encoding="utf-8"))
    if event_manifest.get("schema") != "r07_astra_event_map_manifest_v1":
        raise ValueError("Unexpected event-map manifest schema")
    event_map_sha = _check_sha(event_path, event_manifest.get("event_map_sha256"), "event_map.json")
    event_map = json.loads(event_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if event_map.get("schema") != "r07_astra_event_map_v1":
        raise ValueError("Unexpected event-map schema")
    if tuple(event_map.get("event_type_names", ())) != EVENT_TYPES:
        raise ValueError("Event-map type order does not match the frozen event cache")
    if gate.get("gate_pass") is not True:
        raise ValueError("P1 pilot gate must have gate_pass == True")
    if event_map.get("pilot_gate_pass") is not True or event_manifest.get("pilot_gate_pass") is not True:
        raise ValueError("Event map and manifest must also record a passed pilot gate")
    if event_manifest.get("row_count") != len(event_map.get("rows", [])):
        raise ValueError("Event-map manifest row count mismatch")
    if gate.get("schema") != "r07_astra_p1_pilot_gate_v1":
        raise ValueError("Unexpected pilot-gate schema")
    if int(gate.get("seed", -1)) != int(event_map.get("seed", -2)):
        raise ValueError("Pilot gate and event map use different frozen seeds")
    rule = gate.get("permutation_rule", {})
    if (
        rule.get("algorithm") != "within_passage_best_cyclic_rotation_v1"
        or rule.get("movement_gate_pass") is not True
        or rule.get("position_merge_width") not in (1, 2, 4)
    ):
        raise ValueError("Pilot report has no passing frozen within-passage permutation rule")
    expected_gate_sha = event_manifest.get("pilot_gate_report_sha256")
    if expected_gate_sha is not None:
        _check_sha(gate_path, expected_gate_sha, "pilot_gate_report.json")

    records = list(event_map.get("rows", []))
    ids = [str(record["id"]) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Event map contains duplicate passage IDs")
    by_backbone: dict[str, dict[str, np.ndarray]] = {}
    backbone_manifests: dict[str, dict[str, Any]] = {}
    for backbone in BACKBONES:
        arrays, manifest = _load_numeric_backbone(cache_dir / backbone / "events.npz", backbone, event_map_sha)
        if len(arrays["global_stats"]) != len(records):
            raise ValueError(f"{backbone} row count does not match event map")
        if len(arrays["event_offsets"]) != len(records) + 1:
            raise ValueError(f"{backbone} offsets do not map one row per event-map ID")
        by_backbone[backbone] = arrays
        backbone_manifests[backbone] = manifest

    nuisance_rows: list[np.ndarray] = []
    conditional_rows: list[np.ndarray] = []
    curvature_rows: list[np.ndarray] = []
    moved = eligible = 0
    width = int(rule["position_merge_width"])
    perm_seed = int(rule.get("seed", SEED))
    for row_index, record in enumerate(records):
        per_backbone: dict[str, dict[str, np.ndarray]] = {}
        n_events = len(record["event_spans"])
        for backbone in BACKBONES:
            arrays = by_backbone[backbone]
            offsets = arrays["event_offsets"].astype(np.int64, copy=False)
            start, end = int(offsets[row_index]), int(offsets[row_index + 1])
            if end - start != n_events:
                raise ValueError(f"{backbone} row/event alignment drift for ID {record['id']}")
            per_backbone[backbone] = {
                key: arrays[key][start:end]
                for key in ("event_u", "event_H", "event_logr", "event_cov_frac")
            }
            per_backbone[backbone]["global_stats"] = arrays["global_stats"][row_index]
        nuisance, conditional, curvature, _, _, _ = reduce_passage_event_features(record, per_backbone)
        nuisance_rows.append(nuisance)
        conditional_rows.append(conditional)
        curvature_rows.append(curvature)
        row_moved, row_eligible = permutation_move_counts(
            record, position_merge_width=width, seed=perm_seed
        )
        moved += int(row_moved)
        eligible += int(row_eligible)

    nuisance_names, cond_names, curv_names = _feature_names()
    result = ReducedFeatures(
        ids=tuple(ids),
        X_nuis=np.vstack(nuisance_rows),
        X_cond=np.vstack(conditional_rows),
        X_curv=np.vstack(curvature_rows),
        nuisance_names=nuisance_names,
        conditional_names=cond_names,
        curvature_names=curv_names,
        common_event_count=np.asarray(
            [sum(int(v) for v in row.get("common_event_counts", {}).values()) for row in records],
            dtype=np.int64,
        ),
        prefix_coverage=np.asarray(
            [float(row.get("common_byte_coverage_ratio", 0.0)) for row in records], dtype=np.float64
        ),
        permutation_moved=moved,
        permutation_eligible=eligible,
    )
    audit = {
        "event_map_sha256": event_map_sha,
        "event_map_manifest_sha256": sha256_file(event_manifest_path),
        "pilot_gate_report_sha256": sha256_file(gate_path),
        "event_map_row_count": len(records),
        "event_map_id_count": len(set(ids)),
        "backbone_cache_manifests": {
            name: {
                "file_sha256": backbone_manifests[name]["file_sha256"],
                "event_map_sha256": backbone_manifests[name]["event_map_sha256"],
                "row_count": backbone_manifests[name].get("row_count"),
            }
            for name in BACKBONES
        },
        "permutation_rule": rule,
        "permutation_labels_moved": moved,
        "permutation_eligible_punctuation_labels": eligible,
        "permutation_movement_fraction": moved / eligible if eligible else 0.0,
    }
    return result, audit


def permuted_event_type_ids(record: Mapping[str, Any], rule: Mapping[str, Any]) -> np.ndarray:
    """Apply the frozen pilot rule without moving any passage or LM measurement."""
    if rule.get("algorithm") != "within_passage_best_cyclic_rotation_v1":
        raise ValueError("Unsupported frozen event permutation algorithm")
    labels = permute_event_type_ids(
        record,
        position_merge_width=int(rule["position_merge_width"]),
        seed=int(rule.get("seed", SEED)),
    )
    return np.asarray(labels, dtype=np.int64)


def fit_standardizer(training_values: np.ndarray) -> Standardizer:
    """Fit imputation means and population standard deviations on outer-train only."""
    x = np.asarray(training_values, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Training feature matrix must be nonempty and two-dimensional")
    means = np.zeros(x.shape[1], dtype=np.float64)
    for col in range(x.shape[1]):
        finite = x[:, col][np.isfinite(x[:, col])]
        means[col] = float(np.mean(finite, dtype=np.float64)) if len(finite) else 0.0
    imputed = np.where(np.isfinite(x), x, means[None, :])
    scales = np.std(imputed, axis=0, ddof=0, dtype=np.float64)
    scales[~np.isfinite(scales) | (scales < 1e-12)] = 1.0
    return Standardizer(means, scales)


def _sigmoid_negative(margins: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, np.asarray(margins, dtype=np.float64)))


def pairwise_objective_and_gradient(
    weights: np.ndarray,
    pair_differences: np.ndarray,
    pair_weights: np.ndarray,
    *,
    regularization: float = EDGE_REGULARIZATION,
) -> tuple[float, np.ndarray]:
    """Exact pair-balanced softplus objective and analytic L-BFGS gradient."""
    w = np.asarray(weights, dtype=np.float64)
    differences = np.asarray(pair_differences, dtype=np.float64)
    source_weights = np.asarray(pair_weights, dtype=np.float64)
    if differences.ndim != 2 or source_weights.shape != (len(differences),):
        raise ValueError("Pair differences and weights have incompatible shapes")
    if w.shape != (differences.shape[1],):
        raise ValueError("Head weights do not match feature dimension")
    if not np.isfinite(differences).all() or not np.isfinite(source_weights).all() or np.any(source_weights < 0):
        raise ValueError("Pair objective requires finite features and nonnegative weights")
    margins = differences @ w
    loss = float(np.dot(source_weights, np.logaddexp(0.0, -margins)) + 0.5 * regularization * np.dot(w, w))
    gradient = -(differences.T @ (source_weights * _sigmoid_negative(margins))) + regularization * w
    return loss, np.asarray(gradient, dtype=np.float64)


def center_pair_head(
    weights: np.ndarray,
    X_a: np.ndarray,
    X_b: np.ndarray,
    pair_weights: np.ndarray,
) -> float:
    """Source-weighted mean midpoint of the two oriented training passage scores."""
    w = np.asarray(weights, dtype=np.float64)
    xa, xb = np.asarray(X_a, dtype=np.float64), np.asarray(X_b, dtype=np.float64)
    sample_weights = np.asarray(pair_weights, dtype=np.float64)
    if xa.ndim != 2 or xb.shape != xa.shape or sample_weights.shape != (len(xa),):
        raise ValueError("Paired head centering inputs have incompatible shapes")
    total = float(sample_weights.sum(dtype=np.float64))
    if total <= 0.0:
        raise ValueError("Pair centering weights must have positive mass")
    midpoint = 0.5 * ((xa @ w) + (xb @ w))
    return float(np.dot(sample_weights, midpoint) / total)


def fit_pair_head(
    X_a: np.ndarray,
    X_b: np.ndarray,
    pair_weights: np.ndarray,
    *,
    regularization: float = EDGE_REGULARIZATION,
    max_iter: int = 500,
) -> PairHead:
    """Fit one oriented edge head with SciPy L-BFGS and center it on train pairs."""
    xa, xb = np.asarray(X_a, dtype=np.float64), np.asarray(X_b, dtype=np.float64)
    source_weights = np.asarray(pair_weights, dtype=np.float64)
    if xa.ndim != 2 or xb.shape != xa.shape or len(xa) == 0:
        raise ValueError("A pair head needs nonempty, identically shaped paired feature matrices")
    if source_weights.shape != (len(xa),) or np.any(source_weights < 0):
        raise ValueError("Invalid source-balanced pair weights")
    total = float(source_weights.sum(dtype=np.float64))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Source-balanced pair weights must have positive finite mass")
    source_weights = source_weights / total
    differences = xa - xb
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise RuntimeError("SciPy is required for the registered L-BFGS edge heads") from exc

    result = minimize(
        lambda w: pairwise_objective_and_gradient(
            w, differences, source_weights, regularization=regularization
        ),
        np.zeros(xa.shape[1], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8, "maxls": 40},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    objective, _ = pairwise_objective_and_gradient(
        weights, differences, source_weights, regularization=regularization
    )
    if not np.isfinite(weights).all() or not np.isfinite(objective):
        raise FloatingPointError("L-BFGS returned a non-finite edge head")
    if not result.success:
        raise RuntimeError(f"L-BFGS failed to converge: {result.message}")
    center = center_pair_head(weights, xa, xb, source_weights)
    return PairHead(weights=weights, center=center, objective=objective, n_pairs=len(xa))


def pair_weights_for_sources(source_groups: Sequence[str]) -> np.ndarray:
    """Use the shared D2 helper to assign one exact 2:1 official:external mass."""
    sources = np.asarray([str(x) for x in source_groups], dtype=object)
    if sources.ndim != 1 or not len(sources):
        raise ValueError("An edge needs at least one paired training prompt")
    if not set(sources.tolist()).issubset({"official", "p1", "p2"}):
        raise ValueError("Unknown edge pair source group")
    # A single canonical label makes common.compute_d2_class_weights operate on
    # the edge's complete pair set; normalization changes its mean-one scale to
    # the required sum-one objective mass without changing the 2:1 ratio.
    raw = compute_d2_class_weights([LABELS[0]] * len(sources), sources)
    weights = np.asarray(raw, dtype=np.float64)
    weights /= weights.sum(dtype=np.float64)
    official_mass = float(weights[sources == "official"].sum())
    external_mass = float(weights[sources != "official"].sum())
    if np.any(sources == "official") and np.any(sources != "official"):
        if not np.isclose(official_mass / external_mass, 2.0, atol=1e-12, rtol=0.0):
            raise AssertionError("D2 helper failed exact 2:1 official:external edge mass")
    return weights


def collect_edge_pair_tables(training: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """Collect only prompts where both oriented edge classes are observed."""
    required = {"id", "model", "source_group"}
    if not required.issubset(training.columns):
        raise ValueError(f"Training table is missing columns: {sorted(required - set(training.columns))}")
    frame = training.copy()
    if "prompt_key" not in frame:
        if "prompt_id" not in frame:
            raise ValueError("Training table needs prompt_key or prompt_id for grouped pair fitting")
        frame["prompt_key"] = frame["source_group"].astype(str) + "::" + frame["prompt_id"].astype(str)
    frame["id"] = frame["id"].astype(str)
    frame["model"] = frame["model"].astype(str)
    frame["source_group"] = frame["source_group"].astype(str)
    if frame["id"].duplicated().any():
        raise ValueError("Training table has duplicate passage IDs")
    tables: dict[tuple[str, str], pd.DataFrame] = {}
    for edge in ORIENTED_EDGES:
        records: list[dict[str, str]] = []
        for prompt_key, group in frame.groupby(frame["prompt_key"].astype(str), sort=True):
            by_class = group.set_index("model", drop=False)
            if by_class.index.duplicated().any():
                raise ValueError(f"Duplicate class rows within training prompt {prompt_key}")
            if edge[0] in by_class.index and edge[1] in by_class.index:
                row_a, row_b = by_class.loc[edge[0]], by_class.loc[edge[1]]
                if str(row_a["source_group"]) != str(row_b["source_group"]):
                    raise ValueError("Pair members from one prompt disagree on source group")
                records.append(
                    {
                        "prompt_key": str(prompt_key),
                        "id_a": str(row_a["id"]),
                        "id_b": str(row_b["id"]),
                        "source_group": str(row_a["source_group"]),
                    }
                )
        tables[edge] = pd.DataFrame.from_records(
            records, columns=("prompt_key", "id_a", "id_b", "source_group")
        )
    return tables


def audit_absent_p2_pair_protection(
    training: pd.DataFrame,
    pair_tables: Mapping[tuple[str, str], pd.DataFrame] | None = None,
) -> dict[str, int]:
    """Assert P2 creates no direct Kimi/OpenAI or OpenAI sibling pair examples."""
    tables = dict(pair_tables or collect_edge_pair_tables(training))
    protected = [
        edge
        for edge in ORIENTED_EDGES
        if (edge[0] == "kimi-k3" and edge[1].startswith("gpt-"))
        or edge in (("gpt-5.6-sol", "gpt-5.6-luna"), ("gpt-5.6-terra", "gpt-5.6-luna"))
    ]
    if len(protected) != 7:
        raise AssertionError("Expected five Kimi-OpenAI and two OpenAI sibling protection edges")
    result: dict[str, int] = {}
    for edge in protected:
        frame = tables[edge]
        count = int(np.sum(frame["source_group"].astype(str).to_numpy() == "p2")) if len(frame) else 0
        result[f"{edge[0]}__{edge[1]}"] = count
        if count != 0:
            raise AssertionError(f"P2 supplied an absent-class pair for {edge}: {count}")
    return result


def aggregate_incident_edge_residuals(
    edge_values: np.ndarray,
    edges: Sequence[tuple[str | int, str | int]] = ORIENTED_EDGES,
    *,
    n_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Aggregate signed edge residuals: + at a, - at b, mean over incidence."""
    values = np.asarray(edge_values, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] != len(edges):
        raise ValueError("Last edge-values dimension must match the oriented edge list")
    output = np.zeros((*values.shape[:-1], n_classes), dtype=np.float64)
    degree = np.zeros(n_classes, dtype=np.int64)
    for index, (left, right) in enumerate(edges):
        a = LABEL_TO_IDX[left] if isinstance(left, str) else int(left)
        b = LABEL_TO_IDX[right] if isinstance(right, str) else int(right)
        if not (0 <= a < n_classes and 0 <= b < n_classes) or a == b:
            raise ValueError(f"Invalid oriented class edge {(left, right)}")
        output[..., a] += values[..., index]
        output[..., b] -= values[..., index]
        degree[a] += 1
        degree[b] += 1
    nonzero = degree > 0
    output[..., nonzero] /= degree[nonzero]
    return output


def _bounded_tanh(values: np.ndarray) -> np.ndarray:
    return np.clip(np.tanh(np.asarray(values, dtype=np.float64)), -_TANH_LIMIT, _TANH_LIMIT)


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Softmax logits must be a two-dimensional matrix")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


_PARAMETER_KEYS = (
    "nuis_mean", "nuis_scale", "full_mean", "full_scale", "perm_nuis_mean", "perm_nuis_scale",
    "perm_full_mean", "perm_full_scale", "curv_mean", "curv_scale", "nuis_w", "nuis_c",
    "full_w", "full_c", "perm_nuis_w", "perm_nuis_c", "perm_full_w", "perm_full_c",
    "curv_w", "curv_c",
)


def save_fold_parameters(path: pathlib.Path, parameters: Mapping[str, np.ndarray]) -> str:
    """Persist fold parameters in numeric NPZ form and return their SHA-256."""
    path = pathlib.Path(path)
    if set(parameters) != set(_PARAMETER_KEYS):
        raise ValueError("Fold parameter bundle does not match its frozen numeric schema")
    arrays = {key: np.asarray(parameters[key]) for key in _PARAMETER_KEYS}
    if any(value.dtype.hasobject or not np.issubdtype(value.dtype, np.number) for value in arrays.values()):
        raise ValueError("Fold parameter NPZ may contain numeric arrays only")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Fold parameters must be finite")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return sha256_file(path)


def load_fold_parameters(path: pathlib.Path) -> dict[str, np.ndarray]:
    """Cold-load a numeric fold bundle with pickle explicitly disabled."""
    with np.load(pathlib.Path(path), allow_pickle=False) as saved:
        if set(saved.files) != set(_PARAMETER_KEYS):
            raise ValueError("Cold-reloaded fold parameter keys do not match the frozen schema")
        result = {key: np.asarray(saved[key]).copy() for key in _PARAMETER_KEYS}
    if any(value.dtype.hasobject or not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Cold-reloaded fold parameters are invalid")
    return result


def _score_edges(values: np.ndarray, mean: np.ndarray, scale: np.ndarray, weights: np.ndarray, centers: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    z = Standardizer(mean, scale).transform(x)
    return z @ np.asarray(weights, dtype=np.float64).T - np.asarray(centers, dtype=np.float64)[None, :]


def residuals_from_parameters(
    feature_views: Mapping[str, np.ndarray], parameters: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Produce bounded residuals for full, permuted, curvature, and nuisance arms."""
    nuis = _score_edges(
        feature_views["nuis"], parameters["nuis_mean"], parameters["nuis_scale"],
        parameters["nuis_w"], parameters["nuis_c"],
    )
    full = _score_edges(
        feature_views["full"], parameters["full_mean"], parameters["full_scale"],
        parameters["full_w"], parameters["full_c"],
    )
    perm_nuis = _score_edges(
        feature_views["perm_nuis"], parameters["perm_nuis_mean"], parameters["perm_nuis_scale"],
        parameters["perm_nuis_w"], parameters["perm_nuis_c"],
    )
    perm_full = _score_edges(
        feature_views["perm_full"], parameters["perm_full_mean"], parameters["perm_full_scale"],
        parameters["perm_full_w"], parameters["perm_full_c"],
    )
    curv = _score_edges(
        feature_views["curv"], parameters["curv_mean"], parameters["curv_scale"],
        parameters["curv_w"], parameters["curv_c"],
    )
    return {
        "full": aggregate_incident_edge_residuals(_bounded_tanh((full - nuis) / 2.0)),
        "permuted": aggregate_incident_edge_residuals(_bounded_tanh((perm_full - perm_nuis) / 2.0)),
        "curvature_only": aggregate_incident_edge_residuals(_bounded_tanh((curv - nuis) / 2.0)),
        # The global-only arm reports its centered nuisance edge evidence alone.
        "global_nuis": aggregate_incident_edge_residuals(_bounded_tanh(nuis / 2.0)),
    }


def predict_single_passage_probabilities(
    feature_views: Mapping[str, np.ndarray],
    parameters: Mapping[str, np.ndarray],
    B8: np.ndarray,
    seven_group: np.ndarray,
) -> dict[str, np.ndarray]:
    """Cold-reload-safe one-passage inference for the seven registered outputs."""
    residuals = residuals_from_parameters(feature_views, parameters)
    b8 = normalize_probs(np.asarray(B8, dtype=np.float64).reshape(1, -1))
    p7 = normalize_probs(np.asarray(seven_group, dtype=np.float64).reshape(1, -1))
    output = {
        "CT_primary_on_B8": softmax_logits(np.log(b8) + RESIDUAL_SCALE * residuals["full"]),
        "CT_primary_on_7g": softmax_logits(np.log(p7) + RESIDUAL_SCALE * residuals["full"]),
        "CT_standalone_R": softmax_logits(residuals["full"]),
        "CT_ctrl_permuted_on_B8": softmax_logits(np.log(b8) + RESIDUAL_SCALE * residuals["permuted"]),
        "CT_ctrl_permuted_on_7g": softmax_logits(np.log(p7) + RESIDUAL_SCALE * residuals["permuted"]),
        "CT_ablation_curvature_only_on_B8": softmax_logits(
            np.log(b8) + RESIDUAL_SCALE * residuals["curvature_only"]
        ),
        "CT_ablation_global_nuis_on_B8": softmax_logits(
            np.log(b8) + RESIDUAL_SCALE * residuals["global_nuis"]
        ),
    }
    return {name: normalize_probs(value) for name, value in output.items()}


def _pair_arrays(
    table: pd.DataFrame,
    feature_ids: Mapping[str, int],
    feature_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if table.empty:
        raise ValueError("No co-observed training prompts for a required edge")
    try:
        a_idx = np.asarray([feature_ids[str(value)] for value in table["id_a"]], dtype=np.int64)
        b_idx = np.asarray([feature_ids[str(value)] for value in table["id_b"]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Training pair ID is missing from the event cache: {exc}") from exc
    X_a, X_b = feature_matrix[a_idx], feature_matrix[b_idx]
    return X_a, X_b, pair_weights_for_sources(table["source_group"].astype(str).tolist())


def _fit_view_heads(
    training: pd.DataFrame,
    feature_ids: Mapping[str, int],
    feature_matrix: np.ndarray,
    tables: Mapping[tuple[str, str], pd.DataFrame] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tables = dict(tables or collect_edge_pair_tables(training))
    audit_absent_p2_pair_protection(training, tables)
    weights: list[np.ndarray] = []
    centers: list[float] = []
    pair_counts: list[int] = []
    for edge in ORIENTED_EDGES:
        table = tables[edge]
        xa, xb, pair_weight = _pair_arrays(table, feature_ids, feature_matrix)
        head = fit_pair_head(xa, xb, pair_weight)
        weights.append(head.weights)
        centers.append(head.center)
        pair_counts.append(len(table))
    return np.vstack(weights), np.asarray(centers, dtype=np.float64), np.asarray(pair_counts, dtype=np.int64)


def _fit_view_preprocessor(
    train_values: np.ndarray,
    all_values: np.ndarray,
) -> tuple[Standardizer, np.ndarray, np.ndarray]:
    scaler = fit_standardizer(train_values)
    return scaler, scaler.transform(train_values), scaler.transform(all_values)


def _fold_parameter_fit(
    training: pd.DataFrame,
    all_feature_ids: Mapping[str, int],
    reduced: ReducedFeatures,
    permuted: ReducedFeatures,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    train_ids = training["id"].astype(str).tolist()
    train_idx = np.asarray([all_feature_ids[row_id] for row_id in train_ids], dtype=np.int64)
    raw_views = {
        "nuis": reduced.X_nuis,
        "full": reduced.X_full,
        "perm_nuis": permuted.X_nuis,
        "perm_full": permuted.X_full,
        "curv": np.concatenate((reduced.X_nuis, reduced.X_curv), axis=1),
    }
    all_views: dict[str, np.ndarray] = {}
    scalers: dict[str, Standardizer] = {}
    for view, matrix in raw_views.items():
        scaler, _, all_z = _fit_view_preprocessor(matrix[train_idx], matrix)
        scalers[view] = scaler
        all_views[view] = all_z

    tables = collect_edge_pair_tables(training)
    audit_absent_p2_pair_protection(training, tables)
    nuisance_w, nuisance_c, nuisance_counts = _fit_view_heads(training, all_feature_ids, all_views["nuis"], tables)
    full_w, full_c, full_counts = _fit_view_heads(training, all_feature_ids, all_views["full"], tables)
    perm_nuis_w, perm_nuis_c, perm_nuis_counts = _fit_view_heads(training, all_feature_ids, all_views["perm_nuis"], tables)
    perm_full_w, perm_full_c, perm_full_counts = _fit_view_heads(training, all_feature_ids, all_views["perm_full"], tables)
    curv_w, curv_c, curv_counts = _fit_view_heads(training, all_feature_ids, all_views["curv"], tables)
    if not (
        np.array_equal(nuisance_counts, full_counts)
        and np.array_equal(nuisance_counts, perm_nuis_counts)
        and np.array_equal(nuisance_counts, perm_full_counts)
        and np.array_equal(nuisance_counts, curv_counts)
    ):
        raise AssertionError("Feature-view edge pair coverage changed between arms")

    params = {
        "nuis_mean": scalers["nuis"].mean, "nuis_scale": scalers["nuis"].scale,
        "full_mean": scalers["full"].mean, "full_scale": scalers["full"].scale,
        "perm_nuis_mean": scalers["perm_nuis"].mean, "perm_nuis_scale": scalers["perm_nuis"].scale,
        "perm_full_mean": scalers["perm_full"].mean, "perm_full_scale": scalers["perm_full"].scale,
        "curv_mean": scalers["curv"].mean, "curv_scale": scalers["curv"].scale,
        "nuis_w": nuisance_w, "nuis_c": nuisance_c,
        "full_w": full_w, "full_c": full_c,
        "perm_nuis_w": perm_nuis_w, "perm_nuis_c": perm_nuis_c,
        "perm_full_w": perm_full_w, "perm_full_c": perm_full_c,
        "curv_w": curv_w, "curv_c": curv_c,
    }
    pair_audit = {
        "edge_count": len(ORIENTED_EDGES),
        "n_pairs_by_edge": {f"{a}__{b}": int(count) for (a, b), count in zip(ORIENTED_EDGES, nuisance_counts)},
        "p2_pairs_by_edge": {
            f"{a}__{b}": int(np.sum(tables[(a, b)]["source_group"] == "p2"))
            for a, b in ORIENTED_EDGES
        },
        "source_weight_mass_by_edge": {},
        "absent_p2_protected_edges": audit_absent_p2_pair_protection(training, tables),
    }
    for edge in ORIENTED_EDGES:
        frame = tables[edge]
        sources = frame["source_group"].astype(str).to_numpy()
        pair_weight = pair_weights_for_sources(sources.tolist())
        pair_audit["source_weight_mass_by_edge"][f"{edge[0]}__{edge[1]}"] = {
            "official": float(pair_weight[sources == "official"].sum()),
            "p1": float(pair_weight[sources == "p1"].sum()),
            "p2": float(pair_weight[sources == "p2"].sum()),
            "external": float(pair_weight[sources != "official"].sum()),
        }
    return params, pair_audit, all_views


def _slice_summary(dev: pd.DataFrame, probs: np.ndarray) -> dict[str, Any]:
    metrics = evaluate_oof_probabilities(dev, probs, name="slice")
    return {
        "n": int(len(dev)),
        "balanced_accuracy_18": metrics["balanced_accuracy_18"],
        "macro_f1": metrics["macro_f1"],
        "multi_class_log_loss": metrics["multi_class_log_loss"],
    }


def _stratified_slices(
    dev: pd.DataFrame,
    metadata: ReducedFeatures,
    probabilities: Mapping[str, np.ndarray],
    id_to_feature: Mapping[str, int],
) -> dict[str, Any]:
    index = np.asarray([id_to_feature[str(row_id)] for row_id in dev["id"]], dtype=np.int64)
    counts = metadata.common_event_count[index]
    coverage = metadata.prefix_coverage[index]
    event_masks = {
        "0-4": counts < 5,
        "5-9": (counts >= 5) & (counts < 10),
        "10-19": (counts >= 10) & (counts < 20),
        "20+": counts >= 20,
    }
    coverage_masks = {
        "<0.50": coverage < 0.50,
        "0.50-0.75": (coverage >= 0.50) & (coverage < 0.75),
        "0.75-0.95": (coverage >= 0.75) & (coverage < 0.95),
        "0.95-1.00": coverage >= 0.95,
    }
    result: dict[str, Any] = {"event_count": {}, "prefix_coverage": {}}
    for label, mask in event_masks.items():
        result["event_count"][label] = {
            name: _slice_summary(dev.iloc[np.flatnonzero(mask)].reset_index(drop=True), probs[mask])
            for name, probs in probabilities.items()
            if mask.any()
        }
    for label, mask in coverage_masks.items():
        result["prefix_coverage"][label] = {
            name: _slice_summary(dev.iloc[np.flatnonzero(mask)].reset_index(drop=True), probs[mask])
            for name, probs in probabilities.items()
            if mask.any()
        }
    return result


def _directed_confusion_counts(dev: pd.DataFrame, probs: np.ndarray) -> dict[str, int]:
    truth = dev["model"].astype(str).to_numpy()
    predictions = np.asarray(LABELS, dtype=object)[normalize_probs(probs).argmax(axis=1)]
    is_claude = np.asarray([value.startswith("claude-") for value in predictions])
    is_glm = np.asarray([value.startswith("glm-") for value in predictions])
    is_openai = np.asarray([value.startswith("gpt-") for value in predictions])
    true_glm = np.asarray([value.startswith("glm-") for value in truth])
    true_claude = np.asarray([value.startswith("claude-") for value in truth])
    true_kimi = truth == "kimi-k3"
    return {
        "glm_to_claude": int(np.sum(true_glm & is_claude)),
        "claude_to_glm": int(np.sum(true_claude & is_glm)),
        "kimi_to_openai": int(np.sum(true_kimi & is_openai)),
        "kimi_to_claude": int(np.sum(true_kimi & is_claude)),
    }


def _non_glm_kimi_net_hits(dev: pd.DataFrame, candidate: np.ndarray, reference: np.ndarray) -> int:
    true = dev["model"].astype(str).to_numpy()
    mask = np.asarray([not (label.startswith("glm-") or label == "kimi-k3") for label in true])
    y = np.asarray([LABEL_TO_IDX[label] for label in true], dtype=np.int64)
    pred_c = normalize_probs(candidate).argmax(axis=1)
    pred_r = normalize_probs(reference).argmax(axis=1)
    return int(np.sum((pred_c == y) & mask) - np.sum((pred_r == y) & mask))


def _artifact_hashes(paths: Sequence[pathlib.Path], base: pathlib.Path) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(base)) if path.is_relative_to(base) else str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]


def _assert_remote_fit_context(root: pathlib.Path) -> None:
    """Fail closed if the real five-fold CPU fit is launched outside the L40 workspace."""
    if sys.platform == "darwin":
        raise RuntimeError("Real R07-CT five-fold fitting is prohibited on the local Mac")
    allowed_root = pathlib.Path.home() / "文档" / "WLLM"
    try:
        pathlib.Path(root).resolve().relative_to(allowed_root.resolve())
    except ValueError as exc:
        raise RuntimeError("Real R07-CT fitting must run inside ~/文档/WLLM/") from exc


def _verify_admitted_provenance(
    root: pathlib.Path,
    datasets: Mapping[str, pd.DataFrame],
    event_map: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify admitted P1/P2 artifacts and row-local text digests only."""
    manifest_path = root / "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
        raise ValueError("P1/P2 admission manifest is not admitted for local research")
    if manifest.get("no_submission_authorized") is not True:
        raise ValueError("P1/P2 admission manifest has an unexpected submission scope")
    artifacts = {str(item.get("name")): item for item in manifest.get("artifacts", [])}
    source_specs = {
        "p1": ("P1", "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"),
        "p2": ("P2", "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet"),
    }
    source_info: dict[str, Any] = {}
    id_owner: dict[str, str] = {}
    text_hashes: dict[str, set[str]] = {}
    text_hash_by_id: dict[str, str] = {}
    for source, (artifact_name, relative_path) in source_specs.items():
        item = artifacts.get(artifact_name)
        if item is None or item.get("path", item.get("source_path")) != relative_path:
            raise ValueError(f"Admission manifest path mismatch for {artifact_name}")
        artifact_path = root / relative_path
        expected_digest = item.get("sha256", item.get("source_sha256"))
        actual_digest = _check_sha(artifact_path, expected_digest, f"admitted {artifact_name} parquet")
        frame = datasets[source]
        expected_rows = int(item.get("admitted_rows", item.get("source_rows", -1)))
        if len(frame) != expected_rows:
            raise ValueError(f"Curated {artifact_name} row count differs from the admission manifest")
        ids = frame["id"].astype(str).tolist()
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate row IDs in admitted {artifact_name}")
        for row_id in ids:
            if row_id in id_owner:
                raise ValueError(f"Duplicate row ID across R07 sources: {row_id}")
            id_owner[row_id] = source
        hashes = {
            row_id: hashlib.sha256(str(text).encode("utf-8")).hexdigest()
            for row_id, text in zip(ids, frame["text"].astype(str).tolist())
        }
        text_hash_by_id.update(hashes)
        text_hashes[source] = set(hashes.values())
        aggregate = hashlib.sha256(
            "\n".join(f"{row_id}\t{hashes[row_id]}" for row_id in sorted(hashes)).encode("utf-8")
        ).hexdigest()
        source_info[source] = {
            "path": relative_path,
            "file_sha256": actual_digest,
            "rows": len(frame),
            "unique_ids": len(set(ids)),
            "unique_text_hashes": len(text_hashes[source]),
            "row_text_sha256_aggregate": aggregate,
        }

    p2_item = artifacts["P2"]
    audit_relative = str(p2_item.get("row_audit_summary_path", ""))
    audit_expected = str(p2_item.get("row_audit_summary_sha256", ""))
    if not audit_relative or not audit_expected:
        raise ValueError("P2 admission metadata is missing its duplicate-audit summary")
    audit_path = root / audit_relative
    p2_audit_sha = _check_sha(audit_path, audit_expected, "P2 row-audit summary")
    p2_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    duplicate_checks = p2_audit.get("duplicate_checks", {})
    required_zero_checks = (
        "exact_duplicate_rows_detected",
        "normalized_duplicate_rows_detected",
        "p1_id_overlap_rows",
        "r03_quarantine_overlap_rows",
    )
    if any(int(duplicate_checks.get(key, -1)) != 0 for key in required_zero_checks):
        raise ValueError("P2 duplicate-exclusion audit failed or is incomplete")
    if int(p2_audit.get("excluded_rows", -1)) != 0:
        raise ValueError("P2 duplicate/quality audit reports excluded rows")

    dev = datasets["dev"]
    dev_ids = dev["id"].astype(str).tolist()
    if len(dev_ids) != len(set(dev_ids)):
        raise ValueError("Dev-50 contains duplicate row IDs")
    for row_id in dev_ids:
        if row_id in id_owner:
            raise ValueError("Dev-50 row ID collides with an admitted external row")
        id_owner[row_id] = "dev"
    dev_hashes = {
        row_id: hashlib.sha256(str(text).encode("utf-8")).hexdigest()
        for row_id, text in zip(dev_ids, dev["text"].astype(str).tolist())
    }
    text_hash_by_id.update(dev_hashes)
    text_hashes["dev"] = set(dev_hashes.values())
    map_rows = {str(row["id"]): row for row in event_map.get("rows", [])}
    if set(map_rows) != set(text_hash_by_id):
        raise ValueError("Event-map passage IDs differ from verified Dev/P1/P2 inputs")
    for row_id, digest in text_hash_by_id.items():
        if map_rows[row_id].get("text_sha256") != digest:
            raise ValueError(f"Event-map text SHA-256 mismatch for row {row_id}")

    overlaps = {
        "p1_p2_text_hashes": len(text_hashes["p1"] & text_hashes["p2"]),
        "p1_dev_text_hashes": len(text_hashes["p1"] & text_hashes["dev"]),
        "p2_dev_text_hashes": len(text_hashes["p2"] & text_hashes["dev"]),
    }
    return {
        "admission_manifest_sha256": sha256_file(manifest_path),
        "admission_status": manifest["admission_status"],
        "sources": {
            **source_info,
            "dev": {
                "rows": len(dev),
                "unique_ids": len(set(dev_ids)),
                "unique_text_hashes": len(text_hashes["dev"]),
            },
        },
        "p2_row_audit_summary_sha256": p2_audit_sha,
        "p2_duplicate_checks": {key: int(duplicate_checks[key]) for key in required_zero_checks},
        "cross_source_text_hash_overlaps": overlaps,
        "event_map_text_sha256_checks": len(text_hash_by_id),
        "duplicate_row_id_count": 0,
    }


def run_astra_event_edges(
    root: pathlib.Path,
    cache_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    c2_dir: pathlib.Path = DEFAULT_C2_DIR,
) -> dict[str, Any]:
    """Run five outer folds and write combined OOF, report, NPZ params, and manifest."""
    root = pathlib.Path(root).resolve()
    _assert_remote_fit_context(root)
    cache_dir = pathlib.Path(cache_dir)
    cache_dir = cache_dir if cache_dir.is_absolute() else root / cache_dir
    out_dir = pathlib.Path(out_dir)
    out_dir = out_dir if out_dir.is_absolute() else root / out_dir

    reduced, cache_audit = load_and_reduce_event_cache(cache_dir)
    cache_ids = set(reduced.ids)
    datasets = verify_r06_split_and_load_datasets(root)
    dev = datasets["dev"].copy().sort_values("id").reset_index(drop=True)
    p1, p2 = datasets["p1"], datasets["p2"]
    all_authorized_ids = set(dev["id"].astype(str)) | set(p1["id"].astype(str)) | set(p2["id"].astype(str))
    if cache_ids != all_authorized_ids:
        raise ValueError(
            f"Event-cache IDs must exactly match authorized Dev/P1/P2 IDs: "
            f"missing={len(all_authorized_ids-cache_ids)}, extra={len(cache_ids-all_authorized_ids)}"
        )
    id_to_feature = {row_id: index for index, row_id in enumerate(reduced.ids)}

    gate = json.loads((cache_dir / "pilot_gate_report.json").read_text(encoding="utf-8"))
    event_map = json.loads((cache_dir / "event_map.json").read_text(encoding="utf-8"))
    admission_audit = _verify_admitted_provenance(root, datasets, event_map)
    rule = gate["permutation_rule"]
    cache_arrays: dict[str, dict[str, np.ndarray]] = {}
    for backbone in BACKBONES:
        cache_arrays[backbone], _ = _load_numeric_backbone(
            cache_dir / backbone / "events.npz", backbone, cache_audit["event_map_sha256"]
        )
    perm_nuis_rows: list[np.ndarray] = []
    perm_cond_rows: list[np.ndarray] = []
    perm_curv_rows: list[np.ndarray] = []
    for record in event_map["rows"]:
        # Re-read numeric event shards by their verified ID-aligned offsets. The
        # in-memory reduced vectors contain the same measurements; tags alone
        # are changed here, never row order or LM statistics.
        idx = id_to_feature[str(record["id"])]
        row_stats: dict[str, dict[str, np.ndarray]] = {}
        for backbone in BACKBONES:
            arrays = cache_arrays[backbone]
            offsets = arrays["event_offsets"].astype(np.int64, copy=False)
            start, end = int(offsets[idx]), int(offsets[idx + 1])
            row_stats[backbone] = {
                key: arrays[key][start:end]
                for key in ("event_u", "event_H", "event_logr", "event_cov_frac")
            }
            row_stats[backbone]["global_stats"] = arrays["global_stats"][idx]
        perm_tags = permuted_event_type_ids(record, rule)
        x_nuis, x_cond, x_curv, _, _, _ = reduce_passage_event_features(
            record, row_stats, event_type_ids=perm_tags
        )
        perm_nuis_rows.append(x_nuis)
        perm_cond_rows.append(x_cond)
        perm_curv_rows.append(x_curv)
    permuted = ReducedFeatures(
        ids=reduced.ids,
        X_nuis=np.vstack(perm_nuis_rows),
        X_cond=np.vstack(perm_cond_rows),
        X_curv=np.vstack(perm_curv_rows),
        nuisance_names=reduced.nuisance_names,
        conditional_names=reduced.conditional_names,
        curvature_names=reduced.curvature_names,
        common_event_count=reduced.common_event_count.copy(),
        prefix_coverage=reduced.prefix_coverage.copy(),
        permutation_moved=reduced.permutation_moved,
        permutation_eligible=reduced.permutation_eligible,
    )

    p7, group_probs = load_baseline_7group_oof(root)
    if len(p7) != len(dev) or len(group_probs) != 7:
        raise ValueError("Verified baseline must contain seven groups aligned to the 900 Dev rows")
    c2_dir = pathlib.Path(c2_dir)
    c2_dir = c2_dir if c2_dir.is_absolute() else root / c2_dir
    from whatsllm.experiments.r07.astra_replay import _load_c2

    p_c2, c2_audit = _load_c2(root, c2_dir, dev)
    p8 = logpool_probs([group_probs[name] for name in sorted(group_probs)] + [p_c2])

    output_names = (
        "CT_primary_on_B8", "CT_primary_on_7g", "CT_standalone_R",
        "CT_ctrl_permuted_on_B8", "CT_ctrl_permuted_on_7g",
        "CT_ablation_curvature_only_on_B8", "CT_ablation_global_nuis_on_B8",
    )
    oof_probs = {name: np.full((len(dev), NUM_CLASSES), np.nan, dtype=np.float64) for name in output_names}
    fold_metrics: dict[str, dict[str, Any]] = {name: {} for name in (*output_names, "B8", "7g")}
    fold_audits: dict[str, Any] = {}
    cold_reload_audits: list[dict[str, Any]] = []
    parameter_paths: list[pathlib.Path] = []

    for fold in range(5):
        training, validation = build_outer_fold_splits(datasets["dev"], p1, p2, fold)
        params, pair_audit, all_views = _fold_parameter_fit(training, id_to_feature, reduced, permuted)
        dev_position_by_id = {str(row_id): index for index, row_id in enumerate(dev["id"].astype(str))}
        val_positions = np.asarray([dev_position_by_id[str(row_id)] for row_id in validation["id"]], dtype=np.int64)
        val_feature_idx = np.asarray([id_to_feature[str(row_id)] for row_id in validation["id"]], dtype=np.int64)
        feature_views = {name: matrix[val_feature_idx] for name, matrix in all_views.items()}
        for local_idx, global_idx in enumerate(val_positions):
            single_views = {name: values[local_idx] for name, values in feature_views.items()}
            predicted = predict_single_passage_probabilities(
                single_views, params, p8[global_idx], p7[global_idx]
            )
            for output_name in output_names:
                oof_probs[output_name][global_idx] = predicted[output_name][0]

        fold_path = out_dir / f"fold_{fold}_parameters.npz"
        fold_sha = save_fold_parameters(fold_path, params)
        parameter_paths.append(fold_path)
        cold = load_fold_parameters(fold_path)
        if len(validation):
            local_idx = 0
            global_idx = int(val_positions[local_idx])
            single_views = {name: values[local_idx] for name, values in feature_views.items()}
            reloaded = predict_single_passage_probabilities(
                single_views, cold, p8[global_idx], p7[global_idx]
            )
            expected = predict_single_passage_probabilities(
                single_views, params, p8[global_idx], p7[global_idx]
            )
            diffs = [float(np.max(np.abs(reloaded[name] - expected[name]))) for name in output_names]
            argmax_mismatches = sum(
                int(np.argmax(reloaded[name][0]) != np.argmax(expected[name][0])) for name in output_names
            )
            cold_reload_audits.append(
                {
                    "fold": fold,
                    "single_passage_fixture_count": 1,
                    "parameter_sha256": fold_sha,
                    "allow_pickle": False,
                    "max_abs_diff": max(diffs, default=0.0),
                    "argmax_mismatch_count": int(argmax_mismatches),
                }
            )
        fold_audits[str(fold)] = {
            "n_train_rows": int(len(training)),
            "n_validation_rows": int(len(validation)),
            "pair_audit": pair_audit,
            "parameter_file": fold_path.name,
        }
        for name in output_names:
            fold_metric = evaluate_oof_probabilities(validation, oof_probs[name][val_positions], name=name)
            fold_metrics[name][str(fold)] = {
                "n": len(validation),
                "balanced_accuracy_18": fold_metric["balanced_accuracy_18"],
                "macro_f1": fold_metric["macro_f1"],
                "multi_class_log_loss": fold_metric["multi_class_log_loss"],
                "exact_hits": fold_metric["exact_hits"],
            }
        for name, matrix in (("B8", p8), ("7g", p7)):
            fold_metric = evaluate_oof_probabilities(validation, matrix[val_positions], name=name)
            fold_metrics[name][str(fold)] = {
                "n": len(validation),
                "balanced_accuracy_18": fold_metric["balanced_accuracy_18"],
                "macro_f1": fold_metric["macro_f1"],
                "multi_class_log_loss": fold_metric["multi_class_log_loss"],
                "exact_hits": fold_metric["exact_hits"],
            }

    if any(not np.isfinite(values).all() for values in oof_probs.values()):
        raise AssertionError("Five-fold OOF predictions are incomplete or non-finite")
    if any(row["max_abs_diff"] > 1e-5 or row["argmax_mismatch_count"] != 0 for row in cold_reload_audits):
        raise AssertionError("Fold parameter cold-reload parity failed")

    report_metrics = {
        name: evaluate_oof_probabilities(dev, oof_probs[name], name=name)
        for name in output_names
    }
    report_metrics["B8"] = evaluate_oof_probabilities(dev, p8, name="B8")
    report_metrics["7g"] = evaluate_oof_probabilities(dev, p7, name="7g")
    bootstrap: dict[str, Any] = {}
    for candidate_name in output_names:
        bootstrap[candidate_name] = {
            "vs_B8": paired_prompt_cluster_bootstrap(dev, oof_probs[candidate_name], p8, n_draws=2000, seed=SEED),
            "vs_7g": paired_prompt_cluster_bootstrap(dev, oof_probs[candidate_name], p7, n_draws=2000, seed=SEED),
            "vs_CT_ctrl_permuted_on_B8": paired_prompt_cluster_bootstrap(
                dev, oof_probs[candidate_name], oof_probs["CT_ctrl_permuted_on_B8"], n_draws=2000, seed=SEED
            ),
        }
    refs = {"B8": p8, "7g": p7, "CT_ctrl_permuted_on_B8": oof_probs["CT_ctrl_permuted_on_B8"]}
    error_audits: dict[str, Any] = {}
    for candidate_name in output_names:
        error_audits[candidate_name] = {
            "directed_errors": _directed_confusion_counts(dev, oof_probs[candidate_name]),
            "net_hits_non_glm_kimi": {
                ref_name: _non_glm_kimi_net_hits(dev, oof_probs[candidate_name], ref_probs)
                for ref_name, ref_probs in refs.items()
            },
        }
    prediction_arrays = {**oof_probs, "B8": p8, "7g": p7}
    slices = _stratified_slices(dev, reduced, prediction_arrays, id_to_feature)
    prediction_metrics = {
        name: {
            key: value
            for key, value in metric.items()
            if key in ("balanced_accuracy_18", "macro_f1", "multi_class_log_loss", "exact_hits", "per_class_recall")
        }
        for name, metric in report_metrics.items()
    }
    report = {
        "task": "NTL-R07 Astra-1 Order 2b R07-CT",
        "scope": scope_metadata(),
        "class_order": list(LABELS),
        "oriented_edges": [list(edge) for edge in ORIENTED_EDGES],
        "feature_schema": {
            "nuisance_columns": list(reduced.nuisance_names),
            "conditional_columns": list(reduced.conditional_names),
            "curvature_only_columns": list(reduced.curvature_names),
            "full_dim": int(reduced.X_full.shape[1]),
            "nuisance_dim": int(reduced.X_nuis.shape[1]),
            "curvature_dim": int(reduced.X_nuis.shape[1] + reduced.X_curv.shape[1]),
            "standardization": "outer-train imputation mean and population standard deviation; missing values map to zero",
        },
        "inputs": {
            "cache": cache_audit,
            "admission_provenance": admission_audit,
            "c2": c2_audit,
            "baseline_group_count": len(group_probs),
            "authorized_id_count": len(all_authorized_ids),
        },
        "outputs": list(output_names),
        "metrics": prediction_metrics,
        "five_fold_metrics": fold_metrics,
        "paired_2000_draw_prompt_cluster_bootstrap": bootstrap,
        "directed_error_and_net_hit_audits": error_audits,
        "event_count_and_prefix_coverage_slices": slices,
        "permutation_movement": {
            "moved_punctuation_labels": reduced.permutation_moved,
            "eligible_punctuation_labels": reduced.permutation_eligible,
            "fraction_moved": reduced.permutation_moved / reduced.permutation_eligible
            if reduced.permutation_eligible else 0.0,
            "rule": rule,
        },
        "fold_pair_audits": fold_audits,
        "single_passage_cold_reload_parity": {
            "fold_fixtures": cold_reload_audits,
            "max_abs_diff": max((item["max_abs_diff"] for item in cold_reload_audits), default=0.0),
            "argmax_mismatch_count": sum(item["argmax_mismatch_count"] for item in cold_reload_audits),
            "gate": "max_abs_diff <= 1e-5 and zero argmax mismatches",
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame(
        {
            "id": dev["id"].astype(str).to_numpy(),
            "prompt_id": dev["prompt_id"].astype(str).to_numpy(),
            "r06_dev_fold": dev["r06_dev_fold"].astype(int).to_numpy(),
            "model": dev["model"].astype(str).to_numpy(),
        }
    )
    for name, matrix in {**prediction_arrays}.items():
        oof[f"pred__{name}"] = [LABELS[index] for index in normalize_probs(matrix).argmax(axis=1)]
        for class_idx, label in enumerate(LABELS):
            oof[f"prob__{name}__{label}"] = normalize_probs(matrix)[:, class_idx]
    oof_path = out_dir / "oof.parquet"
    oof.to_parquet(oof_path, index=False)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    artifact_paths = [oof_path, report_path, *parameter_paths]
    manifest = {
        "format": "ntl_r07_astra_event_edges_manifest_v1",
        "experiment_id": "astra1_order2b_r07_ct",
        "class_order": list(LABELS),
        "output_arms": list(output_names),
        "input_cache_sha256": cache_audit["event_map_sha256"],
        "files": _artifact_hashes(artifact_paths, out_dir),
        **scope_metadata(),
    }
    (out_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--cache-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--c2-dir", type=pathlib.Path, default=DEFAULT_C2_DIR)
    args = parser.parse_args(argv)
    result = run_astra_event_edges(args.root, args.cache_dir, args.out_dir, c2_dir=args.c2_dir)
    print(
        json.dumps(
            {
                "task": result["task"],
                "output_arms": result["outputs"],
                "cold_reload_max_abs_diff": result["single_passage_cold_reload_parity"]["max_abs_diff"],
                "scope": result["scope"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
