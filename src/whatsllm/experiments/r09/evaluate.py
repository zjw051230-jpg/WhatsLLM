"""Complete-only evaluation and aggregate reporting for NTL-R09.

The evaluator keeps passage-level arrays in memory only. Published artifacts
contain aggregate metrics and checksums, never text, labels, IDs, or OOF rows.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r09 import contracts

NUM_CLASSES = contracts.NUM_CLASSES
PROB_FLOOR = 1e-12
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 2000
PROMPTS_PER_DRAW = 50
EVALUATOR_VERSION = "r09_eval_v1_fp64_integer_prompt_bootstrap"
SCOPE_TAG = contracts.SCOPE_TAG
SUBMISSION_CLEARANCE = contracts.SUBMISSION_CLEARANCE

_PROBABILITY_COLUMNS = (
    tuple(f"prob_{i}" for i in range(NUM_CLASSES)),
    tuple(f"prob_{i:02d}" for i in range(NUM_CLASSES)),
    tuple(f"prob_{name}" for name in contracts.LABELS),
    tuple(contracts.LABELS),
)
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", flags=re.UNICODE)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)")
_MARKDOWN_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s|>\s|```|[-*+]\s)|\[[^\]]+\]\([^)]*\)")
_CODE_RE = re.compile(r"```|`[^`]+`|\b(?:def|class|return|import|const|function)\b|=>|[{};]")
_DIRECTIONAL_TARGETS = {
    "glm": tuple(i for i, label in enumerate(contracts.LABELS) if label.startswith("glm-")),
    "claude": tuple(i for i, label in enumerate(contracts.LABELS) if label.startswith("claude-")),
    "terra": contracts.LABEL_TO_IDX.get("gpt-5.6-terra"),
    "gpt": tuple(i for i, label in enumerate(contracts.LABELS) if label.startswith("gpt-")),
    "gemini38": contracts.LABEL_TO_IDX.get("gemini-3.8-flash"),
    "gemini37": contracts.LABEL_TO_IDX.get("gemini-3.7-flash"),
}
_FOUR_TARGET_CLASSES = tuple(
    contracts.LABEL_TO_IDX[label]
    for label in ("glm-5.3", "glm-5.3-flash", "gpt-5.6-terra", "gemini-3.8-flash")
    if label in contracts.LABEL_TO_IDX
)
_ARCHIVED_ALIASES = {
    "7g": "ref_7g",
    "b8": "ref_B8",
    "c9": "ref_C9",
    "row10+b8": "r08_Row10_B8",
    "row06+b8": "r08_Row06_B8",
    "row07": "r08_Row07_standalone",
}
_ANCHOR_NAMES = ("ref_7g", "ref_B8", "ref_C9", "r08_Row10_B8")
_BASELINE_NAMES = ("r08_Row10_B8", "ref_C9")
_MECHANISM_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("A02", "A01", "A_order_vs_marginal"),
    ("A02", "A03", "A_order_vs_permuted"),
    ("A04", "A02", "A_conditional_dynamics"),
    ("A05", "A05_permuted", "A05_order"),
    ("A06", "A02", "A06_incremental_tail"),
    ("A06", "A01", "A06_vs_marginal"),
    ("A06", "A06_tail_disabled", "A06_tail_vs_disabled"),
    ("A06", "A06_permuted", "A06_order"),
    ("B01", "B02", "B_same_class_vs_deranged"),
    ("B01", "B03", "B_same_class_vs_cosine"),
    ("C02", "C01", "C_pairing_vs_shared"),
    ("C02", "C03", "C_pairing_vs_broken"),
    ("C04", "C04_1comp", "C_mixture_vs_one_component"),
    ("C04", "C04_rand", "C_mixture_vs_random"),
    ("C05", "C01", "C05_vs_shared"),
    ("C05", "C02", "C05_vs_random_effects"),
    ("D04", "D02", "D_interaction_vs_learned_raw"),
    ("D04", "D03", "D_interaction_vs_uniform_nap"),
    ("D03", "D01", "D_nap_simple_effect"),
    ("D02", "D01", "D_mixer_simple_effect"),
    ("D04_temp__B8_overlay", "D04__B8_overlay", "D_temperature_overlay"),
)


@dataclass
class PredictorStats:
    """Cached aggregate statistics and one canonical probability matrix."""

    name: str
    config_id: str
    status: str
    n_rows: int = 0
    n_prompts: int = 0
    prompt_ids: tuple[str, ...] = ()
    prompt_hits: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    prompt_ll: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    y_pred: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    probabilities: np.ndarray = field(default_factory=lambda: np.empty((0, NUM_CLASSES), dtype=np.float64), repr=False)
    ba: float | None = None
    six_family_accuracy: float | None = None
    hits: int | None = None
    macro_f1: float | None = None
    ll: float | None = None
    family_hits: int | None = None
    within_family_errors: int | None = None
    cross_family_errors: int | None = None
    per_fold_ba: dict[int, float] = field(default_factory=dict)
    per_fold_hits: dict[int, int] = field(default_factory=dict)
    per_fold_ll: dict[int, float] = field(default_factory=dict)
    per_class_recall: dict[str, float] = field(default_factory=dict)
    per_class_hits: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    per_class_rows: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64))
    family_recall: dict[str, float] = field(default_factory=dict)
    confusion_18x18: np.ndarray = field(default_factory=lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))
    top3_oracle_acc: float | None = None
    top5_oracle_acc: float | None = None
    directional_targets: dict[str, Any] = field(default_factory=dict)
    four_target_class_hits: dict[str, int] = field(default_factory=dict)
    slices: dict[str, Any] = field(default_factory=dict)
    net_rescue_loss_vs_row10: dict[str, int] = field(default_factory=dict)
    net_rescue_loss_vs_c9: dict[str, int] = field(default_factory=dict)
    reason: str | None = None
    identity: object = field(default_factory=object, repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.status == "COMPLETE"


def _encode_label(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        result = int(value)
        if 0 <= result < NUM_CLASSES:
            return result
        raise ValueError(f"class index out of range: {value!r}")
    try:
        return int(contracts.LABEL_TO_IDX[str(value)])
    except KeyError as exc:
        raise ValueError(f"unknown canonical class label: {value!r}") from exc


def _labels_from_frame(frame: pd.DataFrame) -> np.ndarray:
    for key in ("y_true", "model", "label"):
        if key in frame.columns:
            return np.asarray([_encode_label(value) for value in frame[key].tolist()], dtype=np.int64)
    raise ValueError("aligned OOF data must contain canonical labels")


def _probability_values(frame: pd.DataFrame) -> np.ndarray:
    for columns in _PROBABILITY_COLUMNS:
        if all(column in frame.columns for column in columns):
            return frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
    raise ValueError("OOF table must contain canonical 18-way probabilities")


def canonicalize_probability_matrix(probs: Any, *, prob_floor: float = PROB_FLOOR) -> np.ndarray:
    """Apply the frozen R08 clip/normalize rule once in FP64."""
    floor = float(prob_floor)
    if not math.isfinite(floor) or floor <= 0.0 or floor >= 1.0 / NUM_CLASSES:
        raise ValueError("prob_floor must be finite, positive, and less than 1/18")
    values = np.asarray(probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES or values.shape[0] < 1:
        raise ValueError(f"probabilities must have nonempty shape (N, {NUM_CLASSES})")
    if not np.isfinite(values).all():
        raise ValueError("probabilities must be finite")
    if np.any(values < 0.0):
        raise ValueError("probabilities must be nonnegative")
    row_sums = values.sum(axis=1, dtype=np.float64)
    if not np.isfinite(row_sums).all() or np.any(row_sums <= 0.0):
        raise ValueError("probability rows must have positive finite sums")
    clipped = np.clip(values, floor, 1.0)
    normalized = clipped / clipped.sum(axis=1, keepdims=True, dtype=np.float64)
    below_floor = normalized < floor
    if below_floor.any():
        for row_index in np.flatnonzero(below_floor.any(axis=1)):
            row = normalized[row_index]
            row[below_floor[row_index]] = floor
            pivot = int(np.argmax(row))
            row[pivot] = 1.0 - float(np.delete(row, pivot).sum(dtype=np.float64))
            if row[pivot] < floor:
                raise ValueError("canonical row cannot satisfy the configured probability floor")
    if not np.isfinite(normalized).all() or np.any(normalized < floor):
        raise ValueError("canonical probability matrix violates its finite/floor invariant")
    return np.asarray(normalized, dtype=np.float64)


def _canonical_reference(reference: pd.DataFrame, expected_n: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    if not isinstance(reference, pd.DataFrame) or reference.columns.duplicated().any():
        raise TypeError("reference must be a DataFrame with unique columns")
    if not {"id", "prompt_id"}.issubset(reference.columns):
        raise ValueError("reference requires id and prompt_id")
    if not any(key in reference.columns for key in ("y_true", "model", "label")):
        raise ValueError("reference requires canonical labels")
    raw_ids = reference["id"].astype("string")
    raw_prompts = reference["prompt_id"].astype("string")
    if raw_ids.isna().any() or raw_prompts.isna().any() or raw_ids.str.strip().eq("").any():
        raise ValueError("reference IDs and prompt IDs must be nonempty")
    if raw_ids.duplicated().any():
        raise ValueError("duplicate IDs in reference OOF")
    target_n = len(reference) if expected_n is None else int(expected_n)
    if target_n < NUM_CLASSES or target_n % NUM_CLASSES or len(reference) != target_n:
        raise ValueError(f"reference must contain exactly {target_n} rows in complete 18-class prompts")
    original = reference.copy()
    original["id"] = raw_ids.astype(str)
    original["prompt_id"] = raw_prompts.astype(str)
    original["_canonical_y"] = _labels_from_frame(original)
    order = np.argsort(original["id"].to_numpy(dtype=str), kind="stable")
    frame = original.iloc[order].drop(columns="_canonical_y").reset_index(drop=True)
    y = _labels_from_frame(frame)
    prompts = frame["prompt_id"].to_numpy(dtype=str)
    prompt_ids = sorted(set(prompts.tolist()))
    if len(prompt_ids) != target_n // NUM_CLASSES:
        raise ValueError("reference prompt roster is incomplete")
    for prompt_id in prompt_ids:
        rows = np.flatnonzero(prompts == prompt_id)
        if len(rows) != NUM_CLASSES or set(y[rows].tolist()) != set(range(NUM_CLASSES)):
            raise ValueError(f"reference prompt {prompt_id!r} must contain each class exactly once")
    if "fold" not in frame.columns:
        for alias in ("r06_dev_fold", "dev_fold"):
            if alias in frame.columns:
                frame["fold"] = frame[alias]
                break
    if "fold" in frame.columns:
        folds_raw = pd.to_numeric(frame["fold"], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(folds_raw).all() or np.any(folds_raw != np.floor(folds_raw)):
            raise ValueError("fold IDs must be finite integers")
        folds = folds_raw.astype(np.int64)
        if np.any((folds < 0) | (folds > 4)):
            raise ValueError("fold IDs must be in 0..4")
        frame["fold"] = folds
        prompt_fold_counts = frame.groupby("prompt_id", sort=False)["fold"].nunique()
        if (prompt_fold_counts != 1).any():
            raise ValueError("all rows from a prompt must share one frozen fold")
        if target_n == 900 and set(folds.tolist()) != set(range(5)):
            raise ValueError("complete 900-row R09 references require all five folds")
    return frame, order


def fixed_prompt_bootstrap_draws(
    n_prompts: int = PROMPTS_PER_DRAW,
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


def _log_pool_canonical(matrices: Sequence[np.ndarray]) -> np.ndarray:
    if not matrices:
        raise ValueError("log pooling requires at least one predictor")
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("all voters must have the same aligned shape")
    log_pool = np.zeros(shape, dtype=np.float64)
    weight = np.float64(1.0 / len(matrices))
    for matrix in matrices:
        log_pool += weight * np.log(np.clip(matrix, PROB_FLOOR, 1.0))
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool)
    pooled /= pooled.sum(axis=1, keepdims=True, dtype=np.float64)
    return pooled.astype(np.float64, copy=False)


def build_b8_overlay(
    b8_voter_probs: Sequence[Any],
    arm_probs: Any,
    *,
    prob_floor: float = PROB_FLOOR,
) -> np.ndarray:
    """Pool eight fixed B8 voters plus one R09 arm at equal log weight."""
    voters = list(b8_voter_probs)
    if len(voters) != 8:
        raise ValueError(f"fixed B8 overlay requires exactly eight voters; got {len(voters)}")
    arm = canonicalize_probability_matrix(arm_probs, prob_floor=prob_floor)
    aligned = [canonicalize_probability_matrix(value, prob_floor=prob_floor) for value in voters]
    if any(value.shape != arm.shape for value in aligned):
        raise ValueError("B8 voters and R09 arm must have the same aligned shape")
    pooled = _log_pool_canonical([*aligned, arm])
    if not np.isfinite(pooled).all():
        raise ValueError("fixed overlay produced nonfinite probabilities")
    return pooled


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _format_flags(text: str) -> dict[str, bool]:
    lines = text.splitlines()
    list_lines = sum(bool(_LIST_LINE_RE.match(line)) for line in lines)
    punctuation = any(unicodedata.category(char).startswith("P") for char in text)
    return {
        "markdown": bool(_MARKDOWN_RE.search(text)),
        "code": bool(_CODE_RE.search(text)),
        "list": list_lines >= 2,
        "punctuation": punctuation,
    }


def _slice_summary(rows: np.ndarray, y: np.ndarray, y_pred: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    if not len(rows):
        return {"n": 0, "hits": 0, "accuracy": None, "log_loss": None}
    hits = y_pred[rows] == y[rows]
    chosen = p[rows, y[rows]]
    return {
        "n": int(len(rows)),
        "hits": int(hits.sum()),
        "accuracy": float(hits.mean()),
        "log_loss": float(-np.log(chosen).mean(dtype=np.float64)),
    }


def _fold_trained_slices(
    frame: pd.DataFrame,
    y: np.ndarray,
    y_pred: np.ndarray,
    p: np.ndarray,
    *,
    folds: np.ndarray | None,
) -> dict[str, Any]:
    if "text" not in frame.columns or folds is None or len(np.unique(folds)) < 2:
        return {}
    texts = frame["text"].fillna("").astype(str).to_numpy()
    lengths = np.asarray([_word_count(text) for text in texts], dtype=np.float64)
    result: dict[str, Any] = {"word_length_quartile": {}, "format_flags": {key: {} for key in ("markdown", "code", "list", "punctuation")}}
    flags = {key: np.asarray([_format_flags(text)[key] for text in texts], dtype=bool) for key in result["format_flags"]}
    for fold in sorted(set(folds.tolist())):
        test = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        edges = np.quantile(lengths[train], [0.25, 0.5, 0.75], method="linear")
        quartiles = np.searchsorted(edges, lengths[test], side="right")
        for quartile in range(4):
            rows = test[quartiles == quartile]
            result["word_length_quartile"][f"fold_{fold}_q{quartile + 1}"] = _slice_summary(rows, y, y_pred, p)
        for key, mask in flags.items():
            for value in (False, True):
                rows = test[mask[test] == value]
                result["format_flags"][key][f"fold_{fold}_{str(value).lower()}"] = _slice_summary(rows, y, y_pred, p)
    return result


def _empty_stats(name: str, config_id: str, reason: str, metadata: Mapping[str, Any] | None = None) -> PredictorStats:
    return PredictorStats(name=name, config_id=config_id, status="INCOMPLETE", reason=str(reason), metadata=dict(metadata or {}))


def _compute_canonical_stats(
    reference: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    name: str,
    config_id: str,
    metadata: Mapping[str, Any] | None = None,
) -> PredictorStats:
    """Compute scores from one already canonical FP64 matrix."""
    ref, _ = _canonical_reference(reference, expected_n=len(reference))
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (len(ref), NUM_CLASSES) or not np.isfinite(p).all() or np.any(p < PROB_FLOOR):
        raise ValueError("canonical probabilities are not aligned or violate the FP64 floor")
    y = _labels_from_frame(ref)
    # Stable sorting resolves equal maxima by the canonical class index.
    order = np.argsort(-p, axis=1, kind="stable")
    y_pred = order[:, 0].astype(np.int64)
    prompt_values = ref["prompt_id"].astype(str).to_numpy()
    prompt_ids = tuple(sorted(set(prompt_values.tolist())))
    prompt_hits = np.empty(len(prompt_ids), dtype=np.int64)
    prompt_ll = np.empty(len(prompt_ids), dtype=np.float64)
    for index, prompt_id in enumerate(prompt_ids):
        rows = np.flatnonzero(prompt_values == prompt_id)
        prompt_hits[index] = np.count_nonzero(y_pred[rows] == y[rows])
        prompt_ll[index] = float(-np.log(p[rows, y[rows]]).mean(dtype=np.float64))
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y, y_pred), 1)
    class_rows = confusion.sum(axis=1, dtype=np.int64)
    class_hits = np.diag(confusion).copy()
    recall = np.divide(class_hits, class_rows, out=np.zeros(NUM_CLASSES, dtype=np.float64), where=class_rows > 0)
    f1 = np.zeros(NUM_CLASSES, dtype=np.float64)
    for index in range(NUM_CLASSES):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum()) - tp
        fn = int(class_rows[index]) - tp
        denominator = 2 * tp + fp + fn
        f1[index] = 0.0 if denominator == 0 else (2.0 * tp) / denominator
    true_families = np.asarray([contracts.FAMILY_MAP[contracts.LABELS[index]] for index in y], dtype=object)
    pred_families = np.asarray([contracts.FAMILY_MAP[contracts.LABELS[index]] for index in y_pred], dtype=object)
    family_hits = int(np.count_nonzero(true_families == pred_families))
    family_recall: dict[str, float] = {}
    for family in sorted(set(true_families.tolist())):
        family_rows = true_families == family
        family_recall[family] = float(np.mean(true_families[family_rows] == pred_families[family_rows]))
    fold_values: np.ndarray | None = None
    per_fold_ba: dict[int, float] = {}
    per_fold_hits: dict[int, int] = {}
    per_fold_ll: dict[int, float] = {}
    if "fold" in ref.columns:
        fold_values = ref["fold"].to_numpy(dtype=np.int64)
        for fold in sorted(set(fold_values.tolist())):
            rows = np.flatnonzero(fold_values == fold)
            local_confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
            np.add.at(local_confusion, (y[rows], y_pred[rows]), 1)
            local_recall = np.divide(
                np.diag(local_confusion), local_confusion.sum(axis=1),
                out=np.zeros(NUM_CLASSES, dtype=np.float64), where=local_confusion.sum(axis=1) > 0,
            )
            per_fold_hits[int(fold)] = int(np.count_nonzero(y_pred[rows] == y[rows]))
            per_fold_ba[int(fold)] = float(local_recall.mean(dtype=np.float64))
            per_fold_ll[int(fold)] = float(-np.log(p[rows, y[rows]]).mean(dtype=np.float64))
    total_hits = int(class_hits.sum(dtype=np.int64))
    n_rows = len(ref)
    top3 = float(np.mean(np.any(order[:, :3] == y[:, None], axis=1)))
    top5 = float(np.mean(np.any(order[:, :5] == y[:, None], axis=1)))
    label_to_idx = contracts.LABEL_TO_IDX
    glm_rows = np.asarray(_DIRECTIONAL_TARGETS["glm"], dtype=np.int64)
    claude_cols = np.asarray(_DIRECTIONAL_TARGETS["claude"], dtype=np.int64)
    gpt_classes = np.asarray(_DIRECTIONAL_TARGETS["gpt"], dtype=np.int64)
    terra = _DIRECTIONAL_TARGETS["terra"]
    gemini38 = _DIRECTIONAL_TARGETS["gemini38"]
    gemini37 = _DIRECTIONAL_TARGETS["gemini37"]
    directional = {
        "glm_to_claude": int(confusion[np.ix_(glm_rows, claude_cols)].sum()),
        "claude_to_glm": int(confusion[np.ix_(claude_cols, glm_rows)].sum()),
        "terra_to_gpt_siblings": int(confusion[terra, gpt_classes[gpt_classes != terra]].sum()) if terra is not None else None,
        "gemini38_to_gemini37": int(confusion[gemini38, gemini37]) if gemini38 is not None and gemini37 is not None else None,
        "gemini37_to_gemini38": int(confusion[gemini37, gemini38]) if gemini38 is not None and gemini37 is not None else None,
    }
    four_target_hits = {contracts.LABELS[index]: int(class_hits[index]) for index in _FOUR_TARGET_CLASSES}
    return PredictorStats(
        name=str(name), config_id=str(config_id), status="COMPLETE", n_rows=n_rows,
        n_prompts=len(prompt_ids), prompt_ids=prompt_ids, prompt_hits=prompt_hits,
        prompt_ll=prompt_ll, y_pred=y_pred, probabilities=p,
        ba=float(total_hits / n_rows), six_family_accuracy=float(family_hits / n_rows),
        hits=total_hits, macro_f1=float(f1.mean(dtype=np.float64)),
        ll=float(prompt_ll.mean(dtype=np.float64)), family_hits=family_hits,
        within_family_errors=int(family_hits - total_hits), cross_family_errors=int(n_rows - family_hits),
        per_fold_ba=per_fold_ba, per_fold_hits=per_fold_hits, per_fold_ll=per_fold_ll,
        per_class_recall={contracts.LABELS[i]: float(recall[i]) for i in range(NUM_CLASSES)},
        per_class_hits=class_hits, per_class_rows=class_rows, family_recall=family_recall,
        confusion_18x18=confusion, top3_oracle_acc=top3, top5_oracle_acc=top5,
        directional_targets=directional, four_target_class_hits=four_target_hits,
        slices=_fold_trained_slices(ref, y, y_pred, p, folds=fold_values),
        metadata=dict(metadata or {}),
    )


def compute_predictor_stats(
    reference: pd.DataFrame,
    probabilities: Any,
    *,
    name: str = "predictor",
    config_id: str | None = None,
    folds: Sequence[int] | np.ndarray | None = None,
    expected_n: int | None = None,
    prob_floor: float = PROB_FLOOR,
    metadata: Mapping[str, Any] | None = None,
) -> PredictorStats:
    """Validate, align, canonicalize once, and cache a predictor's aggregates."""
    ref, order = _canonical_reference(reference, expected_n=expected_n)
    p_raw = np.asarray(probabilities, dtype=np.float64)
    if p_raw.ndim != 2 or p_raw.shape != (len(reference), NUM_CLASSES):
        raise ValueError(f"probabilities must align to the supplied reference with shape ({len(reference)},18)")
    p = canonicalize_probability_matrix(p_raw[order], prob_floor=prob_floor)
    if folds is not None:
        fold_array = np.asarray(folds)
        if fold_array.ndim != 1 or len(fold_array) != len(reference):
            raise ValueError("fold vector must align to the supplied reference")
        ref["fold"] = fold_array[order]
        ref, _ = _canonical_reference(ref, expected_n=len(ref))
    return _compute_canonical_stats(ref, p, name=name, config_id=config_id or name, metadata=metadata)


def _backend_profile(stats: PredictorStats) -> tuple[str, ...]:
    raw_profile = stats.metadata.get("backend_profile")
    if raw_profile is not None:
        if isinstance(raw_profile, (tuple, list)):
            return tuple(str(value) for value in raw_profile) or ("UNKNOWN",)
        return (str(raw_profile),)
    per_fold = stats.metadata.get("backend_by_fold")
    if isinstance(per_fold, Mapping):
        def key_order(value: Any) -> tuple[int, Any]:
            text = str(value)
            return (0, int(text)) if text.isdigit() else (1, text)
        values = tuple(str(per_fold[key]) for key in sorted(per_fold, key=key_order))
        return values or ("UNKNOWN",)
    backend = stats.metadata.get("backend")
    if backend is not None:
        return (str(backend),)
    if _is_archived_name(stats.name):
        return ("ARCHIVED_FROZEN",)
    return ("UNKNOWN",)


def _is_archived_name(name: str) -> bool:
    folded = str(name).casefold()
    return folded in {item.casefold() for item in (*_ANCHOR_NAMES, "r08_Row06_B8", "r08_Row07_standalone")}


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
    """Paired prompt bootstrap with exact int64 hit totals and clustered LL."""
    if isinstance(name_a, PredictorStats):
        if not isinstance(stats_a, PredictorStats) or name_b is not None or stats_b is not None:
            raise TypeError("stats shorthand requires compare_predictors_bootstrap(stats_a, stats_b)")
        a, b = name_a, stats_a
        label_a, label_b = a.name, b.name
    elif isinstance(name_a, str) and isinstance(stats_a, str) and isinstance(name_b, PredictorStats) and isinstance(stats_b, PredictorStats):
        label_a, label_b, a, b = name_a, stats_a, name_b, stats_b
    else:
        if not isinstance(stats_a, PredictorStats) or not isinstance(name_b, str) or not isinstance(stats_b, PredictorStats):
            raise TypeError("expected (name_a, stats_a, name_b, stats_b)")
        label_a, label_b, a, b = str(name_a), str(name_b), stats_a, stats_b
    if not a.complete or not b.complete:
        return {"name_a": label_a, "name_b": label_b, "status": "INCOMPLETE", "reason": "one or both predictors lack complete OOF fits"}
    if a.n_rows != b.n_rows or a.n_prompts != b.n_prompts or a.prompt_ids != b.prompt_ids:
        raise ValueError("paired predictors must share exactly aligned complete prompt statistics")
    if a is b:
        result = {
            "name_a": label_a, "name_b": label_b, "status": "COMPLETE",
            "delta_ba": 0.0, "delta_hits": 0.0, "delta_ll": 0.0,
            "ci_low": 0.0, "ci_high": 0.0, "ci_ba_low": 0.0, "ci_ba_high": 0.0,
            "ci_hits_low": 0.0, "ci_hits_high": 0.0, "ci_ll_low": 0.0, "ci_ll_high": 0.0,
            "frac_pos": 0.0, "frac_neg": 0.0, "frac_tie": 1.0, "frac_ll_neg": 0.0,
            "n_prompts": a.n_prompts, "n_draws": int(num_draws), "seed": int(seed),
            "self_comparison": True, "backend_mixed": False, "eligibility": "CONFIRMATORY",
            "backend_profile_a": list(_backend_profile(a)), "backend_profile_b": list(_backend_profile(b)),
        }
        return result
    if draws is None:
        draws = fixed_prompt_bootstrap_draws(a.n_prompts, num_draws=num_draws, seed=seed)
    draw_array = np.asarray(draws, dtype=np.int64)
    if draw_array.ndim != 2 or draw_array.shape[1] != a.n_prompts or not len(draw_array):
        raise ValueError("bootstrap draw table must have shape (draws,n_prompts)")
    if np.any(draw_array < 0) or np.any(draw_array >= a.n_prompts):
        raise ValueError("bootstrap draw table contains an out-of-range prompt index")
    hit_delta_int = a.prompt_hits.astype(np.int64, copy=False) - b.prompt_hits.astype(np.int64, copy=False)
    ll_delta = a.prompt_ll.astype(np.float64, copy=False) - b.prompt_ll.astype(np.float64, copy=False)
    draw_hits_int = hit_delta_int[draw_array].sum(axis=1, dtype=np.int64)
    draw_ba = draw_hits_int.astype(np.float64) / float(a.n_prompts * NUM_CLASSES)
    draw_ll = ll_delta[draw_array].mean(axis=1, dtype=np.float64)
    profile_a, profile_b = _backend_profile(a), _backend_profile(b)
    archived_participant = "ARCHIVED_FROZEN" in profile_a or "ARCHIVED_FROZEN" in profile_b
    internal_mix = len(set(profile_a)) > 1 or len(set(profile_b)) > 1
    backend_mixed = bool(internal_mix or (profile_a != profile_b and not archived_participant))
    total_hits = int(hit_delta_int.sum(dtype=np.int64))
    delta_ll = float(ll_delta.mean(dtype=np.float64))
    return {
        "name_a": label_a, "name_b": label_b, "status": "COMPLETE",
        "delta_ba": float(total_hits) / float(a.n_rows), "delta_hits": float(total_hits), "delta_ll": delta_ll,
        "ci_low": float(np.quantile(draw_ba, 0.025, method="linear")),
        "ci_high": float(np.quantile(draw_ba, 0.975, method="linear")),
        "ci_ba_low": float(np.quantile(draw_ba, 0.025, method="linear")),
        "ci_ba_high": float(np.quantile(draw_ba, 0.975, method="linear")),
        "ci_hits_low": float(np.quantile(draw_hits_int.astype(np.float64), 0.025, method="linear")),
        "ci_hits_high": float(np.quantile(draw_hits_int.astype(np.float64), 0.975, method="linear")),
        "ci_ll_low": float(np.quantile(draw_ll, 0.025, method="linear")),
        "ci_ll_high": float(np.quantile(draw_ll, 0.975, method="linear")),
        "frac_pos": float(np.mean(draw_hits_int > 0)),
        "frac_neg": float(np.mean(draw_hits_int < 0)),
        "frac_tie": float(np.mean(draw_hits_int == 0)),
        "frac_ll_neg": float(np.mean(draw_ll < 0.0)),
        "n_prompts": a.n_prompts, "n_draws": int(len(draw_array)), "seed": int(seed),
        "self_comparison": False, "backend_mixed": backend_mixed,
        "eligibility": "EXPLORATORY" if backend_mixed else "CONFIRMATORY",
        "backend_profile_a": list(profile_a), "backend_profile_b": list(profile_b),
    }


def classify_verdict(
    *,
    available: bool,
    point_pass: bool | None = None,
    ci_pass: bool | None = True,
    negative: bool = False,
) -> str:
    """Map explicit evidence gates to the frozen five-state verdict vocabulary."""
    if not available:
        return "UNAVAILABLE"
    if negative:
        return "NEGATIVE"
    if point_pass is None:
        return "UNAVAILABLE"
    if not point_pass:
        return "POINT_MISS"
    if ci_pass is None or not ci_pass:
        return "IMPRECISE"
    return "PASS"


def _normal_name(value: str) -> str:
    text = str(value).strip().replace("R09-", "").replace("r09-", "")
    text = re.sub(r"@seed-\d+", "", text, flags=re.IGNORECASE)
    text = text.replace("-", "_").replace(" ", "_")
    return text.casefold()


def _comparison_key(left: str, right: str) -> tuple[str, str, str, str]:
    def seed(value: str) -> str:
        match = re.search(r"@seed-(\d+)", str(value), flags=re.IGNORECASE)
        return "" if match is None else match.group(1)
    return _normal_name(left), _normal_name(right), seed(left), seed(right)


def _find_stats(stats: Mapping[str, PredictorStats], name: str) -> PredictorStats | None:
    wanted = _normal_name(name)
    seed_match = re.search(r"@seed-(\d+)", str(name), flags=re.IGNORECASE)
    requested_seed = None if seed_match is None else seed_match.group(1)
    if wanted in {"d04_temp__b8_overlay", "r09_d04_temp__b8_overlay"} and requested_seed in (None, "20261207"):
        for key, value in stats.items():
            if "@seed-20261207" in key.casefold() and _normal_name(key) == wanted:
                return value
        # This endpoint is frozen to the primary seed. Never fall through to a
        # later seed when the report asks for its unseeded display name.
        if requested_seed is None or requested_seed == "20261207":
            return None
    if name in stats:
        return stats[name]
    if requested_seed is None:
        for key, value in stats.items():
            if value.config_id == name:
                return value
    if requested_seed is not None:
        for key, value in stats.items():
            key_seed = re.search(r"@seed-(\d+)", key, flags=re.IGNORECASE)
            if key_seed is None or key_seed.group(1) != requested_seed:
                continue
            if _normal_name(key) == wanted or _normal_name(value.config_id) == wanted:
                return value
    if requested_seed is None:
        for key, value in stats.items():
            if _normal_name(key) == wanted or _normal_name(value.config_id) == wanted:
                return value
    aliases = {
        "d04_temp__b8_overlay": ("d04_temp__b8_overlay", "r09_d04_temp__b8_overlay"),
        "d04__b8_overlay": ("d04__b8_overlay", "r09_d04__b8_overlay"),
        "c04_1comp": ("c04_1comp", "c04_1_component", "r09_c04_1comp"),
        "c04_rand": ("c04_rand", "c04_random", "r09_c04_random"),
        "a05_permuted": ("a05_permuted", "r09_a05_permuted"),
        "a06_permuted": ("a06_permuted", "r09_a06_permuted", "a06_edge_permuted"),
        "a06_tail_disabled": ("a06_tail_disabled", "r09_a06_tail_disabled", "a06_tail_disabled__b8_overlay"),
        "best_single": ("best_single", "g_r09_best_single", "best_single_temp"),
    }
    for alias in aliases.get(wanted, ()):
        for key, value in stats.items():
            if requested_seed is not None:
                key_seed = re.search(r"@seed-(\d+)", key, flags=re.IGNORECASE)
                if key_seed is None or key_seed.group(1) != requested_seed:
                    continue
            if _normal_name(key) == _normal_name(alias) or _normal_name(value.config_id) == _normal_name(alias):
                return value
    return None


def _comparison_record(
    left_name: str,
    right_name: str,
    stats: Mapping[str, PredictorStats],
    draws: np.ndarray,
) -> dict[str, Any]:
    left, right = _find_stats(stats, left_name), _find_stats(stats, right_name)
    if left is None or right is None or not left.complete or not right.complete:
        return {"name_a": left_name, "name_b": right_name, "status": "INCOMPLETE", "reason": "one or both complete OOF predictors are unavailable"}
    return compare_predictors_bootstrap(left_name, left, right_name, right, draws=draws)


def _pair_verdict(
    comparison: Mapping[str, Any],
    *,
    min_hits: float = 5.0,
    max_delta_ll: float = 0.02,
    min_nonnegative_folds: int | None = None,
    min_supported_classes: int | None = None,
    require_ci_lower_positive: bool = False,
) -> dict[str, Any]:
    if comparison.get("status") != "COMPLETE":
        return {"verdict": "UNAVAILABLE", "comparison": dict(comparison), "gates": {"complete": False}}
    delta_hits = float(comparison["delta_hits"])
    delta_ll = float(comparison["delta_ll"])
    point = delta_hits >= min_hits and delta_ll <= max_delta_ll
    gates: dict[str, Any] = {"complete": True, "min_hits": delta_hits >= min_hits, "max_delta_ll": delta_ll <= max_delta_ll}
    if min_nonnegative_folds is not None:
        folds_a = _find_stats_by_display_name(comparison.get("name_a", ""))
        folds_b = _find_stats_by_display_name(comparison.get("name_b", ""))
        fold_deltas: list[int] = []
        if folds_a is not None and folds_b is not None:
            fold_deltas = [
                int(folds_a.per_fold_hits[key]) - int(folds_b.per_fold_hits[key])
                for key in sorted(set(folds_a.per_fold_hits) & set(folds_b.per_fold_hits))
            ]
        gates["nonnegative_folds"] = sum(value >= 0 for value in fold_deltas) >= min_nonnegative_folds
        gates["fold_deltas"] = fold_deltas
        point = point and bool(gates["nonnegative_folds"])
    if min_supported_classes is not None:
        supported = comparison.get("supported_two_component_classes")
        supported_by_fold = comparison.get("supported_two_component_classes_by_fold")
        if isinstance(supported_by_fold, Mapping):
            values = [int(value) for value in supported_by_fold.values()]
            gates["supported_classes_by_fold"] = supported_by_fold
            gates["supported_classes"] = len(values) == 5 and all(value >= min_supported_classes for value in values)
        else:
            gates["supported_classes"] = supported is not None and int(supported) >= min_supported_classes
        point = point and bool(gates["supported_classes"])
    if comparison.get("backend_mixed"):
        gates["same_backend"] = False
        return {"verdict": "UNAVAILABLE", "comparison": dict(comparison), "gates": gates, "reason": "fresh mechanism contrast has mixed backend provenance"}
    else:
        gates["same_backend"] = True
    ci_pass = float(comparison.get("ci_ba_low", -math.inf)) > 0.0
    if require_ci_lower_positive:
        point = point and ci_pass
    harmful = delta_hits < 0.0 and float(comparison.get("ci_hits_high", math.inf)) < 0.0
    verdict = classify_verdict(available=True, point_pass=point, ci_pass=ci_pass if require_ci_lower_positive else True, negative=harmful)
    return {"verdict": verdict, "comparison": dict(comparison), "gates": gates}


_ACTIVE_STATS_FOR_FOLD_LOOKUP: Mapping[str, PredictorStats] = {}


def _find_stats_by_display_name(name: str) -> PredictorStats | None:
    for key, value in _ACTIVE_STATS_FOR_FOLD_LOOKUP.items():
        if key == name or value.name == name:
            return value
    return None


def _registered_mechanism_comparisons(
    stats: Mapping[str, PredictorStats], draws: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparison_rows: list[dict[str, Any]] = []
    verdicts: dict[str, Any] = {}
    seen: set[tuple[str, str, str, str]] = set()
    seed_values = sorted({match.group(1) for name in stats
                          if (match := re.search(r"@seed-(\d+)", name, flags=re.IGNORECASE))})
    pairs: list[tuple[str, str, str]] = []
    for left, right, label in _MECHANISM_PAIRS:
        seeded_pairs = []
        for seed in seed_values:
            seeded_left, seeded_right = f"{left}@seed-{seed}", f"{right}@seed-{seed}"
            if _find_stats(stats, seeded_left) is not None and _find_stats(stats, seeded_right) is not None:
                seeded_pairs.append((seeded_left, seeded_right, label if seed == "20261207" else f"{label}_seed_{seed}"))
        pairs.extend(seeded_pairs or [(left, right, label)])
    # Each published panel family has its own best-single and track-level LOO
    # names. This recognizes both 4-voter and explicitly named 3-voter panels.
    for panel_name in ("G_r09", "G_r09_3voter"):
        temperature_name = f"{panel_name}_temp"
        if _find_stats(stats, temperature_name) is None:
            continue
        loo_prefix = _normal_name(temperature_name) + "__loo_track_"
        for name in stats:
            normalized = _normal_name(name)
            if normalized.startswith(loo_prefix):
                track = normalized[len(loo_prefix):].upper()
                pairs.append((temperature_name, name, f"{panel_name}_leave_one_out_track_{track}"))
        pairs.append((temperature_name, f"{panel_name}_best_single", f"{panel_name}_panel_vs_best_single"))
    for left, right, label in pairs:
        key = _comparison_key(left, right)
        if key in seen:
            continue
        seen.add(key)
        comp = _comparison_record(left, right, stats, draws)
        comp["contrast_id"] = label
        if label.startswith("C_mixture") and comp.get("status") == "COMPLETE":
            candidate = _find_stats(stats, left)
            if candidate is not None:
                support = candidate.metadata.get("mixture_supported_classes_by_fold")
                if isinstance(support, Mapping):
                    comp["supported_two_component_classes_by_fold"] = dict(support)
                    comp["supported_two_component_classes"] = min((int(value) for value in support.values()), default=None)
        comparison_rows.append(comp)
        if "_leave_one_out_track_" in label:
            verdicts[label] = _pair_verdict(comp, min_hits=1.0, max_delta_ll=math.inf)
        elif label.endswith("_panel_vs_best_single"):
            verdicts[label] = _pair_verdict(comp, min_hits=5.0, max_delta_ll=0.02)
        elif label == "D_temperature_overlay":
            if comp.get("status") != "COMPLETE":
                verdicts[label] = {"verdict": "UNAVAILABLE", "comparison": comp}
            else:
                point = float(comp["delta_ll"]) <= -0.02 and float(comp["delta_hits"]) >= -5.0
                ci = float(comp["ci_ll_high"]) < 0.0
                verdicts[label] = {
                    "verdict": classify_verdict(available=True, point_pass=point, ci_pass=ci),
                    "comparison": comp,
                    "gates": {"delta_ll_le_minus_0_02": float(comp["delta_ll"]) <= -0.02,
                              "lost_at_most_5_hits": float(comp["delta_hits"]) >= -5.0,
                              "paired_ll_ci_upper_below_zero": ci},
                }
        elif label.startswith("A_order"):
            verdicts[label] = _pair_verdict(comp, min_hits=5.0, max_delta_ll=0.02, min_nonnegative_folds=4 if label == "A_order_vs_permuted" else None)
        elif label == "A_conditional_dynamics":
            verdicts[label] = _pair_verdict(comp, min_hits=5.0, max_delta_ll=0.02)
        elif label.startswith("A05") or label.startswith("A06") or label.startswith("B_") or label.startswith("C_") or label.startswith("D_"):
            verdicts[label] = _pair_verdict(
                comp, min_hits=5.0, max_delta_ll=0.02,
                min_supported_classes=9 if label.startswith("C_mixture") else None,
            )
    # Candidate-to-anchor comparisons are registered for every supplied R09 arm.
    for name, predictor in stats.items():
        if not predictor.complete or not _is_r09_candidate(name, predictor.config_id):
            continue
        for anchor in _ANCHOR_NAMES:
            comp = _comparison_record(name, anchor, stats, draws)
            comp["contrast_id"] = f"{name}_vs_{anchor}"
            if _comparison_key(name, anchor) not in seen:
                comparison_rows.append(comp)
                seen.add(_comparison_key(name, anchor))
    # Frozen required archive comparison and primary D04 endpoint.
    for left, right, label in (
        ("r08_Row10_B8", "ref_C9", "Row10_B8_vs_C9"),
        ("R09-D04_temp__B8_overlay", "r08_Row10_B8", "primary_D04_temp_B8_vs_Row10_B8"),
        ("R09-D04_temp__B8_overlay", "R09-D04__B8_overlay", "D04_temp_overlay_vs_raw_overlay"),
    ):
        comp = _comparison_record(left, right, stats, draws)
        comp["contrast_id"] = label
        if _comparison_key(left, right) not in seen:
            comparison_rows.append(comp)
            seen.add(_comparison_key(left, right))
        if label == "primary_D04_temp_B8_vs_Row10_B8":
            verdicts[label] = _pair_verdict(comp, min_hits=1.0, max_delta_ll=math.inf)
    return comparison_rows, verdicts


def _is_r09_candidate(name: str, config_id: str) -> bool:
    text = f"{name} {config_id}".casefold()
    return "r09" in text or bool(re.search(r"(?:^|[^a-z])(?:a0[1-6]|b0[1-3]|c0[1-5]|d0[1-4])", text)) or "g_r09" in text


def _practical_confirmation(
    candidate: PredictorStats | None,
    row10: PredictorStats | None,
    comparison: Mapping[str, Any] | None,
    *,
    second_seed_positive: bool = False,
) -> dict[str, Any]:
    if candidate is None or row10 is None or not candidate.complete or not row10.complete or not comparison or comparison.get("status") != "COMPLETE":
        return {"verdict": "UNAVAILABLE", "gates": {"complete": False}}
    class_losses = row10.per_class_hits - candidate.per_class_hits
    family_losses = {
        family: (float(row10.family_recall.get(family, 0.0)) - float(candidate.family_recall.get(family, 0.0))) * 100.0
        for family in set(row10.family_recall) | set(candidate.family_recall)
    }
    fold_deltas = [
        int(candidate.per_fold_hits[fold]) - int(row10.per_fold_hits[fold])
        for fold in sorted(set(candidate.per_fold_hits) & set(row10.per_fold_hits))
    ]
    stable = sum(value >= 0 for value in fold_deltas) >= 4 or bool(second_seed_positive)
    gates = {
        "hits_at_least_420": int(candidate.hits) >= 420,
        "gain_at_least_9": float(comparison["delta_hits"]) >= 9.0,
        "delta_ll_at_most_0_02": float(comparison["delta_ll"]) <= 0.02,
        "max_single_class_loss_at_most_5": int(np.max(class_losses)) <= 5,
        "max_family_recall_loss_pp_at_most_5": max(family_losses.values(), default=0.0) <= 5.0,
        "fold_or_seed_stability": stable,
        "fold_hit_deltas": fold_deltas,
        "max_class_loss": int(np.max(class_losses)),
        "max_family_recall_loss_pp": float(max(family_losses.values(), default=0.0)),
    }
    point = all(gates[key] for key in (
        "hits_at_least_420", "gain_at_least_9", "delta_ll_at_most_0_02",
        "max_single_class_loss_at_most_5", "max_family_recall_loss_pp_at_most_5", "fold_or_seed_stability",
    ))
    return {
        "verdict": classify_verdict(available=True, point_pass=point),
        "confirmation_status": "PASS" if point else "FAIL",
        "gates": gates,
    }


def _strong_evidence(
    candidate: PredictorStats | None,
    comparison: Mapping[str, Any] | None,
    practical: Mapping[str, Any],
    *,
    same_backend_mechanism_pass: bool,
) -> dict[str, Any]:
    if candidate is None or not candidate.complete or not comparison or comparison.get("status") != "COMPLETE":
        return {"verdict": "UNAVAILABLE", "gates": {"complete": False}}
    gates = {
        "hits_at_least_423": int(candidate.hits) >= 423,
        "balanced_accuracy_at_least_0_47": float(candidate.ba) >= 0.47,
        "paired_ba_ci_lower_above_zero": float(comparison["ci_ba_low"]) > 0.0,
        "practical_quality_limits": practical.get("verdict") == "PASS",
        "same_backend_mechanism_pass": bool(same_backend_mechanism_pass) and not bool(comparison.get("backend_mixed")),
    }
    point = all(gates.values())
    ci = gates["paired_ba_ci_lower_above_zero"]
    return {"verdict": classify_verdict(available=True, point_pass=point, ci_pass=ci), "gates": gates}


def _all_hypothesis_verdicts(
    stats: Mapping[str, PredictorStats],
    comparisons: Sequence[Mapping[str, Any]],
    mechanism_verdicts: Mapping[str, Any],
) -> dict[str, Any]:
    comparison_by_key = {(str(row.get("name_a")), str(row.get("name_b"))): row for row in comparisons}
    def pair(left: str, right: str) -> Mapping[str, Any] | None:
        return comparison_by_key.get((left, right))
    row10 = _find_stats(stats, "r08_Row10_B8")
    result: dict[str, Any] = {"mechanisms": dict(mechanism_verdicts)}
    for name, predictor in stats.items():
        if not _is_r09_candidate(name, predictor.config_id):
            continue
        comp = pair(name, "r08_Row10_B8")
        if comp is None:
            comp = _comparison_record(name, "r08_Row10_B8", stats, fixed_prompt_bootstrap_draws(predictor.n_prompts) if predictor.complete else np.empty((0, 0), dtype=np.int64))
        practical = _practical_confirmation(predictor, row10, comp)
        normalized_name = _normal_name(name)
        if normalized_name.startswith("g_r09"):
            mechanism_prefix = "G_"
        else:
            track_match = re.search(r"(?:^|_)r?([abcd])0[1-6]", normalized_name)
            mechanism_prefix = f"{track_match.group(1).upper()}_" if track_match else ""
        mechanism_pass = any(
            key.startswith(mechanism_prefix)
            and row.get("verdict") == "PASS"
            and row.get("comparison", {}).get("backend_mixed") is False
            for key, row in mechanism_verdicts.items()
            if mechanism_prefix and isinstance(row, Mapping)
        )
        second_seed_positive = False
        seed_match = re.search(r"@seed-(\d+)", name, flags=re.IGNORECASE)
        if seed_match and seed_match.group(1) == "20261207" and row10 is not None and row10.complete:
            primary_name = re.sub(r"@seed-\d+", "", name, flags=re.IGNORECASE)
            for other_name, other in stats.items():
                other_seed = re.search(r"@seed-(\d+)", other_name, flags=re.IGNORECASE)
                if (
                    other_seed
                    and other_seed.group(1) != "20261207"
                    and other_seed.group(1) != seed_match.group(1)
                    and re.sub(r"@seed-\d+", "", other_name, flags=re.IGNORECASE) == primary_name
                    and other.complete
                ):
                    second_seed_positive = second_seed_positive or int(other.hits) > int(row10.hits)
        practical = _practical_confirmation(
            predictor, row10, comp, second_seed_positive=second_seed_positive,
        )
        result.setdefault("candidates", {})[name] = {
            "practical_confirmation": practical,
            "strong_evidence": _strong_evidence(
                predictor, comp, practical, same_backend_mechanism_pass=mechanism_pass,
            ),
        }
    # Broad §2 mechanism families summarize only their required registered subgates.
    for family_prefix in ("A_", "B_", "C_", "D_", "G_"):
        family = {key: value for key, value in mechanism_verdicts.items() if key.startswith(family_prefix)}
        if family:
            states = [item.get("verdict", "UNAVAILABLE") for item in family.values()]
            if all(value == "PASS" for value in states):
                status = "PASS"
            elif any(value == "NEGATIVE" for value in states):
                status = "NEGATIVE"
            elif all(value == "UNAVAILABLE" for value in states):
                status = "UNAVAILABLE"
            elif any(value == "IMPRECISE" for value in states):
                status = "IMPRECISE"
            else:
                status = "POINT_MISS"
            result[family_prefix.rstrip("_")] = {"verdict": status, "subgates": family}
    return result


def _row_source(
    source: Any,
    reference: pd.DataFrame,
    *,
    name: str,
    expected_n: int,
    prob_floor: float,
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    metadata: dict[str, Any] = {}
    if source is None:
        return None, metadata, "predictor not supplied"
    if isinstance(source, Mapping) and str(source.get("status", "")).upper() in {"INCOMPLETE", "PILOT_STOPPED", "CAP_REFUSED"}:
        metadata = {str(key): value for key, value in source.items() if key not in {"oof", "probabilities", "records"}}
        return None, metadata, str(source.get("reason", "source is incomplete"))
    if isinstance(source, PredictorStats):
        if not source.complete:
            return None, dict(source.metadata), source.reason or "source is incomplete"
        if source.n_rows != expected_n:
            raise ValueError(f"{name} predictor stats row count is incomplete")
        return source.probabilities.copy(), dict(source.metadata), None
    frame: pd.DataFrame | None = None
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
        metadata.update({key: frame.attrs[key] for key in (
            "backend", "backend_by_fold", "backend_profile", "mixture_supported_classes_by_fold",
        ) if key in frame.attrs})
    elif isinstance(source, Mapping) and isinstance(source.get("oof"), pd.DataFrame):
        frame = source["oof"].copy()
        metadata.update({str(key): value for key, value in source.items() if key not in {"oof", "probabilities"}})
        metadata.update({key: frame.attrs[key] for key in (
            "backend", "backend_by_fold", "backend_profile", "mixture_supported_classes_by_fold",
        ) if key in frame.attrs})
    elif isinstance(source, Mapping) and "probabilities" in source:
        raw = np.asarray(source["probabilities"], dtype=np.float64)
        metadata.update({str(key): value for key, value in source.items() if key != "probabilities"})
        if raw.shape != (expected_n, NUM_CLASSES):
            raise ValueError(f"{name} probabilities are misaligned or incomplete")
        return canonicalize_probability_matrix(raw, prob_floor=prob_floor), metadata, None
    else:
        raw = np.asarray(source, dtype=np.float64)
        if raw.shape != (expected_n, NUM_CLASSES):
            raise ValueError(f"{name} probabilities are misaligned or incomplete")
        return canonicalize_probability_matrix(raw, prob_floor=prob_floor), metadata, None
    if not {"id", "prompt_id"}.issubset(frame.columns):
        raise ValueError(f"{name} OOF table requires id and prompt_id")
    ids = frame["id"].astype("string")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{name} OOF IDs must be nonempty and unique")
    ref_ids = reference["id"].astype(str).tolist()
    if len(frame) != expected_n or set(ids.astype(str).tolist()) != set(ref_ids):
        raise ValueError(f"{name} OOF IDs must exactly cover all {expected_n} reference rows")
    frame["id"] = ids.astype(str)
    aligned = frame.set_index("id", drop=False).loc[ref_ids].reset_index(drop=True)
    if not np.array_equal(aligned["prompt_id"].astype(str).to_numpy(), reference["prompt_id"].astype(str).to_numpy()):
        raise ValueError(f"{name} prompt IDs do not align by passage ID")
    if any(column in aligned.columns for column in ("y_true", "model", "label")):
        if not np.array_equal(_labels_from_frame(aligned), _labels_from_frame(reference)):
            raise ValueError(f"{name} labels do not align by passage ID")
    if "fold" in reference.columns:
        candidate_fold = next((key for key in ("fold", "r06_dev_fold", "dev_fold") if key in aligned.columns), None)
        if candidate_fold is not None and not np.array_equal(
            pd.to_numeric(aligned[candidate_fold], errors="raise").to_numpy(dtype=np.int64),
            reference["fold"].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"{name} fold IDs do not align by passage ID")
    raw = _probability_values(aligned)
    if raw.shape != (expected_n, NUM_CLASSES):
        raise ValueError(f"{name} probabilities are malformed")
    return canonicalize_probability_matrix(raw, prob_floor=prob_floor), metadata, None


def _anchor_arrays(archived_replay: Mapping[str, Any]) -> dict[str, np.ndarray]:
    raw = archived_replay.get("probabilities", {})
    if not isinstance(raw, Mapping):
        raise ValueError("archived replay probabilities must be a mapping")
    aliases = {
        "ref_7g": ("7g", "ref_7g"),
        "ref_B8": ("B8", "ref_B8"),
        "ref_C9": ("C9", "ref_C9"),
        "r08_Row10_B8": ("Row10+B8", "r08_Row10_B8"),
        "r08_Row06_B8": ("Row06+B8", "r08_Row06_B8"),
        "r08_Row07_standalone": ("Row07", "r08_Row07_standalone"),
    }
    output: dict[str, np.ndarray] = {}
    for name, possibilities in aliases.items():
        for key in possibilities:
            if key in raw:
                output[name] = np.asarray(raw[key], dtype=np.float64)
                break
    return output


def _align_archive_matrix(
    matrix: Any,
    archive_reference: pd.DataFrame | None,
    reference: pd.DataFrame,
) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (len(reference), NUM_CLASSES):
        raise ValueError("archived probability matrix is misaligned or incomplete")
    if archive_reference is None:
        return values
    if "id" not in archive_reference.columns or archive_reference["id"].astype(str).duplicated().any():
        raise ValueError("archived reference IDs must be unique")
    archive_ids = archive_reference["id"].astype(str).tolist()
    target_ids = reference["id"].astype(str).tolist()
    if len(archive_ids) != len(target_ids) or set(archive_ids) != set(target_ids):
        raise ValueError("archived reference IDs do not exactly match the evaluation reference")
    lookup = {row_id: i for i, row_id in enumerate(archive_ids)}
    return values[np.asarray([lookup[row_id] for row_id in target_ids], dtype=np.int64)]


def _verify_anchor_pins(stats: Mapping[str, PredictorStats]) -> None:
    expected = {
        "ref_7g": 371, "ref_B8": 384, "ref_C9": 406,
        "r08_Row10_B8": 411, "r08_Row06_B8": 405,
        "r08_Row07_standalone": 377,
    }
    for name, hits in expected.items():
        predictor = stats.get(name)
        if predictor is not None and predictor.complete and predictor.n_rows == 900 and predictor.hits != hits:
            raise ValueError(f"archived anchor {name} does not match its frozen hit pin")
    row10 = stats.get("r08_Row10_B8")
    if row10 is not None and row10.complete and row10.n_rows == 900 and not np.isclose(
        row10.ll, contracts.ROW10_B8_LL_PIN, atol=1e-12, rtol=0.0,
    ):
        raise ValueError("archived Row10+B8 LL does not match its frozen pin")


def _enrich_archived_anchor_inputs(
    archive: Mapping[str, Any], reference: pd.DataFrame, project_root: pathlib.Path,
) -> dict[str, Any]:
    """Add the separately archived Row07 OOF and fixed B8 voter roster."""
    enriched = dict(archive)
    probabilities = dict(archive.get("probabilities", {}))
    enriched["probabilities"] = probabilities
    if not isinstance(archive.get("dev"), pd.DataFrame):
        return enriched
    if archive.get("b8_voter_probs") is None or "Row07" not in probabilities:
        from whatsllm.experiments.r08 import factorial

        replay = factorial.verify_archived_r07_replay(project_root)
        if archive.get("b8_voter_probs") is None:
            enriched["b8_voter_probs"] = replay.get("b8_voters")
        if "Row07" not in probabilities:
            manifests: list[tuple[int, pathlib.Path, Mapping[str, Any]]] = []
            oof_paths: list[tuple[int, pathlib.Path, str]] = []
            for fold in range(5):
                manifest_path = pathlib.Path(
                    f"runs/NTL-R08/attempt-00/oof/r08_07_f1_encoders_learned/seed-20261207/fold-{fold}.manifest.json"
                )
                checked_manifest = contracts.validate_artifact_path(
                    manifest_path, "r08_manifest_json", project_root=project_root,
                )
                manifest = contracts.load_validated_json(checked_manifest, "r08_manifest_json", project_root=project_root)
                if not isinstance(manifest, Mapping) or manifest.get("schema_version") != "ntl_r08_fit_oof_manifest_v1":
                    raise ValueError(f"Invalid archived R08 Row07 OOF manifest for fold {fold}")
                if manifest.get("split_sha256") != contracts.R06_SPLIT_SHA256 or int(manifest.get("fold", -1)) != fold:
                    raise ValueError(f"Archived R08 Row07 split/fold mismatch for fold {fold}")
                artifacts = manifest.get("artifacts")
                if not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], Mapping):
                    raise ValueError(f"Archived R08 Row07 artifact list is invalid for fold {fold}")
                record = artifacts[0]
                if record.get("role") != "r08_oof_parquet":
                    raise ValueError(f"Archived R08 Row07 role mismatch for fold {fold}")
                digest = str(record.get("sha256", ""))
                if len(digest) != 64 or any(char not in "0123456789abcdefABCDEF" for char in digest):
                    raise ValueError(f"Archived R08 Row07 digest is invalid for fold {fold}")
                path = contracts.validate_artifact_path(record.get("path", ""), "r08_oof_parquet", project_root=project_root)
                manifests.append((fold, checked_manifest, manifest))
                oof_paths.append((fold, path, digest))
            parts: list[pd.DataFrame] = []
            for fold, path, digest in oof_paths:
                part = contracts.load_validated_parquet(path, "r08_oof_parquet", project_root=project_root, expected_sha256=digest)
                fold_rows = reference.loc[pd.to_numeric(reference["fold"], errors="raise").eq(fold)]
                aligned = factorial._align_oof_frame(fold_rows, part, source=f"Row07/fold-{fold}")
                if len(aligned) != 180:
                    raise ValueError(f"Archived R08 Row07 fold {fold} must contain 180 rows")
                if "fold" in aligned.columns and not pd.to_numeric(aligned["fold"], errors="raise").eq(fold).all():
                    raise ValueError(f"Archived R08 Row07 fold {fold} contains mismatched fold IDs")
                parts.append(aligned)
            row07 = pd.concat(parts, ignore_index=True).sort_values("id", kind="mergesort").reset_index(drop=True)
            if len(row07) != 900 or row07["id"].astype(str).duplicated().any():
                raise ValueError("Archived R08 Row07 OOF must cover the complete 900-row reference")
            aligned_all = factorial._align_oof_frame(reference, row07, source="Row07")
            probabilities["Row07"] = _probability_values(aligned_all)
            enriched["dev"] = reference
    return enriched


def _overlay_name(name: str) -> str:
    return f"{name}__B8_overlay"


def _registered_overlay_config(config_id: str, registry: Mapping[str, Any]) -> bool:
    for entry in registry.get("frozen_base_configs", []):
        if str(entry.get("config_id", "")).casefold() == str(config_id).casefold():
            return bool(entry.get("b8_overlay", entry.get("overlay_with_B8", False)))
    return False


def _canonicalize_b8_voters(
    b8_voter_probs: Sequence[Any] | np.ndarray,
    *,
    expected_n: int,
    prob_floor: float,
) -> list[np.ndarray]:
    if isinstance(b8_voter_probs, np.ndarray) and b8_voter_probs.ndim == 3:
        if b8_voter_probs.shape != (expected_n, 8, NUM_CLASSES):
            raise ValueError("B8 member probabilities must have shape (N,8,18)")
        values = [b8_voter_probs[:, index, :] for index in range(8)]
    else:
        values = list(b8_voter_probs)
    if len(values) != 8:
        raise ValueError("fixed B8 overlay requires exactly eight aligned voters")
    output = [canonicalize_probability_matrix(value, prob_floor=prob_floor) for value in values]
    if any(value.shape != (expected_n, NUM_CLASSES) for value in output):
        raise ValueError("B8 voter matrices must align exactly to the reference")
    return output


def _stats_to_row(name: str, predictor: PredictorStats) -> dict[str, Any]:
    base = {
        "name": name,
        "config_id": predictor.config_id,
        "status": predictor.status,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    if not predictor.complete:
        return {**base, "reason": predictor.reason, "backend_profile": list(_backend_profile(predictor))}
    return {
        **base,
        "backend_profile": list(_backend_profile(predictor)),
        "n_rows": predictor.n_rows,
        "n_prompts": predictor.n_prompts,
        "hits": predictor.hits,
        "balanced_accuracy_18": predictor.ba,
        "six_family_accuracy": predictor.six_family_accuracy,
        "macro_f1": predictor.macro_f1,
        "multi_class_log_loss": predictor.ll,
        "family_hits": predictor.family_hits,
        "within_family_errors": predictor.within_family_errors,
        "cross_family_errors": predictor.cross_family_errors,
        "per_fold_hits": predictor.per_fold_hits,
        "per_fold_ba": predictor.per_fold_ba,
        "per_fold_ll": predictor.per_fold_ll,
        "top3_oracle_acc": predictor.top3_oracle_acc,
        "top5_oracle_acc": predictor.top5_oracle_acc,
        "directional_targets": predictor.directional_targets,
        "four_target_class_hits": predictor.four_target_class_hits,
        "family_recall": predictor.family_recall,
        "slices": predictor.slices,
        "net_rescue_loss_vs_r08_Row10_B8": predictor.net_rescue_loss_vs_row10,
        "net_rescue_loss_vs_ref_C9": predictor.net_rescue_loss_vs_c9,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, PredictorStats):
        return _stats_to_row(value.name, value)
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


def _safe_digest_mapping(value: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(name): digest.casefold()
        for name, raw_digest in value.items()
        if isinstance(raw_digest, str)
        and re.fullmatch(r"[0-9a-fA-F]{64}", raw_digest)
        for digest in (raw_digest,)
    }


def _safe_backend_events(events: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    allowed = {
        "stage", "status", "reason_code", "backend", "device", "physical_gpu", "evaluator",
        "cache_sha256", "manifest_sha256", "snapshot_sha256", "elapsed_seconds", "peak_vram_bytes",
    }
    output: list[dict[str, Any]] = []
    for event in events or ():
        if not isinstance(event, Mapping):
            continue
        item = {str(key): _json_safe(value) for key, value in event.items() if str(key) in allowed}
        for key in ("cache_sha256", "manifest_sha256", "snapshot_sha256"):
            if key in item and (not isinstance(item[key], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", item[key])):
                item.pop(key)
        output.append(item)
    return output


def _csv_bytes(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean: dict[str, Any] = {}
        for key in fieldnames:
            value = _json_safe(row.get(key))
            clean[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value
        writer.writerow(clean)
    return stream.getvalue().encode("utf-8")


def _publish_csv(path: pathlib.Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str], *, project_root: str | pathlib.Path) -> str:
    root = contracts._project_root(project_root)
    supplied = pathlib.Path(path).expanduser()
    if supplied.is_absolute():
        lexical_root = pathlib.Path(os.path.abspath(os.fspath(pathlib.Path(project_root).expanduser())))
        lexical_supplied = pathlib.Path(os.path.abspath(os.fspath(supplied)))
        try:
            target = root / lexical_supplied.relative_to(lexical_root)
        except ValueError:
            target = lexical_supplied
    else:
        target = root / supplied
    allowed_root = root / "research/NTL-R09"
    try:
        target.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError("Aggregate CSV paths must remain under research/NTL-R09") from exc
    if target.suffix.casefold() != ".csv":
        raise ValueError("Aggregate CSV artifacts must use a .csv suffix")
    return contracts._write_immutable_bytes(_csv_bytes(rows, fields), target, allowed_root, root)


def _publish_json(path: pathlib.Path, value: Mapping[str, Any], *, project_root: str | pathlib.Path) -> str:
    return contracts.write_immutable_json(path, value, "r09_report_json", project_root=project_root)


def emit_r09_aggregates(
    stats: Mapping[str, PredictorStats],
    comparisons: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    *,
    output_dir: str | pathlib.Path,
    project_root: str | pathlib.Path = ".",
    mechanism_ablation: Mapping[str, Any] | None = None,
    run_manifest_path: str | pathlib.Path | None = None,
) -> dict[str, str]:
    """Publish the six aggregate-only R09 reports through immutable lanes."""
    target = pathlib.Path(output_dir)
    if not target.is_absolute():
        target = pathlib.Path(project_root).resolve() / target
    metric_rows = [_stats_to_row(name, stats[name]) for name in sorted(stats)]
    metric_fields = (
        "name", "config_id", "status", "reason", "backend_profile", "n_rows", "n_prompts",
        "hits", "balanced_accuracy_18", "six_family_accuracy", "macro_f1", "multi_class_log_loss", "family_hits",
        "within_family_errors", "cross_family_errors", "per_fold_hits", "per_fold_ba", "per_fold_ll",
        "top3_oracle_acc", "top5_oracle_acc", "directional_targets", "four_target_class_hits",
        "family_recall", "slices", "net_rescue_loss_vs_r08_Row10_B8", "net_rescue_loss_vs_ref_C9",
        "scope_tag", "submission_clearance",
    )
    paired_rows = [
        {**dict(row), "scope_tag": SCOPE_TAG, "submission_clearance": SUBMISSION_CLEARANCE}
        for row in comparisons
    ]
    paired_fields = (
        "contrast_id", "name_a", "name_b", "status", "reason", "delta_ba", "delta_hits", "delta_ll",
        "ci_low", "ci_high", "ci_ba_low", "ci_ba_high", "ci_hits_low", "ci_hits_high",
        "ci_ll_low", "ci_ll_high", "frac_pos", "frac_neg", "frac_tie", "frac_ll_neg",
        "n_prompts", "n_draws", "seed", "self_comparison", "backend_mixed", "eligibility",
        "backend_profile_a", "backend_profile_b", "scope_tag", "submission_clearance",
    )
    per_class_rows: list[dict[str, Any]] = []
    confusion: dict[str, Any] = {
        "schema_version": "ntl_r09_aggregate_confusion_v1",
        "classes": list(contracts.LABELS),
        "predictors": {},
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    for name, predictor in sorted(stats.items()):
        if not predictor.complete:
            continue
        confusion["predictors"][name] = predictor.confusion_18x18.astype(int).tolist()
        for index, label in enumerate(contracts.LABELS):
            per_class_rows.append({
                "name": name, "class": label, "rows": int(predictor.per_class_rows[index]),
                "hits": int(predictor.per_class_hits[index]), "recall": float(predictor.per_class_recall[label]),
                "scope_tag": SCOPE_TAG, "submission_clearance": SUBMISSION_CLEARANCE,
            })
    paths = {
        "metrics.csv": target / "metrics.csv",
        "paired_bootstrap.csv": target / "paired_bootstrap.csv",
        "per_class.csv": target / "per_class.csv",
        "aggregate_confusion.json": target / "aggregate_confusion.json",
        "mechanism_ablation.json": target / "mechanism_ablation.json",
    }
    digests: dict[str, str] = {}
    digests["metrics.csv"] = _publish_csv(paths["metrics.csv"], metric_rows, metric_fields, project_root=project_root)
    digests["paired_bootstrap.csv"] = _publish_csv(paths["paired_bootstrap.csv"], paired_rows, paired_fields, project_root=project_root)
    digests["per_class.csv"] = _publish_csv(
        paths["per_class.csv"], per_class_rows,
        ("name", "class", "rows", "hits", "recall", "scope_tag", "submission_clearance"),
        project_root=project_root,
    )
    digests["aggregate_confusion.json"] = _publish_json(paths["aggregate_confusion.json"], confusion, project_root=project_root)
    mechanism_doc = {
        "schema_version": "ntl_r09_mechanism_ablation_v1",
        "aggregate_only": True,
        "mechanisms": _json_safe(dict(mechanism_ablation or {})),
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
        "raw_text_emitted": False,
        "row_level_oof_or_labels_emitted": False,
    }
    digests["mechanism_ablation.json"] = _publish_json(paths["mechanism_ablation.json"], mechanism_doc, project_root=project_root)
    report_doc = {
        **dict(report),
        "schema_version": "ntl_r09_evaluation_report_v1",
        "aggregate_only": True,
        "raw_text_emitted": False,
        "row_level_oof_or_labels_emitted": False,
        "file_sha256": dict(digests),
        "checksum_note": "Sibling aggregate digests exclude report.json to avoid a self-referential checksum.",
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    report_path = target / "report.json"
    report_digest = _publish_json(report_path, report_doc, project_root=project_root)
    digests["report.json"] = report_digest
    if run_manifest_path is not None:
        manifest_target = pathlib.Path(run_manifest_path)
        if not manifest_target.is_absolute():
            manifest_target = pathlib.Path(project_root).resolve() / manifest_target
        manifest = {
            "schema_version": "ntl_r09_run_manifest_v1",
            "evaluator_version": EVALUATOR_VERSION,
            "aggregate_paths": {name: str(target / name) for name in digests},
            "aggregate_sha256": dict(digests),
            "sanitized_bundle_manifest": {
                "included_aggregates": list(digests),
                "contains_raw_text": False,
                "contains_row_level_oof_or_labels": False,
                "contains_secrets": False,
            },
            "scope_tag": SCOPE_TAG,
            "submission_clearance": SUBMISSION_CLEARANCE,
        }
        _publish_json(manifest_target, manifest, project_root=project_root)
    return digests


def _add_archive_stats(
    stats: dict[str, PredictorStats],
    reference: pd.DataFrame,
    archive: Mapping[str, Any],
    *,
    expected_n: int,
    prob_floor: float,
) -> None:
    arrays = _anchor_arrays(archive)
    archive_ref = archive.get("dev") if isinstance(archive.get("dev"), pd.DataFrame) else None
    for name, raw in arrays.items():
        aligned_raw = _align_archive_matrix(raw, archive_ref, reference)
        canonical = canonicalize_probability_matrix(aligned_raw, prob_floor=prob_floor)
        stats[name] = _compute_canonical_stats(
            reference, canonical, name=name, config_id=name,
            metadata={"backend_profile": ("ARCHIVED_FROZEN",), "source": "verified_archived_anchor"},
        )
    if "r08_Row06_B8" not in stats and "Row06" in archive.get("probabilities", {}) and archive.get("b8_voter_probs") is not None:
        voters = _canonicalize_b8_voters(archive["b8_voter_probs"], expected_n=expected_n, prob_floor=prob_floor)
        row06 = _align_archive_matrix(archive["probabilities"]["Row06"], archive_ref, reference)
        row06_canonical = canonicalize_probability_matrix(row06, prob_floor=prob_floor)
        overlay = _log_pool_canonical([*voters, row06_canonical])
        stats["r08_Row06_B8"] = _compute_canonical_stats(
            reference, overlay, name="r08_Row06_B8", config_id="r08_Row06_B8",
            metadata={"backend_profile": ("ARCHIVED_FROZEN",), "source": "verified_archived_anchor"},
        )
    _verify_anchor_pins(stats)


def _set_rescue_loss(stats: Mapping[str, PredictorStats]) -> None:
    for candidate in stats.values():
        if not candidate.complete:
            continue
        for baseline_name, key in (("r08_Row10_B8", "net_rescue_loss_vs_row10"), ("ref_C9", "net_rescue_loss_vs_c9")):
            baseline = _find_stats(stats, baseline_name)
            if baseline is None or not baseline.complete or baseline.n_rows != candidate.n_rows:
                continue
            y_pred_a = candidate.y_pred
            y_pred_b = baseline.y_pred
            # Both objects share the same canonical reference and row order.
            true = np.asarray([_encode_label(value) for value in _reference_labels_cache], dtype=np.int64) if _reference_labels_cache else None
            if true is None or len(true) != candidate.n_rows:
                continue
            correct_a = y_pred_a == true
            correct_b = y_pred_b == true
            rescue = int(np.count_nonzero(~correct_b & correct_a))
            loss = int(np.count_nonzero(correct_b & ~correct_a))
            getattr(candidate, key).update({"rescues": rescue, "losses": loss, "net": rescue - loss})


_reference_labels_cache: tuple[int, ...] = ()


def _create_registered_overlays(
    stats: dict[str, PredictorStats],
    registry: Mapping[str, Any],
    b8_voters: Sequence[np.ndarray] | None,
) -> None:
    if b8_voters is None:
        return
    entries = registry.get("frozen_base_configs", [])
    for name, arm in list(stats.items()):
        if not arm.complete or name.endswith("__B8_overlay"):
            continue
        base = arm.config_id.split("@seed-")[0]
        if not _registered_overlay_config(base, registry):
            continue
        def overlay_key(value: str) -> tuple[str, str]:
            seed_match = re.search(r"@seed-(\d+)", str(value), flags=re.IGNORECASE)
            return _normal_name(value), "" if seed_match is None else seed_match.group(1)
        if any(overlay_key(existing) == overlay_key(_overlay_name(name)) for existing in stats):
            continue
        if any(value.shape != arm.probabilities.shape for value in b8_voters):
            raise ValueError("fixed B8 voters do not align with the R09 arm")
        pooled = _log_pool_canonical([*b8_voters, arm.probabilities])
        overlay_name = _overlay_name(name)
        metadata = {**arm.metadata, "fixed_b8_overlay": True}
        stats[overlay_name] = _compute_canonical_stats(
            _CURRENT_REFERENCE, pooled, name=overlay_name, config_id=overlay_name, metadata=metadata,
        )


_CURRENT_REFERENCE: pd.DataFrame | None = None


def evaluate_r09_run(
    predictors: Mapping[str, Any],
    *,
    project_root: str | pathlib.Path = ".",
    output_dir: str | pathlib.Path | None = None,
    registry_path: str | pathlib.Path = "research/NTL-R09/EXPERIMENT_REGISTRY.json",
    registry: Mapping[str, Any] | tuple[Mapping[str, Any], str] | None = None,
    reference: pd.DataFrame | None = None,
    expected_n: int | None = None,
    archived_replay: Mapping[str, Any] | None = None,
    b8_voter_probs: Sequence[Any] | np.ndarray | None = None,
    backend_log: Sequence[Mapping[str, Any]] | None = None,
    cache_digests: Mapping[str, Any] | None = None,
    oof_inventory_sha256: str | None = None,
    resource_ledger_path: str | pathlib.Path | None = None,
    run_manifest_path: str | pathlib.Path | None = None,
    prob_floor: float = PROB_FLOOR,
) -> dict[str, Any]:
    """Evaluate verified OOFs, registered overlays, contrasts, and verdicts."""
    global _reference_labels_cache, _CURRENT_REFERENCE, _ACTIVE_STATS_FOR_FOLD_LOOKUP
    root = pathlib.Path(project_root).expanduser().resolve()
    if reference is None:
        reference = contracts.verify_split_and_admission_r09(root)["dev"]
    expected_n = len(reference) if expected_n is None else int(expected_n)
    ref, _reference_order = _canonical_reference(reference, expected_n=expected_n)
    reference = ref
    _CURRENT_REFERENCE = reference
    _reference_labels_cache = tuple(_labels_from_frame(reference).tolist())
    if registry is None:
        registry_value, registry_sha = contracts.load_r09_registry(registry_path, project_root=root)
    elif isinstance(registry, tuple):
        registry_value, registry_sha = registry
    else:
        registry_value, registry_sha = registry, "IN_MEMORY"
    if archived_replay is None:
        archived_replay = contracts.verify_r09_archived_anchors(root)
    archived_replay = _enrich_archived_anchor_inputs(archived_replay, reference, root)
    stats: dict[str, PredictorStats] = {}
    predictor_arrays: dict[str, np.ndarray] = {}
    for name, source in predictors.items():
        array, metadata, issue = _row_source(source, reference, name=str(name), expected_n=expected_n, prob_floor=prob_floor)
        if issue is not None or array is None:
            stats[str(name)] = _empty_stats(str(name), str(name), issue or "incomplete OOF", metadata)
            continue
        if array.shape != (expected_n, NUM_CLASSES):
            raise ValueError(f"{name} probabilities are misaligned or incomplete")
        predictor_arrays[str(name)] = array
        # Input frames and raw arrays are canonicalized in _row_source exactly once.
        stats[str(name)] = _compute_canonical_stats(reference, array, name=str(name), config_id=str(metadata.get("config_id", name)), metadata=metadata)
    _add_archive_stats(stats, reference, archived_replay, expected_n=expected_n, prob_floor=prob_floor)
    b8_voters = None if b8_voter_probs is None else _canonicalize_b8_voters(b8_voter_probs, expected_n=expected_n, prob_floor=prob_floor)
    if b8_voters is None and archived_replay.get("b8_voter_probs") is not None:
        b8_voters = _canonicalize_b8_voters(archived_replay["b8_voter_probs"], expected_n=expected_n, prob_floor=prob_floor)
    _create_registered_overlays(stats, registry_value, b8_voters)
    _ACTIVE_STATS_FOR_FOLD_LOOKUP = stats
    _set_rescue_loss(stats)
    draws = fixed_prompt_bootstrap_draws(len(reference) // NUM_CLASSES, num_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    comparisons, mechanism_verdicts = _registered_mechanism_comparisons(stats, draws)
    hypotheses = _all_hypothesis_verdicts(stats, comparisons, mechanism_verdicts)
    primary_name = _find_stats(stats, "R09-D04_temp__B8_overlay")
    primary_comparison = _comparison_record("R09-D04_temp__B8_overlay", "r08_Row10_B8", stats, draws)
    ledger_path = None
    if resource_ledger_path is not None:
        resolved_ledger_path = pathlib.Path(resource_ledger_path).expanduser().resolve()
        try:
            ledger_path = resolved_ledger_path.relative_to(root).as_posix()
        except ValueError:
            ledger_path = resolved_ledger_path.name
    report = {
        "schema_version": "ntl_r09_evaluation_v1",
        "evaluator_version": EVALUATOR_VERSION,
        "registry_sha256": registry_sha,
        "split_sha256": contracts.R06_SPLIT_SHA256,
        "expected_rows": expected_n,
        "prompt_count": len(reference) // NUM_CLASSES,
        "bootstrap": {"rng": "numpy.random.Generator(PCG64)", "seed": BOOTSTRAP_SEED,
                      "draws": BOOTSTRAP_DRAWS, "prompts_per_draw": len(reference) // NUM_CLASSES,
                      "integer_hit_sum_first": True, "prob_floor": float(prob_floor)},
        "primary_contrast": primary_comparison,
        "primary_predictor_hits": None if primary_name is None or not primary_name.complete else int(primary_name.hits),
        "hypothesis_verdicts": hypotheses,
        "backend_log": _safe_backend_events(backend_log),
        "cache_digests": _safe_digest_mapping(cache_digests),
        "oof_inventory_sha256": (oof_inventory_sha256.casefold() if isinstance(oof_inventory_sha256, str) and re.fullmatch(r"[0-9a-fA-F]{64}", oof_inventory_sha256) else None),
        "resource_ledger_path": ledger_path,
        "predictor_count": len(stats),
        "complete_predictor_count": sum(value.complete for value in stats.values()),
        "raw_text_emitted": False,
        "row_level_oof_or_labels_emitted": False,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    hashes = None
    if output_dir is not None:
        hashes = emit_r09_aggregates(
            stats, comparisons, report, output_dir=output_dir, project_root=project_root,
            mechanism_ablation=hypotheses, run_manifest_path=run_manifest_path,
        )
    return {
        "status": "COMPLETE",
        "stats": stats,
        "comparisons": comparisons,
        "hypothesis_verdicts": hypotheses,
        "report": report,
        "aggregate_sha256": hashes or {},
        "aggregate_paths": ({
            name: str((pathlib.Path(output_dir) if pathlib.Path(output_dir).is_absolute() else root / pathlib.Path(output_dir)) / name)
            for name in hashes
        } if output_dir is not None and hashes else {}),
        "registry_sha256": registry_sha,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }


__all__ = [
    "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED", "EVALUATOR_VERSION", "PROB_FLOOR", "PredictorStats",
    "build_b8_overlay", "canonicalize_probability_matrix", "classify_verdict", "compare_predictors_bootstrap",
    "compute_predictor_stats", "emit_r09_aggregates", "evaluate_r09_run", "fixed_prompt_bootstrap_draws",
]
