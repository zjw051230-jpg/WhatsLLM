"""Fail-closed prediction, probability, OOF, and paired bootstrap contracts."""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss

from .schema import (
    CANONICAL_LABELS,
    LABEL_TO_FAMILY,
    EvaluationContractError,
)
from .lockbox import authenticate_split, load_dev_only
from .split import PROJECT_ROOT


def _as_ids(values: Sequence[Any], *, name: str) -> list[Any]:
    result = list(values)
    for value in result:
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError) as exc:
            raise EvaluationContractError(f"{name} contains non-scalar IDs") from exc
        if not isinstance(missing, (bool, np.bool_)):
            raise EvaluationContractError(f"{name} contains non-scalar IDs")
        if missing:
            raise EvaluationContractError(f"{name} contains null IDs")
    return result


def _assert_unique_ids(values: Sequence[Any], *, name: str) -> list[Any]:
    ids = _as_ids(values, name=name)
    try:
        unique_count = len(set(ids))
    except TypeError as exc:
        raise EvaluationContractError(f"{name} contains unhashable IDs") from exc
    if unique_count != len(ids):
        raise EvaluationContractError(f"{name} contains duplicate IDs")
    return ids


def validate_probability_matrix(
    probs: Any,
    ids: Sequence[Any],
    expected_ids: Sequence[Any],
    label_order: Sequence[str],
) -> np.ndarray:
    """Validate probabilities and align rows by ID to ``expected_ids``."""

    if tuple(label_order) != tuple(CANONICAL_LABELS):
        raise EvaluationContractError("label_order must exactly equal CANONICAL_LABELS")
    row_ids = _assert_unique_ids(ids, name="probability IDs")
    requested_ids = _assert_unique_ids(expected_ids, name="expected IDs")
    try:
        matrix = np.asarray(probs, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationContractError("probabilities must be numeric") from exc
    if matrix.ndim != 2:
        raise EvaluationContractError("probability matrix must be two-dimensional")
    if matrix.shape != (len(row_ids), len(CANONICAL_LABELS)):
        raise EvaluationContractError(
            "probability matrix shape must be "
            f"({len(row_ids)}, {len(CANONICAL_LABELS)}); received {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise EvaluationContractError("probability matrix contains NaN or infinity")
    if not np.all((matrix >= 0.0) & (matrix <= 1.0)):
        raise EvaluationContractError("each probability entry must be within [0, 1]")
    row_sums = matrix.sum(axis=1)
    if not np.all(np.abs(row_sums - 1.0) <= 1e-5):
        raise EvaluationContractError("probability row sums must be within 1e-5 of 1")
    if set(row_ids) != set(requested_ids):
        missing = len(set(requested_ids).difference(row_ids))
        extra = len(set(row_ids).difference(requested_ids))
        raise EvaluationContractError(
            f"probability IDs do not match expected IDs (missing={missing}, extra={extra})"
        )
    positions = {identifier: index for index, identifier in enumerate(row_ids)}
    return matrix[[positions[identifier] for identifier in requested_ids], :]


def _validate_prediction_frames(
    y_true_df: pd.DataFrame, pred_df: pd.DataFrame
) -> tuple[pd.DataFrame, list[Any], list[str], list[str]]:
    if not isinstance(y_true_df, pd.DataFrame) or not {"id", "model"}.issubset(
        y_true_df.columns
    ):
        raise EvaluationContractError("y_true_df must contain id and model columns")
    if not isinstance(pred_df, pd.DataFrame) or not {"id", "model"}.issubset(
        pred_df.columns
    ):
        raise EvaluationContractError("pred_df must contain id and model columns")
    truth_ids = _assert_unique_ids(y_true_df["id"].tolist(), name="truth IDs")
    pred_ids = _assert_unique_ids(pred_df["id"].tolist(), name="prediction IDs")
    if set(truth_ids) != set(pred_ids):
        raise EvaluationContractError("truth and prediction IDs do not match exactly")
    truth_labels = y_true_df["model"].tolist()
    prediction_labels = pred_df["model"].tolist()
    if y_true_df["model"].isna().any() or pred_df["model"].isna().any():
        raise EvaluationContractError("truth or prediction labels contain null values")
    if any(not isinstance(label, str) for label in truth_labels + prediction_labels):
        raise EvaluationContractError("truth and prediction labels must be strings")
    predicted_by_id = dict(zip(pred_ids, prediction_labels))
    predictions = [predicted_by_id[identifier] for identifier in truth_ids]
    unknown_truth = sorted(set(truth_labels).difference(CANONICAL_LABELS))
    unknown_pred = sorted(set(predictions).difference(CANONICAL_LABELS))
    if unknown_truth:
        raise EvaluationContractError(f"truth contains unknown labels: {unknown_truth}")
    if unknown_pred:
        raise EvaluationContractError(f"predictions contain unknown labels: {unknown_pred}")
    aligned = y_true_df.copy().reset_index(drop=True)
    return aligned, truth_ids, truth_labels, predictions


def evaluate_predictions(
    y_true_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    probs_df: pd.DataFrame | None = None,
    allow_incomplete_classes: bool = False,
) -> dict[str, Any]:
    """Compute canonical 18-class metrics after strict ID alignment."""

    truth, truth_ids, y_true, y_pred = _validate_prediction_frames(y_true_df, pred_df)
    support = Counter(y_true)
    missing_classes = [label for label in CANONICAL_LABELS if support.get(label, 0) == 0]
    if missing_classes and not allow_incomplete_classes:
        raise EvaluationContractError(
            f"truth is missing canonical classes: {missing_classes}"
        )

    recalls: dict[str, float | None] = {}
    for label in CANONICAL_LABELS:
        if support.get(label, 0) == 0:
            recalls[label] = None
        else:
            selected = [index for index, value in enumerate(y_true) if value == label]
            recalls[label] = float(
                sum(y_pred[index] == label for index in selected) / len(selected)
            )
    supported_recalls = [value for value in recalls.values() if value is not None]
    balanced_accuracy_18 = (
        None
        if missing_classes
        else float(np.mean([recalls[label] for label in CANONICAL_LABELS]))
    )
    supported_class_mean_recall = (
        float(np.mean(supported_recalls)) if supported_recalls else None
    )
    confusion = confusion_matrix(
        y_true, y_pred, labels=list(CANONICAL_LABELS)
    ).astype(int)
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(CANONICAL_LABELS),
            average="macro",
            zero_division=0,
        )
    )

    within_family: dict[str, dict[str, Any]] = {}
    families = sorted(set(LABEL_TO_FAMILY.values()))
    for family in families:
        family_labels = [
            label for label in CANONICAL_LABELS if LABEL_TO_FAMILY[label] == family
        ]
        if len(family_labels) <= 1:
            continue
        family_truth_indices = [
            index for index, label in enumerate(y_true) if label in family_labels
        ]
        family_support = Counter(y_true[index] for index in family_truth_indices)
        family_missing = [
            label for label in family_labels if family_support.get(label, 0) == 0
        ]
        if family_missing:
            family_ba = None
        else:
            family_recall = []
            for label in family_labels:
                selected = [
                    index
                    for index in family_truth_indices
                    if y_true[index] == label
                ]
                family_recall.append(
                    sum(y_pred[index] == label for index in selected) / len(selected)
                )
            family_ba = float(np.mean(family_recall))
        within_family[family] = {
            "balanced_accuracy": family_ba,
            "n_rows": int(len(family_truth_indices)),
            "missing_classes": family_missing,
        }

    result: dict[str, Any] = {
        "n_rows": int(len(truth)),
        "balanced_accuracy_18": balanced_accuracy_18,
        "ba_status": (
            "UNAVAILABLE_MISSING_CLASSES" if missing_classes else "AVAILABLE_18_CLASSES"
        ),
        "missing_classes": missing_classes,
        "supported_class_mean_recall": supported_class_mean_recall,
        "macro_f1": macro_f1,
        "per_class_recall": recalls,
        "confusion_matrix_18": confusion.tolist(),
        "label_order": list(CANONICAL_LABELS),
        "within_family_balanced_accuracy": within_family,
    }
    if probs_df is not None:
        if not isinstance(probs_df, pd.DataFrame) or "id" not in probs_df.columns:
            raise EvaluationContractError("probs_df must be a DataFrame with an id column")
        probability_columns = [column for column in probs_df.columns if column != "id"]
        probability_ids = probs_df["id"].tolist()
        if len(probability_columns) != len(CANONICAL_LABELS):
            raise EvaluationContractError("probs_df must have exactly 18 probability columns")
        aligned_probs = validate_probability_matrix(
            probs_df[probability_columns].to_numpy(),
            probability_ids,
            truth_ids,
            probability_columns,
        )
        result["multi_class_log_loss"] = float(
            log_loss(y_true, aligned_probs, labels=list(CANONICAL_LABELS))
        )
    return result


def _aligned_pred_labels(
    y_true_df: pd.DataFrame, pred_df: pd.DataFrame
) -> tuple[list[Any], list[str]]:
    _, truth_ids, y_true, y_pred = _validate_prediction_frames(y_true_df, pred_df)
    return truth_ids, y_pred


def paired_prompt_cluster_bootstrap(
    y_true_df: pd.DataFrame,
    pred_a_df: pd.DataFrame,
    pred_b_df: pd.DataFrame,
    n_resamples: int = 2000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Paired prompt-cluster bootstrap for canonical 18-class balanced accuracy."""

    if n_resamples <= 0:
        raise EvaluationContractError("n_resamples must be positive")
    if not isinstance(y_true_df, pd.DataFrame) or not {
        "id",
        "prompt_id",
        "model",
    }.issubset(y_true_df.columns):
        raise EvaluationContractError("bootstrap truth must contain id, prompt_id, and model")
    ids, pred_a = _aligned_pred_labels(y_true_df, pred_a_df)
    _, pred_b = _aligned_pred_labels(y_true_df, pred_b_df)
    if y_true_df["prompt_id"].isna().any():
        raise EvaluationContractError("bootstrap truth contains null prompt_id values")
    y_true = y_true_df["model"].tolist()
    if any(not isinstance(label, str) for label in y_true) or set(y_true).difference(CANONICAL_LABELS):
        raise EvaluationContractError("bootstrap truth contains unknown labels")
    prompts = _as_ids(y_true_df["prompt_id"].tolist(), name="bootstrap prompt IDs")
    unique_prompts = list(dict.fromkeys(prompts))
    if not unique_prompts:
        raise EvaluationContractError("bootstrap requires at least one prompt cluster")
    row_indices_by_prompt: dict[Any, list[int]] = {}
    for index, prompt in enumerate(prompts):
        row_indices_by_prompt.setdefault(prompt, []).append(index)

    rng = np.random.default_rng(seed)
    score_a: list[float] = []
    score_b: list[float] = []
    n_unscoreable = 0
    canonical_set = set(CANONICAL_LABELS)
    for _ in range(n_resamples):
        drawn_indices = rng.integers(0, len(unique_prompts), size=len(unique_prompts))
        drawn_prompts = [unique_prompts[int(index)] for index in drawn_indices]
        sampled_indices: list[int] = []
        for prompt in drawn_prompts:
            sampled_indices.extend(row_indices_by_prompt[prompt])
        sampled_truth = [y_true[index] for index in sampled_indices]
        if set(sampled_truth) != canonical_set:
            n_unscoreable += 1
            continue

        def score(predictions: list[str]) -> float:
            sampled_predictions = [predictions[index] for index in sampled_indices]
            recalls = []
            for label in CANONICAL_LABELS:
                selected = [
                    position
                    for position, value in enumerate(sampled_truth)
                    if value == label
                ]
                recalls.append(
                    sum(sampled_predictions[position] == label for position in selected)
                    / len(selected)
                )
            return float(np.mean(recalls))

        score_a.append(score(pred_a))
        score_b.append(score(pred_b))

    deltas = [b - a for a, b in zip(score_a, score_b)]

    def summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "ci95_low": None, "ci95_high": None}
        low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
        return {
            "mean": float(np.mean(values)),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }

    n_scoreable = len(score_a)
    small_sample_warning = (
        "Fewer than 30 prompt clusters; percentile intervals may be unstable."
        if len(unique_prompts) < 30
        else None
    )
    return {
        "n_prompt_clusters": int(len(unique_prompts)),
        "n_resamples": int(n_resamples),
        "n_scoreable_draws": int(n_scoreable),
        "n_unscoreable_missing_class_draws": int(n_unscoreable),
        "scoreable_draw_rate": float(n_scoreable / n_resamples),
        "ba_a": summary(score_a),
        "ba_b": summary(score_b),
        "delta_b_minus_a": summary(deltas),
        "small_sample_warning": small_sample_warning,
        "seed": int(seed),
    }


def validate_oof_contract(
    oof_df: pd.DataFrame,
    split_csv: str,
    provenance_meta: Any = None,
    *,
    _train_csv: str | Path | None = None,
    split_manifest_path: str | Path | None = None,
    access_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate an OOF file against exactly the Dev IDs and their assigned folds.

    Probability columns use the explicit ``prob_<canonical-label>`` naming
    convention and canonical label order.
    """

    if not isinstance(provenance_meta, dict) or not provenance_meta:
        raise EvaluationContractError("non-empty provenance_meta is required")
    fold_provenance = provenance_meta.get("folds")
    if not isinstance(fold_provenance, dict):
        raise EvaluationContractError("provenance_meta must declare a folds object")
    for fold in range(5):
        record = fold_provenance.get(str(fold), fold_provenance.get(fold))
        if not isinstance(record, dict) or record.get("fit_scope") != "train_fold_only":
            raise EvaluationContractError(
                f"fold {fold} must explicitly declare fit_scope='train_fold_only'"
            )
    forbidden = (
        "prefit",
        "full_train",
        "full-train",
        "full train",
        "global",
        "ntl666",
        "pb115",
        "all_train",
        "all-train",
        "external_unedited",
    )

    def provenance_strings(value: Any):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, nested in value.items():
                yield str(key)
                yield from provenance_strings(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                yield from provenance_strings(nested)

    provenance_text = " ".join(provenance_strings(provenance_meta)).casefold()
    matches = [marker for marker in forbidden if marker in provenance_text]
    if matches:
        raise EvaluationContractError(f"forbidden OOF provenance strings: {matches}")

    authoritative_train = (
        Path(_train_csv)
        if _train_csv is not None
        else PROJECT_ROOT / "reproduction/data/official/train.csv"
    )
    try:
        split, _ = authenticate_split(
            authoritative_train,
            split_csv,
            split_manifest_path,
        )
        dev_truth = load_dev_only(
            authoritative_train,
            split_csv,
            split_manifest_path=split_manifest_path,
            **({"access_log_path": access_log_path} if access_log_path is not None else {}),
        )
    except Exception as exc:
        raise EvaluationContractError("OOF split or authoritative Dev truth failed authentication") from exc

    required = {"id", "prompt_id", "dev_fold", "model"}
    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    if not isinstance(oof_df, pd.DataFrame) or not required.issubset(oof_df.columns):
        raise EvaluationContractError("OOF data must contain id, prompt_id, dev_fold, and model")
    if oof_df["id"].duplicated().any():
        raise EvaluationContractError("OOF data contains duplicate IDs")
    if any(column not in oof_df.columns for column in probability_columns):
        raise EvaluationContractError("OOF data is missing canonical probability columns")
    dev = split.loc[split["partition"] == "dev", ["id", "prompt_id", "dev_fold"]].copy()
    lockbox_ids = set(split.loc[split["partition"] == "prospective_lockbox", "id"])
    oof_ids = set(oof_df["id"].map(str))
    dev_ids = set(dev["id"].map(str))
    leaked = oof_ids.intersection(lockbox_ids)
    if leaked:
        raise EvaluationContractError("OOF data contains prospective lockbox IDs")
    if oof_ids != dev_ids:
        raise EvaluationContractError(
            f"OOF IDs must exactly cover Dev IDs (missing={len(dev_ids-oof_ids)}, "
            f"extra={len(oof_ids-dev_ids)})"
        )

    truth_by_id = dev_truth.set_index("id")
    if set(dev_truth["id"]) != dev_ids:
        raise EvaluationContractError("authenticated Dev truth IDs do not match split Dev IDs")

    check = oof_df[["id", "prompt_id", "dev_fold", "model"]].copy()
    check["id"] = check["id"].map(str)
    check["prompt_id"] = check["prompt_id"].map(str)
    dev["id"] = dev["id"].map(str)
    dev["prompt_id"] = dev["prompt_id"].map(str)
    merged = check.merge(
        dev,
        on="id",
        how="left",
        suffixes=("_oof", "_split"),
        validate="one_to_one",
    )
    if not merged["prompt_id_oof"].equals(merged["prompt_id_split"]):
        raise EvaluationContractError("OOF prompt IDs do not align with split assignments")
    fold_values: list[int] = []
    for value in merged["dev_fold_oof"].tolist():
        if isinstance(value, (bool, np.bool_)):
            raise EvaluationContractError("OOF dev_fold values must be exact integers")
        if isinstance(value, str):
            if value not in {"0", "1", "2", "3", "4"}:
                raise EvaluationContractError("OOF dev_fold values must be exact integers")
            fold_values.append(int(value))
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EvaluationContractError("OOF dev_fold values must be exact integers") from exc
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise EvaluationContractError("OOF dev_fold values must be exact integers")
        fold_values.append(int(numeric))
    folds = pd.Series(fold_values, index=merged.index, dtype=np.int64)
    if not folds.isin(range(5)).all():
        raise EvaluationContractError("OOF fold values must be one of 0, 1, 2, 3, 4")
    if not np.array_equal(folds.to_numpy(), merged["dev_fold_split"].astype(int).to_numpy()):
        raise EvaluationContractError("OOF rows cross their assigned Dev folds")
    if oof_df["model"].isna().any() or oof_df["model"].map(lambda value: not isinstance(value, str)).any():
        raise EvaluationContractError("OOF labels must be non-null strings")
    unknown = sorted(set(oof_df["model"]).difference(CANONICAL_LABELS))
    if unknown:
        raise EvaluationContractError(f"OOF data contains unknown labels: {unknown}")
    missing_labels = sorted(set(CANONICAL_LABELS).difference(set(oof_df["model"])))
    if missing_labels:
        raise EvaluationContractError(f"OOF Dev labels are missing: {missing_labels}")
    oof_truth_by_id = dict(zip(oof_df["id"].map(str), oof_df["model"]))
    mismatched_truth = [
        identifier
        for identifier in dev_truth["id"]
        if oof_truth_by_id.get(identifier) != truth_by_id.loc[identifier, "model"]
    ]
    if mismatched_truth:
        raise EvaluationContractError("OOF truth labels differ from authoritative Dev truth")

    aligned_ids = sorted(dev_ids)
    validate_probability_matrix(
        oof_df[probability_columns].to_numpy(),
        oof_df["id"].tolist(),
        aligned_ids,
        CANONICAL_LABELS,
    )
    return {
        "valid": True,
        "n_dev_ids": int(len(dev_ids)),
        "n_lockbox_ids_in_oof": 0,
        "n_folds": int(dev["dev_fold"].nunique()),
        "label_order": list(CANONICAL_LABELS),
    }
