"""Shared authenticated data, provenance, and OOF utilities for NTL-R04."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..lockbox import authenticate_split, load_dev_only
from ..metrics import evaluate_predictions, validate_oof_contract
from ..schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ..split import PROJECT_ROOT

ROOT = PROJECT_ROOT
PROTOCOL_PATH = ROOT / "research/NTL-R04/protocol_config.json"
RUNS_ROOT = ROOT / "runs/NTL-R04"
ARTIFACTS_ROOT = ROOT / "research/NTL-R04/artifacts"
SPLIT_PATH = ROOT / "research/NTL-R03/artifacts/split_assignments.csv"
SPLIT_MANIFEST_PATH = ROOT / "research/NTL-R03/artifacts/split_manifest.json"
TRAIN_PATH = ROOT / "reproduction/data/official/train.csv"


def protocol_config() -> tuple[dict[str, Any], str]:
    payload = PROTOCOL_PATH.read_bytes()
    config = json.loads(payload.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError("R04 protocol must be a JSON object")
    return config, hashlib.sha256(payload).hexdigest()


def protocol_sha256() -> str:
    return protocol_config()[1]


def _read_authenticated_assignments() -> pd.DataFrame:
    assignments, _ = authenticate_split(
        TRAIN_PATH, SPLIT_PATH, split_manifest_path=SPLIT_MANIFEST_PATH
    )
    return assignments


def load_authenticated_dev_with_folds() -> pd.DataFrame:
    """Load only authenticated Dev text, then join its frozen fold by ID."""
    access_log = RUNS_ROOT / "dev_only_access_log.jsonl"
    dev = load_dev_only(
        TRAIN_PATH,
        SPLIT_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
        access_log_path=access_log,
    )
    assignments = _read_authenticated_assignments()
    lockbox_ids = set(
        assignments.loc[assignments["partition"] == "prospective_lockbox", "id"].astype(str)
    )
    dev_assignments = assignments.loc[
        assignments["partition"] == "dev", ["id", "prompt_id", "dev_fold"]
    ].copy()
    if set(dev["id"].astype(str)).intersection(lockbox_ids):
        raise AssertionError("Dev loader returned a prospective Lockbox ID")
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev_assignments["id"] = dev_assignments["id"].astype(str)
    dev_assignments["prompt_id"] = dev_assignments["prompt_id"].astype(str)
    dev_assignments["dev_fold"] = pd.to_numeric(
        dev_assignments["dev_fold"], errors="raise"
    ).astype("int64")
    result = dev.merge(
        dev_assignments,
        on="id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split"),
    )
    if result["dev_fold"].isna().any():
        raise AssertionError("an authenticated Dev row is missing a fold assignment")
    if not result["prompt_id"].equals(result["prompt_id_split"]):
        raise AssertionError("Dev prompt IDs do not match the authenticated assignment")
    result = result[["id", "prompt_id", "dev_fold", "text", "model"]]
    result["dev_fold"] = result["dev_fold"].astype("int64")
    if len(result) != 2159 or result["prompt_id"].nunique() != 120:
        raise AssertionError("authenticated Dev row or prompt count differs from R04")
    counts = result.groupby("dev_fold", sort=True).size().reindex(range(5), fill_value=0)
    if counts.tolist() != [432, 432, 432, 432, 431]:
        raise AssertionError(f"authenticated Dev fold row counts differ: {counts.tolist()}")
    if set(result["model"]) != set(CANONICAL_LABELS):
        raise AssertionError("authenticated Dev rows do not cover all canonical labels")
    if set(result["id"].astype(str)).intersection(lockbox_ids):
        raise AssertionError("Dev rows contain Lockbox IDs")
    return result.reset_index(drop=True)


def authenticate_dev_frame(dev_df: pd.DataFrame) -> pd.DataFrame:
    """Verify that a caller-supplied frame matches authenticated Dev IDs, labels, folds, and text."""
    required = {"id", "prompt_id", "dev_fold", "text", "model"}
    if not required.issubset(dev_df.columns):
        raise ValueError(f"dev_df is missing required columns: {sorted(required.difference(dev_df.columns))}")
    canonical = load_authenticated_dev_with_folds().set_index("id", drop=False)
    candidate = dev_df[["id", "prompt_id", "dev_fold", "text", "model"]].copy()
    candidate["id"] = candidate["id"].astype(str)
    if candidate["id"].duplicated().any() or len(candidate) != len(canonical):
        raise ValueError("supplied dev_df row count or ID uniqueness does not match authenticated Dev")
    if set(candidate["id"]) != set(canonical.index):
        raise ValueError("supplied dev_df IDs do not match authenticated Dev")
    aligned = candidate.set_index("id", drop=False).loc[canonical.index]
    if not aligned["prompt_id"].astype(str).equals(canonical["prompt_id"].astype(str)):
        raise ValueError("supplied dev_df prompt_id values do not match authenticated Dev")
    raw_folds = aligned["dev_fold"]
    if pd.api.types.is_bool_dtype(raw_folds):
        raise ValueError("supplied dev_df dev_fold values must be exact integers")
    if not pd.api.types.is_integer_dtype(raw_folds):
        if not raw_folds.map(lambda v: isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))).all():
            raise ValueError("supplied dev_df dev_fold values must be exact integers")
    if not raw_folds.astype("int64").equals(canonical["dev_fold"].astype("int64")):
        raise ValueError("supplied dev_df dev_fold values do not match authenticated Dev")
    if not aligned["model"].astype(str).equals(canonical["model"].astype(str)):
        raise ValueError("supplied dev_df model labels do not match authenticated Dev")
    if not aligned["text"].astype(str).equals(canonical["text"].astype(str)):
        raise ValueError("supplied dev_df text content does not match authenticated Dev")
    return canonical.reset_index(drop=True)


def fold_id_digests(dev_df: pd.DataFrame, fold: int) -> dict[str, str]:
    if fold not in range(5) or "id" not in dev_df or "dev_fold" not in dev_df:
        raise ValueError("fold_id_digests requires id/dev_fold columns and fold 0..4")
    train_ids = sorted(dev_df.loc[dev_df["dev_fold"] != fold, "id"].astype(str))
    val_ids = sorted(dev_df.loc[dev_df["dev_fold"] == fold, "id"].astype(str))
    def digest(values: list[str]) -> str:
        return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()
    return {"train_ids_sha256": digest(train_ids), "val_ids_sha256": digest(val_ids)}


def _aligned_matrix(value: Any, dev_df: pd.DataFrame, name: str) -> np.ndarray:
    ids = dev_df["id"].astype(str).tolist()
    if isinstance(value, pd.DataFrame):
        if "id" not in value:
            raise ValueError(f"{name} DataFrame must include id")
        prefix = "prob" if name == "pred_probs" else "logit"
        prefixed_columns = [f"{prefix}_{label}" for label in CANONICAL_LABELS]
        target_columns = prefixed_columns if set(prefixed_columns).issubset(value.columns) else list(CANONICAL_LABELS)
        if not set(target_columns).issubset(value.columns):
            raise ValueError(f"{name} DataFrame has no canonical {prefix} columns")
        selected = value.assign(id=value["id"].astype(str)).set_index("id")
        if selected.index.has_duplicates or set(selected.index) != set(ids):
            raise ValueError(f"{name} IDs do not exactly cover Dev IDs")
        return selected.loc[ids, target_columns].to_numpy(float)
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (len(ids), len(CANONICAL_LABELS)):
        raise ValueError(f"{name} must have shape ({len(ids)}, 18); got {matrix.shape}")
    return matrix


def _metrics_bundle(dev_df: pd.DataFrame, oof: pd.DataFrame, probabilities: np.ndarray) -> dict[str, Any]:
    pred_df = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    prob_df = pd.DataFrame(probabilities, columns=list(CANONICAL_LABELS))
    prob_df.insert(0, "id", oof["id"].astype(str).to_numpy())
    truth_df = dev_df[["id", "prompt_id", "dev_fold", "model"]].copy()
    result: dict[str, Any] = {
        "pooled_oof": evaluate_predictions(truth_df, pred_df, prob_df),
        "fold_balanced_accuracy": {},
        "length_bucket_balanced_accuracy": {},
        "per_class_denominators": {
            label: int((dev_df["model"] == label).sum()) for label in CANONICAL_LABELS
        },
    }
    for fold in range(5):
        mask = dev_df["dev_fold"].to_numpy() == fold
        fold_truth = truth_df.loc[mask].reset_index(drop=True)
        fold_pred = pred_df.loc[mask].reset_index(drop=True)
        fold_probs = prob_df.loc[mask].reset_index(drop=True)
        result["fold_balanced_accuracy"][str(fold)] = evaluate_predictions(
            fold_truth, fold_pred, fold_probs
        )["balanced_accuracy_18"]
    lengths = dev_df["text"].map(lambda text: len(str(text).split())).to_numpy()
    for name, mask in {
        "<=70": lengths <= 70,
        "71-130": (lengths >= 71) & (lengths <= 130),
        ">130": lengths > 130,
    }.items():
        if not mask.any():
            result["length_bucket_balanced_accuracy"][name] = None
        else:
            result["length_bucket_balanced_accuracy"][name] = evaluate_predictions(
                truth_df.loc[mask].reset_index(drop=True),
                pred_df.loc[mask].reset_index(drop=True),
                prob_df.loc[mask].reset_index(drop=True),
                allow_incomplete_classes=True,
            )
    return result


def build_and_validate_oof(
    dev_df: pd.DataFrame,
    pred_probs: Any,
    pred_logits: Any,
    provenance_meta: dict[str, Any],
    *,
    model_name: str,
    extra_metrics: dict[str, Any] | None = None,
    extra_oof_columns: dict[str, Any] | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a canonical OOF frame, enforce the frozen contracts, and persist it."""
    required = {"id", "prompt_id", "dev_fold", "text", "model"}
    if not required.issubset(dev_df.columns):
        raise ValueError(f"dev_df is missing {sorted(required.difference(dev_df.columns))}")
    if save:
        dev_df = authenticate_dev_frame(dev_df)
    probs = _aligned_matrix(pred_probs, dev_df, "pred_probs")
    logits = _aligned_matrix(pred_logits, dev_df, "pred_logits")
    if not np.isfinite(probs).all() or not np.isfinite(logits).all():
        raise ValueError("OOF predictions contain non-finite values")
    if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("OOF probabilities must be normalized")
    pred_model = np.asarray(CANONICAL_LABELS, dtype=object)[probs.argmax(axis=1)]
    oof = dev_df[["id", "prompt_id", "dev_fold", "model"]].copy()
    oof["dev_fold"] = oof["dev_fold"].astype("int64")
    oof["pred_model"] = pred_model
    for index, label in enumerate(CANONICAL_LABELS):
        oof[f"prob_{label}"] = probs[:, index]
    for index, label in enumerate(CANONICAL_LABELS):
        oof[f"logit_{label}"] = logits[:, index]
    for column, values in (extra_oof_columns or {}).items():
        array = np.asarray(values)
        if array.ndim != 1 or len(array) != len(oof) or not np.isfinite(array.astype(float)).all():
            raise ValueError(f"extra OOF column {column!r} must be a finite vector aligned to Dev rows")
        oof[column] = array
    split_validation = validate_oof_contract(
        oof,
        str(SPLIT_PATH),
        provenance_meta,
        _train_csv=TRAIN_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
        access_log_path=RUNS_ROOT / "dev_only_access_log.jsonl",
    )
    metrics = _metrics_bundle(dev_df, oof, probs)
    metrics.update(extra_metrics or {})
    metrics["oof_contract"] = split_validation
    metrics["protocol_sha256"] = protocol_sha256()
    metrics["model_name"] = model_name
    metrics["provenance"] = provenance_meta
    if save:
        run_dir = RUNS_ROOT / model_name
        ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        oof_path = run_dir / "oof.parquet"
        oof.to_parquet(oof_path, index=False)
        manifest = {
            "protocol_version": protocol_config()[0]["protocol_version"],
            "protocol_sha256": protocol_sha256(),
            "model_name": model_name,
            "n_rows": int(len(oof)),
            "label_order": list(CANONICAL_LABELS),
            "oof_file": oof_path.name,
            "provenance": provenance_meta,
            "metrics_file": f"{model_name}_metrics.json",
        }
        (run_dir / "experiment_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (ARTIFACTS_ROOT / f"{model_name}_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return oof, metrics
