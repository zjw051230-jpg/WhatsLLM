"""Run the four fold-local B03 sparse experiments on the frozen R06 Dev-50."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

from ...baselines.artifacts import load_sparse_artifact, save_sparse_artifact
from ...baselines.common import protocol_config
from ...baselines.m2_sparse import _ordered_probabilities, _pipeline_for
from ...metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY, DataContractError
from .admission import P1_MANIFEST_PATH, P1_P2_MANIFEST_PATH, require_r06_admitted


PROJECT_ROOT = Path(__file__).resolve().parents[4]
R06_SPLIT_PATH = PROJECT_ROOT / "research/NTL-R06/artifacts/r06_split_assignments.csv"
R06_SPLIT_MANIFEST_PATH = PROJECT_ROOT / "research/NTL-R06/artifacts/r06_split_manifest.json"
DEV50_PROJECTION_PATH = PROJECT_ROOT / "data/curated/NTL-R06/r06_dev50_projection.parquet"
RUNS_ROOT = PROJECT_ROOT / "runs/NTL-R06"
ARTIFACTS_ROOT = PROJECT_ROOT / "research/NTL-R06/artifacts"

TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_STATUS = "NOT_SUBMISSION_CLEARED"
GLOBAL_SEED = 20261207
BOOTSTRAP_RESAMPLES = 2000


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    role: str
    external_set: str
    official_to_external_mass_ratio: float


EXPERIMENTS = (
    ExperimentSpec("R06_D0_b03_official", "PRIMARY_CONTROL", "official", 2.0),
    ExperimentSpec("R06_D1_b03_p1_2to1", "PRIMARY_TREATMENT_P1", "p1", 2.0),
    ExperimentSpec("R06_D2_b03_p1p2_2to1", "PRIMARY_TREATMENT_P1P2", "p1p2", 2.0),
    ExperimentSpec("R06_D2_b03_p1p2_1to1", "SECONDARY_SENSITIVITY_CONTROL", "p1p2", 1.0),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def authenticate_r06_projection() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Authenticate the saved Dev-50 projection without reopening official CSV data."""
    try:
        manifest = json.loads(R06_SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("R06 split manifest is unavailable or malformed") from exc
    if not isinstance(manifest, dict):
        raise DataContractError("R06 split manifest root must be an object")
    manifest_body = dict(manifest)
    digest = manifest_body.pop("manifest_canonical_sha256", None)
    if not isinstance(digest, str) or _canonical_json_sha256(manifest_body) != digest:
        raise DataContractError("R06 split manifest canonical digest is invalid")

    try:
        split_bytes = R06_SPLIT_PATH.read_bytes()
        projection_bytes = DEV50_PROJECTION_PATH.read_bytes()
    except OSError as exc:
        raise DataContractError("R06 split or Dev-50 projection is unavailable") from exc
    if _sha256_bytes(split_bytes) != manifest.get("r06_split_sha256"):
        raise DataContractError("R06 split assignment digest does not match its manifest")
    projection_digest = _sha256_bytes(projection_bytes)
    if projection_digest != manifest.get("dev50_projection_sha256"):
        raise DataContractError("Dev-50 projection digest does not match its split manifest")
    projection_summary = manifest.get("dev50_projection")
    if not isinstance(projection_summary, dict) or projection_summary.get("sha256") != projection_digest:
        raise DataContractError("Dev-50 projection summary digest is inconsistent")

    # Split assignments are label-free. Read only ID and partition fields to establish
    # the Dev-50 whitelist; no holdout text or model field is accessed here.
    try:
        reader = csv.DictReader(io.StringIO(split_bytes.decode("utf-8-sig"), newline=""))
    except UnicodeDecodeError as exc:
        raise DataContractError("R06 split assignment file is not UTF-8") from exc
    if tuple(reader.fieldnames or ()) != (
        "id",
        "prompt_id",
        "partition",
        "r06_dev_fold",
        "r03_partition",
    ):
        raise DataContractError("R06 split assignment columns are invalid")
    dev_ids: set[str] = set()
    row_ids: set[str] = set()
    for record in reader:
        identifier = record["id"]
        if not identifier or identifier in row_ids:
            raise DataContractError("R06 split contains an empty or duplicate ID")
        row_ids.add(identifier)
        if record["partition"] == "dev_50":
            dev_ids.add(identifier)
    if len(row_ids) != 2699 or len(dev_ids) != 900:
        raise DataContractError("R06 split row or Dev-50 ID counts are invalid")

    try:
        table = pq.read_table(io.BytesIO(projection_bytes))
    except Exception as exc:
        raise DataContractError(f"R06 Dev-50 projection decode failed: {type(exc).__name__}") from exc
    metadata = table.schema.metadata or {}
    expected_metadata = {
        b"r06_split_sha256": str(manifest["r06_split_sha256"]).encode("ascii"),
        b"n_dev_prompts": b"50",
        b"holdout_100_excluded": b"true",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise DataContractError("Dev-50 Parquet schema metadata does not match the split contract")
    expected_columns = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if set(table.column_names) != expected_columns:
        raise DataContractError("Dev-50 projection columns are invalid")
    dev = table.select(["id", "prompt_id", "r06_dev_fold", "text", "model"]).to_pandas()
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev["model"] = dev["model"].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype("int64")
    if len(dev) != 900 or dev["id"].duplicated().any() or set(dev["id"]) != dev_ids:
        raise DataContractError("Dev-50 projection IDs do not exactly match the split whitelist")
    if set(dev["model"]) != set(CANONICAL_LABELS):
        raise DataContractError("Dev-50 projection does not contain all 18 canonical classes")
    if dev["prompt_id"].nunique() != 50 or not dev["r06_dev_fold"].isin(range(5)).all():
        raise DataContractError("Dev-50 projection prompt or fold counts are invalid")
    prompt_fold_counts = dev.groupby("r06_dev_fold")["prompt_id"].nunique().reindex(range(5))
    row_fold_counts = dev.groupby("r06_dev_fold").size().reindex(range(5))
    if prompt_fold_counts.tolist() != [10] * 5 or row_fold_counts.tolist() != [180] * 5:
        raise DataContractError("R06 Dev-50 folds must each contain 10 prompts and 180 rows")
    class_counts = dev["model"].value_counts().reindex(CANONICAL_LABELS, fill_value=0)
    if class_counts.tolist() != [50] * len(CANONICAL_LABELS):
        raise DataContractError("R06 Dev-50 class support is not exactly 50 per class")
    dev = dev.sort_values("id", kind="mergesort").reset_index(drop=True)
    return dev, manifest


def compute_r06_class_mass_weights(
    y: Sequence[str],
    is_external: Sequence[bool],
    *,
    official_to_external_mass_ratio: float = 2.0,
) -> np.ndarray:
    """Give each class equal total mass and split that mass by source ratio."""
    labels = np.asarray(list(y), dtype=object)
    external = np.asarray(list(is_external))
    if labels.ndim != 1 or external.ndim != 1 or len(labels) != len(external) or not len(labels):
        raise ValueError("y and is_external must be non-empty aligned one-dimensional sequences")
    if not np.isfinite(float(official_to_external_mass_ratio)) or official_to_external_mass_ratio <= 0:
        raise ValueError("official_to_external_mass_ratio must be positive and finite")
    if not np.isin(external, [False, True]).all():
        raise ValueError("is_external must contain only boolean values")
    external = external.astype(bool, copy=False)
    unknown = set(labels.tolist()).difference(CANONICAL_LABELS)
    if unknown:
        raise ValueError(f"y contains unknown canonical labels: {sorted(unknown)}")
    missing = set(CANONICAL_LABELS).difference(labels.tolist())
    if missing:
        raise ValueError(f"training data lack canonical classes: {sorted(missing)}")

    total_class_mass = len(labels) / float(len(CANONICAL_LABELS))
    ratio = float(official_to_external_mass_ratio)
    weights = np.zeros(len(labels), dtype=np.float64)
    for label in CANONICAL_LABELS:
        class_mask = labels == label
        official_mask = class_mask & ~external
        external_mask = class_mask & external
        n_official = int(official_mask.sum())
        n_external = int(external_mask.sum())
        if n_official and n_external:
            official_mass = ratio / (ratio + 1.0) * total_class_mass
            external_mass = 1.0 / (ratio + 1.0) * total_class_mass
        elif n_official:
            official_mass, external_mass = total_class_mass, 0.0
        elif n_external:
            official_mass, external_mass = 0.0, total_class_mass
        else:  # pragma: no cover - missing class check above makes this unreachable
            raise ValueError(f"class {label} has no training rows")
        if n_official:
            weights[official_mask] = official_mass / n_official
        if n_external:
            weights[external_mask] = external_mass / n_external
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("class mass weights must be positive finite values")
    return weights


def _mass_report(
    labels: np.ndarray,
    is_external: np.ndarray,
    weights: np.ndarray,
    ratio: float,
) -> dict[str, Any]:
    total_class_mass = len(labels) / float(len(CANONICAL_LABELS))
    per_class: dict[str, Any] = {}
    deviations: list[float] = []
    for label in CANONICAL_LABELS:
        class_mask = labels == label
        official_mask = class_mask & ~is_external
        external_mask = class_mask & is_external
        official_count = int(official_mask.sum())
        external_count = int(external_mask.sum())
        official_mass = float(weights[official_mask].sum(dtype=np.float64))
        external_mass = float(weights[external_mask].sum(dtype=np.float64))
        total_mass = official_mass + external_mass
        deviations.append(abs(total_mass - total_class_mass))
        per_class[label] = {
            "official_rows": official_count,
            "external_rows": external_count,
            "official_effective_mass": official_mass,
            "external_effective_mass": external_mass,
            "total_effective_mass": total_mass,
            "expected_class_mass": total_class_mass,
            "realized_official_to_external_mass_ratio": (
                official_mass / external_mass if external_mass > 0 else None
            ),
            "expected_official_to_external_mass_ratio": ratio if external_count else None,
        }
    return {
        "rule": "equal_class_total_mass_within_class_official_external_ratio",
        "official_to_external_mass_ratio": float(ratio),
        "n_training_rows": int(len(labels)),
        "target_mass_per_class": total_class_mass,
        "sum_of_row_weights": float(weights.sum(dtype=np.float64)),
        "max_absolute_class_mass_deviation": max(deviations, default=0.0),
        "per_class": per_class,
    }


def _expected_train_rows(external_rows: int) -> int:
    return 720 + external_rows


def _hash_ids(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode("utf-8")).hexdigest()


def _update_fold_artifact_manifest(fold_dir: Path, experiment_id: str, split_sha: str) -> dict[str, Any]:
    filenames = ("model_state.json", "model_arrays.npz", "fold_report.json")
    files = {
        name: {
            "sha256": _sha256_file(fold_dir / name),
            "size_bytes": int((fold_dir / name).stat().st_size),
        }
        for name in filenames
    }
    manifest = {
        "format_version": "r04_safe_artifact_v1",
        "kind": "sparse_lr",
        "experiment_id": experiment_id,
        "label_order": list(CANONICAL_LABELS),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "files": files,
    }
    _write_json(fold_dir / "artifact_manifest.json", manifest)
    return manifest


def _save_fold_model(
    fold_dir: Path,
    experiment: ExperimentSpec,
    pipeline: Any,
    classifier: LogisticRegression,
    fold_report: dict[str, Any],
    split_sha: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    baseline_exp_id = "B03_combined_sparse_xrtok_lr"
    save_sparse_artifact(fold_dir, experiment.experiment_id, pipeline, classifier)
    state_path = fold_dir / "model_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "r06_split_sha256": split_sha,
            "baseline_experiment_id": baseline_exp_id,
            "experiment_role": experiment.role,
            "official_to_external_mass_ratio": experiment.official_to_external_mass_ratio,
            "classifier": {
                "C": float(config["C"]),
                "max_iter": int(config["max_iter"]),
                "solver": "lbfgs",
                "class_weight": None,
                "random_state": int(config["seed"]),
                "sample_weight_rule": "R06_2_3_equal_class_mass_source_split",
                "classes": [str(value) for value in classifier.classes_],
                "n_features_in": int(classifier.n_features_in_),
                "n_iter": [int(value) for value in classifier.n_iter_],
            },
        }
    )
    _write_json(state_path, state)
    _write_json(fold_dir / "fold_report.json", fold_report)
    return _update_fold_artifact_manifest(fold_dir, experiment.experiment_id, split_sha)


def _write_oof(
    run_dir: Path,
    oof: pd.DataFrame,
    split_sha: str,
) -> str:
    table = pa.Table.from_pandas(oof, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"training_scope": TRAINING_SCOPE.encode("ascii"),
            b"competition_submission_scope_status": SUBMISSION_STATUS.encode("ascii"),
            b"r06_split_sha256": split_sha.encode("ascii"),
        }
    )
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, run_dir / "oof.parquet", compression="zstd", version="2.6")
    return _sha256_file(run_dir / "oof.parquet")


def _train_experiment(
    experiment: ExperimentSpec,
    dev: pd.DataFrame,
    external: pd.DataFrame,
    *,
    split_sha: str,
    config: dict[str, Any],
    protocol_sha: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    baseline_cfg = config["m2_sparse_experiments"]["B03_combined_sparse_xrtok_lr"]
    labels = dev["model"].astype(str).to_numpy(dtype=object)
    ids = dev["id"].astype(str).to_numpy(dtype=object)
    prompts = dev["prompt_id"].astype(str).to_numpy(dtype=object)
    folds = dev["r06_dev_fold"].to_numpy(dtype=np.int64)
    probabilities = np.zeros((len(dev), len(CANONICAL_LABELS)), dtype=np.float64)
    logits = np.zeros_like(probabilities)
    fold_records: dict[str, Any] = {}
    run_dir = RUNS_ROOT / experiment.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment_start = time.perf_counter()

    external_texts = external["text"].astype(str).tolist() if len(external) else []
    external_labels = external["model"].astype(str).to_numpy(dtype=object) if len(external) else np.array([], dtype=object)
    expected_train_count = _expected_train_rows(len(external))

    for fold in range(5):
        validation_mask = folds == fold
        train_mask = ~validation_mask
        train_indices = np.flatnonzero(train_mask)
        validation_indices = np.flatnonzero(validation_mask)
        official_train = dev.iloc[train_indices]
        validation = dev.iloc[validation_indices]
        if len(official_train) != 720 or len(validation) != 180:
            raise DataContractError(f"{experiment.experiment_id} fold {fold} official row counts are invalid")
        if official_train["prompt_id"].nunique() != 40 or validation["prompt_id"].nunique() != 10:
            raise DataContractError(f"{experiment.experiment_id} fold {fold} prompt counts are invalid")

        train_texts = official_train["text"].astype(str).tolist() + external_texts
        train_labels = np.concatenate(
            [official_train["model"].astype(str).to_numpy(dtype=object), external_labels]
        )
        external_flags = np.concatenate(
            [np.zeros(len(official_train), dtype=bool), np.ones(len(external), dtype=bool)]
        )
        if len(train_labels) != expected_train_count:
            raise DataContractError(f"{experiment.experiment_id} fold {fold} train row count is invalid")
        sample_weight = compute_r06_class_mass_weights(
            train_labels,
            external_flags,
            official_to_external_mass_ratio=experiment.official_to_external_mass_ratio,
        )
        mass_summary = _mass_report(
            train_labels,
            external_flags,
            sample_weight,
            experiment.official_to_external_mass_ratio,
        )
        if mass_summary["max_absolute_class_mass_deviation"] >= 1e-12:
            raise DataContractError("R06 effective class masses exceed the 1e-12 tolerance")

        fold_start = time.perf_counter()
        # This is the exact self-owned B03 feature pipeline. Only train-fold text is
        # passed to fit_transform; held-in validation text is transform-only.
        pipeline = _pipeline_for("B03_combined_sparse_xrtok_lr", config["m2_sparse_experiments"])
        train_matrix = pipeline.fit_transform(train_texts)
        validation_texts = validation["text"].astype(str).tolist()
        validation_matrix = pipeline.transform(validation_texts)
        classifier = LogisticRegression(
            C=float(baseline_cfg["C"]),
            max_iter=int(baseline_cfg["max_iter"]),
            class_weight=None,
            solver="lbfgs",
            random_state=int(baseline_cfg.get("seed", GLOBAL_SEED)),
        )
        classifier.fit(train_matrix, train_labels, sample_weight=sample_weight)
        if set(map(str, classifier.classes_)) != set(CANONICAL_LABELS):
            raise DataContractError(f"{experiment.experiment_id} fold {fold} fitted class set is incomplete")
        fold_probs, fold_logits = _ordered_probabilities(classifier, validation_matrix)
        if not np.isfinite(fold_probs).all() or not np.allclose(fold_probs.sum(axis=1), 1.0, atol=1e-12):
            raise DataContractError(f"{experiment.experiment_id} fold {fold} produced invalid probabilities")
        probabilities[validation_indices] = fold_probs
        logits[validation_indices] = fold_logits

        validation_pred = np.asarray(CANONICAL_LABELS, dtype=object)[fold_probs.argmax(axis=1)]
        fold_truth = validation[["id", "prompt_id", "model"]].copy()
        fold_predictions = pd.DataFrame({"id": validation["id"].astype(str), "model": validation_pred})
        fold_probability_frame = pd.DataFrame(fold_probs, columns=list(CANONICAL_LABELS))
        fold_probability_frame.insert(0, "id", validation["id"].astype(str).to_numpy())
        fold_metric = evaluate_predictions(fold_truth, fold_predictions, fold_probability_frame)
        fold_report = {
            "experiment_id": experiment.experiment_id,
            "experiment_role": experiment.role,
            "fold": fold,
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "r06_split_sha256": split_sha,
            "fit_scope": "train_fold_only",
            "feature_input_columns": ["text"],
            "inference_input_columns": ["id", "text"],
            "official_train_rows": int(len(official_train)),
            "external_train_rows": int(len(external)),
            "total_train_rows": int(len(train_labels)),
            "expected_total_train_rows": int(expected_train_count),
            "official_train_prompts": int(official_train["prompt_id"].nunique()),
            "validation_rows": int(len(validation)),
            "validation_prompts": int(validation["prompt_id"].nunique()),
            "validation_class_support": {
                label: int((validation["model"] == label).sum()) for label in CANONICAL_LABELS
            },
            "training_class_mass": mass_summary,
            "classifier": {
                "C": float(baseline_cfg["C"]),
                "max_iter": int(baseline_cfg["max_iter"]),
                "solver": "lbfgs",
                "class_weight": None,
                "sample_weight_rule": "R06_2_3_equal_class_mass_source_split",
                "seed": int(baseline_cfg.get("seed", GLOBAL_SEED)),
                "n_iter": [int(value) for value in classifier.n_iter_],
                "n_features": int(classifier.n_features_in_),
                "converged_before_max_iter": bool(np.all(classifier.n_iter_ < int(baseline_cfg["max_iter"]))),
            },
            "validation_metrics": {
                "balanced_accuracy_18": fold_metric["balanced_accuracy_18"],
                "macro_f1": fold_metric["macro_f1"],
                "multi_class_log_loss": fold_metric["multi_class_log_loss"],
            },
            "train_ids_sha256": _hash_ids(official_train["id"].astype(str).tolist()),
            "validation_ids_sha256": _hash_ids(validation["id"].astype(str).tolist()),
            "wall_seconds": float(time.perf_counter() - fold_start),
            "protocol_sha256": protocol_sha,
        }
        fold_dir = run_dir / f"fold_{fold}"
        _save_fold_model(
            fold_dir,
            experiment,
            pipeline,
            classifier,
            fold_report,
            split_sha,
            baseline_cfg,
        )
        fold_records[str(fold)] = fold_report
        print(
            f"{experiment.experiment_id}: fold {fold}/4 complete; "
            f"BA={fold_metric['balanced_accuracy_18']:.6f}; train={len(train_labels)}",
            flush=True,
        )
        del pipeline, classifier, train_matrix, validation_matrix, sample_weight

    pred_labels = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    oof = dev[["id", "prompt_id", "r06_dev_fold", "model"]].copy()
    oof = oof.rename(columns={"r06_dev_fold": "dev_fold"})
    oof["pred_model"] = pred_labels
    for index, label in enumerate(CANONICAL_LABELS):
        oof[f"prob_{label}"] = probabilities[:, index]
    for index, label in enumerate(CANONICAL_LABELS):
        oof[f"logit_{label}"] = logits[:, index]
    oof_sha = _write_oof(run_dir, oof, split_sha)
    metrics = _compute_metrics(dev, oof, probabilities)
    metrics.update(
        {
            "experiment_id": experiment.experiment_id,
            "experiment_role": experiment.role,
            "external_set": experiment.external_set,
            "external_rows": int(len(external)),
            "train_rows_per_fold": int(expected_train_count),
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "r06_split_sha256": split_sha,
            "oof_sha256": oof_sha,
            "protocol_sha256": protocol_sha,
            "folds": {
                fold: {
                    "balanced_accuracy_18": record["validation_metrics"]["balanced_accuracy_18"],
                    "train_rows": record["total_train_rows"],
                    "validation_rows": record["validation_rows"],
                    "wall_seconds": record["wall_seconds"],
                }
                for fold, record in fold_records.items()
            },
            "fold_balanced_accuracy_mean": float(
                np.mean([fold_records[str(f)]["validation_metrics"]["balanced_accuracy_18"] for f in range(5)])
            ),
            "fold_balanced_accuracy_std_population": float(
                np.std([fold_records[str(f)]["validation_metrics"]["balanced_accuracy_18"] for f in range(5)], ddof=0)
            ),
        }
    )
    _write_json(run_dir / "metrics.json", metrics)
    root_manifest = {
        "format_version": "r06_b03_safe_artifact_v1",
        "experiment_id": experiment.experiment_id,
        "experiment_role": experiment.role,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "files": {
            "oof.parquet": {"sha256": oof_sha, "size_bytes": int((run_dir / "oof.parquet").stat().st_size)},
            "metrics.json": {"sha256": _sha256_file(run_dir / "metrics.json"), "size_bytes": int((run_dir / "metrics.json").stat().st_size)},
        },
        "fold_artifact_manifests": {
            str(fold): {
                "path": f"fold_{fold}/artifact_manifest.json",
                "sha256": _sha256_file(run_dir / f"fold_{fold}/artifact_manifest.json"),
            }
            for fold in range(5)
        },
    }
    _write_json(run_dir / "artifact_manifest.json", root_manifest)
    metrics["wall_seconds_total"] = float(time.perf_counter() - experiment_start)
    _write_json(run_dir / "metrics.json", metrics)
    root_manifest["files"]["metrics.json"] = {
        "sha256": _sha256_file(run_dir / "metrics.json"),
        "size_bytes": int((run_dir / "metrics.json").stat().st_size),
    }
    _write_json(run_dir / "artifact_manifest.json", root_manifest)
    return oof, metrics


def _compute_metrics(dev: pd.DataFrame, oof: pd.DataFrame, probabilities: np.ndarray) -> dict[str, Any]:
    truth = dev[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
    prediction = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probability_frame = pd.DataFrame(probabilities, columns=list(CANONICAL_LABELS))
    probability_frame.insert(0, "id", oof["id"].astype(str).to_numpy())
    core = evaluate_predictions(truth, prediction, probability_frame)
    y = truth["model"].astype(str).to_numpy()
    one_hot = np.zeros_like(probabilities, dtype=np.float64)
    label_positions = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    for row, label in enumerate(y):
        one_hot[row, label_positions[label]] = 1.0
    brier = float(np.mean(np.sum(np.square(probabilities - one_hot), axis=1)))
    confidence = probabilities.max(axis=1)
    correct = (np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)] == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    calibration_bins = []
    for index in range(15):
        lower, upper = float(edges[index]), float(edges[index + 1])
        mask = (confidence >= lower) & (
            (confidence < upper) if index < 14 else (confidence <= upper)
        )
        count = int(mask.sum())
        if count:
            bin_accuracy = float(correct[mask].mean())
            bin_confidence = float(confidence[mask].mean())
            ece += count / len(confidence) * abs(bin_accuracy - bin_confidence)
        else:
            bin_accuracy = None
            bin_confidence = None
        calibration_bins.append(
            {
                "bin": index,
                "lower_inclusive": lower,
                "upper_exclusive": upper if index < 14 else None,
                "upper_inclusive": upper if index == 14 else None,
                "count": count,
                "accuracy": bin_accuracy,
                "mean_confidence": bin_confidence,
            }
        )

    fold_ba = {}
    for fold in range(5):
        mask = oof["dev_fold"].to_numpy(dtype=np.int64) == fold
        fold_truth = truth.loc[mask].reset_index(drop=True)
        fold_pred = prediction.loc[mask].reset_index(drop=True)
        fold_probs = probability_frame.loc[mask].reset_index(drop=True)
        fold_ba[str(fold)] = evaluate_predictions(fold_truth, fold_pred, fold_probs)["balanced_accuracy_18"]
    recalls = core["per_class_recall"]
    denominators = {label: int((y == label).sum()) for label in CANONICAL_LABELS}
    numerators = {
        label: int(round(float(recalls[label] or 0.0) * denominators[label]))
        for label in CANONICAL_LABELS
    }
    return {
        "n_rows": int(len(oof)),
        "pooled_metrics": {
            "balanced_accuracy_18": core["balanced_accuracy_18"],
            "macro_f1": core["macro_f1"],
            "multi_class_log_loss": core["multi_class_log_loss"],
            "multi_class_brier_score": brier,
            "ece_15_top_label": float(ece),
            "brier_definition": "mean over rows of the sum of squared 18-class probability errors",
            "ece_definition": "15 equal-width top-label confidence bins on [0,1], weighted by row share",
        },
        "per_class": {
            label: {
                "recall": recalls[label],
                "correct_rows": numerators[label],
                "denominator_rows": denominators[label],
            }
            for label in CANONICAL_LABELS
        },
        "per_fold_balanced_accuracy": fold_ba,
        "per_fold_balanced_accuracy_mean": float(np.mean(list(fold_ba.values()))),
        "per_fold_balanced_accuracy_std_population": float(np.std(list(fold_ba.values()), ddof=0)),
        "confusion_matrix_18": core["confusion_matrix_18"],
        "label_order": list(CANONICAL_LABELS),
        "ece_15_bins": calibration_bins,
    }


def _make_classifier_from_saved_state(artifact: dict[str, Any], model_state: dict[str, Any]) -> LogisticRegression:
    classifier = LogisticRegression(
        C=float(model_state["classifier"]["C"]),
        max_iter=int(model_state["classifier"]["max_iter"]),
        class_weight=None,
        solver="lbfgs",
        random_state=int(model_state["classifier"]["random_state"]),
    )
    classifier.classes_ = np.asarray(artifact["classes"], dtype=object)
    classifier.coef_ = np.asarray(artifact["coef"], dtype=np.float64)
    classifier.intercept_ = np.asarray(artifact["intercept"], dtype=np.float64)
    classifier.n_features_in_ = int(classifier.coef_.shape[1])
    classifier.n_iter_ = np.asarray(model_state["classifier"]["n_iter"], dtype=np.int32)
    return classifier


def _predict_from_id_text(
    pipeline: Any,
    classifier: LogisticRegression,
    id_text: pd.DataFrame,
) -> tuple[list[str], np.ndarray]:
    if list(id_text.columns) != ["id", "text"]:
        raise ValueError("cold-start inference accepts only columns (id, text) in that order")
    ids = id_text["id"].astype(str).tolist()
    texts = id_text["text"].astype(str).tolist()
    matrix = pipeline.transform(texts)
    probs, _ = _ordered_probabilities(classifier, matrix)
    return ids, probs


def verify_cold_start_parity(
    dev: pd.DataFrame,
    *,
    split_sha: str,
    save_reports: bool = True,
) -> dict[str, Any]:
    """Reload every safe fold artifact and check single/batch and OOF parity."""
    experiment_results: dict[str, Any] = {}
    all_single_batch: list[float] = []
    all_oof_diffs: list[float] = []
    for experiment in EXPERIMENTS:
        run_dir = RUNS_ROOT / experiment.experiment_id
        try:
            saved_oof = pq.read_table(run_dir / "oof.parquet").to_pandas()
        except Exception as exc:
            raise DataContractError(f"cannot reload {experiment.experiment_id} OOF Parquet") from exc
        saved_metadata = pq.read_schema(run_dir / "oof.parquet").metadata or {}
        if saved_metadata.get(b"training_scope") != TRAINING_SCOPE.encode("ascii"):
            raise DataContractError("OOF training_scope metadata is missing or incorrect")
        if saved_metadata.get(b"competition_submission_scope_status") != SUBMISSION_STATUS.encode("ascii"):
            raise DataContractError("OOF submission scope metadata is missing or incorrect")
        if saved_metadata.get(b"r06_split_sha256") != split_sha.encode("ascii"):
            raise DataContractError("OOF R06 split metadata is missing or incorrect")
        per_fold = {}
        for fold in range(5):
            fold_dir = run_dir / f"fold_{fold}"
            artifact = load_sparse_artifact(fold_dir, experiment.experiment_id)
            state = json.loads((fold_dir / "model_state.json").read_text(encoding="utf-8"))
            for key, value in {
                "training_scope": TRAINING_SCOPE,
                "competition_submission_scope_status": SUBMISSION_STATUS,
                "r06_split_sha256": split_sha,
            }.items():
                if state.get(key) != value:
                    raise DataContractError(f"{experiment.experiment_id} fold {fold} model state lacks {key}")
            classifier = _make_classifier_from_saved_state(artifact, state)
            val = dev.loc[dev["r06_dev_fold"] == fold, ["id", "text"]].reset_index(drop=True)
            if len(val) != 180:
                raise DataContractError(f"{experiment.experiment_id} fold {fold} validation rows are invalid")
            one_ids, one_probs = _predict_from_id_text(artifact["pipeline"], classifier, val.iloc[:1].copy())
            four_ids, four_probs = _predict_from_id_text(artifact["pipeline"], classifier, val.iloc[:4].copy())
            single_batch_diff = float(np.max(np.abs(one_probs[0] - four_probs[0])))
            if one_ids[0] != four_ids[0] or single_batch_diff != 0.0:
                raise DataContractError(f"{experiment.experiment_id} fold {fold} single/batch parity failed")

            all_ids, all_probs = _predict_from_id_text(artifact["pipeline"], classifier, val)
            expected = (
                saved_oof.loc[saved_oof["dev_fold"] == fold]
                .set_index("id")
                .loc[all_ids, [f"prob_{label}" for label in CANONICAL_LABELS]]
                .to_numpy(dtype=np.float64)
            )
            oof_diff = float(np.max(np.abs(all_probs - expected)))
            if oof_diff >= 1e-12:
                raise DataContractError(f"{experiment.experiment_id} fold {fold} differs from saved OOF")
            per_fold[str(fold)] = {
                "1v4_max_abs_probability_difference": single_batch_diff,
                "vs_oof_max_abs_probability_difference": oof_diff,
                "validation_rows_checked": len(val),
                "inference_input_columns": ["id", "text"],
                "artifact_manifest_sha256": _sha256_file(fold_dir / "artifact_manifest.json"),
            }
            all_single_batch.append(single_batch_diff)
            all_oof_diffs.append(oof_diff)
        experiment_results[experiment.experiment_id] = {
            "folds": per_fold,
            "max_1v4_difference": max(value["1v4_max_abs_probability_difference"] for value in per_fold.values()),
            "max_vs_oof_difference": max(value["vs_oof_max_abs_probability_difference"] for value in per_fold.values()),
        }
    result = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "experiments_checked": len(EXPERIMENTS),
        "fold_artifacts_checked": len(EXPERIMENTS) * 5,
        "all_1v4_exact_zero": all(value == 0.0 for value in all_single_batch),
        "max_1v4_difference": max(all_single_batch, default=0.0),
        "max_vs_oof_difference": max(all_oof_diffs, default=0.0),
        "experiments": experiment_results,
    }
    if not result["all_1v4_exact_zero"] or result["max_vs_oof_difference"] >= 1e-12:
        raise DataContractError("cold-start parity failed its exact/tolerance contract")
    if save_reports:
        _write_json(ARTIFACTS_ROOT / "b03_r06_cold_start.json", result)
        for experiment in EXPERIMENTS:
            _write_json(RUNS_ROOT / experiment.experiment_id / "cold_start.json", experiment_results[experiment.experiment_id])
    return result


def _family_confusion(oof: pd.DataFrame) -> dict[str, Any]:
    families = sorted(set(LABEL_TO_FAMILY.values()))
    index = {family: position for position, family in enumerate(families)}
    matrix = np.zeros((len(families), len(families)), dtype=np.int64)
    for truth, pred in zip(oof["model"].astype(str), oof["pred_model"].astype(str), strict=True):
        matrix[index[LABEL_TO_FAMILY[truth]], index[LABEL_TO_FAMILY[pred]]] += 1
    return {"family_order": families, "confusion_matrix": matrix.tolist()}


def _comparisons(
    dev: pd.DataFrame,
    oofs: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    pred = {
        experiment_id: oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
        for experiment_id, oof in oofs.items()
    }
    specs = (
        ("D1_vs_D0", "R06_D0_b03_official", "R06_D1_b03_p1_2to1"),
        ("D2_vs_D0", "R06_D0_b03_official", "R06_D2_b03_p1p2_2to1"),
        ("D2_vs_D1", "R06_D1_b03_p1_2to1", "R06_D2_b03_p1p2_2to1"),
        ("D2_1to1_vs_D2_2to1", "R06_D2_b03_p1p2_2to1", "R06_D2_b03_p1p2_1to1"),
    )
    comparisons = {}
    truth = dev[["id", "prompt_id", "model"]].copy()
    for name, control_id, treatment_id in specs:
        comparisons[name] = {
            "control": control_id,
            "treatment": treatment_id,
            "delta_definition": "treatment_minus_control",
            "primary_metric": "balanced_accuracy_18",
            **paired_prompt_cluster_bootstrap(
                truth,
                pred[control_id],
                pred[treatment_id],
                n_resamples=BOOTSTRAP_RESAMPLES,
                seed=GLOBAL_SEED,
            ),
        }
    return comparisons


def _write_global_summaries(
    dev: pd.DataFrame,
    all_oofs: dict[str, pd.DataFrame],
    all_metrics: dict[str, dict[str, Any]],
    split_sha: str,
    projection_sha: str,
    protocol_sha: str,
) -> dict[str, Any]:
    comparisons = _comparisons(dev, all_oofs)
    _write_json(
        ARTIFACTS_ROOT / "b03_r06_bootstrap_pairs.json",
        {
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "r06_split_sha256": split_sha,
            "metric": "balanced_accuracy_18",
            "n_prompt_clusters": 50,
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": GLOBAL_SEED,
            "delta_definition": "treatment_minus_control",
            "comparisons": comparisons,
        },
    )

    summary: dict[str, Any] = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "dev50_projection_sha256": projection_sha,
        "protocol_sha256": protocol_sha,
        "n_dev_rows": int(len(dev)),
        "n_dev_prompts": int(dev["prompt_id"].nunique()),
        "label_order": list(CANONICAL_LABELS),
        "mass_rule": "equal total effective mass per class; source split by R/(R+1) official and 1/(R+1) external when both sources exist",
        "experiments": all_metrics,
        "bootstrap_pairs": comparisons,
    }
    _write_json(ARTIFACTS_ROOT / "b03_r06_summary.json", summary)

    comparison_rows = []
    d0_ba = all_metrics["R06_D0_b03_official"]["pooled_metrics"]["balanced_accuracy_18"]
    for experiment in EXPERIMENTS:
        metrics = all_metrics[experiment.experiment_id]
        pooled = metrics["pooled_metrics"]
        ba = pooled["balanced_accuracy_18"]
        comparison_rows.append(
            {
                "experiment_id": experiment.experiment_id,
                "role": experiment.role,
                "external_set": experiment.external_set,
                "external_rows": metrics["external_rows"],
                "train_rows_per_fold": metrics["train_rows_per_fold"],
                "balanced_accuracy_18": ba,
                "delta_ba_vs_D0": float(ba - d0_ba),
                "macro_f1": pooled["macro_f1"],
                "multi_class_log_loss": pooled["multi_class_log_loss"],
                "multi_class_brier_score": pooled["multi_class_brier_score"],
                "ece_15_top_label": pooled["ece_15_top_label"],
                "fold_ba_mean": metrics["fold_balanced_accuracy_mean"],
                "fold_ba_std_population": metrics["fold_balanced_accuracy_std_population"],
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        ARTIFACTS_ROOT / "b03_r06_comparison.csv", index=False, lineterminator="\n"
    )

    recall_rows = []
    family_summary = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "experiments": {},
    }
    for experiment in EXPERIMENTS:
        exp_id = experiment.experiment_id
        oof = all_oofs[exp_id]
        truth = dev[["id", "prompt_id", "model"]].copy()
        prediction = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
        probability_frame = pd.DataFrame(
            oof[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64),
            columns=list(CANONICAL_LABELS),
        )
        probability_frame.insert(0, "id", oof["id"].astype(str).to_numpy())
        core = evaluate_predictions(truth, prediction, probability_frame)
        for label in CANONICAL_LABELS:
            recall = core["per_class_recall"][label]
            denominator = int((dev["model"] == label).sum())
            recall_rows.append(
                {
                    "experiment_id": exp_id,
                    "label": label,
                    "recall": recall,
                    "correct_rows": int(round(float(recall or 0.0) * denominator)),
                    "denominator_rows": denominator,
                }
            )
        family_summary["experiments"][exp_id] = _family_confusion(oof)
    pd.DataFrame(recall_rows).to_csv(
        ARTIFACTS_ROOT / "b03_r06_per_class_recall.csv", index=False, lineterminator="\n"
    )
    _write_json(ARTIFACTS_ROOT / "b03_r06_family_confusion.json", family_summary)
    return summary


def run_b03_r06() -> dict[str, Any]:
    dev, split_manifest = authenticate_r06_projection()
    split_sha = str(split_manifest["r06_split_sha256"])
    projection_sha = str(split_manifest["dev50_projection_sha256"])
    config, protocol_sha = protocol_config()
    # External tables are admitted in the explicitly authorized local-research scope.
    # Only text and canonical model labels are materialized for training.
    p1_table = require_r06_admitted(P1_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY")
    p1p2_table = require_r06_admitted(P1_P2_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY")
    p1 = p1_table.select(["text", "model"]).to_pandas()
    p1p2 = p1p2_table.select(["text", "model"]).to_pandas()
    if len(p1) != 2466 or len(p1p2) != 3233:
        raise DataContractError("R06 admitted P1 or P1+P2 row counts changed")
    external_sets = {
        "official": pd.DataFrame({"text": pd.Series(dtype=str), "model": pd.Series(dtype=str)}),
        "p1": p1,
        "p1p2": p1p2,
    }

    all_oofs: dict[str, pd.DataFrame] = {}
    all_metrics: dict[str, dict[str, Any]] = {}
    for experiment in EXPERIMENTS:
        oof, metrics = _train_experiment(
            experiment,
            dev,
            external_sets[experiment.external_set],
            split_sha=split_sha,
            config=config,
            protocol_sha=protocol_sha,
        )
        all_oofs[experiment.experiment_id] = oof
        all_metrics[experiment.experiment_id] = metrics

    cold_start = verify_cold_start_parity(dev, split_sha=split_sha, save_reports=True)
    summary = _write_global_summaries(
        dev,
        all_oofs,
        all_metrics,
        split_sha,
        projection_sha,
        protocol_sha,
    )
    return {
        "summary": summary,
        "cold_start": cold_start,
        "experiments": {
            experiment.experiment_id: {
                "balanced_accuracy_18": all_metrics[experiment.experiment_id]["pooled_metrics"]["balanced_accuracy_18"],
                "macro_f1": all_metrics[experiment.experiment_id]["pooled_metrics"]["macro_f1"],
                "multi_class_log_loss": all_metrics[experiment.experiment_id]["pooled_metrics"]["multi_class_log_loss"],
                "multi_class_brier_score": all_metrics[experiment.experiment_id]["pooled_metrics"]["multi_class_brier_score"],
                "ece_15_top_label": all_metrics[experiment.experiment_id]["pooled_metrics"]["ece_15_top_label"],
                "fold_balanced_accuracy": all_metrics[experiment.experiment_id]["per_fold_balanced_accuracy"],
                "fold_balanced_accuracy_mean": all_metrics[experiment.experiment_id]["fold_balanced_accuracy_mean"],
                "fold_balanced_accuracy_std_population": all_metrics[experiment.experiment_id]["fold_balanced_accuracy_std_population"],
            }
            for experiment in EXPERIMENTS
        },
        "bootstrap_pairs": summary["bootstrap_pairs"],
    }


def main() -> None:
    result = run_b03_r06()
    print(
        json.dumps(
            {
                "r06_split_sha256": result["summary"]["r06_split_sha256"],
                "experiments": result["experiments"],
                "bootstrap_pairs": result["bootstrap_pairs"],
                "cold_start": {
                    "all_1v4_exact_zero": result["cold_start"]["all_1v4_exact_zero"],
                    "max_1v4_difference": result["cold_start"]["max_1v4_difference"],
                    "max_vs_oof_difference": result["cold_start"]["max_vs_oof_difference"],
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
