"""Run the preregistered local-only B03 D0/D1 DATA02 comparison.

All official examples are loaded through the authenticated Dev-only loader.
The external candidate is accepted only through the explicit
``LOCAL_RESEARCH_ONLY`` admission scope. Model features receive text strings
only; IDs, prompt IDs, source metadata, and routing fields are never features.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from ...baselines.artifacts import load_sparse_artifact, save_sparse_artifact
from ...baselines.common import (
    SPLIT_MANIFEST_PATH,
    SPLIT_PATH,
    TRAIN_PATH,
    fold_id_digests,
    protocol_config as r04_protocol_config,
)
from ...baselines.m2_sparse import _ordered_probabilities, _pipeline_for
from ...lockbox import authenticate_split, load_dev_only
from ...metrics import evaluate_predictions
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ...split import PROJECT_ROOT
from ..r05a.common import calibration_diagnostics
from ..r05b_data01.track_a_train import (
    BOOTSTRAP_RESAMPLES,
    GLOBAL_SEED,
    _assert_verified_bundle,
    compute_effective_weights,
    require_admitted_candidate,
    validate_dev_frame,
)


PROTOCOL_PATH = PROJECT_ROOT / "research/NTL-R05B-DATA02/protocol_config.json"
DATA02_MANIFEST_PATH = PROJECT_ROOT / "data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json"
CANDIDATE_PATH = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"
DATA01_MANIFEST_PATH = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01/admission_manifest.json"
R03_MANIFEST_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/public_data_admission_manifest.json"
RUN_ROOT = PROJECT_ROOT / "runs/NTL-R05B-DATA02"
ARTIFACTS_ROOT = PROJECT_ROOT / "research/NTL-R05B-DATA02/artifacts"
R04_B03_OOF_PATH = PROJECT_ROOT / "runs/NTL-R04/B03_combined_sparse_xrtok_lr/oof.parquet"

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "D0_b03_official": {
        "role": "PRIMARY_CONTROL",
        "official_weight": 1.0,
        "external_weight": 0.0,
        "use_external": False,
    },
    "D1_b03_pub_w05": {
        "role": "PRIMARY_TREATMENT",
        "official_weight": 1.0,
        "external_weight": 0.5,
        "use_external": True,
    },
    "D1_b03_pub_w10": {
        "role": "SECONDARY_SENSITIVITY_CONTROL_NOT_PRIMARY",
        "official_weight": 1.0,
        "external_weight": 1.0,
        "use_external": True,
    },
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_oof_parquet(oof: pd.DataFrame, path: Path) -> None:
    """Write the unchanged OOF columns with DATA02 scope in schema metadata."""
    table = pa.Table.from_pandas(oof, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"training_scope"] = b"LOCAL_RESEARCH_ONLY"
    metadata[b"competition_submission_scope_status"] = b"NOT_SUBMISSION_CLEARED"
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="snappy")


def _prob_columns() -> list[str]:
    return [f"prob_{label}" for label in CANONICAL_LABELS]


def _logit_columns() -> list[str]:
    return [f"logit_{label}" for label in CANONICAL_LABELS]


def _load_protocol() -> tuple[dict[str, Any], str]:
    payload = PROTOCOL_PATH.read_bytes()
    config = json.loads(payload.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError("DATA02 protocol must be a JSON object")
    return config, _sha256_bytes(payload)


def _assert_frozen_inputs(config: Mapping[str, Any]) -> None:
    contract = config["data_contract"]
    expected_hashes = (
        (DATA01_MANIFEST_PATH, contract["data01_manifest_sha256"]),
        (R03_MANIFEST_PATH, contract["r03_manifest_sha256"]),
    )
    for path, expected in expected_hashes:
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"protected manifest SHA-256 changed: {path.relative_to(PROJECT_ROOT)}")
    if config.get("training_scope") != "LOCAL_RESEARCH_ONLY":
        raise PermissionError("DATA02 protocol must authorize LOCAL_RESEARCH_ONLY")
    if config.get("competition_submission_scope_status") != "NOT_SUBMISSION_CLEARED":
        raise PermissionError("DATA02 protocol must remain NOT_SUBMISSION_CLEARED")


def load_authenticated_dev_with_folds(access_log_path: Path | None = None) -> pd.DataFrame:
    """Load Dev rows only and join frozen folds without writing into R04/R05A."""
    access_log = access_log_path or RUN_ROOT / "dev_only_access_log.jsonl"
    dev = load_dev_only(
        TRAIN_PATH,
        SPLIT_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
        access_log_path=access_log,
    )
    assignments, _ = authenticate_split(
        TRAIN_PATH,
        SPLIT_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
    )
    lockbox_ids = set(
        assignments.loc[assignments["partition"] == "prospective_lockbox", "id"].astype(str)
    )
    dev_assignments = assignments.loc[
        assignments["partition"] == "dev", ["id", "prompt_id", "dev_fold"]
    ].copy()
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev_assignments["id"] = dev_assignments["id"].astype(str)
    dev_assignments["prompt_id"] = dev_assignments["prompt_id"].astype(str)
    dev_assignments["dev_fold"] = pd.to_numeric(
        dev_assignments["dev_fold"], errors="raise"
    ).astype("int64")
    if set(dev["id"]).intersection(lockbox_ids):
        raise AssertionError("authenticated Dev loader returned a Lockbox ID")
    merged = dev.merge(
        dev_assignments,
        on="id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split"),
    )
    if merged["dev_fold"].isna().any() or not merged["prompt_id"].equals(merged["prompt_id_split"]):
        raise AssertionError("authenticated Dev rows do not match frozen prompt/fold assignments")
    result = merged[["id", "prompt_id", "dev_fold", "text", "model"]].reset_index(drop=True)
    validate_dev_frame(result, enforce_r04_contract=True)
    return result


def _make_pipeline() -> Any:
    config, _ = r04_protocol_config()
    return _pipeline_for("B03_combined_sparse_xrtok_lr", config["m2_sparse_experiments"])


def _family_diagnostics(oof: pd.DataFrame) -> dict[str, Any]:
    truth = oof["model"].astype(str).to_numpy()
    predicted = oof["pred_model"].astype(str).to_numpy()
    correct = truth == predicted
    within = np.asarray(
        [LABEL_TO_FAMILY[left] == LABEL_TO_FAMILY[right] for left, right in zip(truth, predicted)],
        dtype=bool,
    )
    errors = ~correct
    families = sorted(set(LABEL_TO_FAMILY.values()))
    truth_family = [LABEL_TO_FAMILY[label] for label in truth]
    predicted_family = [LABEL_TO_FAMILY[label] for label in predicted]
    family_positions = {family: index for index, family in enumerate(families)}
    matrix = np.zeros((len(families), len(families)), dtype=np.int64)
    for left, right in zip(truth_family, predicted_family):
        matrix[family_positions[left], family_positions[right]] += 1
    return {
        "n_rows": int(len(oof)),
        "error_rows": int(errors.sum()),
        "within_family_error_rate_among_errors": float(within[errors].mean()) if errors.any() else None,
        "between_family_error_rate_among_errors": float((~within[errors]).mean()) if errors.any() else None,
        "within_family_misprediction_rate_all_rows": float((errors & within).mean()),
        "between_family_misprediction_rate_all_rows": float((errors & ~within).mean()),
        "family_confusion": {
            "label_order": families,
            "matrix": matrix.tolist(),
        },
    }


def _metrics_for_experiment(
    dev: pd.DataFrame,
    oof: pd.DataFrame,
    *,
    r04_parity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    truth = dev[["id", "prompt_id", "dev_fold", "model"]].copy().reset_index(drop=True)
    prediction = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probability_frame = pd.DataFrame(
        oof[_prob_columns()].to_numpy(dtype=np.float64), columns=list(CANONICAL_LABELS)
    )
    probability_frame.insert(0, "id", oof["id"].astype(str).to_numpy())
    pooled = evaluate_predictions(truth, prediction, probability_frame)
    fold_ba: dict[str, float] = {}
    for fold in range(5):
        selected = dev["dev_fold"].astype(int).to_numpy() == fold
        fold_truth = truth.loc[selected].reset_index(drop=True)
        fold_pred = prediction.loc[selected].reset_index(drop=True)
        fold_prob = probability_frame.loc[selected].reset_index(drop=True)
        fold_ba[str(fold)] = float(
            evaluate_predictions(fold_truth, fold_pred, fold_prob)["balanced_accuracy_18"]
        )
    values = np.asarray(list(fold_ba.values()), dtype=np.float64)
    calibration = calibration_diagnostics(
        truth["model"].astype(str).tolist(),
        oof[_prob_columns()].to_numpy(dtype=np.float64),
    )
    families = _family_diagnostics(oof)
    return {
        "n_rows": int(len(oof)),
        "pooled_balanced_accuracy": float(pooled["balanced_accuracy_18"]),
        "macro_f1": float(pooled["macro_f1"]),
        "log_loss": float(pooled["multi_class_log_loss"]),
        "brier_score": float(calibration["brier_score"]),
        "ece_15_bins": float(calibration["ece_15_bins"]),
        "per_fold_balanced_accuracy": fold_ba,
        "fold_ba_mean": float(values.mean()),
        "fold_ba_std": float(values.std(ddof=1)),
        "per_class_recall": pooled["per_class_recall"],
        "per_class_support": {
            label: int((truth["model"].astype(str) == label).sum()) for label in CANONICAL_LABELS
        },
        "within_family_balanced_accuracy": pooled["within_family_balanced_accuracy"],
        "within_between_family_error_rates": {
            key: families[key]
            for key in (
                "error_rows",
                "within_family_error_rate_among_errors",
                "between_family_error_rate_among_errors",
                "within_family_misprediction_rate_all_rows",
                "between_family_misprediction_rate_all_rows",
            )
        },
        "confusion_matrix_18": pooled["confusion_matrix_18"],
        "label_order": list(CANONICAL_LABELS),
        "family_confusion": families["family_confusion"],
        "r04_d0_parity_check": dict(r04_parity) if r04_parity is not None else None,
    }


def _align_probabilities_to_canonical(
    probabilities: np.ndarray,
    classes: Sequence[str],
) -> np.ndarray:
    aligned = np.zeros((len(probabilities), len(CANONICAL_LABELS)), dtype=np.float64)
    for source_index, label in enumerate(classes):
        aligned[:, CANONICAL_LABELS.index(str(label))] = probabilities[:, source_index]
    return aligned


def _predict_loaded_artifact(artifact: Mapping[str, Any], texts: Sequence[str]) -> np.ndarray:
    pipeline = artifact["pipeline"]
    matrix = pipeline.transform(list(texts))
    logits = np.asarray(matrix @ np.asarray(artifact["coef"], dtype=np.float64).T, dtype=np.float64)
    logits += np.asarray(artifact["intercept"], dtype=np.float64)
    raw = np.asarray(softmax(logits, axis=1), dtype=np.float64)
    return _align_probabilities_to_canonical(raw, artifact["classes"])


def _cold_start_experiment(exp_id: str, dev: pd.DataFrame, oof: pd.DataFrame) -> dict[str, Any]:
    aligned_oof = oof.assign(id=oof["id"].astype(str)).set_index("id", drop=False)
    expected = aligned_oof.loc[dev["id"].astype(str), _prob_columns()].to_numpy(dtype=np.float64)
    single_rows = np.zeros_like(expected)
    batch_rows = np.zeros_like(expected)
    fold_checks: dict[str, Any] = {}
    for fold in range(5):
        indices = np.flatnonzero(dev["dev_fold"].astype(int).to_numpy() == fold)
        texts = dev.iloc[indices]["text"].astype(str).tolist()
        artifact = load_sparse_artifact(RUN_ROOT / exp_id / f"fold_{fold}", exp_id)
        one = np.vstack([_predict_loaded_artifact(artifact, [value])[0] for value in texts])
        four_chunks = []
        for start in range(0, len(texts), 4):
            four_chunks.append(_predict_loaded_artifact(artifact, texts[start : start + 4]))
        four = np.vstack(four_chunks)
        single_rows[indices] = one
        batch_rows[indices] = four
        expected_fold = expected[indices]
        one_four = float(np.max(np.abs(one - four)))
        vs_oof = float(np.max(np.abs(four - expected_fold)))
        if one_four != 0.0:
            raise AssertionError(f"{exp_id} fold {fold} cold-start single/batch parity is not exact: {one_four}")
        if not vs_oof < 1e-12:
            raise AssertionError(f"{exp_id} fold {fold} cold-start probabilities differ from OOF: {vs_oof}")
        fold_checks[str(fold)] = {
            "single_vs_batch_1v4_max_abs_diff": one_four,
            "loaded_artifact_vs_oof_max_abs_diff": vs_oof,
            "validation_rows": int(len(indices)),
        }
    one_four_all = float(np.max(np.abs(single_rows - batch_rows)))
    vs_oof_all = float(np.max(np.abs(batch_rows - expected)))
    return {
        "experiment_id": exp_id,
        "single_vs_batch_1v4_max_abs_diff": one_four_all,
        "loaded_artifact_vs_oof_max_abs_diff": vs_oof_all,
        "single_vs_batch_exact": one_four_all == 0.0,
        "matches_oof_below_1e-12": bool(vs_oof_all < 1e-12),
        "inference_features": ["id", "text"],
        "folds": fold_checks,
    }


def _compare_with_r04(oof: pd.DataFrame) -> dict[str, Any]:
    reference = pd.read_parquet(R04_B03_OOF_PATH, engine="pyarrow")
    if "id" not in reference or not set(_prob_columns()).issubset(reference.columns):
        raise ValueError("frozen R04 B03 OOF lacks canonical IDs or probability columns")
    actual = oof.assign(id=oof["id"].astype(str)).set_index("id", drop=False)
    reference = reference.assign(id=reference["id"].astype(str)).set_index("id", drop=False)
    if set(actual.index) != set(reference.index):
        raise AssertionError("D0 OOF IDs differ from frozen R04 B03 OOF")
    actual_matrix = actual.loc[reference.index, _prob_columns()].to_numpy(dtype=np.float64)
    reference_matrix = reference.loc[reference.index, _prob_columns()].to_numpy(dtype=np.float64)
    max_abs = float(np.max(np.abs(actual_matrix - reference_matrix)))
    result = {
        "reference": R04_B03_OOF_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "n_rows": int(len(reference)),
        "max_abs_probability_difference": max_abs,
        "threshold": 1e-12,
        "passed": bool(max_abs < 1e-12),
    }
    if not result["passed"]:
        raise AssertionError(f"D0 does not reproduce R04 B03 OOF below 1e-12: max_abs={max_abs}")
    return result


def _write_fold_artifact(
    fold_dir: Path,
    exp_id: str,
    pipeline: Any,
    model: LogisticRegression,
    fold_report: Mapping[str, Any],
) -> None:
    manifest = save_sparse_artifact(fold_dir, exp_id, pipeline, model)
    state_path = fold_dir / "model_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["training_scope"] = "LOCAL_RESEARCH_ONLY"
    state["competition_submission_scope_status"] = "NOT_SUBMISSION_CLEARED"
    state_path.write_text(
        json.dumps(state, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    manifest["files"]["model_state.json"] = {
        "sha256": _sha256_file(state_path),
        "size_bytes": int(state_path.stat().st_size),
    }
    report_path = fold_dir / "fold_report.json"
    _write_json(report_path, dict(fold_report))
    manifest["files"]["fold_report.json"] = {
        "sha256": _sha256_file(report_path),
        "size_bytes": int(report_path.stat().st_size),
    }
    manifest["training_scope"] = "LOCAL_RESEARCH_ONLY"
    manifest["competition_submission_scope_status"] = "NOT_SUBMISSION_CLEARED"
    (fold_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def fit_b03_experiment(
    dev: pd.DataFrame,
    exp_id: str,
    candidate_bundle: Any | None = None,
    *,
    pipeline_factory: Callable[[], Any] | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Train one fold-local B03 variant using the same five-fold code path."""
    if exp_id not in EXPERIMENTS:
        raise ValueError(f"unknown DATA02 experiment: {exp_id}")
    validate_dev_frame(dev, enforce_r04_contract=True)
    experiment = EXPERIMENTS[exp_id]
    uses_external = bool(experiment["use_external"])
    if uses_external:
        if candidate_bundle is None:
            raise PermissionError("D1 requires a gate-issued LOCAL_RESEARCH_ONLY candidate bundle")
        _assert_verified_bundle(candidate_bundle, allowed_scope="LOCAL_RESEARCH_ONLY")
    elif candidate_bundle is not None:
        _assert_verified_bundle(candidate_bundle, allowed_scope="LOCAL_RESEARCH_ONLY")

    data_config, protocol_hash = _load_protocol()
    _assert_frozen_inputs(data_config)
    r04_config, r04_protocol_hash = r04_protocol_config()
    classifier_cfg = r04_config["m2_sparse_experiments"]["B03_combined_sparse_xrtok_lr"]
    c_value = float(classifier_cfg["C"])
    max_iter = int(classifier_cfg["max_iter"])
    random_state = int(classifier_cfg.get("seed", r04_config["global_seed"]))
    pipeline_factory = pipeline_factory or _make_pipeline

    frame = dev.reset_index(drop=True).copy()
    official_labels = frame["model"].astype(str).to_numpy(dtype=object)
    official_ids = frame["id"].astype(str).to_numpy(dtype=object)
    official_texts = frame["text"].astype(str).tolist()
    if uses_external:
        ext_frame = candidate_bundle.candidate[["text", "model"]].copy().reset_index(drop=True)
        ext_texts = ext_frame["text"].astype(str).tolist()
        ext_labels = ext_frame["model"].astype(str).to_numpy(dtype=object)
        ext_sha = str(candidate_bundle.candidate_sha256)
        external_weight = float(experiment["external_weight"])
    else:
        ext_texts = []
        ext_labels = np.asarray([], dtype=object)
        ext_sha = None
        external_weight = 0.0

    probabilities = np.zeros((len(frame), len(CANONICAL_LABELS)), dtype=np.float64)
    logits = np.zeros_like(probabilities)
    fold_records: dict[str, Any] = {}
    start_time = time.perf_counter()

    for fold in range(5):
        train_mask = frame["dev_fold"].astype(int).to_numpy() != fold
        validation_mask = ~train_mask
        train_indices = np.flatnonzero(train_mask)
        validation_indices = np.flatnonzero(validation_mask)
        train_texts = [official_texts[index] for index in train_indices]
        validation_texts = [official_texts[index] for index in validation_indices]
        train_labels = official_labels[train_indices]
        domains = np.full(len(train_labels), float(experiment["official_weight"]), dtype=np.float64)
        if uses_external:
            train_texts = train_texts + ext_texts
            train_labels = np.concatenate([train_labels, ext_labels])
            domains = np.concatenate(
                [domains, np.full(len(ext_labels), external_weight, dtype=np.float64)]
            )

        sample_weight, class_balance, weight_summary = compute_effective_weights(train_labels, domains)
        pipeline = pipeline_factory()
        train_matrix = pipeline.fit_transform(train_texts)
        validation_matrix = pipeline.transform(validation_texts)
        model = LogisticRegression(
            C=c_value,
            max_iter=max_iter,
            solver="lbfgs",
            class_weight=None if uses_external else "balanced",
            random_state=random_state,
        )
        # D0 keeps the exact R04 class_weight='balanced' fitting path. The
        # explicit weights are still computed for fold audit reporting. D1
        # passes those same per-row effective weights directly to sklearn.
        model.fit(
            train_matrix,
            train_labels,
            **({"sample_weight": sample_weight} if uses_external else {}),
        )
        fold_probs, fold_logits = _ordered_probabilities(model, validation_matrix)
        probabilities[validation_indices] = fold_probs
        logits[validation_indices] = fold_logits

        official_domain_mask = np.zeros(len(domains), dtype=bool)
        official_domain_mask[: len(train_indices)] = True
        external_domain_mask = np.zeros(len(domains), dtype=bool)
        if uses_external:
            external_domain_mask[len(train_indices) :] = True
        per_class: dict[str, Any] = {}
        for label in CANONICAL_LABELS:
            official_class_mask = (train_labels == label) & official_domain_mask
            external_class_mask = (train_labels == label) & external_domain_mask
            official_row_weight = float(sample_weight[official_class_mask][0])
            external_row_weight = (
                float(sample_weight[external_class_mask][0]) if external_class_mask.any() else None
            )
            per_class[label] = {
                "official_rows": int(official_class_mask.sum()),
                "external_rows": int(external_class_mask.sum()),
                "official_effective_weight_per_row": official_row_weight,
                "external_effective_weight_per_row": external_row_weight,
                "official_to_external_effective_row_weight_ratio": (
                    float(official_row_weight / external_row_weight)
                    if external_row_weight is not None
                    else None
                ),
                "official_effective_weight_total": float(sample_weight[official_class_mask].sum()),
                "external_effective_weight_total": float(sample_weight[external_class_mask].sum()),
                "total_effective_weight": float(sample_weight[(train_labels == label)].sum()),
            }
        if uses_external:
            expected_ratio = float(experiment["official_weight"]) / external_weight
            actual_ratios = [
                float(per_class[label]["official_to_external_effective_row_weight_ratio"])
                for label in CANONICAL_LABELS
            ]
            if not np.allclose(actual_ratios, expected_ratio, rtol=0.0, atol=1e-12):
                raise AssertionError("D1 within-class official/external effective row ratio is incorrect")

        digest_fields = fold_id_digests(frame, fold)
        fold_report = {
            "experiment_id": exp_id,
            "fold": int(fold),
            **digest_fields,
            "external_candidate_sha256": ext_sha,
            "training_scope": "LOCAL_RESEARCH_ONLY",
            "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
            "fit_scope": (
                "official_outer_train_fold_plus_admitted_candidate"
                if uses_external
                else "official_outer_train_fold_only"
            ),
            "training_row_counts": {
                "official_train_rows": int(len(train_indices)),
                "external_train_rows": int(len(ext_labels)),
                "total_train_rows": int(len(train_texts)),
                "validation_rows": int(len(validation_indices)),
                "feature_fit_rows": int(len(train_texts)),
            },
            "external_prompt_groups": int(
                candidate_bundle.candidate["prompt_group"].nunique()
            ) if uses_external else 0,
            "domain_weights": {
                "official_weight": float(experiment["official_weight"]),
                "external_weight": external_weight,
                "official_to_external_ratio": (
                    float(experiment["official_weight"]) / external_weight if uses_external else None
                ),
            },
            "sample_weight_contract": {
                "class_weight_parameter": None if uses_external else "balanced",
                "d1_effective_weights_passed_as_sample_weight": uses_external,
                "effective_weight_formula_for_d1": "w_i = domain_weight_i * class_balance_weight(y_i)",
                "effective_total_weight_equal_for_all_classes": True,
                "target_total_per_class": float(weight_summary["target_total_per_class"]),
                "total_effective_weight": float(weight_summary["total_effective_weight"]),
                "class_balance_weight_by_label": class_balance,
                "effective_total_weight_by_class": weight_summary["effective_total_weight_by_class"],
                "per_class_effective_weight_stats": per_class,
            },
            "classifier": {
                "name": "LogisticRegression",
                "C": c_value,
                "max_iter": max_iter,
                "solver": "lbfgs",
                "random_state": random_state,
                "feature_pipeline": "R04 B03_combined_sparse_xrtok_lr",
                "r04_protocol_sha256": r04_protocol_hash,
            },
        }
        fold_records[str(fold)] = fold_report
        if save:
            fold_dir = RUN_ROOT / exp_id / f"fold_{fold}"
            _write_fold_artifact(fold_dir, exp_id, pipeline, model, fold_report)
        del train_matrix, validation_matrix, model, pipeline
        print(f"{exp_id}: completed outer fold {fold}", flush=True)

    oof = frame[["id", "prompt_id", "dev_fold", "model"]].copy()
    oof["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    for column, label in enumerate(CANONICAL_LABELS):
        oof[f"prob_{label}"] = probabilities[:, column]
        oof[f"logit_{label}"] = logits[:, column]
    r04_parity = _compare_with_r04(oof) if exp_id == "D0_b03_official" else None
    metrics = _metrics_for_experiment(frame, oof, r04_parity=r04_parity)
    if save:
        experiment_dir = RUN_ROOT / exp_id
        experiment_dir.mkdir(parents=True, exist_ok=True)
        _write_oof_parquet(oof, experiment_dir / "oof.parquet")
        cold_start = _cold_start_experiment(exp_id, frame, oof)
        manifest = {
            "experiment_id": exp_id,
            "backbone": "B03_combined_sparse_xrtok_lr",
            "role": experiment["role"],
            "official_weight": float(experiment["official_weight"]),
            "external_weight": external_weight,
            "external_candidate_sha256": ext_sha,
            "training_scope": "LOCAL_RESEARCH_ONLY",
            "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
            "data02_protocol_sha256": protocol_hash,
            "r04_protocol_sha256": r04_protocol_hash,
            "oof_file": "oof.parquet",
            "oof_sha256": _sha256_file(experiment_dir / "oof.parquet"),
            "cold_start": cold_start,
            "elapsed_seconds": float(time.perf_counter() - start_time),
        }
        _write_json(experiment_dir / "experiment_manifest.json", manifest)
    else:
        cold_start = None
    return {
        "experiment_id": exp_id,
        "oof": oof,
        "probabilities": probabilities,
        "metrics": metrics,
        "fold_reports": fold_records,
        "r04_parity": r04_parity,
        "cold_start": cold_start,
    }


def _float64_log_loss(labels: Sequence[str], probabilities: np.ndarray) -> float:
    y = np.asarray(labels, dtype=object)
    probs = np.asarray(probabilities, dtype=np.float64)
    eps = np.finfo(np.float64).eps
    clipped = np.clip(probs, eps, 1.0 - eps)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    label_indices = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    indices = np.asarray([label_indices[str(label)] for label in y], dtype=np.int64)
    return float(-np.log(clipped[np.arange(len(y)), indices]).mean())


def paired_prompt_cluster_bootstrap(
    dev: pd.DataFrame,
    first_probabilities: np.ndarray,
    second_probabilities: np.ndarray,
    *,
    first_name: str,
    second_name: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired prompt-cluster bootstrap for BA and float64-eps log loss."""
    if n_resamples <= 0:
        raise ValueError("bootstrap n_resamples must be positive")
    first = np.asarray(first_probabilities, dtype=np.float64)
    second = np.asarray(second_probabilities, dtype=np.float64)
    if first.shape != second.shape or first.shape != (len(dev), len(CANONICAL_LABELS)):
        raise ValueError("bootstrap probability arrays must be aligned n-by-18 matrices")
    prompts = dev["prompt_id"].astype(str).tolist()
    labels = dev["model"].astype(str).tolist()
    unique_prompts = list(dict.fromkeys(prompts))
    rows_by_prompt: dict[str, list[int]] = {}
    for row_index, prompt in enumerate(prompts):
        rows_by_prompt.setdefault(prompt, []).append(row_index)
    rng = np.random.default_rng(seed)
    first_ba: list[float] = []
    second_ba: list[float] = []
    first_ll: list[float] = []
    second_ll: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.integers(0, len(unique_prompts), size=len(unique_prompts))
        sampled_indices = [
            row for prompt_index in drawn for row in rows_by_prompt[unique_prompts[int(prompt_index)]]
        ]
        sampled_labels = [labels[index] for index in sampled_indices]
        if set(sampled_labels) != set(CANONICAL_LABELS):
            continue
        sampled_first = first[sampled_indices]
        sampled_second = second[sampled_indices]

        def balanced_accuracy(values: np.ndarray) -> float:
            predicted_indices = values.argmax(axis=1)
            recalls = []
            for label_index, label in enumerate(CANONICAL_LABELS):
                selected = np.asarray([value == label for value in sampled_labels], dtype=bool)
                recalls.append(float(np.mean(predicted_indices[selected] == label_index)))
            return float(np.mean(recalls))

        first_ba.append(balanced_accuracy(sampled_first))
        second_ba.append(balanced_accuracy(sampled_second))
        first_ll.append(_float64_log_loss(sampled_labels, sampled_first))
        second_ll.append(_float64_log_loss(sampled_labels, sampled_second))

    if len(first_ba) != len(first_ll):
        raise AssertionError("paired bootstrap score draws are misaligned")

    def interval(values: Sequence[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "ci95_low": None, "ci95_high": None}
        low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
        return {"mean": float(np.mean(values)), "ci95_low": float(low), "ci95_high": float(high)}

    truth_indices = np.asarray([CANONICAL_LABELS.index(label) for label in labels], dtype=np.int64)

    def observed_ba(values: np.ndarray) -> float:
        predicted_indices = np.asarray(values, dtype=np.float64).argmax(axis=1)
        recalls = [
            float(np.mean(predicted_indices[truth_indices == label_index] == label_index))
            for label_index in range(len(CANONICAL_LABELS))
        ]
        return float(np.mean(recalls))

    first_ba_point = observed_ba(first)
    second_ba_point = observed_ba(second)
    return {
        "first_experiment": first_name,
        "second_experiment": second_name,
        "delta_direction": "first_experiment_minus_second_experiment",
        "method": "paired prompt-cluster bootstrap; draws missing any canonical class are unscoreable",
        "n_prompt_clusters": int(len(unique_prompts)),
        "n_resamples": int(n_resamples),
        "n_scoreable_draws": int(len(first_ba)),
        "n_unscoreable_missing_class_draws": int(n_resamples - len(first_ba)),
        "seed": int(seed),
        "log_loss_clip_epsilon": float(np.finfo(np.float64).eps),
        "log_loss_clipping_rule": "clip float64 probabilities to [eps, 1-eps], renormalize rows, then mean negative log true-class probability",
        "balanced_accuracy": {
            "first": first_ba_point,
            "second": second_ba_point,
            "delta_first_minus_second": interval([a - b for a, b in zip(first_ba, second_ba)]),
        },
        "log_loss": {
            "first": _float64_log_loss(labels, first),
            "second": _float64_log_loss(labels, second),
            "delta_first_minus_second": interval([a - b for a, b in zip(first_ll, second_ll)]),
        },
    }


def _write_analysis_artifacts(
    dev: pd.DataFrame,
    results: Mapping[str, Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    bootstrap_cfg = config["bootstrap"]
    n_resamples = int(bootstrap_cfg["n_resamples"])
    seed = int(bootstrap_cfg["seed"])
    comparisons = (
        ("D1_b03_pub_w05", "D0_b03_official"),
        ("D1_b03_pub_w10", "D0_b03_official"),
        ("D1_b03_pub_w10", "D1_b03_pub_w05"),
    )
    bootstrap_pairs = {
        f"{first}__vs__{second}": paired_prompt_cluster_bootstrap(
            dev,
            results[first]["probabilities"],
            results[second]["probabilities"],
            first_name=first,
            second_name=second,
            n_resamples=n_resamples,
            seed=seed,
        )
        for first, second in comparisons
    }
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    for exp_id in EXPERIMENTS:
        _write_json(ARTIFACTS_ROOT / f"{exp_id}_metrics.json", results[exp_id]["metrics"])
    _write_json(ARTIFACTS_ROOT / "b03_data02_bootstrap_pairs.json", bootstrap_pairs)

    family_confusions = {
        exp_id: results[exp_id]["metrics"]["family_confusion"] for exp_id in EXPERIMENTS
    }
    _write_json(ARTIFACTS_ROOT / "b03_data02_family_confusion.json", family_confusions)
    cold_start = {exp_id: results[exp_id]["cold_start"] for exp_id in EXPERIMENTS}
    _write_json(ARTIFACTS_ROOT / "b03_data02_cold_start.json", cold_start)

    rows = []
    recall_rows = []
    control = results["D0_b03_official"]["metrics"]
    for exp_id, settings in EXPERIMENTS.items():
        metrics = results[exp_id]["metrics"]
        row: dict[str, Any] = {
            "experiment_id": exp_id,
            "role": settings["role"],
            "official_weight": settings["official_weight"],
            "external_weight": settings["external_weight"],
            "pooled_balanced_accuracy": metrics["pooled_balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "ece_15_bins": metrics["ece_15_bins"],
            "fold_ba_mean": metrics["fold_ba_mean"],
            "fold_ba_std": metrics["fold_ba_std"],
            "r04_d0_max_abs_probability_difference": (
                metrics["r04_d0_parity_check"]["max_abs_probability_difference"]
                if metrics["r04_d0_parity_check"]
                else None
            ),
        }
        for fold, value in metrics["per_fold_balanced_accuracy"].items():
            row[f"fold_{fold}_balanced_accuracy"] = value
        row["delta_pooled_ba_vs_D0"] = metrics["pooled_balanced_accuracy"] - control["pooled_balanced_accuracy"]
        row["delta_log_loss_vs_D0"] = metrics["log_loss"] - control["log_loss"]
        rows.append(row)
        for label in CANONICAL_LABELS:
            recall = metrics["per_class_recall"][label]
            recall_rows.append(
                {
                    "experiment_id": exp_id,
                    "label": label,
                    "support": metrics["per_class_support"][label],
                    "recall": recall,
                    "delta_recall_vs_D0": recall - control["per_class_recall"][label],
                }
            )
    pd.DataFrame(rows).to_csv(ARTIFACTS_ROOT / "b03_data02_comparison.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(ARTIFACTS_ROOT / "b03_data02_per_class_recall.csv", index=False)

    summary = {
        "experiment_id": "NTL-R05B-DATA02",
        "training_scope": "LOCAL_RESEARCH_ONLY",
        "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
        "n_dev_rows": int(len(dev)),
        "n_dev_prompt_clusters": int(dev["prompt_id"].nunique()),
        "dev_fold_counts": dev["dev_fold"].value_counts().sort_index().astype(int).tolist(),
        "candidate_sha256": str(config["data_contract"]["external_candidate_sha256"]),
        "bootstrap_pairs_file": "b03_data02_bootstrap_pairs.json",
        "experiments": {
            exp_id: {
                "role": EXPERIMENTS[exp_id]["role"],
                "official_weight": EXPERIMENTS[exp_id]["official_weight"],
                "external_weight": EXPERIMENTS[exp_id]["external_weight"],
                "metrics": results[exp_id]["metrics"],
                "cold_start": results[exp_id]["cold_start"],
            }
            for exp_id in EXPERIMENTS
        },
        "bootstrap_pairs": bootstrap_pairs,
    }
    _write_json(ARTIFACTS_ROOT / "b03_data02_summary.json", summary)
    return {"bootstrap_pairs": bootstrap_pairs, "summary": summary}


def run_b03_data02() -> dict[str, Any]:
    """Execute all registered runs, then write metrics and paired bootstrap."""
    config, _ = _load_protocol()
    _assert_frozen_inputs(config)
    if config.get("training_scope") != "LOCAL_RESEARCH_ONLY":
        raise PermissionError("DATA02 protocol does not authorize this local research scope")
    if config.get("competition_submission_scope_status") != "NOT_SUBMISSION_CLEARED":
        raise PermissionError("DATA02 must remain outside competition submission scope")
    # The explicit scoped gate runs before official Dev loading or model fitting.
    candidate_bundle = require_admitted_candidate(
        DATA02_MANIFEST_PATH,
        CANDIDATE_PATH,
        allowed_scope="LOCAL_RESEARCH_ONLY",
    )
    _assert_verified_bundle(candidate_bundle, allowed_scope="LOCAL_RESEARCH_ONLY")
    if candidate_bundle.candidate_sha256 != config["data_contract"]["external_candidate_sha256"]:
        raise RuntimeError("candidate hash differs from frozen DATA02 protocol")
    dev = load_authenticated_dev_with_folds()

    results: dict[str, Any] = {}
    for exp_id in EXPERIMENTS:
        results[exp_id] = fit_b03_experiment(
            dev,
            exp_id,
            candidate_bundle if EXPERIMENTS[exp_id]["use_external"] else None,
            save=True,
        )
        print(
            json.dumps(
                {
                    "experiment_id": exp_id,
                    "pooled_balanced_accuracy": results[exp_id]["metrics"]["pooled_balanced_accuracy"],
                    "macro_f1": results[exp_id]["metrics"]["macro_f1"],
                    "log_loss": results[exp_id]["metrics"]["log_loss"],
                    "per_fold_balanced_accuracy": results[exp_id]["metrics"]["per_fold_balanced_accuracy"],
                    "r04_d0_parity_check": results[exp_id]["r04_parity"],
                    "cold_start": results[exp_id]["cold_start"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    analysis = _write_analysis_artifacts(dev, results, config=config)
    return {
        "experiments": {
            exp_id: {
                "metrics": results[exp_id]["metrics"],
                "cold_start": results[exp_id]["cold_start"],
            }
            for exp_id in EXPERIMENTS
        },
        **analysis,
    }


def embed_scope_metadata_in_saved_artifacts() -> dict[str, Any]:
    """Patch scope tags into completed OOF/state artifacts without refitting."""
    dev = load_authenticated_dev_with_folds()
    cold_start_results: dict[str, Any] = {}
    probability_diffs: dict[str, float] = {}
    state_core_preserved: dict[str, bool] = {}
    model_arrays_sha256: dict[str, str] = {}
    model_state_sha256: dict[str, str] = {}
    artifact_manifest_sha256: dict[str, str] = {}
    experiment_manifest_sha256: dict[str, str] = {}
    oof_sha256: dict[str, str] = {}

    for exp_id in EXPERIMENTS:
        experiment_dir = RUN_ROOT / exp_id
        oof_path = experiment_dir / "oof.parquet"
        before_table = pq.read_table(oof_path)
        before_frame = before_table.to_pandas()
        before_probabilities = before_frame[_prob_columns()].to_numpy(dtype=np.float64)
        metadata = dict(before_table.schema.metadata or {})
        metadata[b"training_scope"] = b"LOCAL_RESEARCH_ONLY"
        metadata[b"competition_submission_scope_status"] = b"NOT_SUBMISSION_CLEARED"
        pq.write_table(
            before_table.replace_schema_metadata(metadata),
            oof_path,
            compression="snappy",
        )
        after_table = pq.read_table(oof_path)
        after_frame = after_table.to_pandas()
        after_probabilities = after_frame[_prob_columns()].to_numpy(dtype=np.float64)
        if not np.array_equal(before_probabilities, after_probabilities):
            raise AssertionError(f"{exp_id} OOF probability rows changed while writing schema metadata")
        probability_diffs[exp_id] = float(np.max(np.abs(before_probabilities - after_probabilities)))
        if probability_diffs[exp_id] != 0.0:
            raise AssertionError(f"{exp_id} OOF probability difference is not exactly zero")
        oof_sha256[exp_id] = _sha256_file(oof_path)

        for fold in range(5):
            fold_dir = experiment_dir / f"fold_{fold}"
            state_path = fold_dir / "model_state.json"
            arrays_path = fold_dir / "model_arrays.npz"
            arrays_hash_before = _sha256_file(arrays_path)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            old_scope = state.get("training_scope")
            old_submission_scope = state.get("competition_submission_scope_status")
            if old_scope not in (None, "LOCAL_RESEARCH_ONLY"):
                raise ValueError(f"unexpected training_scope in saved model state: {state_path}")
            if old_submission_scope not in (None, "NOT_SUBMISSION_CLEARED"):
                raise ValueError(f"unexpected competition scope in saved model state: {state_path}")
            core_before = {key: value for key, value in state.items() if key not in {
                "training_scope", "competition_submission_scope_status"
            }}
            canonical_core_before = json.dumps(
                core_before, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            state["training_scope"] = "LOCAL_RESEARCH_ONLY"
            state["competition_submission_scope_status"] = "NOT_SUBMISSION_CLEARED"
            state_path.write_text(
                json.dumps(state, separators=(",", ":"), sort_keys=True),
                encoding="utf-8",
            )
            state_after = json.loads(state_path.read_text(encoding="utf-8"))
            core_after = {key: value for key, value in state_after.items() if key not in {
                "training_scope", "competition_submission_scope_status"
            }}
            state_core_preserved[f"{exp_id}/fold_{fold}"] = (
                json.dumps(core_before, separators=(",", ":"), sort_keys=True).encode("utf-8")
                == json.dumps(core_after, separators=(",", ":"), sort_keys=True).encode("utf-8")
                == canonical_core_before
            )
            if not state_core_preserved[f"{exp_id}/fold_{fold}"]:
                raise AssertionError(f"{exp_id} fold {fold} model parameters changed during metadata update")
            arrays_hash_after = _sha256_file(arrays_path)
            if arrays_hash_after != arrays_hash_before:
                raise AssertionError(f"{exp_id} fold {fold} model array bytes changed during metadata update")
            model_arrays_sha256[f"{exp_id}/fold_{fold}"] = arrays_hash_after

            artifact_manifest_path = fold_dir / "artifact_manifest.json"
            artifact_manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
            artifact_manifest["files"]["model_state.json"] = {
                "sha256": _sha256_file(state_path),
                "size_bytes": int(state_path.stat().st_size),
            }
            artifact_manifest["training_scope"] = "LOCAL_RESEARCH_ONLY"
            artifact_manifest["competition_submission_scope_status"] = "NOT_SUBMISSION_CLEARED"
            _write_json(artifact_manifest_path, artifact_manifest)
            model_state_sha256[f"{exp_id}/fold_{fold}"] = _sha256_file(state_path)
            artifact_manifest_sha256[f"{exp_id}/fold_{fold}"] = _sha256_file(artifact_manifest_path)
            # Loading validates every registered SHA-256 and the safe NPZ format.
            load_sparse_artifact(fold_dir, exp_id)

        cold_start_results[exp_id] = _cold_start_experiment(exp_id, dev, after_frame)
        experiment_manifest_path = experiment_dir / "experiment_manifest.json"
        experiment_manifest = json.loads(experiment_manifest_path.read_text(encoding="utf-8"))
        experiment_manifest["training_scope"] = "LOCAL_RESEARCH_ONLY"
        experiment_manifest["competition_submission_scope_status"] = "NOT_SUBMISSION_CLEARED"
        experiment_manifest["oof_sha256"] = _sha256_file(oof_path)
        experiment_manifest["cold_start"] = cold_start_results[exp_id]
        _write_json(experiment_manifest_path, experiment_manifest)
        experiment_manifest_sha256[exp_id] = _sha256_file(experiment_manifest_path)

    _write_json(ARTIFACTS_ROOT / "b03_data02_cold_start.json", cold_start_results)
    result = {
        "updated_experiments": list(EXPERIMENTS),
        "updated_fold_states": int(len(state_core_preserved)),
        "all_model_state_core_values_preserved": all(state_core_preserved.values()),
        "all_model_arrays_sha256_preserved": len(model_arrays_sha256) == 15,
        "oof_probability_max_abs_differences": probability_diffs,
        "oof_sha256": oof_sha256,
        "model_state_sha256": model_state_sha256,
        "model_arrays_sha256": model_arrays_sha256,
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "experiment_manifest_sha256": experiment_manifest_sha256,
        "cold_start": cold_start_results,
    }
    _write_json(ARTIFACTS_ROOT / "b03_data02_scope_metadata_migration.json", result)
    return result


def refresh_analysis_artifacts() -> dict[str, Any]:
    """Rebuild metrics and bootstrap files from completed safe OOF artifacts."""
    config, _ = _load_protocol()
    _assert_frozen_inputs(config)
    dev = load_authenticated_dev_with_folds()
    saved_cold_start = json.loads(
        (ARTIFACTS_ROOT / "b03_data02_cold_start.json").read_text(encoding="utf-8")
    )
    results: dict[str, Any] = {}
    for exp_id in EXPERIMENTS:
        oof_path = RUN_ROOT / exp_id / "oof.parquet"
        oof = pd.read_parquet(oof_path, engine="pyarrow")
        if "text" in oof.columns or len(oof) != len(dev):
            raise ValueError(f"saved OOF violates the non-text {len(dev)}-row contract: {exp_id}")
        parity = _compare_with_r04(oof) if exp_id == "D0_b03_official" else None
        results[exp_id] = {
            "probabilities": oof[_prob_columns()].to_numpy(dtype=np.float64),
            "metrics": _metrics_for_experiment(dev, oof, r04_parity=parity),
            "cold_start": saved_cold_start[exp_id],
        }
    return _write_analysis_artifacts(dev, results, config=config)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-analysis",
        action="store_true",
        help="rebuild reports from already completed safe OOF files without refitting models",
    )
    parser.add_argument(
        "--embed-scope-metadata",
        action="store_true",
        help="add DATA02 scope tags to completed OOF/model artifacts without refitting",
    )
    args = parser.parse_args(argv)
    if args.embed_scope_metadata and args.refresh_analysis:
        parser.error("choose only one no-refit maintenance action")
    if args.embed_scope_metadata:
        result = embed_scope_metadata_in_saved_artifacts()
    elif args.refresh_analysis:
        result = refresh_analysis_artifacts()
    else:
        result = run_b03_data02()
    print(
        json.dumps(
            {
                "status": "COMPLETED",
                "experiments": list(EXPERIMENTS),
                "training_scope": "LOCAL_RESEARCH_ONLY",
                "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
                "metrics_artifacts": str(ARTIFACTS_ROOT.relative_to(PROJECT_ROOT)),
                "bootstrap_pairs": result.get("bootstrap_pairs", {}),
                "artifact_metadata_update": result.get("oof_probability_max_abs_differences"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
