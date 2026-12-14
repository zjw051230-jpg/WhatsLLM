"""Read-only comparison of completed, frozen NTL-R04 Dev OOF artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
from ..schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ..stress import generate_incomplete_group_scenarios, generate_length_and_composite_shift_scenarios
from .common import ARTIFACTS_ROOT, RUNS_ROOT, load_authenticated_dev_with_folds, protocol_sha256

MODEL_IDS = {
    "B00": "B00_uniform",
    "B01": "B01_char_tfidf_lr",
    "B02": "B02_word_style_lr",
    "B02_no_raw_length": "B02_ablation_no_raw_length",
    "B03": "B03_combined_sparse_xrtok_lr",
    "B03_no_xrtok": "B03_ablation_no_xrtok",
    "M5b_byte": "M5b_byte_ngram5_interp",
    "M5b_char": "M5b_char_ngram4_add_alpha",
    "M3": "M3_modernbert_base",
}


def _prob_columns() -> list[str]:
    return [f"prob_{label}" for label in CANONICAL_LABELS]


def _load_completed() -> dict[str, pd.DataFrame]:
    completed: dict[str, pd.DataFrame] = {}
    for short_name, model_name in MODEL_IDS.items():
        path = RUNS_ROOT / model_name / "oof.parquet"
        if path.is_file():
            frame = pd.read_parquet(path)
            required = {"id", "prompt_id", "dev_fold", "model", "pred_model", *_prob_columns()}
            if not required.issubset(frame.columns):
                raise ValueError(f"{path} is missing canonical OOF columns")
            if frame["id"].duplicated().any():
                raise ValueError(f"{path} contains duplicate IDs")
            completed[short_name] = frame
    if not completed:
        raise FileNotFoundError("no completed R04 OOF artifacts were found")
    return completed


def _prediction_frames(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probs = oof[["id", *_prob_columns()]].rename(
        columns={f"prob_{label}": label for label in CANONICAL_LABELS}
    )
    return pred, probs


def _metrics_for(dev: pd.DataFrame, oof: pd.DataFrame) -> dict[str, Any]:
    ordered = oof.assign(id=oof["id"].astype(str)).set_index("id", drop=False).loc[dev["id"].astype(str)].reset_index(drop=True)
    pred, probs = _prediction_frames(ordered)
    truth = dev[["id", "prompt_id", "dev_fold", "model"]].copy().reset_index(drop=True)
    pooled = evaluate_predictions(truth, pred, probs)
    per_fold = {}
    for fold in range(5):
        mask = dev["dev_fold"].to_numpy() == fold
        per_fold[str(fold)] = evaluate_predictions(
            truth.loc[mask].reset_index(drop=True),
            pred.loc[mask].reset_index(drop=True),
            probs.loc[mask].reset_index(drop=True),
        )["balanced_accuracy_18"]
    fold_values = np.asarray(list(per_fold.values()), dtype=float)
    return {
        "pooled_oof_balanced_accuracy": pooled["balanced_accuracy_18"],
        "per_fold_balanced_accuracy": per_fold,
        "fold_ba_mean": float(fold_values.mean()),
        "fold_ba_std": float(fold_values.std(ddof=1)),
        "macro_f1": pooled["macro_f1"],
        "log_loss": pooled["multi_class_log_loss"],
        "per_class_recall": pooled["per_class_recall"],
        "per_class_denominator": {
            label: int((dev["model"] == label).sum()) for label in CANONICAL_LABELS
        },
        "confusion_matrix_18": pooled["confusion_matrix_18"],
        "within_family_balanced_accuracy": pooled["within_family_balanced_accuracy"],
    }


def _row_accuracy_rates(oof: pd.DataFrame) -> dict[str, Any]:
    truth = oof["model"].astype(str).to_numpy()
    pred = oof["pred_model"].astype(str).to_numpy()
    correct = truth == pred
    within = np.asarray([LABEL_TO_FAMILY[a] == LABEL_TO_FAMILY[b] for a, b in zip(truth, pred)])
    errors = ~correct
    return {
        "n_rows": int(len(oof)),
        "error_rows": int(errors.sum()),
        "within_family_error_rate_among_errors": float(np.mean(within[errors])) if errors.any() else None,
        "between_family_error_rate_among_errors": float(np.mean(~within[errors])) if errors.any() else None,
        "within_family_misprediction_rate_all_rows": float(np.mean(errors & within)),
        "between_family_misprediction_rate_all_rows": float(np.mean(errors & ~within)),
    }


def _complementarity(oof_a: pd.DataFrame, oof_b: pd.DataFrame) -> dict[str, Any]:
    indexed_a = oof_a.set_index(oof_a["id"].astype(str))
    indexed_b = oof_b.set_index(oof_b["id"].astype(str)).loc[indexed_a.index]
    truth = indexed_a["model"].astype(str).to_numpy()
    pa = indexed_a["pred_model"].astype(str).to_numpy()
    pb = indexed_b["pred_model"].astype(str).to_numpy()
    correct_a, correct_b = pa == truth, pb == truth
    oracle = correct_a | correct_b
    class_recall = {
        label: float(np.mean(oracle[truth == label])) for label in CANONICAL_LABELS
    }
    return {
        "disagreement_rate": float(np.mean(pa != pb)),
        "oracle_union_balanced_accuracy": float(np.mean(list(class_recall.values()))),
        "oracle_union_per_class_recall": class_recall,
        "correct_a_only": int(np.sum(correct_a & ~correct_b)),
        "correct_b_only": int(np.sum(correct_b & ~correct_a)),
        "both_correct": int(np.sum(correct_a & correct_b)),
        "both_wrong": int(np.sum(~correct_a & ~correct_b)),
    }


def _equal_blend(completed: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    names = ["B03", "M5b_byte"]
    if "M3" in completed:
        names.append("M3")
    reference = completed[names[0]].set_index("id", drop=False)
    summed = np.zeros((len(reference), 18), dtype=np.float64)
    for name in names:
        frame = completed[name].set_index("id", drop=False).loc[reference.index]
        summed += frame[_prob_columns()].to_numpy(dtype=np.float64)
    averaged = summed / len(names)
    blend = reference[["id", "prompt_id", "dev_fold", "model"]].copy().reset_index(drop=True)
    blend["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[averaged.argmax(axis=1)]
    for column, values in zip(_prob_columns(), averaged.T):
        blend[column] = values
    blend["blend_label"] = "EXPLORATORY_EQUAL_WEIGHT_NOT_M6"
    return blend, names


def _bootstrap_pairs(dev: pd.DataFrame, completed: dict[str, pd.DataFrame], blend: pd.DataFrame,
                     blend_members: list[str], summary: dict[str, Any]) -> dict[str, Any]:
    requested = [
        ("B03", "B01"), ("B03", "B02"), ("B02", "B02_no_raw_length"),
        ("B03", "B03_no_xrtok"), ("M5b_byte", "M5b_char"), ("M5b_byte", "B00"),
    ]
    if "M3" in completed:
        requested.extend([("M3", "B03")])
    output: dict[str, Any] = {}
    truth = dev[["id", "prompt_id", "model"]].copy()
    for left, right in requested:
        if left not in completed or right not in completed:
            continue
        pred_left = completed[left][["id", "pred_model"]].rename(columns={"pred_model": "model"})
        pred_right = completed[right][["id", "pred_model"]].rename(columns={"pred_model": "model"})
        output[f"{left}_vs_{right}"] = paired_prompt_cluster_bootstrap(
            truth, pred_left, pred_right, n_resamples=2000, seed=20261207
        )
    if "M3" in completed:
        best_single = max(
            [name for name in blend_members],
            key=lambda name: summary[name]["pooled_oof_balanced_accuracy"],
        )
        output[f"EqualBlend_vs_{best_single}"] = paired_prompt_cluster_bootstrap(
            truth,
            blend[["id", "pred_model"]].rename(columns={"pred_model": "model"}),
            completed[best_single][["id", "pred_model"]].rename(columns={"pred_model": "model"}),
            n_resamples=2000,
            seed=20261207,
        )
    return output


def run_analysis() -> dict[str, Any]:
    dev = load_authenticated_dev_with_folds()
    completed = _load_completed()
    expected_ids = set(dev["id"].astype(str))
    for name, oof in completed.items():
        if set(oof["id"].astype(str)) != expected_ids:
            raise ValueError(f"{name} does not contain the identical 2,159-row Dev OOF")
    model_metrics = {name: _metrics_for(dev, oof) for name, oof in completed.items()}
    for name, oof in completed.items():
        model_metrics[name]["family_error_rates"] = _row_accuracy_rates(oof)

    blend, blend_members = _equal_blend(completed) if {"B03", "M5b_byte"}.issubset(completed) else (None, [])
    if blend is not None:
        truth = dev[["id", "prompt_id", "dev_fold", "model"]].copy()
        blend_probs = blend[["id", *_prob_columns()]].rename(
            columns={f"prob_{label}": label for label in CANONICAL_LABELS}
        )
        blend_pred = blend[["id", "pred_model"]].rename(columns={"pred_model": "model"})
        pooled = evaluate_predictions(truth, blend_pred, blend_probs)
        model_metrics["EXPLORATORY_EQUAL_WEIGHT_NOT_M6"] = {
            "pooled_oof_balanced_accuracy": pooled["balanced_accuracy_18"],
            "macro_f1": pooled["macro_f1"],
            "log_loss": pooled["multi_class_log_loss"],
            "per_class_recall": pooled["per_class_recall"],
            "per_class_denominator": {label: int((dev["model"] == label).sum()) for label in CANONICAL_LABELS},
            "members": blend_members,
            "weights": [1.0 / len(blend_members)] * len(blend_members),
        }

    complementarity: dict[str, Any] = {}
    for left, right in [
        ("B03", "M5b_byte"),
        ("B03", "M5b_char"),
        ("M5b_byte", "M5b_char"),
        ("B03", "M3"),
        ("M5b_byte", "M3"),
        ("M5b_char", "M3"),
    ]:
        if left in completed and right in completed:
            complementarity[f"{left}_vs_{right}"] = _complementarity(completed[left], completed[right])
    if blend is not None and completed:
        blend_best = max(blend_members, key=lambda name: model_metrics[name]["pooled_oof_balanced_accuracy"])
        complementarity[f"EqualBlend_vs_{blend_best}"] = _complementarity(blend, completed[blend_best])

    bootstraps = _bootstrap_pairs(dev, completed, blend, blend_members, model_metrics) if blend is not None else {}
    length_data = dev[["id", "prompt_id", "model", "text"]].copy()
    length_data["word_count"] = length_data["text"].map(lambda value: len(str(value).split()))
    stress_metrics: dict[str, Any] = {"scope": "Frozen OOF only; no fitting or inference refits"}
    for name, oof in completed.items():
        indexed = oof.assign(id=oof["id"].astype(str)).set_index("id", drop=False).loc[length_data["id"].astype(str)].reset_index(drop=True)
        stress_metrics[name] = {}
        for bucket, mask in {
            "short_biased_le_70": length_data["word_count"] <= 70,
            "middle_71_130": length_data["word_count"].between(71, 130),
            "long_biased_gt_130": length_data["word_count"] > 130,
        }.items():
            truth = dev.loc[mask, ["id", "prompt_id", "dev_fold", "model"]].reset_index(drop=True)
            selected = indexed.loc[mask.to_numpy()].reset_index(drop=True)
            pred = selected[["id", "pred_model"]].rename(columns={"pred_model": "model"})
            probs = selected[["id", *_prob_columns()]].rename(
                columns={f"prob_{label}": label for label in CANONICAL_LABELS}
            )
            stress_metrics[name][bucket] = evaluate_predictions(
                truth, pred, probs, allow_incomplete_classes=True
            )
    # Generate the registered Dev stress metadata fixtures for provenance only;
    # their inference frames intentionally contain no grouping or label columns.
    stress_meta = dev[["id", "prompt_id", "model", "text"]].copy()
    stress_metrics["stress_fixture_metadata"] = generate_length_and_composite_shift_scenarios(stress_meta)
    _, incomplete_audit = generate_incomplete_group_scenarios(stress_meta)
    stress_metrics["incomplete_group_fixture"] = {
        "n_rows": int(len(incomplete_audit)),
        "n_prompt_clusters": int(incomplete_audit["prompt_id"].nunique()),
        "group_size_counts": {
            str(int(key)): int(value)
            for key, value in incomplete_audit.groupby("group_size").size().items()
        },
        "inference_used": False,
        "oof_predictions_refit": False,
    }

    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    recall_rows = []
    for name, metrics in model_metrics.items():
        if "pooled_oof_balanced_accuracy" not in metrics:
            continue
        rows.append({
            "model": name,
            "balanced_accuracy": metrics["pooled_oof_balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "log_loss": metrics["log_loss"],
            "fold_ba_mean": metrics.get("fold_ba_mean"),
            "fold_ba_std": metrics.get("fold_ba_std"),
        })
        for label, recall in metrics["per_class_recall"].items():
            recall_rows.append({"model": name, "label": label, "recall": recall,
                                "denominator": metrics.get("per_class_denominator", {}).get(label)})
    summary = {
        "protocol_sha256": protocol_sha256(),
        "n_dev_rows": int(len(dev)),
        "n_dev_prompts": int(dev["prompt_id"].nunique()),
        "completed_models": sorted(completed),
        "models": model_metrics,
        "complementarity": complementarity,
        "exploratory_blend": {
            "label": "EXPLORATORY_EQUAL_WEIGHT_NOT_M6",
            "members": blend_members,
            "weights": [1.0 / len(blend_members)] * len(blend_members) if blend_members else [],
        },
    }
    (ARTIFACTS_ROOT / "r04_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (ARTIFACTS_ROOT / "bootstrap_pairs.json").write_text(json.dumps(bootstraps, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (ARTIFACTS_ROOT / "error_analysis.json").write_text(json.dumps(complementarity, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (ARTIFACTS_ROOT / "stress_eval.json").write_text(json.dumps(stress_metrics, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(ARTIFACTS_ROOT / "model_comparison.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(ARTIFACTS_ROOT / "per_class_recall.csv", index=False)
    return summary


def main() -> int:
    summary = run_analysis()
    print(json.dumps({"completed_models": summary["completed_models"], "artifact_dir": str(ARTIFACTS_ROOT)}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
