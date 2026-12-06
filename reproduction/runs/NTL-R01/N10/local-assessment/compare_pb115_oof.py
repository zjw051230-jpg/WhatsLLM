"""Compare N10 and N03 PB115 heads on identical prompt-group OOF splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
N03 = ROOT / "reproduction/runs/NTL-R01/N03/local-assessment"
N10 = HERE
N03_METRICS = json.loads((N03 / "pb115_group_cv_metrics.json").read_text())
N10_METRICS = json.loads((N10 / "pb115_n10_group_cv_metrics.json").read_text())
N03_OOF = pd.read_csv(N03 / "pb115_group_cv_oof.csv")
N10_OOF = pd.read_csv(N10 / "pb115_n10_group_cv_oof.csv")
N03_CLASSES = pd.read_csv(N03 / "pb115_group_cv_class_metrics.csv")
N10_CLASSES = pd.read_csv(N10 / "pb115_n10_group_cv_class_metrics.csv")
OUT = HERE / "pb115_n10_vs_n03_comparison.json"


def main() -> None:
    alignment = []
    for seed in (42, 123, 2026):
        a = N03_OOF[N03_OOF.seed == seed].sort_values("id").reset_index(drop=True)
        b = N10_OOF[N10_OOF.split_seed == seed].sort_values("id").reset_index(drop=True)
        checks = {
            "same_ids": a.id.tolist() == b.id.tolist(),
            "same_prompt_ids": a.prompt_id.tolist() == b.prompt_id.tolist(),
            "same_y_true": a.y_true.tolist() == b.y_true.tolist(),
            "same_fold_assignments": a.fold.tolist() == b.fold.tolist(),
            "n03_zero_prompt_overlap": all(
                item["prompt_overlap"] == 0 for item in N03_METRICS["runs"][str(seed)]["fold_metrics"]
            ),
            "n10_zero_prompt_overlap": all(
                item["prompt_overlap"] == 0 for item in N10_METRICS["runs"][str(seed)]["fold_metrics"]
            ),
        }
        if not all(checks.values()):
            raise AssertionError(f"split mismatch for seed {seed}: {checks}")
        alignment.append({"seed": seed, "checks": checks})

    metric_pairs = {
        "accuracy": ("blend18_accuracy", "blend18_accuracy"),
        "balanced_accuracy": ("blend18_balanced_accuracy", "blend18_balanced_accuracy"),
        "macro_f1": ("blend18_macro_f1", "blend18_macro_f1"),
        "log_loss": ("blend18_log_loss", "blend18_log_loss"),
        "glm_vs_non_glm_roc_auc": ("glm_vs_non_glm_roc_auc", "glm_vs_non_glm_roc_auc"),
        "glm_vs_non_glm_average_precision": ("glm_vs_non_glm_average_precision", "glm_vs_non_glm_average_precision"),
    }
    deltas = {}
    for metric, (n03_name, n10_name) in metric_pairs.items():
        n03 = N03_METRICS["summary"][n03_name]
        n10 = N10_METRICS["summary"][n10_name]
        deltas[metric] = {
            "n03_mean": n03["mean"],
            "n03_std": n03["std"],
            "n10_mean": n10["mean"],
            "n10_std": n10["std"],
            "n10_minus_n03": n10["mean"] - n03["mean"],
        }

    per_seed_metric_deltas = {}
    per_seed_metrics = {
        "accuracy": ("blend18_pooled_oof", "accuracy"),
        "macro_f1": ("blend18_pooled_oof", "macro_f1"),
        "log_loss": ("blend18_pooled_oof", "log_loss"),
        "glm_vs_non_glm_roc_auc": (None, "glm_vs_non_glm_roc_auc"),
        "glm_vs_non_glm_average_precision": (None, "glm_vs_non_glm_average_precision"),
    }
    for seed in (42, 123, 2026):
        a = N03_METRICS["runs"][str(seed)]
        b = N10_METRICS["runs"][str(seed)]
        row = {}
        for metric, (section, field) in per_seed_metrics.items():
            if section is None:
                row[metric] = b[field] - a[field]
            else:
                row[metric] = b[section][field] - a[section][field]
        per_seed_metric_deltas[str(seed)] = row

    recall = {}
    for label in ("glm-5.3", "glm-5.3-flash"):
        n03_mean = float(N03_CLASSES[N03_CLASSES.model == label].recall.mean())
        n10_mean = float(N10_CLASSES[N10_CLASSES.model == label].recall.mean())
        recall[label] = {
            "n03_mean_recall": n03_mean,
            "n10_mean_recall": n10_mean,
            "n10_minus_n03": n10_mean - n03_mean,
        }

    result = {
        "comparison": "N10 44/36/20 LR+3-seed-LGB+RBF-SVC vs N03 55/45 LR+3-seed-LGB",
        "data_hashes_match": (
            N03_METRICS["data"]["train_sha256"] == N10_METRICS["data"]["official_train_sha256"]
            and all(
                N03_METRICS["data"][field] == N10_METRICS["data"][field]
                for field in (
                    "spec_sha256",
                    "flash_features_sha256",
                    "glm53_features_sha256",
                    "paired_token_features_sha256",
                )
            )
        ),
        "same_group_splits": alignment,
        "metrics": deltas,
        "per_seed_metric_deltas": per_seed_metric_deltas,
        "glm_class_recall": recall,
        "interpretation": "N10 differs from the N03 PB115 head by adding a 20% RBF-SVC probability component: renormalizing N10's 0.44 LR and 0.36 LGB weights gives N03's 0.55/0.45 blend. Inputs, feature hashes, software versions, prompt-group splits, LR settings, and LightGBM settings/seeds match by artifact and source review. Across all three split seeds log loss and GLM-vs-other AUC/AP improve; accuracy improves in two of three while macro-F1 drops in all three. This supports a small probability-ranking/calibration effect from SVC, not a robust 18-class accuracy gain or a full N10 gain without Stage1 logits and test likelihoods.",
        "scope": "Three repeated five-fold prompt-group OOF runs on official train; no test labels, Stage1 logits, or test-row GLM decoding.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"metrics": deltas, "glm_class_recall": recall, "same_group_splits": alignment}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
