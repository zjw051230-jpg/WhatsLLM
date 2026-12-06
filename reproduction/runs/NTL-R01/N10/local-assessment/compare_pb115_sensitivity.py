"""Paired N03/N10 comparison on two additional prompt-group split seeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
N03 = ROOT / "reproduction/runs/NTL-R01/N03/local-assessment"
N10 = HERE
SEEDS = (31415, 27182)
METRIC_KEYS = {
    "accuracy": ("blend18_pooled_oof", "accuracy"),
    "macro_f1": ("blend18_pooled_oof", "macro_f1"),
    "log_loss": ("blend18_pooled_oof", "log_loss"),
    "glm_vs_non_glm_roc_auc": (None, "glm_vs_non_glm_roc_auc"),
    "glm_vs_non_glm_average_precision": (None, "glm_vs_non_glm_average_precision"),
}


def main() -> None:
    a_metrics = json.loads((N03 / "pb115_group_cv_metrics_sensitivity.json").read_text())
    b_metrics = json.loads((N10 / "pb115_n10_group_cv_metrics_sensitivity.json").read_text())
    a_oof = pd.read_csv(N03 / "pb115_group_cv_oof_sensitivity.csv")
    b_oof = pd.read_csv(N10 / "pb115_n10_group_cv_oof_sensitivity.csv")

    alignments = []
    deltas: dict[str, dict[str, float]] = {}
    for seed in SEEDS:
        a = a_oof[a_oof.seed == seed].sort_values("id").reset_index(drop=True)
        b = b_oof[b_oof.split_seed == seed].sort_values("id").reset_index(drop=True)
        checks = {
            "same_ids": a.id.tolist() == b.id.tolist(),
            "same_prompt_ids": a.prompt_id.tolist() == b.prompt_id.tolist(),
            "same_labels": a.y_true.tolist() == b.y_true.tolist(),
            "same_folds": a.fold.tolist() == b.fold.tolist(),
        }
        if not all(checks.values()):
            raise AssertionError(f"paired split mismatch for seed {seed}: {checks}")
        if not all(x["prompt_overlap"] == 0 for x in a_metrics["runs"][str(seed)]["fold_metrics"]):
            raise AssertionError(f"N03 prompt overlap for seed {seed}")
        if not all(x["prompt_overlap"] == 0 for x in b_metrics["runs"][str(seed)]["fold_metrics"]):
            raise AssertionError(f"N10 prompt overlap for seed {seed}")
        alignments.append({"seed": seed, **checks, "prompt_overlap": 0})
        deltas[str(seed)] = {}
        for metric, (section, field) in METRIC_KEYS.items():
            a_run = a_metrics["runs"][str(seed)]
            b_run = b_metrics["runs"][str(seed)]
            left = a_run[field] if section is None else a_run[section][field]
            right = b_run[field] if section is None else b_run[section][field]
            deltas[str(seed)][metric] = float(right - left)

    summary = {}
    for metric, (section, field) in METRIC_KEYS.items():
        a_values, b_values = [], []
        for seed in SEEDS:
            a_run = a_metrics["runs"][str(seed)]
            b_run = b_metrics["runs"][str(seed)]
            a_values.append(a_run[field] if section is None else a_run[section][field])
            b_values.append(b_run[field] if section is None else b_run[section][field])
        summary[metric] = {
            "n03_mean": float(np.mean(a_values)),
            "n03_sd_between_two_splits": float(np.std(a_values, ddof=1)),
            "n10_mean": float(np.mean(b_values)),
            "n10_sd_between_two_splits": float(np.std(b_values, ddof=1)),
            "paired_delta_mean": float(np.mean(np.asarray(b_values) - np.asarray(a_values))),
            "paired_delta_by_seed": {str(s): deltas[str(s)][metric] for s in SEEDS},
        }

    result = {
        "experiment": "Paired N03 vs N10 PB115 head sensitivity on two additional prompt-group split seeds",
        "seeds": list(SEEDS),
        "same_split_data_and_labels": alignments,
        "metrics": summary,
        "interpretation": "This adds two paired group splits beyond the original three. SVC changes may vary across prompt partitions; treat the two-split deltas as sensitivity evidence, not an independent test score. It still evaluates only the PB115 head using cached GLM features, not full N10.",
        "scope": "115-feature classifier head only; no Stage1 logits, test-row GLM decoding, Stage3, or hidden leaderboard labels.",
    }
    out = N10 / "pb115_n10_svc_sensitivity_comparison.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"metrics": summary, "paired_splits": alignments}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
