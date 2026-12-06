"""Summarize class recalls and confusion changes after N09 pool filtering."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
base = pd.read_csv(OUT / "svc_oof_predictions.csv")
filtered = pd.read_csv(OUT / "svc_oof_pool_filter_sensitivity.csv")
assert base["id"].tolist() == filtered["id"].tolist()
labels = sorted(base["true_model"].unique())
mapping = {label: idx for idx, label in enumerate(labels)}
y = base["true_model"].map(mapping).to_numpy()
p0 = base["pred_model"].map(mapping).to_numpy()
p1 = filtered["pred_model"].map(mapping).to_numpy()
cm0 = confusion_matrix(y, p0, labels=np.arange(len(labels)))
cm1 = confusion_matrix(y, p1, labels=np.arange(len(labels)))
r0 = recall_score(y, p0, labels=np.arange(len(labels)), average=None)
r1 = recall_score(y, p1, labels=np.arange(len(labels)), average=None)

recall_changes = [
    {"model": label, "baseline_recall": float(a), "filtered_recall": float(b), "delta": float(b - a)}
    for label, a, b in zip(labels, r0, r1)
]
recall_changes.sort(key=lambda row: row["delta"])
confusions = []
for i, source in enumerate(labels):
    for j, target in enumerate(labels):
        if i != j and (cm0[i, j] or cm1[i, j]):
            confusions.append({
                "true_model": source,
                "predicted_model": target,
                "baseline_count": int(cm0[i, j]),
                "filtered_count": int(cm1[i, j]),
                "delta": int(cm1[i, j] - cm0[i, j]),
            })
confusions.sort(key=lambda row: row["baseline_count"], reverse=True)
changed = p0 != p1
base_correct = p0 == y
filtered_correct = p1 == y
result = {
    "n_rows": int(len(y)),
    "prediction_changed_rows": int(changed.sum()),
    "prediction_changed_fraction": float(changed.mean()),
    "changed_to_correct": int((changed & ~base_correct & filtered_correct).sum()),
    "changed_to_incorrect": int((changed & base_correct & ~filtered_correct).sum()),
    "net_correct_change": int(filtered_correct.sum() - base_correct.sum()),
    "largest_recall_losses": recall_changes[:5],
    "largest_recall_gains": list(reversed(recall_changes[-5:])),
    "largest_baseline_confusions_with_filtered_counts": confusions[:12],
    "limitations": "Error analysis is conditional on the two fixed OOF prediction sets and does not imply a reliable population-level per-class change.",
}
(OUT / "svc_oof_pool_filter_error_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
