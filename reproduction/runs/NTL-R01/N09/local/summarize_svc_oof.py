"""Produce per-class and confusion summaries from saved N09 SVC OOF predictions."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

HERE = Path(__file__).resolve().parent
p = pd.read_csv(HERE / "outputs/svc_oof_predictions.csv")
labels = sorted(p.true_model.unique())
report = classification_report(p.true_model, p.pred_model, labels=labels,
                               output_dict=True, zero_division=0)
metrics = pd.DataFrame([{"model": label, **report[label]} for label in labels])
metrics.to_csv(HERE / "outputs/svc_oof_class_metrics.csv", index=False)
cm = confusion_matrix(p.true_model, p.pred_model, labels=labels)
flows = [{"n": int(cm[i, j]), "true_model": labels[i], "pred_model": labels[j]}
         for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
flows.sort(key=lambda row: (-row["n"], row["true_model"], row["pred_model"]))
(HERE / "outputs/svc_oof_top_confusions.json").write_text(json.dumps(flows[:30], indent=2) + "\n")
print("lowest recall", metrics.nsmallest(5, "recall")[["model", "recall"]].to_dict("records"))
print("top directed confusions", flows[:10])
