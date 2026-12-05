"""Reproduce the published 54 and 115 feature grouped validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
data = root / "data"
out = root / "runs" / "pb115"
out.mkdir(parents=True, exist_ok=True)
source = data / "pb115"
train = pd.read_csv(data / "official/train.csv", dtype={"id": str})
spec = json.loads((source / "spec.json").read_text())
ids = train.id.tolist()
tables = []
for name in ("flash", "glm53"):
    frame = pd.read_csv(source / f"{name}_features.csv", dtype={"id": str}).set_index("id")
    if not frame.index.is_unique or not set(ids).issubset(frame.index):
        raise ValueError(f"Missing or duplicate IDs in {name}")
    tables.append(frame.loc[ids].add_prefix(f"{name}:"))
features = pd.concat(tables, axis=1)
for col in spec["diff_features"]:
    features[f"d:{col}"] = features[f"flash:{col}"] - features[f"glm53:{col}"]
paired = pd.read_parquet(source / "paired_token_features.parquet")
if not paired.index.is_unique or not set(ids).issubset(paired.index):
    raise ValueError("Missing or duplicate IDs in paired features")
x54 = features[spec["features_54"]].to_numpy(dtype=float)
x115 = np.hstack([x54, paired.loc[ids, spec["features_61"]].to_numpy(dtype=float)])
if not np.isfinite(x115).all():
    raise ValueError("Nonfinite features")
y = train.model.to_numpy()
labels = sorted(set(y))
folds = list(GroupKFold(n_splits=5).split(x54, y, train.prompt_id))
results = {}
predictions = train[["id", "prompt_id", "model"]].copy()
for name, x, c in (("54", x54, 0.05), ("115", x115, 0.025)):
    pred = np.empty(len(y), dtype=object)
    fold_scores = []
    for fit, valid in folds:
        scaler = StandardScaler().fit(x[fit])
        model = LogisticRegression(C=c, max_iter=500).fit(scaler.transform(x[fit]), y[fit])
        pred[valid] = model.predict(scaler.transform(x[valid]))
        fold_scores.append(balanced_accuracy_score(y[valid], pred[valid]))
    predictions[f"pred_{name}"] = pred
    results[name] = {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "fold_scores": fold_scores,
        "per_class_recall": dict(zip(labels, recall_score(y, pred, labels=labels, average=None).tolist())),
        "regularization_C": c,
    }
predictions.to_csv(out / "predictions.csv", index=False)
results["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [
    data / "official/train.csv", source / "spec.json", source / "flash_features.csv",
    source / "glm53_features.csv", source / "paired_token_features.parquet",
]}
(out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
