"""Prompt-cluster bootstrap for paired N09 SVC pool-filter OOF predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
base = pd.read_csv(OUT / "svc_oof_predictions.csv")
filtered = pd.read_csv(OUT / "svc_oof_pool_filter_sensitivity.csv")
assert base["id"].tolist() == filtered["id"].tolist()
assert base["prompt_id"].tolist() == filtered["prompt_id"].tolist()
assert base["true_model"].tolist() == filtered["true_model"].tolist()

groups = base["prompt_id"].drop_duplicates().tolist()
indices = {prompt: np.flatnonzero(base["prompt_id"].to_numpy() == prompt) for prompt in groups}
y = base["true_model"].to_numpy()
pred_base = base["pred_model"].to_numpy()
pred_filtered = filtered["pred_model"].to_numpy()
rng = np.random.default_rng(20261206)
n_boot = 2000
acc_delta = np.empty(n_boot)
f1_delta = np.empty(n_boot)

for b in range(n_boot):
    sampled = rng.choice(groups, size=len(groups), replace=True)
    rows = np.concatenate([indices[prompt] for prompt in sampled])
    acc_delta[b] = accuracy_score(y[rows], pred_filtered[rows]) - accuracy_score(y[rows], pred_base[rows])
    f1_delta[b] = f1_score(y[rows], pred_filtered[rows], average="macro") - f1_score(
        y[rows], pred_base[rows], average="macro"
    )

result = {
    "method": "paired cluster bootstrap by prompt_id on fixed OOF prediction rows",
    "seed": 20261206,
    "replicates": n_boot,
    "clusters": len(groups),
    "point_delta_filtered_minus_baseline": {
        "accuracy": float(accuracy_score(y, pred_filtered) - accuracy_score(y, pred_base)),
        "macro_f1": float(f1_score(y, pred_filtered, average="macro") - f1_score(y, pred_base, average="macro")),
    },
    "bootstrap_95pct_ci": {
        "accuracy": [float(x) for x in np.quantile(acc_delta, [0.025, 0.975])],
        "macro_f1": [float(x) for x in np.quantile(f1_delta, [0.025, 0.975])],
    },
    "limitations": "Intervals condition on these two fixed OOF prediction sets; they do not include refitting or fold/split selection uncertainty.",
}
(OUT / "svc_oof_pool_filter_bootstrap.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
