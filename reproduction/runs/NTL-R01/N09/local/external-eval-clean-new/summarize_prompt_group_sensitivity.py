#!/usr/bin/env python3
"""Summarize prompt-cluster sampling sensitivity without exporting row labels."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=HERE,
                    help="external evaluation folder containing truth/ and outputs/")
args = parser.parse_args()
run_dir = args.run_dir.resolve()
truth = pd.read_csv(run_dir / "truth/labels.csv")
pred = pd.read_parquet(run_dir / "outputs/submission.parquet")
joined = truth[["id", "prompt_id", "model"]].merge(
    pred[["id", "model"]], on="id", how="inner", validate="one_to_one",
    suffixes=("_true", "_pred"),
)
manifest = json.loads((run_dir / "manifest.json").read_text())
if (len(joined) != manifest["rows"]
        or joined.prompt_id.nunique() != manifest["prompt_groups"]):
    raise ValueError(f"unexpected evaluation shape: {joined.shape}")

labels = sorted(joined.model_true.unique())
groups = sorted(joined.prompt_id.unique())
per_group = {
    group: float(accuracy_score(g.model_true, g.model_pred))
    for group, g in joined.groupby("prompt_id", sort=True)
}

loo = {}
for held_out in groups:
    sample = joined[joined.prompt_id != held_out]
    loo[held_out] = {
        "accuracy": float(accuracy_score(sample.model_true, sample.model_pred)),
        "macro_f1": float(f1_score(sample.model_true, sample.model_pred,
                                    labels=labels, average="macro", zero_division=0)),
    }

# Resample whole prompts, preserving within-prompt class dependence.
rng = np.random.default_rng(20261206)
group_frames = {g: joined[joined.prompt_id == g] for g in groups}
boot_acc = np.empty(20_000, dtype=np.float64)
boot_f1 = np.empty(20_000, dtype=np.float64)
for i in range(len(boot_acc)):
    draw = rng.choice(groups, size=len(groups), replace=True)
    sample = pd.concat([group_frames[g] for g in draw], ignore_index=True)
    boot_acc[i] = accuracy_score(sample.model_true, sample.model_pred)
    boot_f1[i] = f1_score(sample.model_true, sample.model_pred, labels=labels,
                          average="macro", zero_division=0)

def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]

result = {
    "scope": "descriptive prompt-cluster sensitivity only; the small cluster count makes the interval unstable",
    "n_rows": int(len(joined)),
    "n_prompt_groups": int(len(groups)),
    "per_prompt_accuracy": per_group,
    "leave_one_prompt_out": loo,
    "leave_one_prompt_out_accuracy_range": [
        float(min(v["accuracy"] for v in loo.values())),
        float(max(v["accuracy"] for v in loo.values())),
    ],
    "prompt_cluster_bootstrap": {
        "replicates": int(len(boot_acc)),
        "seed": 20261206,
        "accuracy_percentile_95": interval(boot_acc),
        "macro_f1_percentile_95": interval(boot_f1),
        "warning": f"only {len(groups)} sampled prompts; intervals are unstable and must not be treated as official-score uncertainty",
    },
}
(run_dir / "prompt_group_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
