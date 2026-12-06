"""Paired prompt-group bootstrap for the N03/N10 PB115 OOF comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
N03_DIR = ROOT / "reproduction/runs/NTL-R01/N03/local-assessment"
N10_DIR = HERE
N03_METRICS = json.loads((N03_DIR / "pb115_group_cv_metrics.json").read_text())
N10_METRICS = json.loads((N10_DIR / "pb115_n10_group_cv_metrics.json").read_text())
N03_OOF = pd.read_csv(N03_DIR / "pb115_group_cv_oof.csv")
N10_OOF = pd.read_csv(N10_DIR / "pb115_n10_group_cv_oof.csv")
OUT = HERE / "pb115_n10_svc_prompt_bootstrap.json"
SEEDS = (42, 123, 2026)
REPS = 2000
BOOT_SEED = 20261206


def metric_set(y: np.ndarray, p: np.ndarray, labels: list[str]) -> dict[str, float]:
    pred = np.asarray(labels, dtype=object)[np.argmax(p, axis=1)]
    glm_idx = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    is_glm = np.isin(y, ["glm-5.3", "glm-5.3-flash"])
    glm_prob = p[:, glm_idx].sum(axis=1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, p, labels=labels)),
        "glm_auc": float(roc_auc_score(is_glm, glm_prob)),
        "glm_average_precision": float(average_precision_score(is_glm, glm_prob)),
    }


def main() -> None:
    labels = sorted(N03_OOF.y_true.astype(str).unique().tolist())
    per_seed = {}
    groups_by_seed = {}
    for seed in SEEDS:
        a = N03_OOF[N03_OOF.seed == seed].sort_values("id").reset_index(drop=True)
        b = N10_OOF[N10_OOF.split_seed == seed].sort_values("id").reset_index(drop=True)
        if not (a.id.tolist() == b.id.tolist() and a.prompt_id.tolist() == b.prompt_id.tolist() and a.y_true.tolist() == b.y_true.tolist()):
            raise AssertionError(f"unaligned OOF rows for seed {seed}")
        pa = a[[f"p_{label}" for label in labels]].to_numpy(dtype=np.float64)
        pb = b[[f"p_{label}" for label in labels]].to_numpy(dtype=np.float64)
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            raise ValueError(f"non-finite probabilities for seed {seed}")
        group_rows = {g: np.flatnonzero(a.prompt_id.to_numpy() == g) for g in a.prompt_id.unique()}
        per_seed[seed] = {"y": a.y_true.astype(str).to_numpy(), "p_n03": pa, "p_n10": pb}
        groups_by_seed[seed] = group_rows

    rng = np.random.default_rng(BOOT_SEED)
    metrics = ["accuracy", "macro_f1", "log_loss", "glm_auc", "glm_average_precision"]
    observed = {m: [] for m in metrics}
    for seed in SEEDS:
        d = per_seed[seed]
        n03 = metric_set(d["y"], d["p_n03"], labels)
        n10 = metric_set(d["y"], d["p_n10"], labels)
        for m in metrics:
            observed[m].append(n10[m] - n03[m])

    samples = {m: np.empty(REPS, dtype=np.float64) for m in metrics}
    for rep in range(REPS):
        deltas = {m: [] for m in metrics}
        for seed in SEEDS:
            group_rows = groups_by_seed[seed]
            group_names = list(group_rows)
            chosen = rng.integers(0, len(group_names), size=len(group_names))
            idx = np.concatenate([group_rows[group_names[i]] for i in chosen])
            d = per_seed[seed]
            n03 = metric_set(d["y"][idx], d["p_n03"][idx], labels)
            n10 = metric_set(d["y"][idx], d["p_n10"][idx], labels)
            for m in metrics:
                deltas[m].append(n10[m] - n03[m])
        for m in metrics:
            samples[m][rep] = float(np.mean(deltas[m]))

    result = {
        "experiment": "paired prompt_id cluster bootstrap of saved N03/N10 PB115 OOF probabilities",
        "resampling_unit": "prompt_id; 150 groups sampled with replacement within each of three shared split seeds",
        "replicates": REPS,
        "bootstrap_random_seed": BOOT_SEED,
        "scope": "Conditional on the three existing trained OOF split runs. This does not include refitting/model-seed variation and is not full N10 validation.",
        "mean_observed_delta_n10_minus_n03": {m: float(np.mean(v)) for m, v in observed.items()},
        "per_split_seed_observed_delta": {str(seed): {m: observed[m][i] for m in metrics} for i, seed in enumerate(SEEDS)},
        "paired_cluster_bootstrap_95pct_ci": {
            m: {
                "lower": float(np.quantile(values, 0.025)),
                "upper": float(np.quantile(values, 0.975)),
                "fraction_delta_positive": float(np.mean(values > 0)),
            }
            for m, values in samples.items()
        },
        "warning": "The CI is conditional on the saved OOF predictions and three split seeds; SVC probability=True uses non-prompt-group internal calibration as in the source notebook.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["mean_observed_delta_n10_minus_n03"], ensure_ascii=False, indent=2))
    print(json.dumps(result["paired_cluster_bootstrap_95pct_ci"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
