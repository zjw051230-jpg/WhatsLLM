#!/usr/bin/env python3
"""Repeat N05 cell-15 LR54/LR115 diagnostics under shuffled prompt-group folds."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
TRAIN = ROOT / "reproduction/data/official/train.csv"
PB115 = ROOT / "reproduction/data/pb115"
OUT_JSON = HERE / "lr_feature_group_sensitivity.json"
OUT_NPZ = HERE / "lr_feature_group_sensitivity_oof.npz"
SPLIT_SEEDS = (42, 123, 2026, 31415, 27182)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aligned_proba(clf: LogisticRegression, x: np.ndarray, n_classes: int) -> np.ndarray:
    raw = clf.predict_proba(x)
    out = np.zeros((len(x), n_classes), dtype=np.float64)
    out[:, clf.classes_.astype(int)] = raw
    return out


def metrics(y: np.ndarray, proba: np.ndarray, glm_ids: list[int]) -> dict:
    pred = proba.argmax(1)
    y_glm = np.isin(y, glm_ids)
    p_glm = proba[:, glm_ids].sum(1)
    return {
        "accuracy18": float(accuracy_score(y, pred)),
        "balanced_accuracy18": float(balanced_accuracy_score(y, pred)),
        "macro_f1_18": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss18": float(log_loss(y, proba, labels=np.arange(proba.shape[1]))),
        "glm_positive_recall": float(recall_score(y_glm, p_glm > 0.5, average="binary", zero_division=0)),
        "glm_binary_balanced_accuracy": float(balanced_accuracy_score(y_glm, p_glm > 0.5)),
    }


def main() -> None:
    started = time.perf_counter()
    tr = pd.read_csv(TRAIN, dtype={"id": str})
    spec = json.loads((PB115 / "spec.json").read_text())
    ids = tr["id"].astype(str).tolist()
    labels = sorted(tr["model"].astype(str).unique())
    label_to_i = {label: i for i, label in enumerate(labels)}
    y = tr["model"].astype(str).map(label_to_i).to_numpy(dtype=np.int64)
    groups = tr["prompt_id"].to_numpy()

    flash = pd.read_csv(PB115 / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    glm = pd.read_csv(PB115 / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    base = pd.concat([flash.add_prefix("flash:"), glm.add_prefix("glm53:")], axis=1).reindex(ids)
    for col in spec["diff_features"]:
        base[f"d:{col}"] = base[f"flash:{col}"] - base[f"glm53:{col}"]
    x54 = base[spec["features_54"]].to_numpy(np.float64)
    paired = pd.read_parquet(PB115 / "paired_token_features.parquet").loc[ids][spec["features_61"]].to_numpy(np.float64)
    x115 = np.hstack([x54, paired])
    glm_ids = [label_to_i["glm-5.3"], label_to_i["glm-5.3-flash"]]

    all_proba = {"lr54": [], "lr115": []}
    split_results = []
    for seed in SPLIT_SEEDS:
        oof = {"lr54": np.zeros((len(y), len(labels))), "lr115": np.zeros((len(y), len(labels)))}
        fold_ids = np.full(len(y), -1, dtype=np.int8)
        max_overlap = 0
        for fold, (ti, vi) in enumerate(
            GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(x115, y, groups)
        ):
            overlap = len(set(groups[ti]).intersection(set(groups[vi])))
            max_overlap = max(max_overlap, overlap)
            assert overlap == 0
            fold_ids[vi] = fold
            scaler54 = StandardScaler().fit(x54[ti])
            model54 = LogisticRegression(C=0.05, max_iter=500).fit(scaler54.transform(x54[ti]), y[ti])
            oof["lr54"][vi] = aligned_proba(model54, scaler54.transform(x54[vi]), len(labels))
            scaler115 = StandardScaler().fit(x115[ti])
            model115 = LogisticRegression(C=0.025, max_iter=500).fit(scaler115.transform(x115[ti]), y[ti])
            oof["lr115"][vi] = aligned_proba(model115, scaler115.transform(x115[vi]), len(labels))

        assert np.all(fold_ids >= 0)
        assert np.isfinite(oof["lr54"]).all() and np.isfinite(oof["lr115"]).all()
        assert np.allclose(oof["lr54"].sum(1), 1.0) and np.allclose(oof["lr115"].sum(1), 1.0)
        m54, m115 = metrics(y, oof["lr54"], glm_ids), metrics(y, oof["lr115"], glm_ids)
        split_results.append({
            "seed": seed,
            "folds": 5,
            "prompt_groups": int(pd.Series(groups).nunique()),
            "max_prompt_overlap": max_overlap,
            "lr54": m54,
            "lr115": m115,
            "lr115_minus_lr54": {k: m115[k] - m54[k] for k in m54},
        })
        all_proba["lr54"].append(oof["lr54"].astype(np.float32))
        all_proba["lr115"].append(oof["lr115"].astype(np.float32))
        print(json.dumps({"seed": seed, "delta": split_results[-1]["lr115_minus_lr54"]}, ensure_ascii=False), flush=True)

    np.savez_compressed(
        OUT_NPZ,
        ids=np.asarray(ids, dtype="U32"),
        labels=np.asarray(labels, dtype="U64"),
        y=y,
        groups=np.asarray([str(group) for group in groups], dtype="U"),
        lr54=np.stack(all_proba["lr54"]),
        lr115=np.stack(all_proba["lr115"]),
    )
    metric_keys = list(split_results[0]["lr115_minus_lr54"])
    summary = {
        key: {
            "mean_delta": float(np.mean([row["lr115_minus_lr54"][key] for row in split_results])),
            "min_delta": float(np.min([row["lr115_minus_lr54"][key] for row in split_results])),
            "max_delta": float(np.max([row["lr115_minus_lr54"][key] for row in split_results])),
            "positive_seeds": int(sum(row["lr115_minus_lr54"][key] > 0 for row in split_results)),
            "negative_seeds": int(sum(row["lr115_minus_lr54"][key] < 0 for row in split_results)),
        }
        for key in metric_keys
    }
    result = {
        "experiment": "N05 cell 15 LR54 vs LR115 prompt-group split sensitivity",
        "scope": "Component diagnostic only; same N05 source features, LR C values, and fold-local scaling; shuffled GroupKFold changes the fixed source split. Not full N05 ensemble or leaderboard score.",
        "source": {
            "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "notebook_sha256": sha256(next((ROOT / "reproduction/runs/NTL-R01/N05/original").glob("*.ipynb"))),
            "train_sha256": sha256(TRAIN),
            "spec_sha256": sha256(PB115 / "spec.json"),
            "flash_features_sha256": sha256(PB115 / "flash_features.csv"),
            "glm53_features_sha256": sha256(PB115 / "glm53_features.csv"),
            "paired_features_sha256": sha256(PB115 / "paired_token_features.parquet"),
            "feature_dimensions": {"lr54": int(x54.shape[1]), "lr115": int(x115.shape[1])},
        },
        "environment": {"python": __import__("platform").python_version(), "scikit_learn": sklearn.__version__},
        "split_seeds": list(SPLIT_SEEDS),
        "rows": len(y),
        "prompt_groups": int(pd.Series(groups).nunique()),
        "lr54_parameters": {"C": 0.05, "max_iter": 500},
        "lr115_parameters": {"C": 0.025, "max_iter": 500},
        "summary_lr115_minus_lr54": summary,
        "per_split": split_results,
        "outputs": {
            "oof_npz": str(OUT_NPZ.relative_to(ROOT)),
            "oof_sha256": sha256(OUT_NPZ),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"summary_lr115_minus_lr54": summary, "elapsed_seconds": result["outputs"]["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
