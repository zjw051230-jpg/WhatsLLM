#!/usr/bin/env python3
"""Compare N05 LR54 and LR115 at identical regularization strengths.

This isolates the feature-dimension change better than the source's default
comparison, which also changes C. It remains a component diagnostic over
precomputed PB115 training features, not full N05 inference or a leaderboard
score.
"""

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
OUT_DIR = HERE / "fixed-c-feature-ablation"
OUT_JSON = OUT_DIR / "metrics.json"
OUT_NPZ = OUT_DIR / "oof-probabilities.npz"
SPLIT_SEEDS = (42, 123, 2026, 31415, 27182)
C_VALUES = (0.025, 0.05)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned_proba(model: LogisticRegression, values: np.ndarray, n_classes: int) -> np.ndarray:
    raw = model.predict_proba(values)
    aligned = np.zeros((len(values), n_classes), dtype=np.float64)
    aligned[:, model.classes_.astype(int)] = raw
    return aligned


def score(y: np.ndarray, proba: np.ndarray, glm_ids: list[int]) -> dict[str, float]:
    pred = proba.argmax(axis=1)
    is_glm = np.isin(y, glm_ids)
    p_glm = proba[:, glm_ids].sum(axis=1)
    return {
        "accuracy18": float(accuracy_score(y, pred)),
        "balanced_accuracy18": float(balanced_accuracy_score(y, pred)),
        "macro_f1_18": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss18": float(log_loss(y, proba, labels=np.arange(proba.shape[1]))),
        "glm_binary_balanced_accuracy": float(balanced_accuracy_score(is_glm, p_glm > 0.5)),
        "glm_positive_recall": float(recall_score(is_glm, p_glm > 0.5, zero_division=0)),
    }


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN, dtype={"id": str})
    spec = json.loads((PB115 / "spec.json").read_text())
    ids = train["id"].astype(str).tolist()
    labels = sorted(train["model"].astype(str).unique())
    label_to_i = {label: index for index, label in enumerate(labels)}
    y = train["model"].astype(str).map(label_to_i).to_numpy(dtype=np.int64)
    groups = train["prompt_id"].to_numpy()

    flash = pd.read_csv(PB115 / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    glm = pd.read_csv(PB115 / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    base = pd.concat([flash.add_prefix("flash:"), glm.add_prefix("glm53:")], axis=1).reindex(ids)
    for column in spec["diff_features"]:
        base[f"d:{column}"] = base[f"flash:{column}"] - base[f"glm53:{column}"]
    x54 = base[spec["features_54"]].to_numpy(dtype=np.float64)
    paired = pd.read_parquet(PB115 / "paired_token_features.parquet").loc[ids][
        spec["features_61"]
    ].to_numpy(dtype=np.float64)
    x115 = np.hstack([x54, paired])
    feature_sets = {"lr54": x54, "lr115": x115}
    glm_ids = [label_to_i["glm-5.3"], label_to_i["glm-5.3-flash"]]

    per_split: list[dict] = []
    all_oof: dict[str, list[np.ndarray]] = {
        f"c{c:g}_{name}": [] for c in C_VALUES for name in feature_sets
    }
    fold_ids_by_seed: dict[int, np.ndarray] = {}

    for c_value in C_VALUES:
        for seed in SPLIT_SEEDS:
            oof = {name: np.zeros((len(y), len(labels)), dtype=np.float64) for name in feature_sets}
            fold_ids = np.full(len(y), -1, dtype=np.int8)
            max_group_overlap = 0
            for fold, (train_idx, valid_idx) in enumerate(
                GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(x115, y, groups)
            ):
                overlap = len(set(groups[train_idx]).intersection(set(groups[valid_idx])))
                max_group_overlap = max(max_group_overlap, overlap)
                if overlap:
                    raise AssertionError(f"prompt leakage in fold {fold}: {overlap} groups")
                fold_ids[valid_idx] = fold

                for name, values in feature_sets.items():
                    scaler = StandardScaler().fit(values[train_idx])
                    model = LogisticRegression(C=c_value, max_iter=500).fit(
                        scaler.transform(values[train_idx]), y[train_idx]
                    )
                    oof[name][valid_idx] = aligned_proba(
                        model, scaler.transform(values[valid_idx]), len(labels)
                    )

            if np.any(fold_ids < 0):
                raise AssertionError("some train rows did not receive an OOF prediction")
            if seed in fold_ids_by_seed and not np.array_equal(fold_ids_by_seed[seed], fold_ids):
                raise AssertionError(f"fold assignments differ across C values for seed={seed}")
            fold_ids_by_seed[seed] = fold_ids.copy()
            for name, proba in oof.items():
                if not np.isfinite(proba).all() or not np.allclose(proba.sum(axis=1), 1.0):
                    raise AssertionError(f"invalid probability output for C={c_value}, {name}")

            metrics = {name: score(y, oof[name], glm_ids) for name in feature_sets}
            delta = {key: metrics["lr115"][key] - metrics["lr54"][key]
                     for key in metrics["lr54"]}
            per_split.append({
                "C": c_value,
                "seed": seed,
                "folds": 5,
                "prompt_groups": int(pd.Series(groups).nunique()),
                "max_prompt_overlap": max_group_overlap,
                "lr54": metrics["lr54"],
                "lr115": metrics["lr115"],
                "lr115_minus_lr54": delta,
            })
            for name in feature_sets:
                all_oof[f"c{c_value:g}_{name}"].append(oof[name].astype(np.float32))
            print(json.dumps({"C": c_value, "seed": seed, "delta": delta}), flush=True)

    np.savez_compressed(
        OUT_NPZ,
        ids=np.asarray(ids, dtype="U32"),
        labels=np.asarray(labels, dtype="U64"),
        y=y,
        groups=np.asarray([str(group) for group in groups], dtype="U"),
        fold_ids=np.stack([fold_ids_by_seed[seed] for seed in SPLIT_SEEDS]),
        **{name: np.stack(values) for name, values in all_oof.items()},
    )

    summary = {}
    for c_value in C_VALUES:
        rows = [row for row in per_split if row["C"] == c_value]
        summary[f"C={c_value:g}"] = {
            metric: {
                "mean_delta": float(np.mean([row["lr115_minus_lr54"][metric] for row in rows])),
                "min_delta": float(np.min([row["lr115_minus_lr54"][metric] for row in rows])),
                "max_delta": float(np.max([row["lr115_minus_lr54"][metric] for row in rows])),
                "positive_seeds": int(sum(row["lr115_minus_lr54"][metric] > 0 for row in rows)),
                "negative_seeds": int(sum(row["lr115_minus_lr54"][metric] < 0 for row in rows)),
            }
            for metric in per_split[0]["lr115_minus_lr54"]
        }

    source_notebook = next((ROOT / "reproduction/runs/NTL-R01/N05/original").glob("*.ipynb"))
    result = {
        "experiment": "N05 LR54 versus LR115 at matched logistic-regression C",
        "scope": "Component OOF over precomputed PB115 training features only. Upstream feature provenance is not re-fit per fold; not full N05 inference, not leaderboard scoring.",
        "source": {
            "analysis_script_sha256": sha256(Path(__file__)),
            "notebook_sha256": sha256(source_notebook),
            "train_sha256": sha256(TRAIN),
            "spec_sha256": sha256(PB115 / "spec.json"),
            "flash_features_sha256": sha256(PB115 / "flash_features.csv"),
            "glm53_features_sha256": sha256(PB115 / "glm53_features.csv"),
            "paired_features_sha256": sha256(PB115 / "paired_token_features.parquet"),
        },
        "environment": {"python": __import__("platform").python_version(), "scikit_learn": sklearn.__version__},
        "rows": len(y),
        "prompt_groups": int(pd.Series(groups).nunique()),
        "feature_dimensions": {"lr54": int(x54.shape[1]), "lr115": int(x115.shape[1])},
        "split_seeds": list(SPLIT_SEEDS),
        "folds_per_seed": 5,
        "matched_C_values": list(C_VALUES),
        "max_prompt_overlap": max(row["max_prompt_overlap"] for row in per_split),
        "summary_lr115_minus_lr54_by_C": summary,
        "per_split": per_split,
        "outputs": {
            "oof_npz": str(OUT_NPZ.relative_to(ROOT)),
            "oof_sha256": sha256(OUT_NPZ),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "summary_lr115_minus_lr54_by_C": summary,
        "elapsed_seconds": result["outputs"]["elapsed_seconds"],
        "outputs": {"metrics": str(OUT_JSON.relative_to(ROOT)), "oof": str(OUT_NPZ.relative_to(ROOT))},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
