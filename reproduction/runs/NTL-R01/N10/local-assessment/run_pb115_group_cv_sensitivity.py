"""Prompt-group OOF for N10's original 115-feature PB115 head."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUN = ROOT / "reproduction/runs/NTL-R01/N10"
DATA = ROOT / "reproduction/data/official/train.csv"
PB115 = RUN / "assets/ntl-prefixb-full-115/extracted"
NOTEBOOK = next((RUN / "original").glob("*.ipynb"))
OUT_PRED = HERE / "pb115_n10_group_cv_oof_sensitivity.csv"
OUT_CLASSES = HERE / "pb115_n10_group_cv_class_metrics_sensitivity.csv"
OUT_METRICS = HERE / "pb115_n10_group_cv_metrics_sensitivity.json"
SPLIT_SEEDS = (31415, 27182)
LGB_SEEDS = (42, 1042, 2042)
GLM_LABELS = ("glm-5.3", "glm-5.3-flash")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_54(ids: list[str], spec: dict, flash: pd.DataFrame, glm53: pd.DataFrame) -> np.ndarray:
    features = pd.concat(
        [flash.add_prefix("flash:"), glm53.add_prefix("glm53:")],
        axis=1,
    ).reindex(ids)
    for name in spec["diff_features"]:
        features[f"d:{name}"] = features[f"flash:{name}"] - features[f"glm53:{name}"]
    return features[spec["features_54"]].to_numpy(dtype=np.float64)


def class_metrics(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict:
    y_pred = np.asarray(labels, dtype=object)[np.argmax(proba, axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
    }


def main() -> None:
    started = time.perf_counter()
    train = pd.read_csv(DATA, dtype={"id": str}).fillna({"text": ""})
    ids = train["id"].tolist()
    y = train["model"].astype(str).to_numpy()
    groups = train["prompt_id"].astype(str).to_numpy()
    labels = sorted(train["model"].astype(str).unique().tolist())
    spec = json.loads((PB115 / "spec.json").read_text())
    if spec.get("format") != "ntl-prefixb-115-v1":
        raise ValueError(f"unexpected PB115 format: {spec.get('format')}")

    flash = pd.read_csv(PB115 / "flash_features.csv", dtype={"id": str}).set_index("id")
    glm53 = pd.read_csv(PB115 / "glm53_features.csv", dtype={"id": str}).set_index("id")
    if not flash.index.is_unique or not glm53.index.is_unique:
        raise ValueError("duplicate IDs in source GLM feature CSVs")
    flash, glm53 = flash.loc[ids], glm53.loc[ids]
    x54 = build_54(ids, spec, flash, glm53)
    paired = pd.read_parquet(PB115 / "paired_token_features.parquet")
    if "id" in paired.columns:
        paired = paired.set_index("id")
    paired.index = paired.index.astype(str)
    if not paired.index.is_unique:
        raise ValueError("duplicate IDs in paired-token parquet index")
    x61 = paired.loc[ids, spec["features_61"]].to_numpy(dtype=np.float64)
    x115 = np.hstack([x54, x61])
    if x54.shape != (len(ids), 54) or x61.shape != (len(ids), 61) or x115.shape != (len(ids), 115):
        raise ValueError(f"unexpected feature shapes: {x54.shape}, {x61.shape}, {x115.shape}")
    if not np.isfinite(x115).all():
        raise ValueError("non-finite 115-dimensional PB115 features")
    if not set(GLM_LABELS) <= set(labels):
        raise ValueError("expected GLM labels missing from official train")

    id_predictions: list[pd.DataFrame] = []
    class_rows: list[dict] = []
    runs: dict[str, dict] = {}
    for split_seed in SPLIT_SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed)
        oof = {name: np.full((len(ids), len(labels)), np.nan) for name in ("lr", "lgb", "svc", "blend")}
        fold_id = np.zeros(len(ids), dtype=np.int8)
        fold_metrics = []

        for fold, (tr_idx, va_idx) in enumerate(splitter.split(x115, y, groups), start=1):
            overlap = set(groups[tr_idx]) & set(groups[va_idx])
            if overlap:
                raise AssertionError(f"prompt leakage in split {split_seed} fold {fold}: {len(overlap)}")
            scaler = StandardScaler().fit(x115[tr_idx])
            x_tr, x_va = scaler.transform(x115[tr_idx]), scaler.transform(x115[va_idx])

            lr = LogisticRegression(C=0.025, max_iter=1000).fit(x_tr, y[tr_idx])
            lr_order = lr.classes_.tolist()
            p_lr = lr.predict_proba(x_va)[:, [lr_order.index(label) for label in labels]]

            lgb_outputs = []
            for lgb_seed in LGB_SEEDS:
                model = lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=len(labels),
                    n_estimators=220,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=25,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=lgb_seed,
                    verbose=-1,
                    n_jobs=4,
                ).fit(x_tr, y[tr_idx])
                order = model.classes_.tolist()
                lgb_outputs.append(model.predict_proba(x_va)[:, [order.index(label) for label in labels]])
            p_lgb = np.mean(lgb_outputs, axis=0)

            svc = SVC(C=1.0, kernel="rbf", probability=True, random_state=42).fit(x_tr, y[tr_idx])
            svc_order = svc.classes_.tolist()
            p_svc = svc.predict_proba(x_va)[:, [svc_order.index(label) for label in labels]]

            p_blend = np.clip(0.44 * p_lr + 0.36 * p_lgb + 0.20 * p_svc, 1e-8, 1.0)
            p_blend /= p_blend.sum(axis=1, keepdims=True)
            for name, values in (("lr", p_lr), ("lgb", p_lgb), ("svc", p_svc), ("blend", p_blend)):
                oof[name][va_idx] = values
            fold_id[va_idx] = fold
            fold_metrics.append({
                "fold": fold,
                "train_rows": int(len(tr_idx)),
                "valid_rows": int(len(va_idx)),
                "train_prompt_ids": int(pd.Series(groups[tr_idx]).nunique()),
                "valid_prompt_ids": int(pd.Series(groups[va_idx]).nunique()),
                "prompt_overlap": 0,
                "lr18": class_metrics(y[va_idx], p_lr, labels),
                "lgb18": class_metrics(y[va_idx], p_lgb, labels),
                "svc18": class_metrics(y[va_idx], p_svc, labels),
                "blend18": class_metrics(y[va_idx], p_blend, labels),
            })

        for name, values in oof.items():
            if not np.isfinite(values).all():
                raise RuntimeError(f"split {split_seed}: incomplete {name} OOF probabilities")

        glm_idx = [labels.index(label) for label in GLM_LABELS]
        glm_binary = np.isin(y, GLM_LABELS)
        glm_probability = oof["blend"][:, glm_idx].sum(axis=1)
        family = np.where(y == GLM_LABELS[0], GLM_LABELS[0], np.where(y == GLM_LABELS[1], GLM_LABELS[1], "other"))
        family_labels = ["other", *GLM_LABELS]
        family_prob = np.column_stack([
            oof["blend"][:, [i for i, label in enumerate(labels) if label not in GLM_LABELS]].sum(axis=1),
            oof["blend"][:, labels.index(GLM_LABELS[0])],
            oof["blend"][:, labels.index(GLM_LABELS[1])],
        ])
        family_pred = np.asarray(family_labels, dtype=object)[np.argmax(family_prob, axis=1)]
        run = {
            "fold_metrics": fold_metrics,
            "lr18_pooled_oof": class_metrics(y, oof["lr"], labels),
            "lgb18_pooled_oof": class_metrics(y, oof["lgb"], labels),
            "svc18_pooled_oof": class_metrics(y, oof["svc"], labels),
            "blend18_pooled_oof": class_metrics(y, oof["blend"], labels),
            "glm_vs_non_glm_roc_auc": float(roc_auc_score(glm_binary, glm_probability)),
            "glm_vs_non_glm_average_precision": float(average_precision_score(glm_binary, glm_probability)),
            "glm_vs_non_glm_recall_at_0_5": float(np.sum(glm_binary & (glm_probability >= 0.5)) / np.sum(glm_binary)),
            "family3_accuracy": float(accuracy_score(family, family_pred)),
            "family3_balanced_accuracy": float(balanced_accuracy_score(family, family_pred)),
        }
        runs[str(split_seed)] = run
        class_report = pd.DataFrame({
            "y_true": y,
            "y_pred": np.asarray(labels, dtype=object)[np.argmax(oof["blend"], axis=1)],
        })
        for label in labels:
            class_rows.append({
                "split_seed": split_seed,
                "model": label,
                "support": int((y == label).sum()),
                "recall": float(((class_report.y_true == label) & (class_report.y_pred == label)).sum() / (class_report.y_true == label).sum()),
            })
        pred = pd.DataFrame({
            "split_seed": split_seed,
            "fold": fold_id,
            "id": ids,
            "prompt_id": groups,
            "y_true": y,
            "y_pred": np.asarray(labels, dtype=object)[np.argmax(oof["blend"], axis=1)],
            "glm_probability": glm_probability,
            "family_true": family,
            "family_pred": family_pred,
        })
        for col, label in enumerate(labels):
            pred[f"p_{label}"] = oof["blend"][:, col]
        id_predictions.append(pred)

    prediction_path = OUT_PRED
    pd.concat(id_predictions, ignore_index=True).to_csv(prediction_path, index=False)
    pd.DataFrame(class_rows).to_csv(OUT_CLASSES, index=False)

    def mean_std(model: str, metric: str) -> dict:
        values = [runs[str(seed)][model][metric] for seed in SPLIT_SEEDS]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}

    def scalar_mean_std(metric: str) -> dict:
        values = [runs[str(seed)][metric] for seed in SPLIT_SEEDS]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}

    metrics = {
        "experiment": "N10 exact PB115 115-feature LR + 3-seed LightGBM + RBF-SVC head; 5-fold prompt-group OOF",
        "data": {
            "train_rows": len(train),
            "classes": len(labels),
            "prompt_ids": int(pd.Series(groups).nunique()),
            "official_train_sha256": sha256(DATA),
            "source_notebook_cell31_sha256": hashlib.sha256("".join(json.loads(NOTEBOOK.read_text())["cells"][31]["source"]).encode()).hexdigest(),
            "dataset_metadata": json.loads((RUN / "assets/ntl-prefixb-full-115/dataset-metadata.json").read_text()),
            "dataset_zip_sha256": sha256(RUN / "assets/ntl-prefixb-full-115/ntl-prefixb-full-115.zip"),
            "spec_sha256": sha256(PB115 / "spec.json"),
            "flash_features_sha256": sha256(PB115 / "flash_features.csv"),
            "glm53_features_sha256": sha256(PB115 / "glm53_features.csv"),
            "paired_token_features_sha256": sha256(PB115 / "paired_token_features.parquet"),
            "feature_shapes": {"legacy54": list(x54.shape), "paired61": list(x61.shape), "combined115": list(x115.shape)},
            "ids_match_official_train_order": True,
            "paired_parquet_index_name": pd.read_parquet(PB115 / "paired_token_features.parquet").index.name,
        },
        "method": {
            "split": "StratifiedGroupKFold(n_splits=5, shuffle=True) by prompt_id",
            "repeat_seeds": list(SPLIT_SEEDS),
            "scaler": "StandardScaler fitted inside each training fold",
            "lr": "LogisticRegression(C=0.025, max_iter=1000)",
            "lgb": "3-seed mean, seeds 42/1042/2042; 220 estimators, learning_rate=.03, num_leaves=15",
            "svc": "SVC(C=1.0, kernel=rbf, probability=True, random_state=42)",
            "blend": "0.44 * LR18 + 0.36 * mean(3 LightGBM 18-class heads) + 0.20 * SVC18",
            "prompt_overlap": "0 for every fold",
            "direct_3class_head": "not used; family metrics aggregate 18-class probabilities, matching source logic",
            "lightgbm_subsample_freq_default": int(lgb.LGBMClassifier().get_params()["subsample_freq"]),
        },
        "runs": runs,
        "summary": {
            "lr18_accuracy": mean_std("lr18_pooled_oof", "accuracy"),
            "lgb18_accuracy": mean_std("lgb18_pooled_oof", "accuracy"),
            "svc18_accuracy": mean_std("svc18_pooled_oof", "accuracy"),
            "blend18_accuracy": mean_std("blend18_pooled_oof", "accuracy"),
            "blend18_balanced_accuracy": mean_std("blend18_pooled_oof", "balanced_accuracy"),
            "blend18_macro_f1": mean_std("blend18_pooled_oof", "macro_f1"),
            "blend18_log_loss": mean_std("blend18_pooled_oof", "log_loss"),
            "glm_vs_non_glm_roc_auc": scalar_mean_std("glm_vs_non_glm_roc_auc"),
            "glm_vs_non_glm_average_precision": scalar_mean_std("glm_vs_non_glm_average_precision"),
            "glm_vs_non_glm_recall_at_0_5": scalar_mean_std("glm_vs_non_glm_recall_at_0_5"),
            "family3_accuracy": scalar_mean_std("family3_accuracy"),
            "family3_balanced_accuracy": scalar_mean_std("family3_balanced_accuracy"),
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "lightgbm": lgb.__version__,
        },
        "artifacts": {
            "oof_predictions_sha256": sha256(OUT_PRED),
            "class_metrics_sha256": sha256(OUT_CLASSES),
        },
        "scope_note": "This is held-out component OOF for N10's PB115 classifier only. It excludes test-row GLM decode, Stage1 ensemble logits, temperature matching, priority queue, hybrid update, and Stage3 postprocessing; it is not a full N10 or Kaggle score.",
    }
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics["summary"], ensure_ascii=False, indent=2))
    print("runtime_seconds=", metrics["runtime_seconds"])


if __name__ == "__main__":
    main()
