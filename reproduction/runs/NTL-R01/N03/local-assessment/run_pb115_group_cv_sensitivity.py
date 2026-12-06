"""Prompt-group CV for N03's original PB115 LR + 3-seed LightGBM head."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DATA = ROOT / "reproduction/data/official/train.csv"
PB115 = ROOT / "reproduction/data/pb115"
ACTIVE_STAGE = HERE / "embedded-stage/prefix_variant_stage.py"
OUT_PRED = HERE / "pb115_group_cv_oof_sensitivity.csv"
OUT_METRICS = HERE / "pb115_group_cv_metrics_sensitivity.json"
OUT_CLASSES = HERE / "pb115_group_cv_class_metrics_sensitivity.csv"
OUT_CONFUSIONS = HERE / "pb115_group_cv_confusions_sensitivity.csv"
SEEDS = [31415, 27182]
LGB_SEEDS = (42, 1042, 2042)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_54(ids: list[str], spec: dict, flash: pd.DataFrame, glm53: pd.DataFrame) -> np.ndarray:
    blocks = [flash.add_prefix("flash:"), glm53.add_prefix("glm53:")]
    matrix = pd.concat(blocks, axis=1).reindex(ids)
    for name in spec["diff_features"]:
        matrix[f"d:{name}"] = matrix[f"flash:{name}"] - matrix[f"glm53:{name}"]
    result = matrix[spec["features_54"]].to_numpy(dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("non-finite PB115 54-dimensional features")
    return result


def metrics_for(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict:
    y_pred = np.asarray(labels, dtype=object)[np.argmax(proba, axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
    }


def main() -> None:
    started = time.perf_counter()
    frame = pd.read_csv(DATA, dtype={"id": str}).fillna({"text": ""})
    ids = frame["id"].tolist()
    labels = sorted(frame["model"].unique().tolist())
    y = frame["model"].astype(str).to_numpy()
    groups = frame["prompt_id"].astype(str).to_numpy()
    spec = json.loads((PB115 / "spec.json").read_text())
    if spec.get("format") != "ntl-prefixb-115-v1":
        raise ValueError(f"unexpected PB115 spec: {spec.get('format')}")

    flash = pd.read_csv(PB115 / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    glm53 = pd.read_csv(PB115 / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    x54 = build_54(ids, spec, flash, glm53)
    p61_df = pd.read_parquet(PB115 / "paired_token_features.parquet")
    if "id" in p61_df.columns:
        p61_df = p61_df.set_index("id")
    p61_df.index = p61_df.index.astype(str)
    p61_df = p61_df.loc[ids]
    x61 = p61_df[spec["features_61"]].to_numpy(dtype=np.float64)
    x115 = np.hstack([x54, x61])
    if x54.shape != (len(ids), 54) or x115.shape != (len(ids), 115):
        raise ValueError(f"unexpected feature shapes: {x54.shape}, {x115.shape}")
    if not np.isfinite(x115).all():
        raise ValueError("non-finite PB115 115-dimensional features")

    predictions: list[pd.DataFrame] = []
    class_rows: list[dict] = []
    run_metrics: dict[str, dict] = {}
    glm_labels = ["glm-5.3", "glm-5.3-flash"]
    if not set(glm_labels) <= set(labels):
        raise ValueError("expected GLM classes are absent")

    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_lr = np.full((len(ids), len(labels)), np.nan, dtype=np.float64)
        oof_lgb = np.full_like(oof_lr, np.nan)
        oof_blend = np.full_like(oof_lr, np.nan)
        oof_fold = np.zeros(len(ids), dtype=np.int8)
        fold_metrics = []

        for fold, (train_idx, valid_idx) in enumerate(splitter.split(x115, y, groups), start=1):
            scaler = StandardScaler().fit(x115[train_idx])
            x_train = scaler.transform(x115[train_idx])
            x_valid = scaler.transform(x115[valid_idx])
            lr = LogisticRegression(C=0.025, max_iter=1000).fit(x_train, y[train_idx])
            p_lr = lr.predict_proba(x_valid)
            lr_order = lr.classes_.tolist()
            p_lr = p_lr[:, [lr_order.index(label) for label in labels]]

            seed_predictions = []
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
                ).fit(x_train, y[train_idx])
                p = model.predict_proba(x_valid)
                model_order = model.classes_.tolist()
                seed_predictions.append(p[:, [model_order.index(label) for label in labels]])
            p_lgb = np.mean(seed_predictions, axis=0)
            p_blend = np.clip(0.55 * p_lr + 0.45 * p_lgb, 1e-8, 1.0)
            p_blend /= p_blend.sum(axis=1, keepdims=True)

            oof_lr[valid_idx] = p_lr
            oof_lgb[valid_idx] = p_lgb
            oof_blend[valid_idx] = p_blend
            oof_fold[valid_idx] = fold
            fold_metrics.append(
                {
                    "fold": fold,
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    "train_prompt_ids": int(pd.Series(groups[train_idx]).nunique()),
                    "valid_prompt_ids": int(pd.Series(groups[valid_idx]).nunique()),
                    "prompt_overlap": int(len(set(groups[train_idx]) & set(groups[valid_idx]))),
                    "lr18": metrics_for(y[valid_idx], p_lr, labels),
                    "lgb18": metrics_for(y[valid_idx], p_lgb, labels),
                    "blend18": metrics_for(y[valid_idx], p_blend, labels),
                }
            )

        for name, values in (("LR18", oof_lr), ("LGB18", oof_lgb), ("blend18", oof_blend)):
            if not np.isfinite(values).all():
                raise RuntimeError(f"seed {seed}: incomplete {name} OOF probabilities")

        # N03 derives the three-way GLM odds from the 18-class head; it does not use its y3 labels.
        family_order = ["other", "glm-5.3", "glm-5.3-flash"]
        family_p = np.column_stack(
            [
                oof_blend[:, [i for i, label in enumerate(labels) if label not in glm_labels]].sum(1),
                oof_blend[:, labels.index("glm-5.3")],
                oof_blend[:, labels.index("glm-5.3-flash")],
            ]
        )
        y_family = np.where(y == "glm-5.3", "glm-5.3", np.where(y == "glm-5.3-flash", "glm-5.3-flash", "other"))
        family_pred = np.asarray(family_order, dtype=object)[np.argmax(family_p, axis=1)]
        glm_binary_true = np.isin(y, glm_labels)
        glm_binary_prob = family_p[:, 1:].sum(1)
        glm_binary_pred = glm_binary_prob >= 0.5
        family_report = classification_report(
            y_family,
            family_pred,
            labels=family_order,
            output_dict=True,
            zero_division=0,
        )

        report = classification_report(
            y,
            np.asarray(labels, dtype=object)[np.argmax(oof_blend, axis=1)],
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        for label in labels:
            class_rows.append(
                {
                    "seed": seed,
                    "model": label,
                    "precision": report[label]["precision"],
                    "recall": report[label]["recall"],
                    "f1": report[label]["f1-score"],
                    "support": report[label]["support"],
                }
            )

        pred_df = pd.DataFrame(
            {
                "seed": seed,
                "fold": oof_fold,
                "id": ids,
                "prompt_id": groups,
                "y_true": y,
                "y_pred": np.asarray(labels, dtype=object)[np.argmax(oof_blend, axis=1)],
                "family_true": y_family,
                "family_pred": family_pred,
                "glm_binary_true": glm_binary_true,
                "glm_binary_probability": glm_binary_prob,
                "glm_binary_pred": glm_binary_pred,
            }
        )
        for i, label in enumerate(labels):
            pred_df[f"p_{label}"] = oof_blend[:, i]
        predictions.append(pred_df)
        run_metrics[str(seed)] = {
            "fold_metrics": fold_metrics,
            "lr18_pooled_oof": metrics_for(y, oof_lr, labels),
            "lgb18_pooled_oof": metrics_for(y, oof_lgb, labels),
            "blend18_pooled_oof": metrics_for(y, oof_blend, labels),
            "family3_accuracy": float(accuracy_score(y_family, family_pred)),
            "family3_balanced_accuracy": float(balanced_accuracy_score(y_family, family_pred)),
            "family3_class_metrics": {
                label: {
                    "precision": family_report[label]["precision"],
                    "recall": family_report[label]["recall"],
                    "f1": family_report[label]["f1-score"],
                    "support": family_report[label]["support"],
                }
                for label in family_order
            },
            "glm_vs_non_glm_accuracy_at_0_5": float(accuracy_score(glm_binary_true, glm_binary_pred)),
            "glm_vs_non_glm_balanced_accuracy_at_0_5": float(
                balanced_accuracy_score(glm_binary_true, glm_binary_pred)
            ),
            "glm_vs_non_glm_precision_at_0_5": float(
                np.sum(glm_binary_true & glm_binary_pred) / max(1, np.sum(glm_binary_pred))
            ),
            "glm_vs_non_glm_recall_at_0_5": float(
                np.sum(glm_binary_true & glm_binary_pred) / np.sum(glm_binary_true)
            ),
            "glm_vs_non_glm_specificity_at_0_5": float(
                np.sum(~glm_binary_true & ~glm_binary_pred) / np.sum(~glm_binary_true)
            ),
            "glm_vs_non_glm_roc_auc": float(roc_auc_score(glm_binary_true, glm_binary_prob)),
            "glm_vs_non_glm_average_precision": float(
                average_precision_score(glm_binary_true, glm_binary_prob)
            ),
            "glm_vs_non_glm_brier": float(np.mean((glm_binary_prob - glm_binary_true.astype(float)) ** 2)),
        }

    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(OUT_PRED, index=False)
    pd.DataFrame(class_rows).to_csv(OUT_CLASSES, index=False)
    (pred[pred.y_true.ne(pred.y_pred)]
        .groupby(["y_true", "y_pred"], as_index=False).size()
        .rename(columns={"size": "errors"})
        .sort_values("errors", ascending=False)
        .to_csv(OUT_CONFUSIONS, index=False))

    def mean_std(key: str, field: str) -> dict:
        values = [run_metrics[str(seed)][key][field] for seed in SEEDS]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}

    def mean_scalar(key: str) -> dict:
        values = [run_metrics[str(seed)][key] for seed in SEEDS]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}

    metrics = {
        "experiment": "N03 exact PB115 115-feature LR + 3-seed LightGBM head; 5-fold prompt-group OOF",
        "data": {
            "train_rows": len(frame),
            "classes": len(labels),
            "prompt_ids": int(pd.Series(groups).nunique()),
            "train_sha256": sha256(DATA),
            "spec_sha256": sha256(PB115 / "spec.json"),
            "flash_features_sha256": sha256(PB115 / "flash_features.csv"),
            "glm53_features_sha256": sha256(PB115 / "glm53_features.csv"),
            "paired_token_features_sha256": sha256(PB115 / "paired_token_features.parquet"),
            "active_stage_sha256": sha256(ACTIVE_STAGE),
            "feature_shapes": {"legacy54": list(x54.shape), "paired61": list(x61.shape), "combined115": list(x115.shape)},
        },
        "method": {
            "split": "StratifiedGroupKFold(n_splits=5, shuffle=True) by prompt_id",
            "repeat_seeds": SEEDS,
            "scaler": "StandardScaler fitted within each training fold",
            "lr": "LogisticRegression(C=0.025, max_iter=1000)",
            "blend": "0.55 * LR18 + 0.45 * mean(3 LightGBM 18-class heads)",
            "lightgbm_seeds": list(LGB_SEEDS),
            "lightgbm_params": {
                "n_estimators": 220, "learning_rate": 0.03, "num_leaves": 15,
                "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.7,
                "reg_alpha": 1.0, "reg_lambda": 5.0, "n_jobs": 4,
            },
            "direct_3class_head": "not used by source; y3 is computed but marginal odds are derived from p18",
            "lightgbm_subsample_freq_default": int(lgb.LGBMClassifier().get_params()["subsample_freq"]),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "lightgbm": lgb.__version__,
        },
        "runs": run_metrics,
        "summary": {
            "blend18_accuracy": mean_std("blend18_pooled_oof", "accuracy"),
            "blend18_balanced_accuracy": mean_std("blend18_pooled_oof", "balanced_accuracy"),
            "blend18_macro_f1": mean_std("blend18_pooled_oof", "macro_f1"),
            "blend18_log_loss": mean_std("blend18_pooled_oof", "log_loss"),
            "family3_accuracy": {
                "mean": float(np.mean([run_metrics[str(s)]["family3_accuracy"] for s in SEEDS])),
                "std": float(np.std([run_metrics[str(s)]["family3_accuracy"] for s in SEEDS], ddof=1)),
            },
            "family3_balanced_accuracy": {
                "mean": float(np.mean([run_metrics[str(s)]["family3_balanced_accuracy"] for s in SEEDS])),
                "std": float(np.std([run_metrics[str(s)]["family3_balanced_accuracy"] for s in SEEDS], ddof=1)),
            },
            "glm_vs_non_glm_roc_auc": mean_scalar("glm_vs_non_glm_roc_auc"),
            "glm_vs_non_glm_average_precision": mean_scalar("glm_vs_non_glm_average_precision"),
            "glm_vs_non_glm_precision_at_0_5": mean_scalar("glm_vs_non_glm_precision_at_0_5"),
            "glm_vs_non_glm_recall_at_0_5": mean_scalar("glm_vs_non_glm_recall_at_0_5"),
            "glm_vs_non_glm_specificity_at_0_5": mean_scalar("glm_vs_non_glm_specificity_at_0_5"),
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "known_warnings": [
            "LightGBM predict_proba emits scikit-learn feature-name UserWarnings for scaled NumPy inputs; predictions completed and passed finite-probability checks."
        ],
        "artifacts": {
            "oof_predictions": {"path": OUT_PRED.name, "sha256": sha256(OUT_PRED)},
            "class_metrics": {"path": OUT_CLASSES.name, "sha256": sha256(OUT_CLASSES)},
            "confusions": {"path": OUT_CONFUSIONS.name, "sha256": sha256(OUT_CONFUSIONS)},
        },
        "scope_note": "Held-out component evaluation of the original PB115 head on official train, with features scaled and classifiers fitted inside each fold. It excludes GLM test likelihood generation, NTL666/S10 logits, temperature matching, queue selection, and final hybrid/postprocessing; it is not a full N03 score or Kaggle score.",
    }
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics["summary"], ensure_ascii=False, indent=2))
    print("runtime_seconds=", metrics["runtime_seconds"])


if __name__ == "__main__":
    main()
