"""Compare row-random and prompt-held-out CV for N03's exact FAST_COMMIT SVC."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DATA = ROOT / "reproduction/data/official/train.csv"
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N03/latest/0-730-the-model-lineup.ipynb"
OUT_PRED = HERE / "svc_prompt_cv_oof.csv"
OUT_METRICS = HERE / "svc_prompt_cv_metrics.json"
OUT_CLASSES = HERE / "svc_prompt_cv_class_metrics.csv"
OUT_CONFUSIONS = HERE / "svc_prompt_cv_confusions.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import numpy as np

    started = time.perf_counter()
    df = pd.read_csv(DATA).fillna({"text": ""})
    labels = df["model"].astype(str)
    texts = df["text"].astype(str)
    groups = df["prompt_id"].astype(str)
    all_labels = sorted(labels.unique())

    protocols = [
        ("stratified_row_5fold", False),
        ("stratified_prompt_group_5fold", True),
    ]
    seeds = [42, 123, 2026]
    prediction_frames = []
    protocol_metrics = {}
    class_frames = []

    for seed, (protocol, grouped) in (
        (seed, spec) for seed in seeds for spec in protocols
    ):
        repeat_name = f"{protocol}_seed{seed}"
        if grouped:
            folds = StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=seed
            ).split(texts, labels, groups)
        else:
            folds = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            ).split(texts, labels)
        oof = pd.Series(index=df.index, dtype=object)
        oof_fold = pd.Series(index=df.index, dtype="int64")
        fold_rows = []
        for fold, (train_idx, valid_idx) in enumerate(folds, start=1):
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=24000,
                sublinear_tf=True,
            )
            x_train = vectorizer.fit_transform(texts.iloc[train_idx])
            x_valid = vectorizer.transform(texts.iloc[valid_idx])
            model = LinearSVC(C=1, random_state=113)
            model.fit(x_train, labels.iloc[train_idx])
            pred = model.predict(x_valid)
            oof.iloc[valid_idx] = pred
            oof_fold.iloc[valid_idx] = fold
            fold_rows.append(
                {
                    "fold": fold,
                    "train_rows": len(train_idx),
                    "valid_rows": len(valid_idx),
                    "train_prompt_ids": int(groups.iloc[train_idx].nunique()),
                    "valid_prompt_ids": int(groups.iloc[valid_idx].nunique()),
                    "prompt_overlap": int(
                        len(set(groups.iloc[train_idx]) & set(groups.iloc[valid_idx]))
                    ),
                    "accuracy": float(accuracy_score(labels.iloc[valid_idx], pred)),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(labels.iloc[valid_idx], pred)
                    ),
                    "macro_f1": float(f1_score(labels.iloc[valid_idx], pred, average="macro")),
                }
            )

        if oof.isna().any():
            raise RuntimeError(f"{repeat_name}: missing out-of-fold predictions")
        truth = labels.to_numpy()
        predicted = oof.astype(str).to_numpy()
        report = classification_report(
            truth,
            predicted,
            labels=all_labels,
            output_dict=True,
            zero_division=0,
        )
        for label in all_labels:
            class_frames.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "model": label,
                    "precision": report[label]["precision"],
                    "recall": report[label]["recall"],
                    "f1": report[label]["f1-score"],
                    "support": report[label]["support"],
                }
            )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "fold": oof_fold.to_numpy(),
                    "id": df["id"].astype(str),
                    "prompt_id": groups,
                    "y_true": labels,
                    "y_pred": predicted,
                }
            )
        )
        protocol_metrics[repeat_name] = {
            "protocol": protocol,
            "seed": seed,
            "fold_metrics": fold_rows,
            "mean_fold_accuracy": float(np.mean([x["accuracy"] for x in fold_rows])),
            "std_fold_accuracy": float(np.std([x["accuracy"] for x in fold_rows], ddof=1)),
            "mean_fold_balanced_accuracy": float(
                np.mean([x["balanced_accuracy"] for x in fold_rows])
            ),
            "pooled_oof_accuracy": float(accuracy_score(truth, predicted)),
            "pooled_oof_balanced_accuracy": float(
                balanced_accuracy_score(truth, predicted)
            ),
            "pooled_oof_macro_f1": float(f1_score(truth, predicted, average="macro")),
        }

    pred_df = pd.concat(prediction_frames, ignore_index=True)
    pred_df.to_csv(OUT_PRED, index=False)
    pd.DataFrame(class_frames).to_csv(OUT_CLASSES, index=False)
    errors = pred_df[pred_df["y_true"].ne(pred_df["y_pred"])]
    (
        errors.groupby(["protocol", "y_true", "y_pred"], as_index=False)
        .size()
        .rename(columns={"size": "errors"})
        .sort_values(["protocol", "errors"], ascending=[True, False])
        .to_csv(OUT_CONFUSIONS, index=False)
    )
    notebook = json.loads(NOTEBOOK.read_text())
    cell = "".join(notebook["cells"][31]["source"])
    summaries = {}
    for protocol, _grouped in protocols:
        repeats = [
            metrics
            for metrics in protocol_metrics.values()
            if metrics["protocol"] == protocol
        ]
        summaries[protocol] = {
            "repeat_count": len(repeats),
            "mean_pooled_oof_accuracy": float(
                np.mean([x["pooled_oof_accuracy"] for x in repeats])
            ),
            "std_pooled_oof_accuracy": float(
                np.std([x["pooled_oof_accuracy"] for x in repeats], ddof=1)
            ),
            "mean_pooled_oof_macro_f1": float(
                np.mean([x["pooled_oof_macro_f1"] for x in repeats])
            ),
            "std_pooled_oof_macro_f1": float(
                np.std([x["pooled_oof_macro_f1"] for x in repeats], ddof=1)
            ),
        }
    metrics = {
        "experiment": "N03 exact FAST_COMMIT char-TFIDF + LinearSVC; 5-fold CV protocol comparison",
        "data": {
            "path": str(DATA.relative_to(ROOT)),
            "sha256": sha256(DATA),
            "rows": len(df),
            "classes": len(all_labels),
            "prompt_ids": int(groups.nunique()),
            "notebook_sha256": sha256(NOTEBOOK),
            "cell_31_sha256": hashlib.sha256(cell.encode()).hexdigest(),
        },
        "model": {
            "vectorizer": {
                "analyzer": "char",
                "ngram_range": [3, 5],
                "min_df": 2,
                "max_features": 24000,
                "sublinear_tf": True,
            },
            "classifier": "LinearSVC(C=1, random_state=113)",
        },
        "protocols": protocol_metrics,
        "summary_by_protocol": summaries,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "artifacts": {
            "oof_predictions": {"path": OUT_PRED.name, "sha256": sha256(OUT_PRED)},
            "class_metrics": {"path": OUT_CLASSES.name, "sha256": sha256(OUT_CLASSES)},
            "confusions": {"path": OUT_CONFUSIONS.name, "sha256": sha256(OUT_CONFUSIONS)},
        },
        "interpretation": "Row-random CV allows the same prompt_id in train and validation; prompt-group CV holds out all answers for each validation prompt. Compare these as different generalization tasks, not as universally optimistic versus conservative estimates. Neither protocol is an official Kaggle score.",
    }
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(protocol_metrics, ensure_ascii=False, indent=2))
    print(f"runtime_seconds={metrics['runtime_seconds']}")


if __name__ == "__main__":
    main()
