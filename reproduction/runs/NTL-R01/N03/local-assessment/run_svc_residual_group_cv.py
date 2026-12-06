"""Prompt-group OOF ablation of the original family residual on N03's SVC logits."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import log_softmax, logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DATA = ROOT / "reproduction/data/official/train.csv"
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N03/latest/0-730-the-model-lineup.ipynb"
RESIDUAL_SRC = ROOT / "reproduction/runs/NTL-R01/N02/local-assessment/pngy_residual.py"
VERSION_TAG = f"sklearn{sklearn.__version__.replace('.', '')}"
OUT_PRED = HERE / f"svc_residual_group_cv_oof_{VERSION_TAG}.csv"
OUT_METRICS = HERE / f"svc_residual_group_cv_metrics_{VERSION_TAG}.json"
OUT_CLASSES = HERE / f"svc_residual_group_cv_class_metrics_{VERSION_TAG}.csv"
SEEDS = [42, 123, 2026]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_residual_class():
    spec = importlib.util.spec_from_file_location("ntl_r01_pngy_residual", RESIDUAL_SRC)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.Residual


def score(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
    }


def main() -> None:
    started = time.perf_counter()
    Residual = load_residual_class()
    frame = pd.read_csv(DATA).fillna({"text": ""})
    texts = frame["text"].astype(str).to_numpy()
    labels = sorted(frame["model"].astype(str).unique().tolist())
    y = frame["model"].astype(str).to_numpy()
    groups = frame["prompt_id"].astype(str).to_numpy()
    oof_rows: list[pd.DataFrame] = []
    class_rows: list[dict] = []
    runs: dict[str, dict] = {}

    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        base_logits = np.full((len(frame), len(labels)), np.nan, dtype=np.float64)
        adjusted_logits = np.full_like(base_logits, np.nan)
        fold_ids = np.zeros(len(frame), dtype=np.int8)
        fold_metrics = []
        max_family_mass_error = 0.0

        for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, y, groups), start=1):
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=24000,
                sublinear_tf=True,
            )
            x_train = vectorizer.fit_transform(texts[train_idx])
            x_valid = vectorizer.transform(texts[valid_idx])
            svc = LinearSVC(C=1, random_state=113).fit(x_train, y[train_idx])
            svc_logits = svc.decision_function(x_valid)
            svc_order = svc.classes_.tolist()
            svc_logits = svc_logits[:, [svc_order.index(label) for label in labels]]
            base_lp = log_softmax(svc_logits, axis=1)

            residual = Residual(labels).fit(texts[train_idx], y[train_idx])
            adjusted_lp = residual.predict_log_probability(base_lp, texts[valid_idx])
            if not np.isfinite(adjusted_lp).all():
                raise RuntimeError(f"seed={seed}, fold={fold}: non-finite residual outputs")
            for columns in residual.families:
                if len(columns) >= 2:
                    err = np.max(np.abs(logsumexp(base_lp[:, columns], axis=1) - logsumexp(adjusted_lp[:, columns], axis=1)))
                    max_family_mass_error = max(max_family_mass_error, float(err))

            base_logits[valid_idx] = base_lp
            adjusted_logits[valid_idx] = adjusted_lp
            fold_ids[valid_idx] = fold
            base_pred = np.asarray(labels, dtype=object)[np.argmax(base_lp, axis=1)]
            adjusted_pred = np.asarray(labels, dtype=object)[np.argmax(adjusted_lp, axis=1)]
            fold_metrics.append(
                {
                    "fold": fold,
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    "train_prompt_ids": int(pd.Series(groups[train_idx]).nunique()),
                    "valid_prompt_ids": int(pd.Series(groups[valid_idx]).nunique()),
                    "prompt_overlap": int(len(set(groups[train_idx]) & set(groups[valid_idx]))),
                    "base_svc": score(y[valid_idx], base_pred, labels),
                    "svc_plus_residual": score(y[valid_idx], adjusted_pred, labels),
                    "changed_rows": int(np.sum(base_pred != adjusted_pred)),
                }
            )

        if not np.isfinite(base_logits).all() or not np.isfinite(adjusted_logits).all():
            raise RuntimeError(f"seed={seed}: incomplete OOF outputs")
        base_pred = np.asarray(labels, dtype=object)[np.argmax(base_logits, axis=1)]
        adjusted_pred = np.asarray(labels, dtype=object)[np.argmax(adjusted_logits, axis=1)]
        base_report = classification_report(y, base_pred, labels=labels, output_dict=True, zero_division=0)
        adjusted_report = classification_report(y, adjusted_pred, labels=labels, output_dict=True, zero_division=0)
        for label in labels:
            class_rows.append(
                {
                    "seed": seed,
                    "model": label,
                    "base_recall": base_report[label]["recall"],
                    "residual_recall": adjusted_report[label]["recall"],
                    "base_f1": base_report[label]["f1-score"],
                    "residual_f1": adjusted_report[label]["f1-score"],
                }
            )
        oof_rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "fold": fold_ids,
                    "id": frame["id"].astype(str),
                    "prompt_id": groups,
                    "y_true": y,
                    "base_pred": base_pred,
                    "residual_pred": adjusted_pred,
                }
            )
        )
        runs[str(seed)] = {
            "fold_metrics": fold_metrics,
            "base_svc_oof": score(y, base_pred, labels),
            "svc_plus_residual_oof": score(y, adjusted_pred, labels),
            "changed_rows": int(np.sum(base_pred != adjusted_pred)),
            "changed_fraction": float(np.mean(base_pred != adjusted_pred)),
            "max_family_logmass_abs_error": max_family_mass_error,
        }

    oof = pd.concat(oof_rows, ignore_index=True)
    oof.to_csv(OUT_PRED, index=False)
    pd.DataFrame(class_rows).to_csv(OUT_CLASSES, index=False)
    split_table = pd.DataFrame(
        [
            {
                "protocol": "stratified_prompt_group_5fold",
                "seed": seed,
                "base_accuracy": r["base_svc_oof"]["accuracy"],
                "base_macro_f1": r["base_svc_oof"]["macro_f1"],
                "residual_accuracy": r["svc_plus_residual_oof"]["accuracy"],
                "residual_macro_f1": r["svc_plus_residual_oof"]["macro_f1"],
                "changed_fraction": r["changed_fraction"],
                "max_family_logmass_abs_error": r["max_family_logmass_abs_error"],
            }
            for seed, r in runs.items()
        ]
    )
    summary = {}
    for metric in ["base_accuracy", "base_macro_f1", "residual_accuracy", "residual_macro_f1", "changed_fraction", "max_family_logmass_abs_error"]:
        values = split_table[metric].to_numpy(dtype=float)
        summary[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}

    nb = json.loads(NOTEBOOK.read_text())
    source_cell = "".join(nb["cells"][7]["source"])
    source_cell = source_cell.split("\n", 1)[1] if source_cell.startswith("%%writefile") else source_cell
    metrics = {
        "experiment": "N03 original 52-feature family Residual applied to exact FAST_COMMIT SVC logits; prompt-group OOF",
        "data": {
            "rows": len(frame),
            "classes": len(labels),
            "prompt_ids": int(pd.Series(groups).nunique()),
            "train_csv_sha256": sha256(DATA),
            "notebook_sha256": sha256(NOTEBOOK),
            "residual_source_sha256": sha256(RESIDUAL_SRC),
            "n03_residual_cell_sha256_without_writefile_header": hashlib.sha256(source_cell.encode()).hexdigest(),
        },
        "method": {
            "split": "StratifiedGroupKFold(n_splits=5, shuffle=True) by prompt_id",
            "repeat_seeds": SEEDS,
            "base": "N03 exact FAST_COMMIT char TF-IDF + LinearSVC(C=1, random_state=113); decision scores converted to row log-softmax",
            "residual": "original pngy_residual.Residual; C=0.03, class_weight=balanced, random_state=166, strength=0.10",
            "family_mass": "verified on each held-out row by comparing per-family logsumexp before/after",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "runs": runs,
        "summary": summary,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "artifacts": {
            "oof_predictions": {"path": OUT_PRED.name, "sha256": sha256(OUT_PRED)},
            "class_metrics": {"path": OUT_CLASSES.name, "sha256": sha256(OUT_CLASSES)},
        },
        "scope_note": "This measures the N03 family Residual on a weak CPU SVC base, not the real N03 S10/full reader logits. It is an isolated component ablation, not a full reproduction or Kaggle score.",
    }
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("runtime_seconds=", metrics["runtime_seconds"])


if __name__ == "__main__":
    main()
