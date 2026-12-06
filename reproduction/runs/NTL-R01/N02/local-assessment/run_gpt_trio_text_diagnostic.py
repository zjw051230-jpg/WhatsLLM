"""Lightweight text-feature diagnostic for N02's QwenTrio data path.

The notebook's specialist uses hidden states from its Qwen3-8B reader. This
script preserves the original data selection and QwenTrio scoring transform,
but substitutes character TF-IDF features to measure whether the data wiring
and prompt-centred classifier behave sensibly on the locked pilot panel.
It is explicitly not a reproduction of the original Qwen3 feature model.
"""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DATA = REPO / "reproduction" / "data" / "n02-fast-smoke"
OFFICIAL = REPO / "reproduction" / "data" / "official"
SOURCE = REPO / "reproduction" / "runs" / "NTL-R01" / "source" / "N02" / "latest" / "0-730-residual-sibling-gating-pb115-hybrid.ipynb"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    spec = importlib.util.spec_from_file_location("n02_gpt_trio", HERE / "gpt_trio.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    local_roots = {
        "sambitpadhan/ntl-original-matched-regime-pilot": DATA / "ntl-original-matched-regime-pilot",
        "kilupy/ntl-18-model-corpus": DATA / "ntl-18-model-corpus",
    }
    module.dataset_root = lambda ref: local_roots[ref]
    trio = module.QwenTrio

    train = pd.read_csv(OFFICIAL / "train.csv", dtype={"id": str})
    panel = trio.panel()
    corpus = trio.corpus(train, panel)
    labels = list(trio.names)

    texts = corpus.loc[:, labels].to_numpy().ravel().astype(str)
    y = np.tile(np.arange(3), len(corpus))
    groups = np.repeat(corpus.index.to_numpy(), 3)
    panel_y = panel.model.map({name: i for i, name in enumerate(labels)}).to_numpy()

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    raw_fold, centered_fold = [], []
    for fold, (tr, va) in enumerate(cv.split(texts, y, groups), start=1):
        vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2,
            max_features=30000, sublinear_tf=True, dtype=np.float32,
        )
        Xtr = vectorizer.fit_transform(texts[tr])
        Xva = vectorizer.transform(texts[va])

        raw = LogisticRegression(C=8, max_iter=500)
        raw.fit(Xtr, y[tr])
        raw_pred = raw.predict(Xva)
        raw_fold.append({
            "fold": fold,
            "accuracy": float(accuracy_score(y[va], raw_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y[va], raw_pred)),
            "rows": int(len(va)),
        })

        prompt_order = pd.Index(corpus.index)
        train_prompt_ids = groups[tr]
        # Grouped splits contain complete prompts; retain their three rows in
        # the same model order expected by QwenTrio.scores.
        train_prompt_ids_ordered = prompt_order[np.isin(prompt_order, np.unique(train_prompt_ids))]
        train_row_order = np.concatenate([
            np.flatnonzero(np.isin(groups[tr], [prompt_id])) for prompt_id in train_prompt_ids_ordered
        ])
        tr_ordered = tr[train_row_order]
        Xtr_ordered = Xtr[train_row_order].toarray()
        Xva_dense = Xva.toarray()
        qwen_style_scores = trio.scores(Xtr_ordered, Xva_dense)
        centered_pred = qwen_style_scores.argmax(axis=1)
        centered_fold.append({
            "fold": fold,
            "accuracy": float(accuracy_score(y[va], centered_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y[va], centered_pred)),
            "rows": int(len(va)),
        })

    # Fit the exact source scoring transform on all 300 paired training prompts
    # and evaluate the 54-row locked panel. Only the feature extractor differs
    # from the Notebook's Qwen3 hidden-state representation.
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=2,
        max_features=30000, sublinear_tf=True, dtype=np.float32,
    )
    X = vectorizer.fit_transform(texts)
    Q = vectorizer.transform(panel.text.fillna("").astype(str)).toarray()
    specialist_scores = trio.scores(X.toarray(), Q)
    specialist_pred = specialist_scores.argmax(axis=1)
    panel_result = {
        "rows": int(len(panel)),
        "accuracy": float(accuracy_score(panel_y, specialist_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(panel_y, specialist_pred)),
        "per_class_accuracy": {
            name: float(accuracy_score(panel_y[panel_y == i], specialist_pred[panel_y == i]))
            for i, name in enumerate(labels)
        },
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(panel_y, specialist_pred, labels=[0, 1, 2]).tolist(),
        "by_prompt": {},
    }
    panel_result["by_prompt"] = {
        str(prompt): {
            "rows": int(mask.sum()),
            "accuracy": float(accuracy_score(panel_y[mask], specialist_pred[mask])),
        }
        for prompt in panel.prompt_id.unique()
        for mask in [panel.prompt_id.to_numpy() == prompt]
    }

    raw_mean = lambda key: float(np.mean([x[key] for x in raw_fold]))
    centered_mean = lambda key: float(np.mean([x[key] for x in centered_fold]))
    pilot_csv = DATA / "ntl-original-matched-regime-pilot" / "passages.csv"
    corpus_parquet = DATA / "ntl-18-model-corpus" / "ntl_18model_passages.parquet"
    output = {
        "target": "N02",
        "variant": "QwenTrio local text-feature diagnostic",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "original_notebook_sha256": digest(SOURCE),
        "gpt_trio_module_sha256": digest(HERE / "gpt_trio.py"),
        "inputs": {
            "official_train_rows": int(len(train)),
            "pilot_rows": int(len(pd.read_csv(pilot_csv))),
            "panel_rows": int(len(panel)),
            "panel_unique_texts": int(panel.text.nunique()),
            "panel_prompt_ids": int(panel.prompt_id.nunique()),
            "panel_count_per_prompt_per_model": 3,
            "corpus_prompts_before_exact_dedup": 300,
            "corpus_prompts_after_exact_dedup": int(len(corpus)),
            "corpus_rows": int(corpus.size),
            "corpus_parquet_sha256": digest(corpus_parquet),
            "pilot_csv_sha256": digest(pilot_csv),
        },
        "diagnostic": {
            "feature_representation": "character TF-IDF 3-5 grams, max_features=30000",
            "source_scoring_transform": "QwenTrio.scores (per-prompt centering for train; global train mean subtraction at query)",
            "grouped_cv": {
                "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
                "group": "prompt_id",
                "raw_tfidf_mean_accuracy": raw_mean("accuracy"),
                "raw_tfidf_mean_balanced_accuracy": raw_mean("balanced_accuracy"),
                "prompt_centered_mean_accuracy": centered_mean("accuracy"),
                "prompt_centered_mean_balanced_accuracy": centered_mean("balanced_accuracy"),
                "raw_tfidf_folds": raw_fold,
                "prompt_centered_folds": centered_fold,
            },
            "locked_panel": panel_result,
            "not_original_model": "The original QwenTrio uses hidden states from the Qwen3-8B q8v5 reader. TF-IDF results here only diagnose data and classifier plumbing; do not report them as N02 or Kaggle scores.",
        },
    }
    out = HERE / "gpt_trio_text_diagnostic.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print("manifest_sha256", digest(out))


if __name__ == "__main__":
    main()
