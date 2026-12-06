#!/usr/bin/env python3
"""Evaluate N01's exact FAST_COMMIT character-SVC recipe with prompt-group OOF."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
TRAIN = ROOT / "reproduction/data/official/train.csv"
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N01/source/latest/0-730-qwen3-8-27b-pb115-54-feature-glm-vote.ipynb"
OUT_JSON = HERE / "char_svc_group_cv.json"
OUT_NPZ = HERE / "char_svc_group_cv_oof.npz"
EXPECTED_NOTEBOOK_SHA256 = "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
SEEDS = (42, 123, 2026, 31415, 27182)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy18": float(accuracy_score(y, pred)),
        "balanced_accuracy18": float(balanced_accuracy_score(y, pred)),
        "macro_f1_18": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def main() -> None:
    started = time.perf_counter()
    notebook_hash = sha256(NOTEBOOK)
    assert notebook_hash == EXPECTED_NOTEBOOK_SHA256
    notebook = json.loads(NOTEBOOK.read_text())
    source = "".join(notebook["cells"][34]["source"])
    assert "TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=24000,sublinear_tf=True)" in source
    assert "LinearSVC(C=1,random_state=113)" in source

    train = pd.read_csv(TRAIN, dtype={"id": str})
    texts = train["text"].fillna("").astype(str).to_numpy()
    labels = np.asarray(sorted(train["model"].astype(str).unique()), dtype="U64")
    label_to_id = {label: i for i, label in enumerate(labels)}
    y = train["model"].astype(str).map(label_to_id).to_numpy(dtype=np.int64)
    groups = train["prompt_id"].to_numpy()
    ids = train["id"].astype(str).to_numpy(dtype="U32")

    predictions = np.full((len(SEEDS), len(y)), "", dtype="U64")
    fold_ids_all = np.full((len(SEEDS), len(y)), -1, dtype=np.int8)
    per_seed = []
    for seed_i, seed in enumerate(SEEDS):
        fold_scores = []
        max_overlap = 0
        for fold, (train_idx, valid_idx) in enumerate(
            GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(texts, y, groups)
        ):
            overlap = len(set(groups[train_idx]).intersection(set(groups[valid_idx])))
            max_overlap = max(max_overlap, overlap)
            assert overlap == 0
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=24000,
                sublinear_tf=True,
            )
            x_train = vectorizer.fit_transform(texts[train_idx])
            x_valid = vectorizer.transform(texts[valid_idx])
            classifier = LinearSVC(C=1, random_state=113).fit(x_train, train["model"].astype(str).to_numpy()[train_idx])
            valid_pred = classifier.predict(x_valid).astype("U64")
            predictions[seed_i, valid_idx] = valid_pred
            fold_ids_all[seed_i, valid_idx] = fold
            fold_scores.append(
                {
                    "fold": fold,
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    "valid_prompt_groups": int(pd.Series(groups[valid_idx]).nunique()),
                    **score(train["model"].astype(str).to_numpy()[valid_idx], valid_pred),
                }
            )
        assert np.all(fold_ids_all[seed_i] >= 0)
        assert np.all(predictions[seed_i] != "")
        seed_metrics = score(train["model"].astype(str).to_numpy(), predictions[seed_i])
        per_seed.append(
            {
                "seed": seed,
                "max_prompt_group_overlap": max_overlap,
                "metrics": seed_metrics,
                "fold_metrics": fold_scores,
            }
        )
        print(json.dumps({"seed": seed, "metrics": seed_metrics}, ensure_ascii=False), flush=True)

    np.savez_compressed(
        OUT_NPZ,
        ids=ids,
        labels=labels,
        y=y,
        groups=np.asarray([str(group) for group in groups], dtype="U"),
        predictions=predictions,
        fold_ids=fold_ids_all,
    )
    metric_names = list(per_seed[0]["metrics"])
    summary = {
        name: {
            "mean": float(np.mean([row["metrics"][name] for row in per_seed])),
            "min_seed": float(np.min([row["metrics"][name] for row in per_seed])),
            "max_seed": float(np.max([row["metrics"][name] for row in per_seed])),
        }
        for name in metric_names
    }
    result = {
        "experiment": "N01 exact FAST_COMMIT character TF-IDF + LinearSVC recipe, prompt-group OOF",
        "scope": (
            "The vectorizer and classifier settings match source cell 34, but evaluation replaces its full-train fit "
            "with fold-local prompt-group fits. This is a local baseline only, not N01's S10/GLM full system or a Kaggle score."
        ),
        "source": {
            "notebook_sha256": notebook_hash,
            "source_cell": 34,
            "source_cell_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "train_csv_sha256": sha256(TRAIN),
        },
        "environment": {"python": __import__("platform").python_version(), "scikit_learn": sklearn.__version__},
        "data": {"rows": int(len(y)), "prompt_groups": int(pd.Series(groups).nunique()), "classes": int(len(labels))},
        "validation": {
            "split": "5-fold shuffled GroupKFold by prompt_id; vectorizer fit independently inside each training fold",
            "seeds": list(SEEDS),
            "fold_count": 5,
            "max_prompt_overlap": 0,
        },
        "model": {
            "vectorizer": {
                "analyzer": "char",
                "ngram_range": [3, 5],
                "min_df": 2,
                "max_features": 24000,
                "sublinear_tf": True,
            },
            "classifier": {"class": "LinearSVC", "C": 1, "random_state": 113},
        },
        "summary": summary,
        "per_seed": per_seed,
        "outputs": {
            "oof_npz": str(OUT_NPZ.relative_to(ROOT)),
            "oof_sha256": sha256(OUT_NPZ),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"summary": summary, "elapsed_seconds": result["outputs"]["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
