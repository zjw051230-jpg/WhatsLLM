"""Audit train-to-pool answer-text similarity using the later author notebook's method.

This is a leakage-risk diagnostic, not a prompt-overlap or score calculation.
It does not change official data or the original N09 notebook.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

train = pd.read_csv(DATA / "official/train.csv")
pool = pd.read_parquet(DATA / "dahal/pool_v1.parquet")
train_text = train["text"].fillna("").astype(str).tolist()
pool_text = pool["text"].fillna("").astype(str).tolist()

vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
matrix = vectorizer.fit_transform(train_text + pool_text).tocsr()
train_matrix = matrix[:len(train_text)]
pool_matrix = matrix[len(train_text):]


def max_cross_similarity(left, right, chunk_size):
    result = np.zeros(left.shape[0], dtype=np.float32)
    for start in range(0, left.shape[0], chunk_size):
        similarity = (left[start:start + chunk_size] @ right.T).tocsr()
        result[start:start + similarity.shape[0]] = np.asarray(
            similarity.max(axis=1).toarray()
        ).ravel()
    return result


train_max = max_cross_similarity(train_matrix, pool_matrix, 128)
pool_max = max_cross_similarity(pool_matrix, train_matrix, 256)
thresholds = [0.3, 0.5, 0.7, 0.9, 0.99]
summary = {
    "method": "TfidfVectorizer(stop_words=english, sublinear_tf=True), exact cosine via L2-normalized sparse dot products",
    "train_rows": len(train_text),
    "pool_rows": len(pool_text),
    "vocab_size": len(vectorizer.vocabulary_),
    "train_max_sim_quantiles": {
        str(q): float(np.quantile(train_max, q)) for q in [0, 0.5, 0.9, 0.95, 0.99, 1]
    },
    "pool_max_sim_quantiles": {
        str(q): float(np.quantile(pool_max, q)) for q in [0, 0.5, 0.9, 0.95, 0.99, 1]
    },
    "train_rows_with_max_similarity_ge_threshold": {
        str(t): int((train_max >= t).sum()) for t in thresholds
    },
    "pool_rows_with_max_similarity_ge_threshold": {
        str(t): int((pool_max >= t).sum()) for t in thresholds
    },
    "pool_fraction_at_0_3": float((pool_max >= 0.3).mean()),
    "limitations": "Answer-text similarity is only a proxy; it does not prove same prompt or label leakage.",
}
(OUT / "pool_v1_similarity_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
np.savez_compressed(OUT / "pool_v1_similarity_scores.npz", train_max=train_max, pool_max=pool_max)
print(json.dumps(summary, indent=2))
