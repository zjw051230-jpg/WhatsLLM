"""N09 SVC OOF sensitivity to excluding pool answers similar to official train text.

This does not use validation labels to filter. It applies the later author's
cosine >= 0.3 text-only filter to the complete visible official train set, then
reruns the same prompt-grouped five-fold SVC evaluation.
"""

import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.svm import LinearSVC


HERE = Path(__file__).resolve().parent
DATA = Path(__file__).resolve().parents[4] / "data"
OUT = HERE / "outputs"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "claude-fable-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FUNCTION_WORDS = set("a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little".split())
VIEWS = [("char", 3, 5, 250000, 1.0), ("word", 1, 3, 180000, 0.7),
         ("shape", 2, 6, 60000, 0.5), ("function", 1, 3, 50000, 0.5)]


def shape_text(text):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_text(text):
    return " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
                    for w in re.findall(r"\w+|[^\w\s]", text))


train = pd.read_csv(DATA / "official/train.csv")
pool = pd.read_parquet(DATA / "dahal/pool_v1.parquet")
similarity = np.load(OUT / "pool_v1_similarity_scores.npz")
pool_max = similarity["pool_max"]
assert len(pool_max) == len(pool)
keep_pool = pool_max < 0.3
pool = pool.loc[keep_pool].reset_index(drop=True)
y = train.model.map({label: i for i, label in enumerate(LABELS)}).to_numpy()
pool_y = pool.model.map({label: i for i, label in enumerate(LABELS)}).to_numpy()
assert not pd.isna(y).any() and not pd.isna(pool_y).any()

prompts = np.array(sorted(train.prompt_id.unique()))
rng = np.random.RandomState(0)
rng.shuffle(prompts)
fold_ids = train.prompt_id.map({prompt: i % 5 for i, prompt in enumerate(prompts)}).to_numpy()
pred = np.full(len(train), -1, dtype=np.int64)
fold_rows = []
t0 = time.time()
partial_path = OUT / "svc_oof_pool_filter_sensitivity_partial.npz"
signature = hashlib.sha256(pool_max.tobytes() + b"threshold=0.3;fold_seed=0").hexdigest()
if partial_path.exists():
    checkpoint = np.load(partial_path, allow_pickle=False)
    if str(checkpoint["signature"]) == signature:
        pred = checkpoint["pred"]
        fold_rows = json.loads(str(checkpoint["fold_rows"]))
        print(f"resuming completed folds={sorted(row['fold'] for row in fold_rows)}", flush=True)
    else:
        partial_path.unlink()

for fold in range(5):
    if any(row["fold"] == fold for row in fold_rows):
        continue
    valid_idx = np.flatnonzero(fold_ids == fold)
    fit_idx = np.flatnonzero(fold_ids != fold)
    fit_texts = train.text.iloc[fit_idx].fillna("").astype(str).tolist() + pool.text.fillna("").astype(str).tolist()
    fit_y = np.r_[y[fit_idx], pool_y]
    valid_texts = train.text.iloc[valid_idx].fillna("").astype(str).tolist()
    A, B = [], []
    for view, lo, hi, max_features, weight in VIEWS:
        prep = shape_text if view == "shape" else function_text if view == "function" else (lambda s: s)
        analyzer = "char" if view == "shape" else "word" if view == "function" else view
        opts = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True,
                    min_df=2, max_features=max_features, dtype=np.float32)
        if analyzer == "word":
            opts["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
        vectorizer = TfidfVectorizer(**opts)
        A.append(vectorizer.fit_transform([prep(t) for t in fit_texts]) * weight)
        B.append(vectorizer.transform([prep(t) for t in valid_texts]) * weight)
    clf = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight="balanced")
    clf.fit(hstack(A, format="csr"), fit_y)
    prediction = clf.predict(hstack(B, format="csr"))
    pred[valid_idx] = prediction
    row = {
        "fold": fold,
        "n_train": len(fit_idx),
        "n_valid": len(valid_idx),
        "accuracy": float(accuracy_score(y[valid_idx], prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y[valid_idx], prediction)),
    }
    fold_rows.append(row)
    np.savez_compressed(partial_path, signature=signature, pred=pred,
                        fold_rows=json.dumps(fold_rows))
    print(json.dumps(row), flush=True)
    del A, B, clf
    gc.collect()

assert (pred >= 0).all()
summary = {
    "method": "N09 SVC prompt-grouped five-fold OOF after excluding pool rows whose max cosine to any official train text is >= 0.3",
    "filter_uses_labels": False,
    "similarity_method": "TfidfVectorizer(stop_words=english, sublinear_tf=True) on official train plus pool answer text",
    "fold_seed": 0,
    "threshold": 0.3,
    "removed_pool_rows": int((~keep_pool).sum()),
    "retained_pool_rows": int(keep_pool.sum()),
    "folds": fold_rows,
    "overall_accuracy": float(accuracy_score(y, pred)),
    "overall_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    "macro_f1": float(f1_score(y, pred, average="macro")),
    "n_rows": int(len(train)),
    "n_unique_prompts": int(len(prompts)),
    "elapsed_seconds": round(time.time() - t0, 3),
    "limitations": "A sensitivity run for text-only pool filtering, not a reproduction of N09's submitted CV or a score for the full ensemble.",
}
baseline = json.loads((OUT / "svc_oof_summary.json").read_text())
baseline_predictions = pd.read_csv(OUT / "svc_oof_predictions.csv")
baseline_macro_f1 = float(f1_score(
    baseline_predictions["true_model"], baseline_predictions["pred_model"], average="macro"
))
summary["baseline_unfiltered"] = {
    "accuracy": baseline["overall_accuracy"],
    "balanced_accuracy": baseline["overall_balanced_accuracy"],
    "macro_f1": baseline_macro_f1,
}
baseline_metrics = {
    "overall_accuracy": baseline["overall_accuracy"],
    "overall_balanced_accuracy": baseline["overall_balanced_accuracy"],
    "macro_f1": baseline_macro_f1,
}
summary["delta_filtered_minus_unfiltered"] = {
    key: summary[name] - baseline_metrics[base_name]
    for key, name, base_name in [
        ("accuracy", "overall_accuracy", "overall_accuracy"),
        ("balanced_accuracy", "overall_balanced_accuracy", "overall_balanced_accuracy"),
        ("macro_f1", "macro_f1", "macro_f1"),
    ]
}
(OUT / "svc_oof_pool_filter_sensitivity.json").write_text(json.dumps(summary, indent=2) + "\n")
pd.DataFrame({"row_index": np.arange(len(train)), "id": train.id.astype(str), "prompt_id": train.prompt_id,
              "true_model": train.model, "pred_model": np.array(LABELS)[pred], "fold": fold_ids}).to_csv(
                  OUT / "svc_oof_pool_filter_sensitivity.csv", index=False)
print(json.dumps(summary, indent=2), flush=True)
