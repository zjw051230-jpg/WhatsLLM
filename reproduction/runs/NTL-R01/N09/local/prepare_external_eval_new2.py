"""Prepare the answer-overlap-clean new2 split for a style-risk sensitivity run."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "reproduction" / "data" / "official" / "train.csv").is_file())
SOURCE = ROOT / "downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv"
TRAIN = ROOT / "reproduction/data/official/train.csv"
POOL = ROOT / "reproduction/data/dahal/pool_v1.parquet"
OUT = HERE / "external-eval-new2-style-risk"
INPUT = OUT / "input"
TRUTH = OUT / "truth"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).casefold().strip())


source = pd.read_csv(SOURCE)
data = source.loc[source["split"].eq("new2"), ["id", "prompt_id", "model", "text"]].copy()
data["_normalized"] = data["text"].fillna("").map(normalize)
official = pd.read_csv(TRAIN)["text"].fillna("").map(normalize)
pool = pd.read_parquet(POOL)["text"].fillna("").map(normalize)
known_answers = set(official) | set(pool)
data["_answer_overlap"] = data["_normalized"].isin(known_answers)
excluded_prompts = sorted(data.loc[data["_answer_overlap"], "prompt_id"].unique().tolist())
clean = data.loc[~data["prompt_id"].isin(excluded_prompts)].copy()

assert len(data) == 144 and data["prompt_id"].nunique() == 8
assert data["_answer_overlap"].sum() == 0 and not excluded_prompts
assert len(clean) == 144 and clean["prompt_id"].nunique() == 8
assert clean.groupby("prompt_id")["model"].nunique().eq(18).all()
assert clean["id"].is_unique and clean["text"].notna().all()

INPUT.mkdir(parents=True, exist_ok=True)
TRUTH.mkdir(parents=True, exist_ok=True)
test = clean[["id", "text"]].copy()
truth = clean[["id", "prompt_id", "model"]].copy()
test.to_csv(INPUT / "test.csv", index=False)
truth.to_csv(TRUTH / "labels.csv", index=False)

manifest = {
    "dataset": "RohanExploit ref_dataset/passages_clean.csv, split=new2",
    "scope": "High-style-risk sensitivity evaluation only; keep separate from the clean-new main check.",
    "source_sha256": sha256(SOURCE),
    "official_train_sha256": sha256(TRAIN),
    "n09_pool_sha256": sha256(POOL),
    "source_rows": int(len(data)),
    "source_prompt_groups": int(data["prompt_id"].nunique()),
    "normalized_answer_overlaps_with_official_train_or_n09_pool": int(data["_answer_overlap"].sum()),
    "excluded_prompt_ids": excluded_prompts,
    "rows": int(len(test)),
    "prompt_groups": int(truth["prompt_id"].nunique()),
    "labels": sorted(truth["model"].unique().tolist()),
    "per_class_rows": {str(k): int(v) for k, v in truth["model"].value_counts().sort_index().items()},
    "test_input_columns": test.columns.tolist(),
    "truth_columns": truth.columns.tolist(),
    "test_input_sha256": sha256(INPUT / "test.csv"),
    "truth_sha256": sha256(TRUTH / "labels.csv"),
    "prompt_style_caveat": "The source audit reports a Claude-generated reconstructed-prompt style; do not interpret as competition-distribution performance.",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in manifest.items() if k not in ("labels", "per_class_rows")}, indent=2, ensure_ascii=False))
