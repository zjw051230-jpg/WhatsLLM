"""Freeze the tiny, prompt-level-clean external N09 diagnostic set."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[6]
SOURCE = REPO / "downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv"
TRAIN = REPO / "reproduction/data/official/train.csv"
POOL = REPO / "reproduction/data/dahal/pool_v1.parquet"
HERE = Path(__file__).resolve().parent
INPUT = HERE / "input"
TRUTH = HERE / "truth"
LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "claude-fable-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(text: object) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


data = pd.read_csv(SOURCE)
train = pd.read_csv(TRAIN)
pool = pd.read_parquet(POOL)
assert set(data["split"]) >= {"new"}
assert set(data["model"].unique()) == set(LABELS)

official_text = set(train["text"].astype(str).map(norm))
pool_text = set(pool["text"].astype(str).map(norm))
blocked_text = official_text | pool_text
new = data.loc[data["split"] == "new"].copy()
new["_norm"] = new["text"].astype(str).map(norm)
overlap = new.groupby("prompt_id")["_norm"].apply(lambda s: bool(set(s) & blocked_text))
clean_prompts = sorted(overlap.index[~overlap].astype(str))
clean = new.loc[new["prompt_id"].astype(str).isin(clean_prompts)].copy()

group_sizes = clean.groupby("prompt_id")["model"].nunique()
assert len(clean_prompts) == 5, f"review changed clean prompt count: {len(clean_prompts)}"
assert len(clean) == 90, f"review changed row count: {len(clean)}"
assert (group_sizes == 18).all()
assert clean["id"].is_unique
assert set(clean["model"].unique()) == set(LABELS)

order = {label: i for i, label in enumerate(LABELS)}
clean["_model_order"] = clean["model"].map(order)
clean = clean.sort_values(["prompt_id", "_model_order"], kind="stable")
INPUT.mkdir(parents=True, exist_ok=True)
TRUTH.mkdir(parents=True, exist_ok=True)

test_path = INPUT / "test.csv"
truth_path = TRUTH / "labels.csv"
clean[["id", "text"]].to_csv(test_path, index=False)
clean[["id", "prompt_id", "model"]].to_csv(truth_path, index=False)

manifest = {
    "dataset": "RohanExploit repository ref_dataset/passages_clean.csv, split=new",
    "source_sha256": sha256(SOURCE),
    "official_train_sha256": sha256(TRAIN),
    "n09_pool_sha256": sha256(POOL),
    "source_rows_in_split": int(len(new)),
    "source_prompt_groups_in_split": int(new["prompt_id"].nunique()),
    "prompt_group_filter": "exclude an entire prompt if any normalized answer overlaps official train or N09 pool",
    "clean_prompt_ids": clean_prompts,
    "rows": int(len(clean)),
    "prompt_groups": int(clean["prompt_id"].nunique()),
    "labels": LABELS,
    "per_class_rows": clean["model"].value_counts().reindex(LABELS).astype(int).to_dict(),
    "test_input_columns": ["id", "text"],
    "truth_columns": ["id", "prompt_id", "model"],
    "test_input_sha256": sha256(test_path),
    "truth_sha256": sha256(truth_path),
    "scope": "Exploratory external check only: 5 prompts, 5 passages per class; not a stable competition score.",
}
(HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
