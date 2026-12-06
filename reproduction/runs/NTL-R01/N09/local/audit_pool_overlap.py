"""Audit exact answer-text overlap between N09's official train set and public pool."""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4] / "data"
HERE = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / "official/train.csv")
pool = pd.read_parquet(ROOT / "dahal/pool_v1.parquet")


def normalize(text: object) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


train_text = train["text"].astype(str)
pool_text = pool["text"].astype(str)
train_exact, pool_exact = set(train_text), set(pool_text)
train_normalized = set(train_text.map(normalize))
pool_normalized = set(pool_text.map(normalize))
train_prompts = set(train["prompt_id"].astype(str))
pool_prompts = set(pool["prompt_id"].astype(str))

result = {
    "train_rows": int(len(train)),
    "train_prompts": int(train["prompt_id"].nunique()),
    "pool_rows": int(len(pool)),
    "pool_prompts": int(pool["prompt_id"].nunique()),
    "shared_exact_answer_text_values": len(train_exact & pool_exact),
    "shared_whitespace_casefold_answer_text_values": len(train_normalized & pool_normalized),
    "official_train_rows_exactly_present_in_pool": int(train_text.isin(pool_exact).sum()),
    "official_train_rows_normalized_present_in_pool": int(train_text.map(normalize).isin(pool_normalized).sum()),
    "shared_prompt_id_values": len(train_prompts & pool_prompts),
    "train_duplicate_answer_text_rows": int(train_text.duplicated().sum()),
    "pool_duplicate_answer_text_rows": int(pool_text.duplicated().sum()),
    "interpretation": (
        "No exact or whitespace/casefold-normalized answer text overlap was found. Prompt IDs use disjoint formats "
        "(official p###, pool xp...); zero ID intersection therefore does not establish that semantic prompts are disjoint."
    ),
}
out = HERE / "outputs/pool_overlap_audit.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
print("wrote", out)
