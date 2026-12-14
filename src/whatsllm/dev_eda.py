"""Descriptive Dev-only EDA. No Lockbox observations enter these summaries."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .lockbox import DEFAULT_ACCESS_LOG, load_dev_only
from .schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from .split import PROJECT_ROOT


OFFICIAL_TRAIN = PROJECT_ROOT / "reproduction/data/official/train.csv"
SPLIT_CSV = PROJECT_ROOT / "research/NTL-R03/artifacts/split_assignments.csv"
ARTIFACT_DIR = PROJECT_ROOT / "research/NTL-R03/artifacts"
TOKEN_RE = re.compile(r"(?u)\b[\w’'-]+\b")
SENTENCE_END_RE = re.compile(r"[.!?]+(?:[\"'’”)]*)")
FUNCTION_WORDS = (
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "being", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "each", "for", "from",
    "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "just", "may", "more", "most", "my", "no",
    "not", "of", "on", "one", "or", "our", "out", "said", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "will",
    "with", "would", "you", "your",
)
PUNCTUATION = {
    "curly_quotes": ("‘", "’", "“", "”"),
    "straight_quotes": ('"', "'"),
    "em_dash": "—",
    "spaced_em_dash": " — ",
    "en_dash": "–",
    "semicolons": ";",
    "colons": ":",
    "newlines": "\n",
    "exclamation_marks": "!",
    "question_marks": "?",
}


def _punctuation_occurrences(text: str, pattern: str | tuple[str, ...]) -> int:
    if isinstance(pattern, tuple):
        return sum(text.count(character) for character in pattern)
    return text.count(pattern)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def _sentence_count(text: str) -> int:
    tokens = SENTENCE_END_RE.findall(text)
    if not text.strip():
        return 0
    if not tokens:
        return 1
    return max(1, len(tokens))


def _distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"min": None, "p10": None, "median": None, "mean": None, "p90": None, "max": None}
    percentiles = np.percentile(array, [10, 50, 90])
    return {
        "min": float(np.min(array)),
        "p10": float(percentiles[0]),
        "median": float(percentiles[1]),
        "mean": float(np.mean(array)),
        "p90": float(percentiles[2]),
        "max": float(np.max(array)),
    }


def _char_category(text: str, *, opening: bool) -> str:
    value = text[0 if opening else -1] if text else ""
    if not value:
        return "empty"
    if value.isspace():
        return "whitespace"
    if value.isalnum():
        return "alphanumeric"
    if value in "‘’“\"'`":
        return "quote"
    if value in "([{<":
        return "opening_bracket"
    if value in ")]}>":
        return "closing_bracket"
    if value in ".,;:!?—–-":
        return "punctuation"
    return "other_symbol"


def _row_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for text in frame["text"]:
        tokens = _tokens(text)
        token_counts = Counter(tokens)
        sentence_count = _sentence_count(text)
        chars = max(1, len(text))
        punctuation_count = sum(
            text.count(character) for character in "‘’“”\"'—–;:!?\n"
        )
        records.append(
            {
                "words": len(text.split()),
                "chars": len(text),
                "sentences": sentence_count,
                "sentence_length": len(tokens) / sentence_count if sentence_count else 0.0,
                "ttr": len(token_counts) / len(tokens) if tokens else 0.0,
                "hapax_ratio": sum(count == 1 for count in token_counts.values()) / len(token_counts)
                if token_counts
                else 0.0,
                "punctuation_density": punctuation_count / chars,
                "tokens": tokens,
                "opening_category": _char_category(text, opening=True),
                "closing_category": _char_category(text, opening=False),
                "first_word": tokens[0] if tokens else "<empty>",
            }
        )
    return pd.DataFrame(records, index=frame.index)


def _stylometric_summary(frame: pd.DataFrame, row_metrics: pd.DataFrame) -> dict[str, Any]:
    total_tokens = sum(len(tokens) for tokens in row_metrics["tokens"])
    function_counts = Counter(
        token
        for tokens in row_metrics["tokens"]
        for token in tokens
        if token in FUNCTION_WORDS
    )
    total_chars = max(1, int(row_metrics["chars"].sum()))
    rates = {}
    for name, needle in PUNCTUATION.items():
        occurrences = sum(
            _punctuation_occurrences(text, needle) for text in frame["text"]
        )
        rows_with_any = sum(
            _punctuation_occurrences(text, needle) > 0 for text in frame["text"]
        )
        rates[name] = {
            "occurrences_per_1000_chars": float(occurrences / total_chars * 1000),
            "row_share_with_any": float(rows_with_any / len(frame)) if len(frame) else 0.0,
        }
    return {
        "punctuation_rates": rates,
        "lexical_diversity": {
            "type_token_ratio": float(row_metrics["ttr"].mean()),
            "hapax_ratio": float(row_metrics["hapax_ratio"].mean()),
            "definition": "Per-row unique-token/token and singleton-type/unique-type ratios, averaged over rows.",
        },
        "top_function_word_rates": [
            {
                "word": word,
                "tokens_per_1000_tokens": float(count / max(1, total_tokens) * 1000),
                "token_count": int(count),
            }
            for word, count in function_counts.most_common(20)
        ],
        "opening_punctuation_categories": {
            str(key): int(value)
            for key, value in row_metrics["opening_category"].value_counts().sort_index().items()
        },
        "closing_punctuation_categories": {
            str(key): int(value)
            for key, value in row_metrics["closing_category"].value_counts().sort_index().items()
        },
        "top_first_words": [
            {"word": str(word), "count": int(count)}
            for word, count in row_metrics["first_word"].value_counts().head(20).items()
        ],
    }


def _variance_decomposition(frame: pd.DataFrame, row_metrics: pd.DataFrame) -> dict[str, Any]:
    metric_names = ("words", "sentence_length", "ttr", "punctuation_density")
    joined = frame[["prompt_id", "model"]].copy().join(row_metrics[list(metric_names)])
    result: dict[str, Any] = {}
    for metric in metric_names:
        prompt_std = joined.groupby("prompt_id", sort=True)[metric].std(ddof=1).dropna()
        model_std = joined.groupby("model", sort=True)[metric].std(ddof=1).dropna()
        result[metric] = {
            "within_prompt_across_models_std_mean": float(prompt_std.mean()) if len(prompt_std) else None,
            "within_prompt_across_models_std_median": float(prompt_std.median()) if len(prompt_std) else None,
            "n_prompt_groups": int(len(prompt_std)),
            "within_model_across_prompts_std_mean": float(model_std.mean()) if len(model_std) else None,
            "within_model_across_prompts_std_median": float(model_std.median()) if len(model_std) else None,
            "n_model_groups": int(len(model_std)),
        }
    return result


def run_dev_eda(
    train_csv: str | Path = OFFICIAL_TRAIN,
    split_csv: str | Path = SPLIT_CSV,
    *,
    split_manifest_path: str | Path | None = None,
    artifact_dir: str | Path = ARTIFACT_DIR,
    access_log_path: str | Path = DEFAULT_ACCESS_LOG,
) -> dict[str, Any]:
    """Load via the Dev-only gate and write concise, non-sensitive summaries."""

    dev = load_dev_only(
        train_csv,
        split_csv,
        split_manifest_path=split_manifest_path,
        access_log_path=access_log_path,
    )
    row_metrics = _row_metrics(dev)
    metric_columns = ("words", "chars", "sentences")
    distributions = {
        metric: _distribution(row_metrics[metric].tolist()) for metric in metric_columns
    }
    class_rows = []
    for label in CANONICAL_LABELS:
        positions = dev["model"] == label
        subset = row_metrics.loc[positions]
        record: dict[str, Any] = {
            "model": label,
            "family": LABEL_TO_FAMILY[label],
            "row_count": int(positions.sum()),
        }
        for metric in ("words", "chars", "sentences"):
            for stat, value in _distribution(subset[metric].tolist()).items():
                record[f"{metric}_{stat}"] = value
        record["mean_ttr"] = float(subset["ttr"].mean()) if len(subset) else None
        record["mean_hapax_ratio"] = float(subset["hapax_ratio"].mean()) if len(subset) else None
        class_rows.append(record)

    family_counts = (
        dev["model"].map(LABEL_TO_FAMILY).value_counts().sort_index().to_dict()
    )
    summary = {
        "scope": "Dev partition only; Lockbox rows and labels are not summarized.",
        "dev_rows": int(len(dev)),
        "dev_prompts": int(dev["prompt_id"].nunique()),
        "canonical_class_count": int(dev["model"].nunique()),
        "per_class_row_counts": {
            label: int((dev["model"] == label).sum()) for label in CANONICAL_LABELS
        },
        "per_family_row_counts": {str(key): int(value) for key, value in family_counts.items()},
        "text_distributions": distributions,
        "stylometric_rates": _stylometric_summary(dev, row_metrics),
        "variance_decomposition": _variance_decomposition(dev, row_metrics),
        "variance_note": (
            "These are descriptive within-sample spreads. They do not identify causes; "
            "correlation is not causation."
        ),
    }
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dev_eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(class_rows).to_csv(
        out_dir / "dev_eda_per_class.csv", index=False, lineterminator="\n"
    )
    return summary
