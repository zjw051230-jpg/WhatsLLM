"""Canonical data contracts for the Name That LLM validation base."""

from __future__ import annotations

from typing import Any

import pandas as pd


CANONICAL_LABELS = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
)

LABEL_TO_FAMILY = {
    "claude-fable-5": "anthropic",
    "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic",
    "claude-opus-5": "anthropic",
    "claude-sonnet-5": "anthropic",
    "gemini-3.1-pro-preview": "google",
    "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google",
    "gemini-3.8-flash": "google",
    "glm-5.3": "zai",
    "glm-5.3-flash": "zai",
    "gpt-5.5": "openai",
    "gpt-5.6-luna": "openai",
    "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai",
    "gpt-6-astra": "openai",
    "kimi-k3": "moonshot",
    "qwen3.8-max": "qwen",
}

EXPECTED_OFFICIAL_ROWS = 2699
EXPECTED_OFFICIAL_PROMPTS = 150
OFFICIAL_COLUMNS = ("id", "prompt_id", "text", "model")


class DataContractError(ValueError):
    """Raised when data do not meet the declared input contract."""


class LockboxAccessError(PermissionError):
    """Raised when an operation would expose prospective lockbox data."""


class EvaluationContractError(ValueError):
    """Raised when predictions cannot be evaluated without ambiguity."""


def _display_values(values: Any, limit: int = 8) -> list[str]:
    return [str(value) for value in list(values)[:limit]]


def validate_official_train_df(
    df: pd.DataFrame, *, strict_contract: bool = True
) -> pd.DataFrame:
    """Validate official training data without repairing or reordering it.

    The returned object is the original DataFrame.  In particular, this helper
    never drops rows, fills nulls, normalizes labels, or rewrites text.
    """

    if not isinstance(df, pd.DataFrame):
        raise DataContractError("official train input must be a pandas DataFrame")
    actual_columns = tuple(df.columns)
    if actual_columns != OFFICIAL_COLUMNS:
        raise DataContractError(
            f"official train columns must be exactly {list(OFFICIAL_COLUMNS)}; "
            f"received {list(actual_columns)}"
        )
    null_columns = [column for column in OFFICIAL_COLUMNS if df[column].isna().any()]
    if null_columns:
        raise DataContractError(f"official train contains null values in {null_columns}")
    for column in ("id", "prompt_id"):
        if df[column].map(lambda value: isinstance(value, str) and not value.strip()).any():
            raise DataContractError(f"official train contains empty values in {column}")
    if df["id"].duplicated().any():
        duplicates = _display_values(df.loc[df["id"].duplicated(keep=False), "id"].unique())
        raise DataContractError(f"official train has duplicate id values: {duplicates}")
    if not df["text"].map(lambda value: isinstance(value, str)).all():
        raise DataContractError("official train text values must all be strings")
    if df["text"].map(lambda value: not value.strip()).any():
        raise DataContractError("official train contains empty text")
    if df["model"].map(lambda value: not isinstance(value, str)).any():
        raise DataContractError("official train model labels must all be strings")

    labels = set(df["model"].tolist())
    unknown = sorted(labels.difference(CANONICAL_LABELS))
    missing = sorted(set(CANONICAL_LABELS).difference(labels))
    if unknown:
        raise DataContractError(f"official train contains unknown labels: {unknown}")
    if missing:
        raise DataContractError(f"official train is missing canonical labels: {missing}")

    if strict_contract:
        if len(df) != EXPECTED_OFFICIAL_ROWS:
            raise DataContractError(
                f"official train must have {EXPECTED_OFFICIAL_ROWS} rows; received {len(df)}"
            )
        prompt_count = df["prompt_id"].nunique(dropna=False)
        if prompt_count != EXPECTED_OFFICIAL_PROMPTS:
            raise DataContractError(
                "official train must have "
                f"{EXPECTED_OFFICIAL_PROMPTS} prompts; received {prompt_count}"
            )
    return df
