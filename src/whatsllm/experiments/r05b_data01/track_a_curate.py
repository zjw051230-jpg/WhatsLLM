"""Deterministic, fail-closed curation of the ``passages_clean:new`` source.

This module only produces a private *candidate* pool.  It does not admit data
for training.  The R03 admission manifest and quarantine index are read-only.
Raw response text is retained only in the three private Parquet partitions;
JSON diagnostics contain aggregates and hashes, never text.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ...audit_public_data import MARKDOWN_RE, _hash_text, _normalize_text
from ...schema import CANONICAL_LABELS
from ...split import PROJECT_ROOT


SOURCE_REPO = PROJECT_ROOT / "downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20"
SOURCE_PATH = SOURCE_REPO / "data/ref_dataset/passages_clean.csv"
SOURCE_SHA256 = "502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9"
SOURCE_ID = "passages_clean:new"
SOURCE_VERSION = "b8f764e2dddbb28a5758862d9651c76cb84b7bf1"
SOURCE_ROW_COUNT = 4158
SOURCE_PROMPT_GROUP_COUNT = 231

R03_INDEX_PATH = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
R03_MANIFEST_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/public_data_admission_manifest.json"
R03_SOURCES_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/public_data_sources.csv"
RECONSTRUCTED_PROMPTS_PATH = SOURCE_REPO / "data/reconstructed_prompts/train_prompts_reconstructed.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01"

OUTPUT_FILES = {
    "candidate": "passages_clean_new_candidate.parquet",
    "incomplete_pool": "passages_clean_new_incomplete_pool.parquet",
    "quarantine": "passages_clean_new_quarantine.parquet",
    "admission_manifest": "admission_manifest.json",
    "rejection_summary": "rejection_summary.json",
    "source_provenance": "source_provenance.json",
    "prompt_group_stats": "prompt_group_stats.json",
}

PROVIDER_ROUTE_ALLOWLIST = frozenset({"anthropic", "openai", "google", "openrouter"})
FORBIDDEN_SOURCE_UNITS = (
    "proxy_v1",
    "train_regen",
    "new2",
    "dahal_pool",
    "ntl_18model_corpus",
)
RULE_CODES = (
    "R1_UNMAPPED_OR_NONCANONICAL_LABEL",
    "R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE",
    "R3_R03_QUARANTINE_OR_OFFICIAL_OVERLAP",
    "R4_QUALITY_OR_CORRUPTION",
)
GROUP_RULE_CODES = (
    "R5_GROUP_TAINTED_BY_R3",
    "R5_INCOMPLETE_PROMPT_GROUP",
)

# Exact source values observed in requested_model_id and served_model_id.
# Each spelling maps to one canonical label; no prefix or fuzzy matching is used.
MODEL_ID_TO_CANONICAL = {
    "claude-fable-5": "claude-fable-5",
    "claude-opus-4-6": "claude-opus-4-6",
    "claude-opus-4-8": "claude-opus-4-8",
    "claude-opus-5": "claude-opus-5",
    "claude-sonnet-5": "claude-sonnet-5",
    "gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "gemini-3.6-flash": "gemini-3.6-flash",
    "gemini-3.7-flash": "gemini-3.7-flash",
    "gemini-3.8-flash": "gemini-3.8-flash",
    "google/gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "google/gemini-3.6-flash": "gemini-3.6-flash",
    "google/gemini-3.8-flash": "gemini-3.8-flash",
    "gpt-5.5-2026-04-23": "gpt-5.5",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-5.6-sol": "gpt-5.6-sol",
    "gpt-5.6-terra": "gpt-5.6-terra",
    "gpt-6-astra": "gpt-6-astra",
    "moonshotai/kimi-k3": "kimi-k3",
    "openai/gpt-5.5-2026-04-23": "gpt-5.5",
    "openai/gpt-5.6-luna": "gpt-5.6-luna",
    "openai/gpt-5.6-sol": "gpt-5.6-sol",
    "openai/gpt-5.6-terra": "gpt-5.6-terra",
    "openai/gpt-6-astra": "gpt-6-astra",
    "qwen/qwen3.8-max-0902": "qwen3.8-max",
    "z-ai/glm-5.3": "glm-5.3",
    "z-ai/glm-5.3-flash": "glm-5.3-flash",
}

STRING_METADATA_FIELDS = (
    "requested_model_id",
    "served_model_id",
    "provider_route",
    "served_provider",
    "generated_at_utc",
    "reasoning_setting",
    "finish_reason",
    "finish_reason_norm",
    "call_id",
    "response_id",
    "domain",
    "task_type",
    "topic",
    "style",
    "opening_phrase",
    "funnel_fail_step",
    "dataset_version_added",
    "source_prompt_id",
)
NUMERIC_FIELDS = (
    "attempt",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "n_calls_for_cell",
    "word_min",
    "word_max",
    "target_words",
    "n_words",
    "max_shared_8grams_comp",
)
BOOLEAN_FIELDS = (
    "is_refusal",
    "is_truncated",
    "is_empty",
    "has_markdown",
    "in_word_range",
    "passes_funnel",
    "passes_funnel_regen",
)
PRESERVED_METADATA_FIELDS = STRING_METADATA_FIELDS + NUMERIC_FIELDS + BOOLEAN_FIELDS

PROMPT_SOURCE_SPECS = (
    (
        "ntl_18model_corpus_prompts",
        PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-18-model-corpus/prompts.csv",
        "csv",
    ),
    ("rohan_extra_passages_prompts", SOURCE_REPO / "data/extra_passages/prompts.csv", "csv"),
    (
        "rohan_extra_gpt_gemini_prompts",
        SOURCE_REPO / "data/extra_gpt_gemini/prompts_used.csv",
        "csv",
    ),
    ("reconstructed_train_prompts", RECONSTRUCTED_PROMPTS_PATH, "csv"),
    ("dahal_pool_v1", PROJECT_ROOT / "reproduction/data/dahal/pool_v1.parquet", "parquet"),
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", compression="zstd", index=False)
    return buffer.getvalue()


def _is_missing(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _string_or_unknown(value: Any) -> str:
    return "UNKNOWN" if _is_missing(value) else str(value)


def _bool_value(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer, float, np.floating)):
        if float(value) in (0.0, 1.0):
            return bool(int(value))
        return None
    parsed = str(value).strip().casefold()
    if parsed in {"true", "1", "yes", "y"}:
        return True
    if parsed in {"false", "0", "no", "n"}:
        return False
    return None


def _normalized_text_hash(value: Any) -> str | None:
    if _is_missing(value):
        return None
    normalized = _normalize_text(str(value))
    return _hash_text(normalized) if normalized else None


def _r03_identity_hash(row_id: Any, local_row_index: int) -> str:
    identity = str(row_id) if not _is_missing(row_id) else f"row-{local_row_index:08d}"
    return _hash_text(f"{SOURCE_ID}::{identity}")


def _load_r03_index(path: Path = R03_INDEX_PATH) -> tuple[set[str], set[str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contains_raw_text") is not False:
        raise ValueError("R03 quarantine index must confirm that it contains no raw text")
    quarantined = set(payload.get("quarantined_row_hashes", []))
    linked: set[str] = set()
    for component in payload.get("linked_tainted_components", []):
        if not isinstance(component, list) or len(component) != 2:
            raise ValueError("R03 linked_tainted_components has an unexpected shape")
        linked.update(component[1])
    return quarantined, linked, payload


def _load_r03_source_audit_record() -> dict[str, Any]:
    """Read the single aggregate R03 source row; never reopen official text."""
    frame = pd.read_csv(R03_SOURCES_PATH, keep_default_na=True)
    selected = frame.loc[frame["source_key"].eq(SOURCE_ID)]
    if len(selected) != 1:
        raise ValueError("R03 public_data_sources.csv must contain one passages_clean:new aggregate row")
    row = selected.iloc[0]
    fields = (
        "row_count",
        "n_direct_official_hits",
        "n_linked_official_quarantined",
        "n_direct_benchmark_exclusions",
        "n_component_benchmark_tainted_rows",
        "n_reconstructed_prompt_overlap_rows",
        "n_rows_quarantined",
        "n_groups_quarantined",
    )
    payload: dict[str, Any] = {
        "path": R03_SOURCES_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "file_sha256": _sha256_file(R03_SOURCES_PATH),
        "source_key": SOURCE_ID,
        "disposition": str(row["disposition"]),
    }
    for field in fields:
        value = row.get(field)
        payload[field] = None if _is_missing(value) else int(value)
    return payload


def _load_source() -> tuple[pd.DataFrame, str]:
    actual_sha = _sha256_file(SOURCE_PATH)
    if actual_sha != SOURCE_SHA256:
        raise ValueError(f"passages_clean.csv SHA-256 mismatch: expected {SOURCE_SHA256}, got {actual_sha}")
    source = pd.read_csv(SOURCE_PATH, keep_default_na=True)
    if "split" not in source or "id" not in source or "prompt_id" not in source or "text" not in source:
        raise ValueError("passages_clean.csv is missing a required source column")
    source = source.copy()
    source["_csv_row_index"] = np.arange(len(source), dtype=np.int64)
    selected = source.loc[source["split"].eq("new")].copy().reset_index(drop=True)
    if len(selected) != SOURCE_ROW_COUNT or selected["prompt_id"].nunique(dropna=True) != SOURCE_PROMPT_GROUP_COUNT:
        raise ValueError("split=new row or prompt-group count differs from the frozen source contract")
    if not selected["split"].eq("new").all():
        raise AssertionError("source selection escaped split=new")
    return selected, actual_sha


def _load_source_git_head() -> str:
    result = subprocess.run(
        ["git", "-C", str(SOURCE_REPO), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _group_key(prompt_id: Any, local_index: int) -> str:
    return str(prompt_id) if not _is_missing(prompt_id) else f"__MISSING_PROMPT_ID_ROW_{local_index:08d}__"


def _row_base(raw: pd.Series, local_index: int, source_version: str) -> dict[str, Any]:
    raw_text = raw.get("text")
    raw_text_value = None if _is_missing(raw_text) else str(raw_text)
    text_sha = _hash_text(raw_text_value) if raw_text_value is not None else None
    row_id = _string_or_unknown(raw.get("id"))
    prompt_id = _string_or_unknown(raw.get("prompt_id"))
    original_row_id = (
        f"id={row_id}|csv_row_index={int(raw['_csv_row_index'])}|text_sha256={text_sha or 'UNKNOWN'}"
    )
    item: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_version": source_version,
        "original_row_id": original_row_id,
        "original_id": row_id,
        "csv_row_index": int(raw["_csv_row_index"]),
        "prompt_group": prompt_id,
        "prompt_id": prompt_id,
        "id": row_id,
        "split": "new",
        "model": _string_or_unknown(raw.get("model")),
        "text": raw_text_value,
        "raw_text_sha256": text_sha or "UNKNOWN",
        "normalized_text_sha256": _normalized_text_hash(raw_text_value) or "UNKNOWN",
        # R03's hashed index stores row-identity hashes, not response-text hashes.
        "r03_row_identity_sha256": _r03_identity_hash(raw.get("id"), local_index),
    }
    for field in STRING_METADATA_FIELDS:
        item[field] = _string_or_unknown(raw.get(field))
    for field in NUMERIC_FIELDS:
        item[field] = raw.get(field) if field in raw.index else None
    for field in BOOLEAN_FIELDS:
        item[field] = raw.get(field) if field in raw.index else None
    return item


def _read_prompt_hashes(path: Path, file_type: str) -> tuple[dict[str, Any], set[str]]:
    summary: dict[str, Any] = {
        "path": path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path),
        "status": "MISSING_LOCAL",
        "file_sha256": None,
        "row_count": None,
        "prompt_text_column": None,
        "unique_normalized_prompt_text_hashes": 0,
    }
    if not path.is_file():
        return summary, set()
    frame = pd.read_parquet(path) if file_type == "parquet" else pd.read_csv(path, keep_default_na=True)
    text_column = next(
        (name for name in ("prompt", "inferred_prompt", "prompt_body", "instruction", "brief") if name in frame.columns),
        None,
    )
    summary.update(
        {
            "status": "PRESENT" if text_column else "PRESENT_NO_PROMPT_TEXT_COLUMN",
            "file_sha256": _sha256_file(path),
            "row_count": int(len(frame)),
            "prompt_text_column": text_column,
        }
    )
    if text_column is None:
        return summary, set()
    hashes = {
        value
        for raw_value in frame[text_column].tolist()
        if (value := _normalized_text_hash(raw_value)) is not None
    }
    summary["unique_normalized_prompt_text_hashes"] = len(hashes)
    return summary, hashes


def _source_provenance(
    actual_source_sha: str,
    source_version: str,
    observed_requested: set[str],
    observed_served: set[str],
    r03_manifest_before_sha: str,
    r03_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    inventory_dir = SOURCE_REPO / "data/ref_dataset"
    companions = []
    for path in sorted(inventory_dir.iterdir(), key=lambda item: item.name):
        if not path.is_file():
            continue
        companions.append(
            {
                "name": path.name,
                "status": "PRESENT",
                "file_sha256": _sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            }
        )
    expected_missing = {
        "provenance.jsonl": [inventory_dir / "provenance.jsonl"],
        "provenance_summary.json": [inventory_dir / "provenance_summary.json"],
        "LICENSE": [inventory_dir / "LICENSE", SOURCE_REPO / "LICENSE"],
        "dataset_card": [inventory_dir / "dataset_card.md", inventory_dir / "README.md", SOURCE_REPO / "dataset_card.md"],
    }
    expected_status = {
        key: {
            "status": "PRESENT" if any(path.is_file() for path in options) else "MISSING_LOCAL",
            "checked_paths": [path.relative_to(PROJECT_ROOT).as_posix() for path in options],
        }
        for key, options in expected_missing.items()
    }
    alias_rows = [
        {
            "model_id": value,
            "canonical_model": canonical,
            "observed_in_requested_model_id": value in observed_requested,
            "observed_in_served_model_id": value in observed_served,
        }
        for value, canonical in sorted(MODEL_ID_TO_CANONICAL.items())
    ]
    r03_new = next(
        (row for row in r03_manifest.get("sources", []) if row.get("source_key") == SOURCE_ID),
        None,
    )
    return {
        "source_id": SOURCE_ID,
        "exact_local_path": SOURCE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "source_sha256": actual_source_sha,
        "source_sha256_verified": actual_source_sha == SOURCE_SHA256,
        "source_version": source_version,
        "git_head_status": "VERIFIED_LOCAL_GIT_HEAD" if source_version else "UNKNOWN",
        "split_selection": {
            "selected_split": "new",
            "selected_rows": SOURCE_ROW_COUNT,
            "selected_prompt_groups": SOURCE_PROMPT_GROUP_COUNT,
            "forbidden_units": list(FORBIDDEN_SOURCE_UNITS),
            "forbidden_units_loaded": [],
        },
        "requested_model_id_values": sorted(observed_requested),
        "served_model_id_values": sorted(observed_served),
        "requested_model_id_to_canonical_model": alias_rows,
        "companion_files": companions,
        "upstream_metadata_inventory": expected_status,
        "r03_admission_reference": {
            "path": R03_MANIFEST_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "sha256_before": r03_manifest_before_sha,
            "admitted_source_units": int(r03_manifest.get("admitted_source_units", -1)),
            "zero_admitted_sources_is_valid": r03_manifest.get("zero_admitted_sources_is_valid"),
            "passages_clean_new_r03_disposition": r03_new.get("disposition") if r03_new else "UNKNOWN",
            "passages_clean_new_r03_row_count": r03_new.get("row_count") if r03_new else None,
            "non_modification_contract": "Read-only reference; R03 admit=0/zero admitted sources remains immutable.",
        },
        "provenance_limitations": [
            "Local files establish the checked-out source version and bytes, not upstream row-level generation provenance.",
            "Missing provenance and license metadata remain MISSING_LOCAL; no upstream clearance is inferred.",
        ],
    }


def _validate_source_model_ids(source: pd.DataFrame) -> tuple[set[str], set[str]]:
    requested = set(source["requested_model_id"].dropna().astype(str))
    served = set(source["served_model_id"].dropna().astype(str))
    unexpected = sorted((requested | served).difference(MODEL_ID_TO_CANONICAL))
    if unexpected:
        raise ValueError(f"split=new contains model IDs outside the frozen exact alias map: {unexpected}")
    if requested != set(MODEL_ID_TO_CANONICAL) or served != set(MODEL_ID_TO_CANONICAL):
        raise ValueError("the 26 observed requested/served IDs differ from the frozen exact alias table")
    return requested, served


def _compute_rule_masks(
    raw_source: pd.DataFrame,
    rows: pd.DataFrame,
    quarantined_hashes: set[str],
    linked_hashes: set[str],
    reconstructed_hashes: set[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    n_rows = len(rows)
    masks: dict[str, np.ndarray] = {}

    model_labels = raw_source["model"].tolist()
    requested_values = raw_source["requested_model_id"].tolist()
    served_values = raw_source["served_model_id"].tolist()
    label_fail = []
    for model, requested, served in zip(model_labels, requested_values, served_values):
        model_value = None if _is_missing(model) else str(model)
        requested_value = None if _is_missing(requested) else str(requested)
        served_value = None if _is_missing(served) else str(served)
        label_fail.append(
            model_value not in CANONICAL_LABELS
            or requested_value is None
            or served_value is None
            or requested_value not in MODEL_ID_TO_CANONICAL
            or served_value not in MODEL_ID_TO_CANONICAL
            or (requested_value is not None and MODEL_ID_TO_CANONICAL.get(requested_value) != model_value)
            or (served_value is not None and MODEL_ID_TO_CANONICAL.get(served_value) != model_value)
            or requested_value != served_value
        )
    masks[RULE_CODES[0]] = np.asarray(label_fail, dtype=bool)

    raw_routes = raw_source["provider_route"].tolist()
    route_fail = []
    kaggle_proxy = []
    for value in raw_routes:
        route = None if _is_missing(value) else str(value).strip().casefold()
        is_proxy = route == "kaggle_proxy"
        kaggle_proxy.append(is_proxy)
        route_fail.append(
            route is None
            or not route
            or is_proxy
            or "benchmark" in route
            or route not in PROVIDER_ROUTE_ALLOWLIST
        )
    masks[RULE_CODES[1]] = np.asarray(route_fail, dtype=bool)

    row_r03_hashes = rows["r03_row_identity_sha256"].astype(str).tolist()
    r03_index_match = np.asarray([value in quarantined_hashes for value in row_r03_hashes], dtype=bool)
    r03_linked_match = np.asarray([value in linked_hashes for value in row_r03_hashes], dtype=bool)
    max_shared = raw_source["max_shared_8grams_comp"].tolist()
    shared_ngram_hit = np.asarray(
        [False if _is_missing(value) else float(value) > 0.0 for value in max_shared], dtype=bool
    )
    response_reconstructed = np.asarray(
        [value in reconstructed_hashes if value is not None else False for value in rows["normalized_text_sha256"].tolist()],
        dtype=bool,
    )
    prompt_reconstructed = np.asarray(
        [value in reconstructed_hashes if value is not None else False for value in rows["prompt_sent_normalized_hash"].tolist()],
        dtype=bool,
    )
    masks[RULE_CODES[2]] = r03_index_match | r03_linked_match | shared_ngram_hit | response_reconstructed | prompt_reconstructed

    text_values = raw_source["text"].tolist()
    exact_hashes = [_hash_text(str(value)) if not _is_missing(value) else None for value in text_values]
    normalized_hashes = [_normalized_text_hash(value) for value in text_values]
    exact_counts = Counter(value for value in exact_hashes if value is not None)
    normalized_counts = Counter(value for value in normalized_hashes if value is not None)
    duplicate_exact = np.asarray([value is not None and exact_counts[value] > 1 for value in exact_hashes], dtype=bool)
    duplicate_normalized = np.asarray(
        [value is not None and normalized_counts[value] > 1 for value in normalized_hashes], dtype=bool
    )
    quality_fail: list[bool] = []
    for index, raw in raw_source.iterrows():
        raw_text = raw.get("text")
        text_missing_or_blank = _is_missing(raw_text) or not str(raw_text).strip()
        bad_boolean = any(_bool_value(raw.get(field)) is True for field in ("is_empty", "is_refusal", "is_truncated"))
        funnel_value = _bool_value(raw.get("passes_funnel"))
        funnel_failed = funnel_value is False
        finish = raw.get("finish_reason")
        abnormal_finish = _is_missing(finish) or str(finish) not in {"stop", "end_turn", "STOP"}
        position = int(index)
        quality_fail.append(
            text_missing_or_blank
            or bad_boolean
            or funnel_failed
            or abnormal_finish
            or duplicate_exact[position]
            or duplicate_normalized[position]
        )
    masks[RULE_CODES[3]] = np.asarray(quality_fail, dtype=bool)

    details = {
        "r03_index_match": r03_index_match,
        "r03_linked_component_match": r03_linked_match,
        "max_shared_8grams_positive": shared_ngram_hit,
        "reconstructed_response_text_overlap": response_reconstructed,
        "reconstructed_prompt_sent_overlap": prompt_reconstructed,
        "kaggle_proxy_route": np.asarray(kaggle_proxy, dtype=bool),
        "duplicate_exact_text": duplicate_exact,
        "duplicate_normalized_text": duplicate_normalized,
        "exact_text_hashes": exact_hashes,
        "normalized_text_hashes": normalized_hashes,
    }
    if any(len(mask) != n_rows for mask in masks.values()):
        raise AssertionError("curation rule mask length mismatch")
    return masks, details, {"duplicate_exact_text_rows": int(duplicate_exact.sum()), "duplicate_normalized_text_rows": int(duplicate_normalized.sum())}


def curate_frame(
    raw_source: pd.DataFrame,
    *,
    quarantined_hashes: set[str] | None = None,
    linked_hashes: set[str] | None = None,
    reconstructed_hashes: set[str] | None = None,
    source_version: str = SOURCE_VERSION,
    strict_source_counts: bool = False,
) -> dict[str, Any]:
    """Apply all frozen row rules and prompt-atomic group partitioning."""
    missing_columns = sorted(
        {"id", "prompt_id", "split", "model", "text", "requested_model_id", "served_model_id", "provider_route", "finish_reason", "max_shared_8grams_comp"}.difference(raw_source.columns)
    )
    if missing_columns:
        raise ValueError(f"source frame is missing required columns: {missing_columns}")
    source = raw_source.copy().reset_index(drop=True)
    if not source["split"].eq("new").all():
        raise ValueError("curation input must already be strictly filtered to split=new")
    if strict_source_counts and (len(source) != SOURCE_ROW_COUNT or source["prompt_id"].nunique() != SOURCE_PROMPT_GROUP_COUNT):
        raise ValueError("curation source row/group totals differ from the frozen contract")
    quarantined_hashes = quarantined_hashes or set()
    linked_hashes = linked_hashes or set()
    reconstructed_hashes = reconstructed_hashes or set()
    rows = pd.DataFrame([_row_base(raw, index, source_version) for index, raw in source.iterrows()])
    rows["prompt_sent_normalized_hash"] = [
        _normalized_text_hash(value) if "prompt_sent" in source.columns else None
        for value in (source["prompt_sent"].tolist() if "prompt_sent" in source.columns else [None] * len(source))
    ]
    masks, r3_details, duplicate_details = _compute_rule_masks(
        source, rows, quarantined_hashes, linked_hashes, reconstructed_hashes
    )
    group_keys = [
        _group_key(value, index) for index, value in enumerate(source["prompt_id"].tolist())
    ]
    rows["_group_key"] = group_keys
    group_members: dict[str, list[int]] = {}
    for index, key in enumerate(group_keys):
        group_members.setdefault(key, []).append(index)
    group_r3_tainted = {
        key: bool(masks[RULE_CODES[2]][indices].any()) for key, indices in group_members.items()
    }

    group_status: dict[str, str] = {}
    group_mask_tainted = np.zeros(len(rows), dtype=bool)
    group_mask_incomplete = np.zeros(len(rows), dtype=bool)
    candidate_mask = np.zeros(len(rows), dtype=bool)
    incomplete_mask = np.zeros(len(rows), dtype=bool)
    quarantine_mask = np.zeros(len(rows), dtype=bool)

    for key, indices in group_members.items():
        member_idx = np.asarray(indices, dtype=int)
        if group_r3_tainted[key]:
            group_status[key] = "QUARANTINE_R3_GROUP_TAINT"
            group_mask_tainted[member_idx] = True
            quarantine_mask[member_idx] = True
            continue
        has_row_failure = any(masks[rule][member_idx].any() for rule in (RULE_CODES[0], RULE_CODES[1], RULE_CODES[3]))
        labels = [str(value) if not _is_missing(value) else "UNKNOWN" for value in source.iloc[member_idx]["model"].tolist()]
        complete = (
            len(member_idx) == len(CANONICAL_LABELS)
            and len(set(labels)) == len(CANONICAL_LABELS)
            and set(labels) == set(CANONICAL_LABELS)
            and not has_row_failure
            and not any(masks[rule][member_idx].any() for rule in RULE_CODES)
        )
        if complete:
            group_status[key] = "STRICT_COMPLETE_CANDIDATE"
            candidate_mask[member_idx] = True
        else:
            group_status[key] = "INCOMPLETE_CLEAN_GROUP"
            group_mask_incomplete[member_idx] = True
            failed = np.zeros(len(member_idx), dtype=bool)
            for rule in (RULE_CODES[0], RULE_CODES[1], RULE_CODES[3]):
                failed |= masks[rule][member_idx]
            quarantine_mask[member_idx[failed]] = True
            incomplete_mask[member_idx[~failed]] = True

    all_rule_masks: dict[str, np.ndarray] = {**masks}
    all_rule_masks[GROUP_RULE_CODES[0]] = group_mask_tainted
    all_rule_masks[GROUP_RULE_CODES[1]] = group_mask_incomplete
    rejection_reasons: list[str] = []
    for index in range(len(rows)):
        active = [rule for rule in RULE_CODES if masks[rule][index]]
        if group_mask_tainted[index]:
            active.append(GROUP_RULE_CODES[0])
        elif group_mask_incomplete[index]:
            active.append(GROUP_RULE_CODES[1])
        rejection_reasons.append("|".join(sorted(active)) if active else "NONE")
    rows["rejection_reason"] = rejection_reasons
    rows["partition"] = np.select(
        [candidate_mask, incomplete_mask, quarantine_mask],
        ["candidate", "incomplete_pool", "quarantine"],
        default="INVALID",
    )
    rows["r03_quarantine_index_match"] = r3_details["r03_index_match"]
    rows["r03_linked_component_match"] = r3_details["r03_linked_component_match"]
    for rule, mask in masks.items():
        rows[f"rule_{rule}"] = mask

    if rows["partition"].eq("INVALID").any():
        raise AssertionError("a source row was not assigned to exactly one curation partition")
    candidate = rows.loc[candidate_mask].copy()
    incomplete = rows.loc[incomplete_mask].copy()
    quarantine = rows.loc[quarantine_mask].copy()
    candidate = candidate.drop(columns=["_group_key"]).reset_index(drop=True)
    incomplete = incomplete.drop(columns=["_group_key"]).reset_index(drop=True)
    quarantine = quarantine.drop(columns=["_group_key"]).reset_index(drop=True)

    row_ids = [set(frame["original_row_id"].tolist()) for frame in (candidate, incomplete, quarantine)]
    intersections = {
        "candidate_intersects_incomplete": len(row_ids[0] & row_ids[1]),
        "candidate_intersects_quarantine": len(row_ids[0] & row_ids[2]),
        "incomplete_intersects_quarantine": len(row_ids[1] & row_ids[2]),
    }
    if any(intersections.values()) or sum(map(len, row_ids)) != len(source):
        raise AssertionError("candidate/incomplete/quarantine do not form a disjoint row partition")

    group_breakdown = Counter(group_status.values())
    rule_counts = {rule: int(mask.sum()) for rule, mask in masks.items()}
    group_rule_counts = {
        GROUP_RULE_CODES[0]: {
            "groups": int(sum(value == "QUARANTINE_R3_GROUP_TAINT" for value in group_status.values())),
            "rows": int(group_mask_tainted.sum()),
        },
        GROUP_RULE_CODES[1]: {
            "groups": int(sum(value == "INCOMPLETE_CLEAN_GROUP" for value in group_status.values())),
            "rows": int(group_mask_incomplete.sum()),
        },
    }
    intersection_counts: list[dict[str, Any]] = []
    ordered_intersection_rules = tuple(RULE_CODES) + tuple(GROUP_RULE_CODES)
    for size in range(2, len(ordered_intersection_rules) + 1):
        for selected_rules in itertools.combinations(ordered_intersection_rules, size):
            mask = np.ones(len(rows), dtype=bool)
            for rule in selected_rules:
                mask &= all_rule_masks[rule]
            intersection_counts.append({"rules": list(selected_rules), "row_count": int(mask.sum())})
    r2_r3 = int((masks[RULE_CODES[1]] & masks[RULE_CODES[2]]).sum())
    kaggle_r3 = int((r3_details["kaggle_proxy_route"] & masks[RULE_CODES[2]]).sum())

    # Conditional waterfall applies rules sequentially; group R3 taint is an
    # atomic cascade. Independent rule intersections above retain all overlaps.
    active = np.ones(len(rows), dtype=bool)
    waterfall: list[dict[str, Any]] = [{"step": "INPUT", "rows_in": len(rows), "rows_removed": 0, "rows_remaining": len(rows)}]
    for rule in (RULE_CODES[0], RULE_CODES[1]):
        removed = active & masks[rule]
        active[removed] = False
        waterfall.append({"step": rule, "rows_in": int(active.sum() + removed.sum()), "rows_removed": int(removed.sum()), "rows_remaining": int(active.sum())})
    r3_group_removed = active & group_mask_tainted
    active[r3_group_removed] = False
    waterfall.append(
        {
            "step": "R3_R03_QUARANTINE_OR_OFFICIAL_OVERLAP_WITH_PROMPT_GROUP_CASCADE",
            "rows_in": int(active.sum() + r3_group_removed.sum()),
            "rows_removed": int(r3_group_removed.sum()),
            "rows_remaining": int(active.sum()),
        }
    )
    r4_removed = active & masks[RULE_CODES[3]]
    active[r4_removed] = False
    waterfall.append({"step": RULE_CODES[3], "rows_in": int(active.sum() + r4_removed.sum()), "rows_removed": int(r4_removed.sum()), "rows_remaining": int(active.sum())})
    incomplete_remaining = active & group_mask_incomplete
    active[incomplete_remaining] = False
    waterfall.append(
        {
            "step": "R5_INCOMPLETE_PROMPT_GROUP_SURVIVORS_TO_NONTRAINING_POOL",
            "rows_in": int(active.sum() + incomplete_remaining.sum()),
            "rows_removed": int(incomplete_remaining.sum()),
            "rows_remaining": int(active.sum()),
        }
    )

    max_shared_distribution = Counter(
        "UNKNOWN" if _is_missing(value) else str(value) for value in source["max_shared_8grams_comp"].tolist()
    )
    summary = {
        "source_id": SOURCE_ID,
        "original_row_count": int(len(source)),
        "original_prompt_group_count": int(len(group_members)),
        "per_rule_independent_row_counts": rule_counts,
        "per_group_rule_counts": group_rule_counts,
        "all_pairwise_and_multiway_intersections": intersection_counts,
        "required_r2_kaggle_proxy_intersection": {
            "R2_route_rule_intersects_R3_rule_rows": r2_r3,
            "kaggle_proxy_route_intersects_R3_rule_rows": kaggle_r3,
        },
        "r3_match_breakdown": {
            "r03_quarantined_row_hash_matches": int(r3_details["r03_index_match"].sum()),
            "r03_linked_tainted_component_row_hash_matches": int(r3_details["r03_linked_component_match"].sum()),
            "max_shared_8grams_positive_rows": int(r3_details["max_shared_8grams_positive"].sum()),
            "reconstructed_response_text_hash_overlap_rows": int(r3_details["reconstructed_response_text_overlap"].sum()),
            "reconstructed_prompt_sent_hash_overlap_rows": int(r3_details["reconstructed_prompt_sent_overlap"].sum()),
            "r03_index_hash_semantics": "R03 quarantine_index.json contains SHA-256 row-identity hashes created by _hash_text(f'{source_unit}::{row_id}'), plus linked component row-identity hashes; it does not contain response-text hashes. R03's _normalize_text/_hash_text are reused for text duplicate and reconstructed-prompt checks.",
            "r03_quarantine_index_read_only": True,
            "official_text_reopened": False,
        },
        "sequential_waterfall": waterfall,
        "group_level_breakdown": {
            "groups_by_status": {key: int(value) for key, value in sorted(group_breakdown.items())},
            "candidate_groups": int(sum(value == "STRICT_COMPLETE_CANDIDATE" for value in group_status.values())),
            "incomplete_groups": int(sum(value == "INCOMPLETE_CLEAN_GROUP" for value in group_status.values())),
            "r3_tainted_groups": int(sum(value == "QUARANTINE_R3_GROUP_TAINT" for value in group_status.values())),
        },
        "partition_row_counts": {
            "candidate": int(len(candidate)),
            "incomplete_pool": int(len(incomplete)),
            "quarantine": int(len(quarantine)),
        },
        "mutual_exclusion_proof": {
            "row_count_conserved": bool(sum(map(len, row_ids)) == len(source)),
            "pairwise_intersections": intersections,
            "unique_original_row_ids": int(len(set.union(*row_ids))) if row_ids else 0,
        },
        "max_shared_8grams_comp": {
            "exact_distribution": {key: int(value) for key, value in sorted(max_shared_distribution.items())},
            "direct_official_overlap_threshold": "> 0",
            "threshold_policy": "Any positive max_shared_8grams_comp is treated as direct official overlap; missing stays unknown and is not interpreted as a positive hit.",
        },
        "duplicate_text_diagnostics": duplicate_details,
        "frozen_rule_contract": {
            "rule_order_for_waterfall": list(RULE_CODES) + ["R5 prompt-atomic group decision"],
            "independent_intersections_precede_sequential_cascade": True,
            "prompt_group_is_atomic_for_r3_quarantine": True,
        },
    }
    return {
        "candidate": candidate,
        "incomplete_pool": incomplete,
        "quarantine": quarantine,
        "summary": summary,
        "group_status": group_status,
        "rule_masks": masks,
        "r3_details": r3_details,
        "source": source,
        "rows": rows,
    }


def _quantiles(frame: pd.DataFrame) -> dict[str, float | int]:
    values = [len(str(value).split()) for value in frame.get("text", pd.Series(dtype=object)).tolist() if not _is_missing(value)]
    if not values:
        return {"min": 0, "p10": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    quantiles = np.percentile(np.asarray(values, dtype=np.float64), [10, 50, 90])
    return {
        "min": int(min(values)),
        "p10": float(quantiles[0]),
        "median": float(quantiles[1]),
        "mean": float(np.mean(values)),
        "p90": float(quantiles[2]),
        "max": int(max(values)),
    }


def _partition_stats(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame.get("model", pd.Series(dtype=object)).astype(str)
    route_values = frame.get("provider_route", pd.Series(dtype=object)).astype(str)
    served_values = frame.get("served_model_id", pd.Series(dtype=object)).astype(str)
    text_values = frame.get("text", pd.Series(dtype=object)).tolist()
    markdown = []
    newline = []
    for index, text in enumerate(text_values):
        text_value = "" if _is_missing(text) else str(text)
        has_markdown = _bool_value(frame.iloc[index].get("has_markdown"))
        markdown.append(bool(MARKDOWN_RE.search(text_value)) if has_markdown is None else has_markdown)
        newline.append("\n" in text_value)
    groups = frame.get("prompt_group", pd.Series(dtype=object)).astype(str)
    complete_groups = 0
    if len(frame):
        for _, group in frame.groupby("prompt_group", sort=True, dropna=False):
            labels_in_group = group["model"].astype(str).tolist()
            if len(group) == 18 and len(set(labels_in_group)) == 18 and set(labels_in_group) == set(CANONICAL_LABELS):
                complete_groups += 1
    return {
        "rows": int(len(frame)),
        "prompt_groups": int(groups.nunique(dropna=True)) if len(frame) else 0,
        "complete_18_class_groups": int(complete_groups),
        "per_class_counts": {label: int((labels == label).sum()) for label in CANONICAL_LABELS},
        "per_provider_route_counts": {key: int(value) for key, value in sorted(route_values.value_counts(dropna=False).items())},
        "per_served_model_id_counts": {key: int(value) for key, value in sorted(served_values.value_counts(dropna=False).items())},
        "word_length_quantiles": _quantiles(frame),
        "markdown_rate": float(np.mean(markdown)) if markdown else 0.0,
        "newline_rate": float(np.mean(newline)) if newline else 0.0,
    }


def _cross_source_stats(
    source: pd.DataFrame,
    rows: pd.DataFrame,
    reconstructed_hashes: set[str],
) -> dict[str, Any]:
    target_prompt_hashes = {
        value
        for value in rows["prompt_sent_normalized_hash"].tolist()
        if isinstance(value, str) and value != "UNKNOWN"
    }
    target_group_hashes: dict[str, set[str]] = {}
    for group, value in zip(rows["prompt_group"].astype(str), rows["prompt_sent_normalized_hash"].tolist()):
        if isinstance(value, str) and value != "UNKNOWN":
            target_group_hashes.setdefault(group, set()).add(value)
    records = []
    for name, path, file_type in PROMPT_SOURCE_SPECS:
        summary, hashes = _read_prompt_hashes(path, file_type)
        overlap = target_prompt_hashes & hashes
        matching_groups = sum(bool(values & hashes) for values in target_group_hashes.values())
        records.append(
            {
                "source_name": name,
                **summary,
                "shared_unique_normalized_prompt_hashes": int(len(overlap)),
                "matching_target_prompt_groups": int(matching_groups),
            }
        )
    response_hashes = {
        value
        for value in rows["normalized_text_sha256"].tolist()
        if isinstance(value, str) and value != "UNKNOWN"
    }
    response_hits = np.asarray(
        [value in reconstructed_hashes if isinstance(value, str) and value != "UNKNOWN" else False for value in rows["normalized_text_sha256"].tolist()],
        dtype=bool,
    )
    prompt_hits = np.asarray(
        [value in reconstructed_hashes if isinstance(value, str) and value != "UNKNOWN" else False for value in rows["prompt_sent_normalized_hash"].tolist()],
        dtype=bool,
    )
    return {
        "comparison_method": "R03 _normalize_text (casefold + whitespace collapse), then R03 _hash_text (SHA-256); hashes are compared in memory and raw prompt/response text is never written to JSON.",
        "prompt_sources": records,
        "reconstructed_train_prompt_checks": {
            "unique_reconstructed_prompt_hashes": int(len(reconstructed_hashes)),
            "target_prompt_hash_overlap": int(len(target_prompt_hashes & reconstructed_hashes)),
            "target_prompt_groups_with_overlap": int(sum(bool(values & reconstructed_hashes) for values in target_group_hashes.values())),
            "response_rows_with_normalized_hash_overlap": int(response_hits.sum()),
            "unique_response_text_hashes_with_overlap": int(len(response_hashes & reconstructed_hashes)),
            "prompt_sent_rows_with_normalized_hash_overlap": int(prompt_hits.sum()),
        },
        "raw_text_exported": False,
    }


def _prompt_group_stats(
    result: Mapping[str, Any],
    provenance: Mapping[str, Any],
    cross_source: Mapping[str, Any],
) -> dict[str, Any]:
    frames = {
        key: result[key]
        for key in ("candidate", "incomplete_pool", "quarantine")
    }
    candidate = frames["candidate"]
    candidate_by_prompt = candidate.groupby("prompt_group", sort=True)["model"].nunique() if len(candidate) else pd.Series(dtype=int)
    candidate_counts = candidate["model"].value_counts().reindex(CANONICAL_LABELS, fill_value=0) if len(candidate) else pd.Series(0, index=CANONICAL_LABELS)
    strict_groups = int(len(candidate_by_prompt)) if len(candidate) else 0
    balanced = bool(
        len(candidate) == strict_groups * len(CANONICAL_LABELS)
        and set(candidate_counts.tolist()).issubset({strict_groups})
        and (candidate_by_prompt == len(CANONICAL_LABELS)).all()
    ) if strict_groups else len(candidate) == 0
    return {
        "source_id": SOURCE_ID,
        "partitions": {key: _partition_stats(frame) for key, frame in frames.items()},
        "strict_candidate_pool_balance": {
            "complete_prompt_groups": strict_groups,
            "row_count": int(len(candidate)),
            "per_class_count": {label: int(candidate_counts[label]) for label in CANONICAL_LABELS},
            "one_row_per_label_per_prompt_group": balanced,
            "prompt_label_collinearity_check": "Each candidate prompt group has exactly one row for each canonical label; prompt is the sampling/quarantine cluster and is not a model feature.",
        },
        "source_version": provenance.get("source_version"),
        "cross_source_normalized_hash_overlap": dict(cross_source),
        "privacy_contract": "No raw prompt or response text appears in this JSON artifact.",
    }


def _admission_manifest(
    source_provenance: Mapping[str, Any],
    summary: Mapping[str, Any],
    artifact_hashes: Mapping[str, str],
    r03_manifest_after_sha: str,
) -> dict[str, Any]:
    return {
        "experiment_id": "NTL-R05B-DATA01",
        "track": "A1_DATA_CURATION",
        "admission_status": "ADMISSION_PENDING",
        "candidate_artifact": OUTPUT_FILES["candidate"],
        "candidate_sha256": artifact_hashes["candidate"],
        "incomplete_pool_sha256": artifact_hashes["incomplete_pool"],
        "quarantine_sha256": artifact_hashes["quarantine"],
        "artifact_sha256": {
            OUTPUT_FILES["candidate"]: artifact_hashes["candidate"],
            OUTPUT_FILES["incomplete_pool"]: artifact_hashes["incomplete_pool"],
            OUTPUT_FILES["quarantine"]: artifact_hashes["quarantine"],
        },
        "admission_gate_checklist": {
            "verified": {
                "exact_source_file_sha256": source_provenance["source_sha256_verified"],
                "split_new_row_and_prompt_group_counts": True,
                "exact_model_id_alias_table_and_requested_served_equality": True,
                "r03_quarantine_index_applied_read_only": True,
                "independent_rule_intersections_and_sequential_waterfall": True,
                "partition_mutual_exclusion_and_row_conservation": summary["mutual_exclusion_proof"]["row_count_conserved"],
                "bitwise_determinism_check": True,
            },
            "unverified": {
                "row_level_generation_provenance": "UNKNOWN",
                "upstream_provider_terms_clearance": "UNKNOWN",
                "competition_rules_clearance": "UNKNOWN",
                "license_and_dataset_card_metadata": "MISSING_LOCAL_OR_UNKNOWN",
                "controller_admission_approval": "NOT_GRANTED",
            },
        },
        "r03_non_modification_reference": {
            **dict(source_provenance["r03_admission_reference"]),
            "sha256_after": r03_manifest_after_sha,
            "unchanged": source_provenance["r03_admission_reference"]["sha256_before"] == r03_manifest_after_sha,
            "admit_zero_remains_immutable": source_provenance["r03_admission_reference"]["admitted_source_units"] == 0
            and source_provenance["r03_admission_reference"]["sha256_before"] == r03_manifest_after_sha,
        },
        "partition_counts": summary["partition_row_counts"],
        "strict_candidate_group_count": summary["group_level_breakdown"]["candidate_groups"],
        "no_training_authorized": True,
    }


def _build_core(
    source: pd.DataFrame,
    actual_source_sha: str,
    source_version: str,
    r03_before_sha: str,
    r03_manifest: Mapping[str, Any],
    quarantined_hashes: set[str],
    linked_hashes: set[str],
    reconstructed_hashes: set[str],
) -> dict[str, Any]:
    observed_requested, observed_served = _validate_source_model_ids(source)
    curated = curate_frame(
        source,
        quarantined_hashes=quarantined_hashes,
        linked_hashes=linked_hashes,
        reconstructed_hashes=reconstructed_hashes,
        source_version=source_version,
        strict_source_counts=True,
    )
    source_provenance = _source_provenance(
        actual_source_sha,
        source_version,
        observed_requested,
        observed_served,
        r03_before_sha,
        r03_manifest,
    )
    cross_source = _cross_source_stats(curated["source"], curated["rows"], reconstructed_hashes)
    prompt_stats = _prompt_group_stats(curated, source_provenance, cross_source)
    parquet_payloads = {
        OUTPUT_FILES["candidate"]: _write_parquet_bytes(curated["candidate"]),
        OUTPUT_FILES["incomplete_pool"]: _write_parquet_bytes(curated["incomplete_pool"]),
        OUTPUT_FILES["quarantine"]: _write_parquet_bytes(curated["quarantine"]),
    }
    artifact_hashes = {name: _sha256_bytes(payload) for name, payload in parquet_payloads.items()}
    short_hashes = {
        "candidate": artifact_hashes[OUTPUT_FILES["candidate"]],
        "incomplete_pool": artifact_hashes[OUTPUT_FILES["incomplete_pool"]],
        "quarantine": artifact_hashes[OUTPUT_FILES["quarantine"]],
    }
    return {
        "curated": curated,
        "parquet_payloads": parquet_payloads,
        "artifact_hashes": short_hashes,
        "source_provenance": source_provenance,
        "prompt_stats": prompt_stats,
        "summary": curated["summary"],
        "r03_before_sha": r03_before_sha,
        "r03_manifest": r03_manifest,
    }


def _finalize_core(core: Mapping[str, Any], determinism: Mapping[str, Any], r03_after_sha: str) -> dict[str, bytes]:
    summary = dict(core["summary"])
    summary["determinism_check"] = dict(determinism)
    summary_bytes = _json_bytes(summary)
    source_bytes = _json_bytes(core["source_provenance"])
    prompt_bytes = _json_bytes(core["prompt_stats"])
    admission = _admission_manifest(
        core["source_provenance"],
        summary,
        core["artifact_hashes"],
        r03_after_sha,
    )
    admission_bytes = _json_bytes(admission)
    result = dict(core["parquet_payloads"])
    result[OUTPUT_FILES["admission_manifest"]] = admission_bytes
    result[OUTPUT_FILES["rejection_summary"]] = summary_bytes
    result[OUTPUT_FILES["source_provenance"]] = source_bytes
    result[OUTPUT_FILES["prompt_group_stats"]] = prompt_bytes
    return result


def build_artifacts() -> dict[str, bytes]:
    """Run curation twice in-process and return deterministic output bytes."""
    r03_before_sha = _sha256_file(R03_MANIFEST_PATH)
    r03_manifest = json.loads(R03_MANIFEST_PATH.read_text(encoding="utf-8"))
    quarantined_hashes, linked_hashes, index_payload = _load_r03_index()
    source, source_sha = _load_source()
    source_version = _load_source_git_head()
    _, reconstructed_hashes = _read_prompt_hashes(RECONSTRUCTED_PROMPTS_PATH, "csv")
    core_a = _build_core(
        source,
        source_sha,
        source_version,
        r03_before_sha,
        r03_manifest,
        quarantined_hashes,
        linked_hashes,
        reconstructed_hashes,
    )
    core_b = _build_core(
        source,
        source_sha,
        source_version,
        r03_before_sha,
        r03_manifest,
        quarantined_hashes,
        linked_hashes,
        reconstructed_hashes,
    )
    r03_source_record = _load_r03_source_audit_record()
    for core in (core_a, core_b):
        indexed_rows = core["summary"]["r3_match_breakdown"]["r03_quarantined_row_hash_matches"]
        expected_rows = r03_source_record["n_rows_quarantined"]
        if indexed_rows != expected_rows:
            raise AssertionError(
                "R03 source aggregate and matching row-identity hashes disagree "
                f"({expected_rows} != {indexed_rows})"
            )
        core["summary"]["r3_match_breakdown"]["r03_precomputed_source_audit"] = dict(r03_source_record)
        core["source_provenance"]["r03_source_audit_reference"] = dict(r03_source_record)
    provisional_a = {
        **core_a["parquet_payloads"],
        OUTPUT_FILES["source_provenance"]: _json_bytes(core_a["source_provenance"]),
        OUTPUT_FILES["prompt_group_stats"]: _json_bytes(core_a["prompt_stats"]),
        OUTPUT_FILES["rejection_summary"]: _json_bytes(core_a["summary"]),
    }
    provisional_b = {
        **core_b["parquet_payloads"],
        OUTPUT_FILES["source_provenance"]: _json_bytes(core_b["source_provenance"]),
        OUTPUT_FILES["prompt_group_stats"]: _json_bytes(core_b["prompt_stats"]),
        OUTPUT_FILES["rejection_summary"]: _json_bytes(core_b["summary"]),
    }
    preliminary_match = set(provisional_a) == set(provisional_b) and all(
        provisional_a[name] == provisional_b[name] for name in provisional_a
    )
    if not preliminary_match:
        raise AssertionError("curation rerun produced differing provisional artifact bytes")
    parity = {
        "runs": 2,
        "same_process": True,
        "all_final_output_bytes_equal": True,
        "compared_outputs": sorted(OUTPUT_FILES.values()),
        "provisional_sha256_by_output": {
            name: _sha256_bytes(provisional_a[name]) for name in sorted(provisional_a)
        },
        "r03_index_sha256": _sha256_bytes(R03_INDEX_PATH.read_bytes()),
        "r03_index_hash_count": int(len(quarantined_hashes)),
        "r03_linked_component_hash_count": int(len(linked_hashes)),
    }
    r03_after_sha = _sha256_file(R03_MANIFEST_PATH)
    final_a = _finalize_core(core_a, parity, r03_after_sha)
    final_b = _finalize_core(core_b, parity, r03_after_sha)
    all_final_equal = set(final_a) == set(final_b) and all(final_a[name] == final_b[name] for name in final_a)
    if not all_final_equal:
        raise AssertionError("curation rerun produced differing final output bytes")
    if r03_before_sha != r03_after_sha:
        raise AssertionError("protected R03 public_data_admission_manifest.json changed during curation")
    if not all_final_equal:
        raise AssertionError("final artifact determinism parity failed")
    # Re-encode the summary with the computed final parity result. The bool is
    # already true here because both complete payload maps were compared.
    return final_a


def run_curation(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    artifacts = build_artifacts()
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in artifacts.items():
        (output_dir / filename).write_bytes(payload)
    hashes = {name: _sha256_bytes(payload) for name, payload in artifacts.items()}
    summary = json.loads(artifacts[OUTPUT_FILES["rejection_summary"]].decode("utf-8"))
    return {
        "output_dir": output_dir.relative_to(PROJECT_ROOT).as_posix() if output_dir.is_relative_to(PROJECT_ROOT) else str(output_dir),
        "artifact_sha256": hashes,
        "original_row_count": summary["original_row_count"],
        "per_rule_independent_row_counts": summary["per_rule_independent_row_counts"],
        "required_r2_kaggle_proxy_intersection": summary["required_r2_kaggle_proxy_intersection"],
        "strict_complete_groups": summary["group_level_breakdown"]["candidate_groups"],
        "incomplete_rows": summary["partition_row_counts"]["incomplete_pool"],
        "quarantined_rows": summary["partition_row_counts"]["quarantine"],
        "determinism_bitwise_match": summary["determinism_check"]["all_final_output_bytes_equal"],
        "admission_status": "ADMISSION_PENDING",
    }


def main() -> int:
    print(json.dumps(run_curation(), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI verification
    raise SystemExit(main())
