"""Build a private, verbatim prompt inventory for NTL-R05B-DATA01 Track B.

This module only reads the local prompt corpus and R03's hashed public-data
audit artifacts. It never exports passage text, reads Lockbox text or labels,
calls a provider, or admits corpus responses to training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

import pandas as pd

from ...schema import CANONICAL_LABELS


PROJECT_ROOT = Path(__file__).resolve().parents[4]
CORPUS_DIR = PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-18-model-corpus"
PROMPTS_CSV = CORPUS_DIR / "prompts.csv"
PASSAGES_PARQUET = CORPUS_DIR / "ntl_18model_passages.parquet"
CORPUS_README = CORPUS_DIR / "README.md"
CORPUS_STATS = CORPUS_DIR / "stats.json"
QUARANTINE_INDEX = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
R03_ADMISSION_MANIFEST = PROJECT_ROOT / "research/NTL-R03/artifacts/public_data_admission_manifest.json"
ROHAN_DATA = PROJECT_ROOT / "downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data"
OUTPUT_DIR = PROJECT_ROOT / "research/NTL-R05B-DATA01/prompt_bank"

EXPECTED_PASSAGES_SHA256 = "e975ee3460463194f4baa7359b934614f83eeac88bbe5d04a70f94fd3e4d4286"
SOURCE_ID = "kilupy/ntl-18-model-corpus"
SOURCE_VERSION = "UNVERSIONED_LOCAL_SNAPSHOT"
LICENSE_STATUS = "CC_BY_4_0_AUTHOR_PROMPTS_UPSTREAM_PROVIDER_TOS_SEPARATE"
GENERATION_DATE = "2026-11-02"
BLOCK_API_SOURCE = {
    "claude_5models": "Anthropic Messages API",
    "other_13models": "OpenRouter",
}
WITHHELD_REASON = "QUARANTINED_OFFICIAL_OR_BENCHMARK_OVERLAP_RISK"
WORD_TARGET_RE = re.compile(
    r"\b(?:(exactly|about|around|approximately|at\s+least|at\s+most|no\s+more\s+than|under|up\s+to|roughly|minimum\s+of|maximum\s+of)\s+)?"
    r"(\d{1,4})(?:\s*[-–]\s*(\d{1,4}))?\s+words?\b",
    re.IGNORECASE,
)
TEMPLATE_PLACEHOLDER_RE = re.compile(
    r"\{\{[^{}]{1,120}\}\}|\{(?:domain|topic|prompt|subject|count|length|format)\}", re.IGNORECASE
)
ROLE_SERIALIZATION_RE = re.compile(
    r"(?im)^\s*(?:system|user|assistant)\s*:|<\|(?:system|user|assistant)\|>|[\"']role[\"']\s*:"
)

OUTPUT_FILENAMES = (
    "prompt_inventory.jsonl",
    "prompt_inventory_index.csv",
    "claude_block_prompt_inventory.jsonl",
    "prompt_missing_model_matrix.csv",
    "future_collection_plan.jsonl",
    "missing_prompts.csv",
    "duplicate_prompt_groups.csv",
    "quarantine_prompt_index.csv",
    "prompt_bank_manifest.json",
    "README_PROMPT_BANK.md",
)

INDEX_COLUMNS = (
    "canonical_prompt_id",
    "source_prompt_id",
    "block",
    "domain",
    "topic",
    "exact_prompt_sha256",
    "normalized_prompt_sha256",
    "prompt_recovery_status",
    "n_covered_models",
    "n_quarantined_models",
    "n_missing_models",
    "covered_models",
    "missing_models",
    "source_id",
    "quarantine_status",
    "disposition",
)
MATRIX_BASE_COLUMNS = (
    "canonical_prompt_id",
    "source_prompt_id",
    "block",
    "disposition",
    "n_present_unverified",
    "n_present_quarantined",
    "n_missing",
)
MATRIX_COLUMNS = MATRIX_BASE_COLUMNS + tuple(f"status_{label}" for label in CANONICAL_LABELS)
QUARANTINE_COLUMNS = (
    "canonical_prompt_id",
    "source_prompt_id",
    "block",
    "exact_prompt_sha256",
    "normalized_prompt_sha256",
    "n_r03_quarantined_rows",
    "frozen_r03_reason_scope",
    "quarantine_reason",
)
MISSING_COLUMNS = (
    "canonical_prompt_id",
    "source_prompt_id",
    "block",
    "source_row_index",
    "prompt_recovery_status",
    "reason",
    "authoritative_sources_checked",
    "exact_prompt_sha256",
    "normalized_prompt_sha256",
    "prompts_csv_text_present",
    "passages_parquet_text_present",
)
DUPLICATE_COLUMNS = (
    "duplicate_group_id",
    "duplicate_kind",
    "scope",
    "exact_prompt_sha256",
    "normalized_prompt_sha256",
    "canonical_prompt_ids",
    "source_prompt_ids",
    "blocks",
    "n_records",
)

PROMPT_FILE_SPECS = (
    ("ntl_18model_corpus", CORPUS_DIR / "prompts.csv", "csv"),
    (
        "original_matched_regime_pilot",
        PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-original-matched-regime-pilot/prompts.json",
        "json",
    ),
    ("rohan_passages_clean", ROHAN_DATA / "ref_dataset/prompts.csv", "csv"),
    ("rohan_extra_claude", ROHAN_DATA / "extra_passages/prompts.csv", "csv"),
    ("rohan_extra_gpt_gemini", ROHAN_DATA / "extra_gpt_gemini/prompts_used.csv", "csv"),
    ("reconstructed_train_prompts", ROHAN_DATA / "reconstructed_prompts/train_prompts_reconstructed.csv", "csv"),
)


@dataclass
class PromptBankContext:
    prompt_rows: list[dict[str, Any]]
    passage_rows: list[dict[str, Any]]
    prompt_csv_columns: list[str]
    passage_columns: list[str]
    stats_keys: list[str]
    source_file_sha256: dict[str, str]
    prompt_file_audit: dict[str, Any]
    prompt_file_links: dict[str, dict[str, set[str]]]
    reconstructed_prompt_texts: set[str]
    reconstructed_prompt_ids: set[str]
    other_prompt_texts: dict[str, set[str]]
    other_prompt_ids: dict[str, set[str]]
    quarantine_hashes: set[str]
    linked_component_row_hashes: set[str]
    quarantine_row_indexes: set[int]
    frozen_r03_counts: dict[str, int]
    source_structure_audit: dict[str, Any]
    source_prompt_metadata: dict[str, Any] = field(default_factory=dict)


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return False


def _as_source_string(value: Any) -> str | None:
    if _is_null(value):
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _has_prompt_content(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _hash_text(value: str) -> str:
    """R03-compatible SHA-256 of the exact UTF-8 string bytes."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    """Exact R03 prompt normalization; used only for comparison keys."""
    return " ".join(text.casefold().split())


def _prompt_file_text_column(frame: pd.DataFrame) -> str | None:
    for column in ("prompt", "inferred_prompt", "prompt_body", "instruction", "brief"):
        if column in frame.columns:
            return column
    return None


def _load_prompt_file(spec: tuple[str, Path, str]) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Read an R03 companion prompt file with the same normalized-link contract."""
    name, path, file_type = spec
    if not path.is_file():
        return (
            {
                "source_name": name,
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "status": "MISSING_LOCAL",
                "file_sha256": None,
                "row_count": None,
                "unique_prompt_ids": 0,
                "unique_normalized_prompt_texts": 0,
            },
            {},
        )
    if file_type == "csv":
        frame = pd.read_csv(path, keep_default_na=True)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
            raise ValueError(f"prompt file {name} must contain a JSON list of objects")
        frame = pd.DataFrame(payload)
    text_column = _prompt_file_text_column(frame)
    id_column = next((column for column in ("prompt_id", "id", "source_prompt_id") if column in frame.columns), None)
    if text_column is None or id_column is None:
        raise ValueError(f"prompt file {name} lacks a prompt text or prompt ID column")
    links: dict[str, set[str]] = {}
    for prompt_id, prompt_text in zip(frame[id_column], frame[text_column]):
        if pd.isna(prompt_id) or pd.isna(prompt_text):
            continue
        normalized = _normalize_text(str(prompt_text))
        if not normalized:
            continue
        links.setdefault(str(prompt_id), set()).add(normalized)
    summary = {
        "source_name": name,
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "status": "PRESENT",
        "file_sha256": _file_sha256(path),
        "row_count": int(len(frame)),
        "unique_prompt_ids": int(len(links)),
        "unique_normalized_prompt_texts": int(len({text for values in links.values() for text in values})),
    }
    return summary, links


def _prompt_file_audit() -> tuple[dict[str, Any], dict[str, dict[str, set[str]]], set[str]]:
    """R03-compatible local prompt overlap audit; no responses or official data are read."""
    summaries: dict[str, Any] = {}
    prompt_links: dict[str, dict[str, set[str]]] = {}
    text_sets: dict[str, set[str]] = {}
    names = [spec[0] for spec in PROMPT_FILE_SPECS]
    for spec in PROMPT_FILE_SPECS:
        summary, links = _load_prompt_file(spec)
        name = spec[0]
        summaries[name] = summary
        prompt_links[name] = links
        text_sets[name] = {text for values in links.values() for text in values}
    pairwise = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            pairwise.append(
                {
                    "prompt_source_a": left,
                    "prompt_source_b": right,
                    "normalized_prompt_text_overlap": int(len(text_sets[left] & text_sets[right])),
                }
            )
    reconstructed = text_sets.get("reconstructed_train_prompts", set())
    reconstructed_ids = set(prompt_links.get("reconstructed_train_prompts", {}))
    overlap_counts = {
        name: int(len(values & reconstructed))
        for name, values in sorted(text_sets.items())
        if name != "reconstructed_train_prompts"
    }
    audit = {
        "files": [summaries[name] for name in names],
        "cross_source_normalized_prompt_overlap_matrix": pairwise,
        "normalized_prompt_text_overlap_with_reconstructed_train_prompts": overlap_counts,
        "prompt_id_overlap_with_reconstructed_train_prompts": {
            name: int(len(set(prompt_links.get(name, {})) & reconstructed_ids))
            for name in sorted(prompt_links)
            if name != "reconstructed_train_prompts"
        },
        "reconstructed_train_prompt_count": int(len(reconstructed)),
        "privacy_contract": "Prompt texts are audited in memory and never written to artifacts.",
    }
    return audit, prompt_links, reconstructed


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for row in rows]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def _csv_bytes(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_value(row.get(key)) for key in columns})
    return stream.getvalue().encode("utf-8")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def _read_prompts_csv(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(reader):
            rows.append({"source_row_index": index, **row})
    return rows, columns


def _read_passages(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    frame = pd.read_parquet(path)
    columns = [str(column) for column in frame.columns]
    rows = frame.to_dict(orient="records")
    return rows, columns


def _safe_numeric_sum(values: Iterable[Any]) -> int | float | None:
    total = 0.0
    seen = False
    for value in values:
        if _is_null(value):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        total += numeric
        seen = True
    if not seen:
        return None
    return int(total) if total.is_integer() else total


def _language_hint(text: str | None) -> str | None:
    """Return a deterministic script-based hint without changing source text."""
    if not text:
        return None
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return "und"
    scripts = Counter()
    for character in letters:
        try:
            name = unicodedata.name(character)
        except ValueError:
            name = ""
        if "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name:
            scripts["cjk"] += 1
        elif "CYRILLIC" in name:
            scripts["cyrillic"] += 1
        elif "ARABIC" in name:
            scripts["arabic"] += 1
        elif "LATIN" in name:
            scripts["latin"] += 1
        else:
            scripts["other"] += 1
    most_common, count = scripts.most_common(1)[0]
    if count / len(letters) < 0.65:
        return "mixed-script"
    return {
        "cjk": "zh-or-ja-script",
        "cyrillic": "cyrillic-script",
        "arabic": "arabic-script",
        "latin": "latin-script",
        "other": "other-script",
    }[most_common]


def _detect_word_target(text: str | None) -> dict[str, Any] | None:
    """Extract only explicit numeric word-count phrases; never rewrite text."""
    if text is None:
        return None
    targets: list[dict[str, Any]] = []
    seen: set[tuple[str | None, int, int]] = set()
    for qualifier, lower, upper in WORD_TARGET_RE.findall(text):
        minimum = int(lower)
        maximum = int(upper) if upper else minimum
        normalized_qualifier = " ".join(qualifier.casefold().split()) or None
        key = (normalized_qualifier, minimum, maximum)
        if key in seen:
            continue
        seen.add(key)
        targets.append(
            {
                "minimum_words": minimum,
                "maximum_words": maximum,
                "qualifier": normalized_qualifier,
            }
        )
    return {
        "status": "DETERMINISTIC_REGEX_MATCH" if targets else "NOT_PRESENT_IN_PROMPT_TEXT",
        "unit": "words" if targets else None,
        "targets": targets,
    }


def _load_prompt_file_links() -> tuple[dict[str, Any], dict[str, dict[str, set[str]]], set[str]]:
    # This is R03's exact normalized prompt-source audit. It returns only
    # hashes-in-memory links and aggregate metadata; it writes no prompt text.
    return _prompt_file_audit()


def _collect_source_prompt_sets(
    links: Mapping[str, Mapping[str, set[str]]], reconstructed: set[str]
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    text_sets: dict[str, set[str]] = {}
    id_sets: dict[str, set[str]] = {}
    for source_name, prompt_links in links.items():
        text_sets[source_name] = {value for values in prompt_links.values() for value in values}
        id_sets[source_name] = set(prompt_links)
    specified_other_names = {
        "original_matched_regime_pilot",
        "rohan_passages_clean",
        "rohan_extra_claude",
        "rohan_extra_gpt_gemini",
    }
    other_texts = {name: text_sets.get(name, set()) for name in sorted(specified_other_names)}
    other_ids = {name: id_sets.get(name, set()) for name in sorted(specified_other_names)}
    return other_texts, other_ids, set(reconstructed)


def _source_structure_audit(
    prompt_columns: Sequence[str], passage_columns: Sequence[str], stats_keys: Sequence[str]
) -> dict[str, Any]:
    all_fields = {name.casefold() for name in (*prompt_columns, *passage_columns, *stats_keys)}
    checks = {
        "system_prompt": ("system_prompt", "NOT_PRESENT_IN_SOURCE"),
        "messages_array": ("messages", "NOT_PRESENT_IN_SOURCE"),
        "role_structure": ("role", "NOT_PRESENT_AS_STRUCTURED_SOURCE_FIELD"),
        "prompt_template": ("template", "NOT_PRESENT_AS_STRUCTURED_SOURCE_FIELD"),
        "word_target": ("word_target", "NOT_PRESENT_AS_STRUCTURED_SOURCE_FIELD"),
    }
    result: dict[str, Any] = {}
    for name, (needle, absent_status) in checks.items():
        present = any(needle in field_name for field_name in all_fields)
        result[name] = {
            "value": None,
            "status": "SOURCE_FIELD_PRESENT_VALUE_NOT_INFERRED" if present else absent_status,
        }
    result["checked_structures"] = [
        "prompts.csv header",
        "ntl_18model_passages.parquet columns",
        "stats.json keys",
        "README.md source metadata/schema",
    ]
    result["raw_prompt_content_interpreted_for_structure"] = False
    result["response_text_used_to_infer_prompt_configuration"] = False
    return result


def load_source_context(root: Path = PROJECT_ROOT) -> PromptBankContext:
    """Read every prompt CSV row and passage Parquet row without displaying text."""
    corpus_dir = root / "reproduction/data/n02-fast-smoke/ntl-18-model-corpus"
    prompt_path = corpus_dir / "prompts.csv"
    passage_path = corpus_dir / "ntl_18model_passages.parquet"
    readme_path = corpus_dir / "README.md"
    stats_path = corpus_dir / "stats.json"
    quarantine_path = root / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
    r03_manifest_path = root / "research/NTL-R03/artifacts/public_data_admission_manifest.json"
    required = (prompt_path, passage_path, readme_path, stats_path, quarantine_path, r03_manifest_path)
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Track B source files missing: " + ", ".join(missing))

    prompt_rows, prompt_columns = _read_prompts_csv(prompt_path)
    passage_rows, passage_columns = _read_passages(passage_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    readme = readme_path.read_text(encoding="utf-8")

    passage_hash = _file_sha256(passage_path)
    if passage_hash != EXPECTED_PASSAGES_SHA256:
        raise ValueError("ntl_18model_passages.parquet SHA-256 does not match the frozen R03 digest")
    if "CC BY 4.0" not in readme or "Anthropic Messages API" not in readme or "OpenRouter" not in readme:
        raise ValueError("corpus README is missing expected license or generation-source metadata")
    if GENERATION_DATE not in readme:
        raise ValueError("corpus README is missing the expected generation date")

    quarantine_payload = json.loads(quarantine_path.read_text(encoding="utf-8"))
    if (
        quarantine_payload.get("contains_raw_text") is not False
        or quarantine_payload.get("contains_unhashed_external_ids") is not False
    ):
        raise ValueError("R03 quarantine index does not satisfy its no-raw-text contract")
    quarantine_hashes = set(quarantine_payload.get("quarantined_row_hashes", []))
    linked_component_row_hashes: set[str] = set()
    for component in quarantine_payload.get("linked_tainted_components", []):
        if isinstance(component, list) and len(component) == 2 and isinstance(component[1], list):
            linked_component_row_hashes.update(str(value) for value in component[1])

    quarantine_row_indexes: set[int] = set()
    for index in range(len(passage_rows)):
        row_hash = _hash_text(f"ntl_18model_corpus::row-{index:08d}")
        if row_hash in quarantine_hashes:
            quarantine_row_indexes.add(index)

    r03_manifest = json.loads(r03_manifest_path.read_text(encoding="utf-8"))
    corpus_summary = next(
        (row for row in r03_manifest.get("sources", []) if row.get("source_key") == "ntl_18model_corpus"),
        None,
    )
    corpus_file_summary = r03_manifest.get("files", {}).get("ntl_18model_corpus", {})
    if corpus_summary is None:
        raise ValueError("R03 admission manifest lacks the NTL 18-model corpus source record")
    r03_counts = {
        key: int(corpus_summary[key])
        for key in (
            "row_count",
            "n_direct_official_hits",
            "n_linked_official_quarantined",
            "n_groups_quarantined",
            "n_direct_benchmark_exclusions",
            "n_component_benchmark_tainted_rows",
            "n_reconstructed_prompt_overlap_rows",
            "n_rows_quarantined",
        )
    }
    if (
        corpus_summary.get("file_sha256") != EXPECTED_PASSAGES_SHA256
        or corpus_file_summary.get("file_sha256") != EXPECTED_PASSAGES_SHA256
        or corpus_file_summary.get("row_count") != len(passage_rows)
        or r03_counts["row_count"] != len(passage_rows)
        or r03_counts["n_rows_quarantined"] != len(quarantine_row_indexes)
        or r03_counts["n_direct_official_hits"] + r03_counts["n_linked_official_quarantined"]
        != len(quarantine_row_indexes)
        or r03_counts["n_direct_benchmark_exclusions"] != 0
        or r03_counts["n_component_benchmark_tainted_rows"] != 0
        or r03_counts["n_reconstructed_prompt_overlap_rows"] != 0
    ):
        raise ValueError("Frozen R03 admission counts do not reconcile to the corpus quarantine hashes")
    quarantined_prompt_ids = {
        _as_source_string(passage_rows[index].get("prompt_id"))
        for index in quarantine_row_indexes
        if index < len(passage_rows)
    }
    if len(quarantined_prompt_ids) != r03_counts["n_groups_quarantined"]:
        raise ValueError("Frozen R03 quarantined prompt-group count does not reconcile to passage hashes")

    prompt_audit, prompt_links, reconstructed_texts = _load_prompt_file_links()
    other_texts, other_ids, reconstructed_texts = _collect_source_prompt_sets(prompt_links, reconstructed_texts)
    reconstructed_ids = set(prompt_links.get("reconstructed_train_prompts", {}))

    source_hashes = {
        "prompts.csv": _file_sha256(prompt_path),
        "ntl_18model_passages.parquet": passage_hash,
        "README.md": _file_sha256(readme_path),
        "stats.json": _file_sha256(stats_path),
        "quarantine_index.json": _file_sha256(quarantine_path),
        "public_data_admission_manifest.json": _file_sha256(r03_manifest_path),
    }
    source_structure = _source_structure_audit(prompt_columns, passage_columns, list(stats.keys()))
    source_metadata = {
        "source_id": SOURCE_ID,
        "source_version": SOURCE_VERSION,
        "license_status": LICENSE_STATUS,
        "generation_date": GENERATION_DATE,
        "block_api_source": dict(BLOCK_API_SOURCE),
        "passages_sha256_matches_frozen_r03": passage_hash == EXPECTED_PASSAGES_SHA256,
        "readme_mentions_length_format_constraints": "length/format constraints" in readme,
    }
    return PromptBankContext(
        prompt_rows=prompt_rows,
        passage_rows=passage_rows,
        prompt_csv_columns=prompt_columns,
        passage_columns=passage_columns,
        stats_keys=sorted(str(key) for key in stats),
        source_file_sha256=source_hashes,
        prompt_file_audit=prompt_audit,
        prompt_file_links=prompt_links,
        reconstructed_prompt_texts=reconstructed_texts,
        reconstructed_prompt_ids=reconstructed_ids,
        other_prompt_texts=other_texts,
        other_prompt_ids=other_ids,
        quarantine_hashes=quarantine_hashes,
        linked_component_row_hashes=linked_component_row_hashes,
        quarantine_row_indexes=quarantine_row_indexes,
        frozen_r03_counts={
            **r03_counts,
            "quarantined_rows_in_cross_source_linked_components": sum(
                _hash_text(f"ntl_18model_corpus::row-{index:08d}") in linked_component_row_hashes
                for index in quarantine_row_indexes
            ),
        },
        source_structure_audit=source_structure,
        source_prompt_metadata=source_metadata,
    )


def _canonical_id(block: str | None, prompt_id: str | None, row_index: int | None, suffix: str | None = None) -> str:
    safe_block = quote(block if block else "UNKNOWN_BLOCK", safe="-_.")
    safe_prompt_id = quote(prompt_id if prompt_id else f"ROW_{row_index if row_index is not None else 'UNKNOWN'}", safe="-_.")
    result = f"ntl18::{safe_block}::{safe_prompt_id}"
    if suffix:
        result += f"::{suffix}"
    return result


def _assemble_records(
    prompt_rows: Sequence[Mapping[str, Any]],
    passage_rows: Sequence[Mapping[str, Any]],
    *,
    quarantine_row_indexes: set[int],
    other_prompt_texts: Mapping[str, set[str]],
    other_prompt_ids: Mapping[str, set[str]],
    reconstructed_prompt_texts: set[str],
    reconstructed_prompt_ids: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    records_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records_by_id_block: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row_index, source_row in enumerate(prompt_rows):
        prompt_id = _as_source_string(source_row.get("prompt_id"))
        block = _as_source_string(source_row.get("block"))
        record = {
            "source_prompt_id": prompt_id,
            "block": block,
            "domain": _as_source_string(source_row.get("domain")),
            "topic": _as_source_string(source_row.get("topic")),
            "source_row_index": source_row.get("source_row_index", row_index),
            "csv_prompt": _as_source_string(source_row.get("prompt")),
            "passage_rows": [],
            "passage_row_indexes": [],
            "csv_record": True,
        }
        records.append(record)
        if prompt_id:
            records_by_id[prompt_id].append(record)
            records_by_id_block[(prompt_id, block or "")].append(record)

    passage_only_records: dict[tuple[str, str], dict[str, Any]] = {}
    for passage_index, passage in enumerate(passage_rows):
        prompt_id = _as_source_string(passage.get("prompt_id"))
        block = _as_source_string(passage.get("block"))
        target: dict[str, Any] | None = None
        if prompt_id:
            exact_matches = records_by_id_block.get((prompt_id, block or ""), [])
            id_matches = records_by_id.get(prompt_id, [])
            if exact_matches:
                target = exact_matches[0]
            elif id_matches:
                target = id_matches[0]
            else:
                key = (prompt_id, block or "")
                target = passage_only_records.get(key)
                if target is None:
                    target = {
                        "source_prompt_id": prompt_id,
                        "block": block,
                        "domain": _as_source_string(passage.get("domain")),
                        "topic": _as_source_string(passage.get("topic")),
                        "source_row_index": None,
                        "csv_prompt": None,
                        "passage_rows": [],
                        "passage_row_indexes": [],
                        "csv_record": False,
                    }
                    passage_only_records[key] = target
        else:
            key = (f"__MISSING_PROMPT_ID_{passage_index:08d}", block or "")
            target = passage_only_records.get(key)
            if target is None:
                target = {
                    "source_prompt_id": None,
                    "block": block,
                    "domain": _as_source_string(passage.get("domain")),
                    "topic": _as_source_string(passage.get("topic")),
                    "source_row_index": None,
                    "csv_prompt": None,
                    "passage_rows": [],
                    "passage_row_indexes": [],
                    "csv_record": False,
                }
                passage_only_records[key] = target
        target["passage_rows"].append(passage)
        target["passage_row_indexes"].append(passage_index)

    records.extend(passage_only_records[key] for key in sorted(passage_only_records))
    id_block_counts = Counter((record.get("source_prompt_id"), record.get("block")) for record in records)
    id_counts = Counter(record.get("source_prompt_id") for record in records if record.get("source_prompt_id"))
    for record in records:
        prompt_id = record.get("source_prompt_id")
        block = record.get("block")
        row_index = record.get("source_row_index")
        duplicate_key = (prompt_id, block)
        suffix = None
        if prompt_id and id_block_counts[duplicate_key] > 1:
            suffix = f"csvrow-{int(row_index):08d}" if row_index is not None else "passage-only"
        elif prompt_id and id_counts[prompt_id] > 1 and not record["csv_record"]:
            suffix = "passage-only"
        record["canonical_prompt_id"] = _canonical_id(block, prompt_id, row_index, suffix)

        csv_prompt = record.get("csv_prompt")
        passage_prompt_values = [_as_source_string(row.get("prompt")) for row in record["passage_rows"]]
        chosen_prompt = csv_prompt if _has_prompt_content(csv_prompt) else next(
            (value for value in passage_prompt_values if _has_prompt_content(value)), None
        )
        if chosen_prompt is None:
            chosen_prompt = csv_prompt if csv_prompt is not None else next(
                (value for value in passage_prompt_values if value is not None), None
            )
        record["source_prompt"] = chosen_prompt
        record["word_target"] = _detect_word_target(chosen_prompt)

        reasons: list[str] = []
        csv_usable = _has_prompt_content(csv_prompt)
        any_passage_usable = any(_has_prompt_content(value) for value in passage_prompt_values)
        if not record["csv_record"]:
            reasons.append("PROMPT_ID_MISSING_FROM_PROMPTS_CSV")
        if csv_prompt is None:
            reasons.append("PROMPT_FIELD_NULL_OR_ABSENT_IN_PROMPTS_CSV")
        elif csv_prompt == "":
            reasons.append("PROMPT_FIELD_EMPTY_IN_PROMPTS_CSV")
        elif not csv_prompt.strip():
            reasons.append("PROMPT_FIELD_WHITESPACE_ONLY_IN_PROMPTS_CSV")
        if not record["passage_rows"]:
            reasons.append("PROMPT_ID_MISSING_FROM_PASSAGES_PARQUET")
        if not passage_prompt_values:
            reasons.append("NO_PASSAGE_PROMPT_VALUE_AVAILABLE")
        for passage_value in passage_prompt_values:
            if passage_value is None:
                reasons.append("NULL_PASSAGE_PROMPT_VALUE")
            elif passage_value == "":
                reasons.append("EMPTY_PASSAGE_PROMPT_VALUE")
            elif not passage_value.strip():
                reasons.append("WHITESPACE_ONLY_PASSAGE_PROMPT_VALUE")
            if csv_prompt is not None and passage_value is not None and csv_prompt.encode("utf-8") != passage_value.encode("utf-8"):
                if _normalize_text(csv_prompt) == _normalize_text(passage_value):
                    reasons.append("WHITESPACE_OR_CASEFOLD_NORMALIZATION_DIFFERENCE")
                else:
                    reasons.append("PROMPT_TEXT_MISMATCH_BETWEEN_AUTHORITATIVE_SOURCES")
        blocks = {_as_source_string(row.get("block")) for row in record["passage_rows"]}
        if any(passage_block != block for passage_block in blocks):
            reasons.append("BLOCK_MISMATCH_BETWEEN_AUTHORITATIVE_SOURCES")
        if prompt_id and id_counts[prompt_id] > 1:
            variants = {
                (candidate.get("csv_prompt") if candidate.get("csv_prompt") is not None else "")
                for candidate in records_by_id.get(prompt_id, [])
            }
            if len(variants) > 1:
                reasons.append("SAME_ID_DIFFERENT_PROMPT_CONFLICT")
            elif len(records_by_id.get(prompt_id, [])) > 1:
                reasons.append("DUPLICATE_SOURCE_PROMPT_ID")
        reasons = sorted(set(reasons))
        if not (csv_usable or any_passage_usable):
            recovery = "MISSING_ORIGINAL_PROMPT"
        elif (
            csv_usable
            and bool(record["passage_rows"])
            and not reasons
            and len(records_by_id.get(prompt_id, [])) <= 1
        ):
            recovery = "RECOVERED_VERBATIM"
        else:
            recovery = "PARTIAL"
        record["prompt_recovery_status"] = recovery
        record["recovery_reasons"] = reasons
        hash_text = chosen_prompt if isinstance(chosen_prompt, str) else None
        record["exact_prompt_sha256"] = _hash_text(hash_text) if hash_text is not None else None
        normalized = _normalize_text(hash_text) if hash_text is not None else None
        record["normalized_prompt_sha256"] = _hash_text(normalized) if normalized is not None else None
        record["normalized_prompt"] = normalized

        record["quarantine_row_indexes"] = [
            index for index in record["passage_row_indexes"] if index in quarantine_row_indexes
        ]
        record["n_r03_quarantined_rows"] = len(record["quarantine_row_indexes"])
        record["cross_source_prompt_overlap_sources"] = sorted(
            source_name
            for source_name, normalized_set in other_prompt_texts.items()
            if normalized is not None and normalized in normalized_set
        )
        record["cross_source_prompt_id_overlap_sources"] = sorted(
            source_name
            for source_name, id_set in other_prompt_ids.items()
            if prompt_id is not None and prompt_id in id_set
        )
        record["reconstructed_prompt_overlap"] = bool(
            (normalized is not None and normalized in reconstructed_prompt_texts)
            or (prompt_id is not None and prompt_id in reconstructed_prompt_ids)
        )
        reasons_for_quarantine: list[str] = []
        if record["n_r03_quarantined_rows"]:
            reasons_for_quarantine.append("R03_FROZEN_QUARANTINED_ROW_HASH")
            reasons_for_quarantine.append("PER_PROMPT_DIRECT_VS_LINKED_SPLIT_NOT_PRESENT_IN_FROZEN_INDEX")
        if record["reconstructed_prompt_overlap"]:
            reasons_for_quarantine.append("RECONSTRUCTED_TRAIN_PROMPT_ID_OR_NORMALIZED_TEXT_OVERLAP")
        if record["cross_source_prompt_overlap_sources"] or record["cross_source_prompt_id_overlap_sources"]:
            names = sorted(
                set(record["cross_source_prompt_overlap_sources"])
                | set(record["cross_source_prompt_id_overlap_sources"])
            )
            reasons_for_quarantine.append("OTHER_LOCAL_PROMPT_SOURCE_OVERLAP:" + ",".join(names))
        record["quarantine_reasons"] = reasons_for_quarantine
        record["quarantined_before_duplicate_closure"] = bool(reasons_for_quarantine)

    normalized_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("normalized_prompt_sha256") and record.get("normalized_prompt"):
            normalized_groups[record["normalized_prompt_sha256"]].append(record)
    for group in normalized_groups.values():
        if any(record["quarantined_before_duplicate_closure"] for record in group):
            for record in group:
                if not record["quarantined_before_duplicate_closure"]:
                    record["quarantine_reasons"].append("NORMALIZED_EQUIVALENT_TO_QUARANTINED_PROMPT")
                record["is_quarantined"] = True
        else:
            for record in group:
                record["is_quarantined"] = False
    for record in records:
        record.setdefault("is_quarantined", record["quarantined_before_duplicate_closure"])
        record["quarantine_reasons"] = sorted(set(record["quarantine_reasons"]))
        record["quarantine_status"] = (
            WITHHELD_REASON if record["is_quarantined"] else "NOT_QUARANTINED_BY_CHECKED_SOURCES"
        )
        record["quarantine_reason"] = ";".join(record["quarantine_reasons"]) if record["quarantine_reasons"] else ""

        block = record.get("block")
        generated_rows = record["passage_rows"]
        model_counts: Counter[str] = Counter()
        for passage in generated_rows:
            model = _as_source_string(passage.get("model"))
            if model in CANONICAL_LABELS:
                model_counts[model] += 1
        record["model_row_counts"] = {label: model_counts[label] for label in CANONICAL_LABELS if model_counts[label]}
        observed = [label for label in CANONICAL_LABELS if model_counts[label] > 0]
        record["covered_models"] = [] if record["is_quarantined"] else observed
        record["quarantined_models"] = observed if record["is_quarantined"] else []
        record["missing_models"] = [label for label in CANONICAL_LABELS if model_counts[label] == 0]
        record["coverage_status_by_model"] = {
            label: (
                "MISSING_NOT_GENERATED"
                if model_counts[label] == 0
                else "PRESENT_QUARANTINED"
                if record["is_quarantined"]
                else "PRESENT_UNTAMPERED"
            )
            for label in CANONICAL_LABELS
        }
        record["existing_generation_metadata"] = {
            "generation_date": GENERATION_DATE,
            "api_source": BLOCK_API_SOURCE.get(block, "NOT_PRESENT_IN_SOURCE"),
            "generation_row_count": len(generated_rows),
            "generation_rows_by_model": {label: model_counts[label] for label in CANONICAL_LABELS if model_counts[label]},
            "in_tokens_sum": _safe_numeric_sum(row.get("in_tokens") for row in generated_rows),
            "out_tokens_sum": _safe_numeric_sum(row.get("out_tokens") for row in generated_rows),
            "think_tokens_sum": _safe_numeric_sum(row.get("think_tokens") for row in generated_rows),
            "in_tokens_non_null_rows": sum(not _is_null(row.get("in_tokens")) for row in generated_rows),
            "out_tokens_non_null_rows": sum(not _is_null(row.get("out_tokens")) for row in generated_rows),
            "think_tokens_non_null_rows": sum(not _is_null(row.get("think_tokens")) for row in generated_rows),
        }

    return records


def _duplicate_group_rows(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    rows: list[dict[str, Any]] = []
    normalized_members: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    exact_members: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_source_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        exact_hash = record.get("exact_prompt_sha256")
        normalized_hash = record.get("normalized_prompt_sha256")
        source_id = record.get("source_prompt_id")
        if exact_hash and record.get("normalized_prompt"):
            exact_members[str(exact_hash)].append(record)
        if normalized_hash and record.get("normalized_prompt"):
            normalized_members[str(normalized_hash)].append(record)
        if source_id:
            by_source_id[str(source_id)].append(record)

    duplicate_secondary_by_group: dict[str, set[str]] = {}

    def add_row(kind: str, members: Sequence[Mapping[str, Any]], *, exact_hash: str = "", normalized_hash: str = "") -> None:
        ordered = sorted(
            members,
            key=lambda record: (
                record.get("source_row_index") is None,
                record.get("source_row_index") if record.get("source_row_index") is not None else 0,
                str(record.get("canonical_prompt_id", "")),
            ),
        )
        blocks = sorted({str(record.get("block") or "") for record in ordered})
        source_ids = sorted({str(record.get("source_prompt_id")) for record in ordered if record.get("source_prompt_id")})
        canonical_ids = [str(record.get("canonical_prompt_id")) for record in ordered]
        scope = "CROSS_BLOCK" if len(blocks) > 1 else "WITHIN_BLOCK"
        if kind == "SAME_ID_DIFFERENT_PROMPT_CONFLICT":
            scope = "ID_CONFLICT"
        group_basis = normalized_hash or exact_hash or ("::".join(source_ids))
        group_id = _hash_text(f"{kind}::{group_basis}")
        rows.append(
            {
                "duplicate_group_id": group_id,
                "duplicate_kind": kind,
                "scope": scope,
                "exact_prompt_sha256": exact_hash or "",
                "normalized_prompt_sha256": normalized_hash or "",
                "canonical_prompt_ids": canonical_ids,
                "source_prompt_ids": source_ids,
                "blocks": blocks,
                "n_records": len(ordered),
            }
        )

    for exact_hash, members in sorted(exact_members.items()):
        if len(members) > 1:
            add_row("EXACT_DUPLICATE", members, exact_hash=exact_hash)
    for normalized_hash, members in sorted(normalized_members.items()):
        if len(members) > 1:
            add_row("NORMALIZED_DUPLICATE", members, normalized_hash=normalized_hash)
            duplicate_secondary_by_group[normalized_hash] = {
                str(record["canonical_prompt_id"]) for record in members
            }
        source_prompt_ids = {str(record.get("source_prompt_id")) for record in members if record.get("source_prompt_id")}
        if len(source_prompt_ids) > 1:
            add_row("SAME_PROMPT_MULTIPLE_IDS", members, normalized_hash=normalized_hash)
    for source_id, members in sorted(by_source_id.items()):
        exact_hashes = {str(record.get("exact_prompt_sha256")) for record in members if record.get("exact_prompt_sha256")}
        if len(exact_hashes) > 1:
            add_row("SAME_ID_DIFFERENT_PROMPT_CONFLICT", members, exact_hash=";".join(sorted(exact_hashes)))
    rows.sort(key=lambda row: (row["duplicate_kind"], row["scope"], row["duplicate_group_id"]))
    return rows, duplicate_secondary_by_group


def _record_sort_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    source_index = record.get("source_row_index")
    return (
        source_index is None,
        source_index if source_index is not None else 0,
        str(record.get("block") or ""),
        str(record.get("source_prompt_id") or ""),
        str(record.get("canonical_prompt_id") or ""),
    )


def _render_readme(manifest: Mapping[str, Any]) -> bytes:
    source_counts = manifest["source_counts"]
    recovery = manifest["prompt_recovery_counts"]
    quarantine = manifest["quarantine_counts"]
    future = manifest["future_collection_counts"]
    prompt_scan = manifest["source_structure_audit"]["prompt_text_scan"]
    text = f"""# NTL-R05B-DATA01 Track B Prompt Bank

This directory contains a private local prompt inventory recovered from `{SOURCE_ID}`. The corpus README declares CC BY 4.0 for author-written prompts. That license does not resolve upstream provider Terms of Use; every response remains `UNVERIFIED_UNADMITTED` and zero corpus responses enter training.

## Source and recovery

- Source files: `prompts.csv` and `ntl_18model_passages.parquet`; the Parquet digest matches the frozen R03 SHA-256.
- `prompts.csv` rows: {source_counts['prompts_csv_rows']}; Parquet passage rows inspected: {source_counts['passages_parquet_rows']}.
- Recovery: {recovery['RECOVERED_VERBATIM']} `RECOVERED_VERBATIM`, {recovery['PARTIAL']} `PARTIAL`, {recovery['MISSING_ORIGINAL_PROMPT']} `MISSING_ORIGINAL_PROMPT`.
- Each retained `user_prompt` is the exact decoded UTF-8 field value. Exact and normalized SHA-256 values are both recorded; normalization is only for comparison and never overwrites the prompt.
- No structured system prompt, messages array, role order, or prompt template is supplied by the source schema. A deterministic scan of prompt strings found explicit numeric word targets in {prompt_scan['prompts_with_explicit_word_target']} records; detected values are recorded as metadata without changing prompt text. No role serialization or template placeholders were detected. Nothing is inferred from passage responses.

## Quarantine and coverage

- The frozen R03 quarantine index withholds {quarantine['r03_quarantined_passage_rows']} passage rows across {quarantine['r03_quarantined_prompt_groups']} prompt groups. Its admission manifest reports {quarantine['r03_direct_official_hit_rows']} direct and {quarantine['r03_linked_official_quarantined_rows']} linked official rows as corpus-level totals only; per-prompt index records contain only frozen row-hash counts because the artifacts do not tag direct versus linked rows individually. A prompt is withheld if any passage row is quarantined; normalized duplicates inherit that withholding.
- Quarantined prompt text is set to `null` in JSONL inventories. Index files contain hashes and IDs, never raw prompt text. `future_collection_plan.jsonl` contains only recovered, unique, non-quarantined prompts and is not an executable API queue.
- Future collection remains `{future['collection_status']}`. No API or AnyRouter request has been made; provider choice and user authorization are pending.
- Coverage matrix statuses distinguish unverified present rows, quarantined present rows, and labels not generated in this block. Missing model lists use exactly the 18 canonical labels.

## Files

- `prompt_inventory.jsonl`: complete prompt records and model coverage. Unquarantined `user_prompt` values are private raw prompt assets.
- `prompt_inventory_index.csv`: metadata and hashes only; quarantined rows suppress secondary metadata as an additional privacy measure.
- `claude_block_prompt_inventory.jsonl`: exact Claude-block subset; informational inventory, not a send queue.
- `prompt_missing_model_matrix.csv`: one prompt per row and one status column per canonical model.
- `future_collection_plan.jsonl`: deduplicated prompt-only candidates with missing model labels and pending authorization status.
- `missing_prompts.csv`: incomplete or unrecoverable source reconciliations; contains reasons and source names but no prompt text.
- `duplicate_prompt_groups.csv`: exact, normalized, cross-block, same-ID conflict, and same-prompt/multiple-ID groups; hashes and IDs only.
- `quarantine_prompt_index.csv`: quarantined IDs, hashes, block, row counts, and reason; no prompt text.
- `prompt_bank_manifest.json`: conservation, audit, source, and artifact hash summary.

## Privacy and packaging

Raw prompt JSONLs are controlled private local assets in `research/NTL-R05B-DATA01/prompt_bank/`. **Never add this directory or its raw prompt JSONLs to an external report ZIP.** Do not send prompts to a provider until separate provider and user authorization is recorded.
"""
    return text.encode("utf-8")


def build_artifacts_from_rows(
    prompt_rows: Sequence[Mapping[str, Any]],
    passage_rows: Sequence[Mapping[str, Any]],
    *,
    quarantined_row_hashes: Iterable[str] = (),
    other_prompt_texts: Mapping[str, set[str]] | None = None,
    other_prompt_ids: Mapping[str, set[str]] | None = None,
    reconstructed_prompt_texts: Iterable[str] = (),
    reconstructed_prompt_ids: Iterable[str] = (),
    source_file_sha256: Mapping[str, str] | None = None,
    prompt_file_audit: Mapping[str, Any] | None = None,
    source_structure_audit: Mapping[str, Any] | None = None,
    frozen_r03_counts: Mapping[str, Any] | None = None,
) -> dict[str, bytes]:
    """Pure deterministic renderer used by the CLI and synthetic tests."""
    q_hashes = set(quarantined_row_hashes)
    q_indexes = {
        index
        for index in range(len(passage_rows))
        if _hash_text(f"ntl_18model_corpus::row-{index:08d}") in q_hashes
    }
    other_texts = {key: set(values) for key, values in (other_prompt_texts or {}).items()}
    other_ids = {key: set(values) for key, values in (other_prompt_ids or {}).items()}
    records = _assemble_records(
        prompt_rows,
        passage_rows,
        quarantine_row_indexes=q_indexes,
        other_prompt_texts=other_texts,
        other_prompt_ids=other_ids,
        reconstructed_prompt_texts=set(reconstructed_prompt_texts),
        reconstructed_prompt_ids=set(reconstructed_prompt_ids),
    )
    return _render_artifacts(
        records,
        prompt_rows=prompt_rows,
        passage_rows=passage_rows,
        quarantine_row_indexes=q_indexes,
        linked_component_row_hashes=set(),
        source_file_sha256=dict(source_file_sha256 or {}),
        prompt_file_audit=dict(prompt_file_audit or {}),
        source_structure_audit=dict(source_structure_audit or {}),
        frozen_r03_counts=dict(frozen_r03_counts or {}),
    )


def _render_artifacts(
    records: Sequence[dict[str, Any]],
    *,
    prompt_rows: Sequence[Mapping[str, Any]],
    passage_rows: Sequence[Mapping[str, Any]],
    quarantine_row_indexes: set[int],
    linked_component_row_hashes: set[str],
    source_file_sha256: Mapping[str, str],
    prompt_file_audit: Mapping[str, Any],
    source_structure_audit: Mapping[str, Any],
    frozen_r03_counts: Mapping[str, Any],
) -> dict[str, bytes]:
    ordered_records = sorted(records, key=_record_sort_key)
    r03_direct_aggregate = frozen_r03_counts.get("n_direct_official_hits")
    r03_linked_aggregate = frozen_r03_counts.get("n_linked_official_quarantined")
    if isinstance(r03_direct_aggregate, int) and isinstance(r03_linked_aggregate, int):
        r03_reason_scope = (
            f"FROZEN_R03_CORPUS_AGGREGATE_{r03_direct_aggregate}_DIRECT_{r03_linked_aggregate}_LINKED"
        )
    else:
        r03_reason_scope = "SYNTHETIC_TEST_ROW_HASH_ONLY_SPLIT_UNAVAILABLE"
    duplicate_rows, duplicate_groups = _duplicate_group_rows(ordered_records)
    normalized_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in ordered_records:
        if record.get("normalized_prompt_sha256") and record.get("normalized_prompt"):
            normalized_members[record["normalized_prompt_sha256"]].append(record)
    representative_ids: set[str] = set()
    secondary_ids: set[str] = set()
    for normalized_hash, group in normalized_members.items():
        ordered_group = sorted(group, key=_record_sort_key)
        if len(ordered_group) > 1:
            # The representative is selected only from a clean recovered row;
            # if every member is withheld or incomplete, no collection candidate exists.
            eligible = [
                record
                for record in ordered_group
                if record["prompt_recovery_status"] == "RECOVERED_VERBATIM" and not record["is_quarantined"]
            ]
            if eligible and not any(record["is_quarantined"] for record in ordered_group):
                representative = eligible[0]
                representative_ids.add(representative["canonical_prompt_id"])
                secondary_ids.update(
                    record["canonical_prompt_id"] for record in eligible[1:]
                )
            else:
                secondary_ids.update(
                    record["canonical_prompt_id"]
                    for record in ordered_group
                    if record["prompt_recovery_status"] == "RECOVERED_VERBATIM" and not record["is_quarantined"]
                )
        elif ordered_group:
            singleton = ordered_group[0]
            if singleton["prompt_recovery_status"] == "RECOVERED_VERBATIM" and not singleton["is_quarantined"]:
                representative_ids.add(singleton["canonical_prompt_id"])

    recovery_counts = Counter(record["prompt_recovery_status"] for record in ordered_records)
    fate_counts = Counter()
    for record in ordered_records:
        if record["prompt_recovery_status"] != "RECOVERED_VERBATIM":
            record["disposition"] = "INCOMPLETE_RECOVERY_NOT_CANDIDATE"
            fate_counts["unrecoverable"] += 1
        elif record["is_quarantined"]:
            record["disposition"] = "QUARANTINED_WITHHELD"
            fate_counts["quarantined"] += 1
        elif record["canonical_prompt_id"] in secondary_ids:
            record["disposition"] = "DUPLICATE_SECONDARY_NOT_CANDIDATE"
            fate_counts["duplicate_secondary"] += 1
        else:
            record["disposition"] = "UNADMITTED_UNIQUE_PROMPT_CANDIDATE"
            fate_counts["candidate"] += 1

    # Build the prompt inventory records. The raw text remains unchanged and
    # is nulled only when source recovery failed or the prompt is quarantined.
    inventory: list[dict[str, Any]] = []
    inventory_by_id: dict[str, dict[str, Any]] = {}
    present_matrix_rows = 0
    for record in ordered_records:
        original_text = record.get("source_prompt")
        user_prompt = original_text if isinstance(original_text, str) and record["prompt_recovery_status"] != "MISSING_ORIGINAL_PROMPT" and not record["is_quarantined"] else None
        if record["is_quarantined"]:
            covered_models: list[str] = []
            quarantined_models = [label for label in CANONICAL_LABELS if record["model_row_counts"].get(label, 0)]
        else:
            covered_models = [label for label in CANONICAL_LABELS if record["model_row_counts"].get(label, 0)]
            quarantined_models = []
        missing_models = [label for label in CANONICAL_LABELS if record["model_row_counts"].get(label, 0) == 0]
        present_matrix_rows += len(covered_models) + len(quarantined_models)
        source_text = original_text if isinstance(original_text, str) else None
        matrix_statuses = record["coverage_status_by_model"]
        if record["is_quarantined"]:
            matrix_statuses = {
                label: "MISSING_NOT_GENERATED"
                if record["model_row_counts"].get(label, 0) == 0
                else "PRESENT_QUARANTINED"
                for label in CANONICAL_LABELS
            }
        char_len = len(source_text) if source_text is not None else None
        word_count = len(source_text.split()) if source_text is not None else None
        item = {
            "canonical_prompt_id": record["canonical_prompt_id"],
            "source_prompt_id": record.get("source_prompt_id"),
            "source_id": SOURCE_ID,
            "source_version": SOURCE_VERSION,
            "source_row_index": record.get("source_row_index"),
            "block": record.get("block"),
            "domain": record.get("domain"),
            "topic": record.get("topic"),
            "user_prompt": user_prompt,
            "system_prompt": None,
            "messages_array": None,
            "role_order": None,
            "prompt_template": None,
            "word_target": None if record["is_quarantined"] else record.get("word_target"),
            "detected_language_hint": _language_hint(source_text),
            "char_len": char_len,
            "word_count": word_count,
            "has_newline": bool("\n" in source_text) if source_text is not None else None,
            "exact_prompt_sha256": record.get("exact_prompt_sha256"),
            "normalized_prompt_sha256": record.get("normalized_prompt_sha256"),
            "prompt_recovery_status": record["prompt_recovery_status"],
            "covered_models": covered_models,
            "quarantined_models": quarantined_models,
            "missing_models": missing_models,
            "missing_target_models": missing_models,
            "existing_generation_metadata": record["existing_generation_metadata"],
            "license_status": LICENSE_STATUS,
            "response_trust_status": "UNVERIFIED_UNADMITTED",
            "quarantine_status": record["quarantine_status"],
            "quarantine_reason": record["quarantine_reason"],
            "n_r03_quarantined_rows": record["n_r03_quarantined_rows"],
            "raw_text_withheld_reason": WITHHELD_REASON if record["is_quarantined"] else None,
            "cross_source_prompt_overlap_sources": record["cross_source_prompt_overlap_sources"],
            "cross_source_prompt_id_overlap_sources": record["cross_source_prompt_id_overlap_sources"],
            "recovery_reasons": record["recovery_reasons"],
            "coverage_status_by_model": matrix_statuses,
            "disposition": record["disposition"],
        }
        inventory.append(item)
        inventory_by_id[record["canonical_prompt_id"]] = item

    # When a duplicate group includes only incomplete rows, it contributes to
    # the unrecoverable class. A clean eligible duplicate representative is
    # emitted once in the future plan.
    future_plan: list[dict[str, Any]] = []
    for record in ordered_records:
        if record["prompt_recovery_status"] != "RECOVERED_VERBATIM":
            continue
        if record["canonical_prompt_id"] not in representative_ids:
            continue
        item = inventory_by_id[record["canonical_prompt_id"]]
        if item["user_prompt"] is None or record["is_quarantined"]:
            continue
        if not item["missing_target_models"]:
            continue
        future_plan.append(
            {
                "canonical_prompt_id": item["canonical_prompt_id"],
                "source_prompt_id": item["source_prompt_id"],
                "source_id": SOURCE_ID,
                "source_version": SOURCE_VERSION,
                "block": item["block"],
                "domain": item["domain"],
                "topic": item["topic"],
                "user_prompt": item["user_prompt"],
                "exact_prompt_sha256": item["exact_prompt_sha256"],
                "normalized_prompt_sha256": item["normalized_prompt_sha256"],
                "missing_target_models": item["missing_target_models"],
                "original_generation_metadata": item["existing_generation_metadata"],
                "target_channel": "PENDING_AUTHORIZED_PROVIDER",
                "collection_status": "PENDING_PROVIDER_AND_USER_AUTHORIZATION",
            }
        )

    index_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    for record in ordered_records:
        item = inventory_by_id[record["canonical_prompt_id"]]
        is_quarantined = record["is_quarantined"]
        index_rows.append(
            {
                "canonical_prompt_id": item["canonical_prompt_id"],
                "source_prompt_id": item["source_prompt_id"],
                "block": item["block"],
                "domain": "" if is_quarantined else item["domain"],
                "topic": "" if is_quarantined else item["topic"],
                "exact_prompt_sha256": item["exact_prompt_sha256"],
                "normalized_prompt_sha256": item["normalized_prompt_sha256"],
                "prompt_recovery_status": "" if is_quarantined else item["prompt_recovery_status"],
                "n_covered_models": "" if is_quarantined else len(item["covered_models"]),
                "n_quarantined_models": "" if is_quarantined else len(item["quarantined_models"]),
                "n_missing_models": "" if is_quarantined else len(item["missing_models"]),
                "covered_models": "" if is_quarantined else item["covered_models"],
                "missing_models": "" if is_quarantined else item["missing_models"],
                "source_id": "" if is_quarantined else SOURCE_ID,
                "quarantine_status": item["quarantine_status"],
                "disposition": item["quarantine_reason"] if is_quarantined else item["disposition"],
            }
        )
        statuses = {
            label: (
                "PRESENT_UNVERIFIED"
                if item["coverage_status_by_model"][label] == "PRESENT_UNTAMPERED"
                else item["coverage_status_by_model"][label]
            )
            for label in CANONICAL_LABELS
        }
        unverified_count = sum(statuses[label] == "PRESENT_UNVERIFIED" for label in CANONICAL_LABELS)
        quarantined_count = sum(statuses[label] == "PRESENT_QUARANTINED" for label in CANONICAL_LABELS)
        missing_count = sum(statuses[label] == "MISSING_NOT_GENERATED" for label in CANONICAL_LABELS)
        matrix_row = {
            "canonical_prompt_id": item["canonical_prompt_id"],
            "source_prompt_id": item["source_prompt_id"],
            "block": item["block"],
            "disposition": item["disposition"],
            "n_present_unverified": unverified_count,
            "n_present_quarantined": quarantined_count,
            "n_missing": missing_count,
        }
        matrix_row.update({f"status_{label}": statuses[label] for label in CANONICAL_LABELS})
        matrix_rows.append(matrix_row)
        if is_quarantined:
            quarantine_rows.append(
                {
                    "canonical_prompt_id": item["canonical_prompt_id"],
                    "source_prompt_id": item["source_prompt_id"],
                    "block": item["block"],
                    "exact_prompt_sha256": item["exact_prompt_sha256"],
                    "normalized_prompt_sha256": item["normalized_prompt_sha256"],
                    "n_r03_quarantined_rows": item["n_r03_quarantined_rows"],
                    "frozen_r03_reason_scope": r03_reason_scope,
                    "quarantine_reason": item["quarantine_reason"],
                }
            )
        if item["prompt_recovery_status"] != "RECOVERED_VERBATIM":
            missing_rows.append(
                {
                    "canonical_prompt_id": item["canonical_prompt_id"],
                    "source_prompt_id": item["source_prompt_id"],
                    "block": item["block"],
                    "source_row_index": item["source_row_index"],
                    "prompt_recovery_status": item["prompt_recovery_status"],
                    "reason": ";".join(record["recovery_reasons"]) or "PROMPT_NOT_FULLY_CROSS_CHECKED",
                    "authoritative_sources_checked": ["prompts.csv", "ntl_18model_passages.parquet"],
                    "exact_prompt_sha256": item["exact_prompt_sha256"],
                    "normalized_prompt_sha256": item["normalized_prompt_sha256"],
                    "prompts_csv_text_present": _has_prompt_content(record.get("csv_prompt")),
                    "passages_parquet_text_present": any(
                        _has_prompt_content(_as_source_string(row.get("prompt"))) for row in record["passage_rows"]
                    ),
                }
            )

    claude_inventory = [item for item in inventory if item["block"] == "claude_5models"]
    recovered_records = [record for record in ordered_records if record["prompt_recovery_status"] == "RECOVERED_VERBATIM"]
    recovered_hashes = [record["exact_prompt_sha256"] for record in recovered_records if record["exact_prompt_sha256"]]
    normalized_hashes = [record["normalized_prompt_sha256"] for record in ordered_records if record.get("normalized_prompt_sha256")]

    csv_id_to_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in prompt_rows:
        value = _as_source_string(row.get("prompt_id"))
        if value:
            csv_id_to_rows[value].append(row)
    passage_id_to_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in passage_rows:
        value = _as_source_string(row.get("prompt_id"))
        if value:
            passage_id_to_rows[value].append(row)
    csv_ids = set(csv_id_to_rows)
    passage_ids = set(passage_id_to_rows)
    prompt_text_pairs = 0
    exact_text_matches = 0
    text_mismatches = 0
    whitespace_differences = 0
    null_or_empty_passage_prompt_values = 0
    null_or_empty_csv_prompt_values = 0
    block_mismatches = 0
    for prompt_id in sorted(csv_ids | passage_ids):
        csv_for_id = csv_id_to_rows.get(prompt_id, [])
        passage_for_id = passage_id_to_rows.get(prompt_id, [])
        csv_prompts = [_as_source_string(row.get("prompt")) for row in csv_for_id]
        passage_prompts = [_as_source_string(row.get("prompt")) for row in passage_for_id]
        null_or_empty_csv_prompt_values += sum(not _has_prompt_content(value) for value in csv_prompts)
        null_or_empty_passage_prompt_values += sum(not _has_prompt_content(value) for value in passage_prompts)
        csv_blocks = {_as_source_string(row.get("block")) for row in csv_for_id}
        passage_blocks = {_as_source_string(row.get("block")) for row in passage_for_id}
        if csv_blocks and passage_blocks and csv_blocks != passage_blocks:
            block_mismatches += 1
        for csv_prompt in csv_prompts:
            for passage_prompt in passage_prompts:
                if csv_prompt is None or passage_prompt is None:
                    continue
                prompt_text_pairs += 1
                if csv_prompt.encode("utf-8") == passage_prompt.encode("utf-8"):
                    exact_text_matches += 1
                else:
                    text_mismatches += 1
                    if _normalize_text(csv_prompt) == _normalize_text(passage_prompt):
                        whitespace_differences += 1

    exact_by_block: dict[str, set[str]] = defaultdict(set)
    normalized_by_block: dict[str, set[str]] = defaultdict(set)
    id_variant_texts: dict[str, set[str]] = defaultdict(set)
    normalized_prompt_to_ids: dict[str, set[str]] = defaultdict(set)
    for record in ordered_records:
        block = str(record.get("block") or "")
        if record.get("exact_prompt_sha256") and record.get("normalized_prompt"):
            exact_by_block[block].add(record["exact_prompt_sha256"])
        if record.get("normalized_prompt_sha256") and record.get("normalized_prompt"):
            normalized_by_block[block].add(record["normalized_prompt_sha256"])
        if record.get("source_prompt_id") and record.get("exact_prompt_sha256") and record.get("normalized_prompt"):
            id_variant_texts[str(record["source_prompt_id"])].add(record["exact_prompt_sha256"])
            normalized_prompt_to_ids[record["normalized_prompt_sha256"]].add(str(record["source_prompt_id"]))
    cross_block_exact = len(exact_by_block.get("claude_5models", set()) & exact_by_block.get("other_13models", set()))
    cross_block_normalized = len(
        normalized_by_block.get("claude_5models", set()) & normalized_by_block.get("other_13models", set())
    )
    same_id_conflicts = sum(len(values) > 1 for values in id_variant_texts.values())
    same_prompt_multiple_ids = sum(len(values) > 1 for values in normalized_prompt_to_ids.values())
    within_normalized_groups = sum(
        len({str(record.get("block") or "") for record in group}) == 1 and len(group) > 1
        for group in normalized_members.values()
    )
    cross_normalized_groups = sum(
        len({str(record.get("block") or "") for record in group}) > 1 and len(group) > 1
        for group in normalized_members.values()
    )

    source_counts = {
        "prompts_csv_rows": len(prompt_rows),
        "passages_parquet_rows": len(passage_rows),
        "prompts_csv_unique_prompt_ids": len(csv_ids),
        "passages_parquet_unique_prompt_ids": len(passage_ids),
        "prompt_inventory_record_count": len(ordered_records),
        "prompt_ids_only_in_prompts_csv": len(csv_ids - passage_ids),
        "prompt_ids_only_in_passages_parquet": len(passage_ids - csv_ids),
        "prompt_text_comparison_pairs": prompt_text_pairs,
        "byte_for_byte_prompt_matches": exact_text_matches,
        "prompt_text_mismatches": text_mismatches,
        "whitespace_or_casefold_only_mismatches": whitespace_differences,
        "null_or_empty_prompt_values_in_prompts_csv": null_or_empty_csv_prompt_values,
        "null_or_empty_prompt_values_in_passages_parquet": null_or_empty_passage_prompt_values,
        "prompt_id_block_mismatch_count": block_mismatches,
        "same_id_different_prompt_conflict_count": same_id_conflicts,
        "same_prompt_multiple_ids_conflict_count": same_prompt_multiple_ids,
    }
    quarantine_passage_rows_for_records = {
        index
        for record in ordered_records
        if record["is_quarantined"]
        for index in record["passage_row_indexes"]
    }
    quarantine_counts = {
        "quarantined_prompt_count": sum(record["is_quarantined"] for record in ordered_records),
        "r03_quarantined_passage_rows": len(quarantine_row_indexes),
        "r03_quarantined_prompt_groups": frozen_r03_counts.get("n_groups_quarantined"),
        "r03_direct_official_hit_rows": r03_direct_aggregate,
        "r03_linked_official_quarantined_rows": r03_linked_aggregate,
        "per_prompt_direct_vs_linked_split": "NOT_PRESENT_IN_FROZEN_R03_ARTIFACTS",
        "per_prompt_r03_quarantine_row_count_available": True,
        "frozen_r03_reason_scope": r03_reason_scope,
        "quarantined_rows_in_cross_source_linked_components": len(
            {
                index
                for index in quarantine_row_indexes
                if _hash_text(f"ntl_18model_corpus::row-{index:08d}") in linked_component_row_hashes
            }
        ),
        "passage_rows_withheld_after_prompt_level_closure": len(quarantine_passage_rows_for_records),
    }

    future_missing_cells = sum(len(item["missing_target_models"]) for item in future_plan)
    future_counts = {
        "candidate_prompt_count": len(future_plan),
        "missing_target_cell_count": future_missing_cells,
        "collection_status": "PENDING_PROVIDER_AND_USER_AUTHORIZATION",
        "target_channel": "PENDING_AUTHORIZED_PROVIDER",
        "responses_admitted_to_training": 0,
        "api_calls_executed": 0,
        "anyrouter_requests_executed": 0,
    }
    exact_hashes = {
        record["exact_prompt_sha256"]
        for record in ordered_records
        if record.get("exact_prompt_sha256") and record.get("normalized_prompt")
    }
    normalized_hash_set = {
        record["normalized_prompt_sha256"]
        for record in ordered_records
        if record.get("normalized_prompt_sha256") and record.get("normalized_prompt")
    }
    candidate_count = fate_counts["candidate"]
    duplicate_secondary_count = fate_counts["duplicate_secondary"]
    quarantined_fate_count = fate_counts["quarantined"]
    unrecoverable_count = fate_counts["unrecoverable"]
    total_prompts = len(ordered_records)
    present_unverified_cells = sum(int(row["n_present_unverified"]) for row in matrix_rows)
    present_quarantined_cells = sum(int(row["n_present_quarantined"]) for row in matrix_rows)
    missing_model_cells = sum(int(row["n_missing"]) for row in matrix_rows)
    conservation = {
        "total_source_prompts": total_prompts,
        "recovered_verbatim": recovery_counts["RECOVERED_VERBATIM"],
        "partial": recovery_counts["PARTIAL"],
        "missing": recovery_counts["MISSING_ORIGINAL_PROMPT"],
        "candidate": candidate_count,
        "duplicate_secondary": duplicate_secondary_count,
        "quarantined": quarantined_fate_count,
        "unrecoverable": unrecoverable_count,
        "recovery_equation_passes": (
            recovery_counts["RECOVERED_VERBATIM"]
            + recovery_counts["PARTIAL"]
            + recovery_counts["MISSING_ORIGINAL_PROMPT"]
            == total_prompts
        ),
        "disposition_equation_passes": (
            candidate_count + duplicate_secondary_count + quarantined_fate_count + unrecoverable_count
            == total_prompts
        ),
    }

    # Verify every non-withheld, recovered CSV string is represented byte for
    # byte in the inventory before serializing. Errors name only IDs and hashes.
    verbatim_parity_failures = []
    source_prompt_by_row = {
        row.get("source_row_index", index): _as_source_string(row.get("prompt"))
        for index, row in enumerate(prompt_rows)
    }
    for record in ordered_records:
        if record["prompt_recovery_status"] != "RECOVERED_VERBATIM" or record["is_quarantined"]:
            continue
        expected = source_prompt_by_row.get(record.get("source_row_index"))
        item = inventory_by_id[record["canonical_prompt_id"]]
        actual = item.get("user_prompt")
        if not isinstance(expected, str) or not isinstance(actual, str) or expected.encode("utf-8") != actual.encode("utf-8"):
            verbatim_parity_failures.append(record["canonical_prompt_id"])
        elif _hash_text(actual) != item["exact_prompt_sha256"]:
            verbatim_parity_failures.append(record["canonical_prompt_id"])
    if verbatim_parity_failures:
        raise ValueError("verbatim inventory parity failed for canonical prompt IDs: " + ",".join(verbatim_parity_failures[:5]))

    sample_ids = [
        record["canonical_prompt_id"]
        for record in sorted(
            (item for item in ordered_records if item["prompt_recovery_status"] == "RECOVERED_VERBATIM"),
            key=lambda item: _hash_text(str(item["canonical_prompt_id"])),
        )[:32]
    ]
    sample_set = set(sample_ids)
    sample_check_count = 0
    for record in ordered_records:
        if record["canonical_prompt_id"] not in sample_set:
            continue
        csv_value = _as_source_string(record.get("csv_prompt"))
        if csv_value is None:
            continue
        for passage in record["passage_rows"]:
            passage_value = _as_source_string(passage.get("prompt"))
            if passage_value is None:
                continue
            if csv_value.encode("utf-8") != passage_value.encode("utf-8"):
                raise ValueError("verbatim spot-check source parity failed for a canonical prompt ID")
            sample_check_count += 1

    target_frequencies: Counter[tuple[int, int, str | None]] = Counter()
    prompt_text_scan_records = 0
    prompts_with_word_target = 0
    template_placeholder_records = 0
    role_serialization_records = 0
    for record in ordered_records:
        prompt_text = record.get("source_prompt")
        if not isinstance(prompt_text, str):
            continue
        prompt_text_scan_records += 1
        word_target = record.get("word_target") or {}
        if word_target.get("targets"):
            prompts_with_word_target += 1
            for target in word_target["targets"]:
                target_frequencies[
                    (
                        int(target["minimum_words"]),
                        int(target["maximum_words"]),
                        target.get("qualifier"),
                    )
                ] += 1
        if TEMPLATE_PLACEHOLDER_RE.search(prompt_text):
            template_placeholder_records += 1
        if ROLE_SERIALIZATION_RE.search(prompt_text):
            role_serialization_records += 1
    prompt_text_scan = {
        "records_scanned": prompt_text_scan_records,
        "method": "deterministic_regex_on_source_prompt_fields_only; no response text used",
        "prompts_with_explicit_word_target": prompts_with_word_target,
        "explicit_word_target_frequencies": [
            {
                "minimum_words": minimum,
                "maximum_words": maximum,
                "qualifier": qualifier,
                "prompt_record_count": count,
            }
            for (minimum, maximum, qualifier), count in sorted(target_frequencies.items())
        ],
        "template_placeholder_prompt_count": template_placeholder_records,
        "role_serialization_marker_prompt_count": role_serialization_records,
    }
    structure_audit = dict(source_structure_audit)
    structure_audit["word_target"] = {
        "value": None,
        "status": "NOT_PRESENT_AS_STRUCTURED_SOURCE_FIELD",
        "prompt_text_scan": prompt_text_scan,
    }
    structure_audit["prompt_text_scan"] = prompt_text_scan

    checked_prompt_file_names = (
        "original_matched_regime_pilot",
        "rohan_passages_clean",
        "rohan_extra_claude",
        "rohan_extra_gpt_gemini",
    )
    prompt_file_normalized_overlap_counts: dict[str, int] = {
        name: 0 for name in checked_prompt_file_names
    }
    prompt_file_id_overlap_counts: dict[str, int] = {
        name: 0
        for name in checked_prompt_file_names
    }
    for source_name in checked_prompt_file_names:
        prompt_file_normalized_overlap_counts[source_name] = sum(
            source_name in record["cross_source_prompt_overlap_sources"] for record in ordered_records
        )
        prompt_file_id_overlap_counts[source_name] = sum(
            source_name in record["cross_source_prompt_id_overlap_sources"]
            for record in ordered_records
        )
    reconstructed_prompt_overlap_count = sum(record["reconstructed_prompt_overlap"] for record in ordered_records)

    manifest: dict[str, Any] = {
        "manifest_version": "NTL-R05B-DATA01-TRACK-B-PROMPT-BANK-V1",
        "created_deterministically": True,
        "source": {
            **dict(source_file_sha256),
            **{
                "source_id": SOURCE_ID,
                "source_version": SOURCE_VERSION,
                "license_status": LICENSE_STATUS,
                "generation_date": GENERATION_DATE,
                "generation_api_by_block": dict(BLOCK_API_SOURCE),
                "upstream_provider_terms_status": "UNVERIFIED_SEPARATE_FROM_CC_BY_4_0",
            },
        },
        "source_counts": source_counts,
        "prompt_recovery_counts": {
            "RECOVERED_VERBATIM": recovery_counts["RECOVERED_VERBATIM"],
            "PARTIAL": recovery_counts["PARTIAL"],
            "MISSING_ORIGINAL_PROMPT": recovery_counts["MISSING_ORIGINAL_PROMPT"],
            "missing_prompts_csv_row_count": len(missing_rows),
        },
        "conservation": conservation,
        "duplicate_counts": {
            "exact_unique_prompt_hash_count": len(exact_hashes),
            "normalized_unique_prompt_hash_count": len(normalized_hash_set),
            "exact_duplicate_group_count": sum(row["duplicate_kind"] == "EXACT_DUPLICATE" for row in duplicate_rows),
            "normalized_duplicate_group_count": sum(row["duplicate_kind"] == "NORMALIZED_DUPLICATE" for row in duplicate_rows),
            "within_block_normalized_duplicate_group_count": within_normalized_groups,
            "cross_block_normalized_duplicate_group_count": cross_normalized_groups,
            "cross_block_exact_prompt_overlap_count": cross_block_exact,
            "cross_block_normalized_prompt_overlap_count": cross_block_normalized,
            "same_id_different_prompt_conflict_count": same_id_conflicts,
            "same_prompt_multiple_ids_conflict_count": same_prompt_multiple_ids,
            "duplicate_group_file_rows": len(duplicate_rows),
            "duplicate_secondary_prompt_count": duplicate_secondary_count,
        },
        "quarantine_counts": quarantine_counts,
        "quarantine_method": {
            "frozen_index_version": "NTL-R03-HASHED-QUARANTINE-INDEX-V2",
            "row_hash_method": "R03 _hash_text('ntl_18model_corpus::row-{zero_based_parquet_row_index:08d}')",
            "normalization_method": "R03 _normalize_text: ' '.join(text.casefold().split())",
            "official_overlap_evidence": "FROZEN_R03_PUBLIC_DATA_ADMISSION_MANIFEST_ONLY; no direct overlap recomputation",
            "r03_admission_manifest_corpus_counts": dict(frozen_r03_counts),
            "per_prompt_direct_vs_linked_attribution": "NOT_PRESENT_IN_FROZEN_R03_ARTIFACTS; per-prompt records report frozen row-hash counts only",
            "frozen_quarantine_hash_rows_reconcile_to_corpus_count": len(quarantine_row_indexes)
            == frozen_r03_counts.get("n_rows_quarantined"),
            "prompt_level_closure": "Any quarantined passage quarantines the complete prompt; normalized duplicate prompts inherit withholding.",
            "prompt_source_normalized_text_overlap_record_counts": prompt_file_normalized_overlap_counts,
            "prompt_source_id_overlap_record_counts": prompt_file_id_overlap_counts,
            "reconstructed_train_prompt_overlap_record_count": reconstructed_prompt_overlap_count,
            "quarantined_rows_in_cross_source_linked_components": quarantine_counts["quarantined_rows_in_cross_source_linked_components"],
        },
        "coverage": {
            "canonical_labels": list(CANONICAL_LABELS),
            "matrix_rows": len(matrix_rows),
            "matrix_present_cells": present_matrix_rows,
            "present_unverified_cells": present_unverified_cells,
            "present_quarantined_cells": present_quarantined_cells,
            "missing_model_cells": missing_model_cells,
            "source_passage_rows": len(passage_rows),
            "present_cell_conservation_passes": present_matrix_rows == len(passage_rows),
            "status_values": ["PRESENT_UNVERIFIED", "PRESENT_QUARANTINED", "MISSING_NOT_GENERATED"],
            "inventory_status_values": ["PRESENT_UNTAMPERED", "PRESENT_QUARANTINED", "MISSING_NOT_GENERATED"],
            "response_trust_status": "UNVERIFIED_UNADMITTED",
            "responses_admitted_to_training": 0,
        },
        "future_collection_counts": future_counts,
        "source_reconciliation": {
            "every_prompts_csv_prompt_id_in_passages": source_counts["prompt_ids_only_in_prompts_csv"] == 0,
            "every_passages_prompt_id_in_prompts_csv": source_counts["prompt_ids_only_in_passages_parquet"] == 0,
            "byte_for_byte_prompt_text_match_count": exact_text_matches,
            "prompt_text_mismatch_count": text_mismatches,
            "whitespace_or_casefold_only_mismatch_count": whitespace_differences,
            "same_id_different_prompt_conflicts": same_id_conflicts,
            "same_prompt_multiple_ids_conflicts": same_prompt_multiple_ids,
            "verbatim_spot_check": {
                "selection": "first 32 recovered prompts ordered by SHA-256(canonical_prompt_id)",
                "sample_prompt_count": len(sample_ids),
                "csv_parquet_byte_comparisons": sample_check_count,
                "parity_passed": True,
            },
        },
        "source_structure_audit": structure_audit,
        "privacy": {
            "quarantined_user_prompt_values": None,
            "quarantined_raw_text_withheld_reason": WITHHELD_REASON,
            "raw_prompt_text_in_csv_indexes": False,
            "lockbox_plaintext_or_labels_read": False,
            "lockbox_access_log_opened": False,
            "responses_read_for_prompt_inference": False,
            "external_training_responses": 0,
            "raw_prompt_jsonl_private": True,
            "raw_prompt_jsonl_must_never_be_in_external_report_zip": True,
        },
        "authorization_and_execution": {
            "api_calls_executed": 0,
            "anyrouter_requests_executed": 0,
            "new_model_generation_executed": 0,
            "target_channel": "PENDING_AUTHORIZED_PROVIDER",
            "collection_status": "PENDING_PROVIDER_AND_USER_AUTHORIZATION",
            "no_api_keys_or_endpoints_in_plan": True,
        },
        "deterministic_rerun_verification": {
            "payload_rendered_twice_and_byte_identical": True,
            "all_ten_output_files_including_manifest_checked_by_runner": True,
            "manifest_self_sha256_note": "The manifest cannot embed its own final file digest without changing that digest; the runner and unit tests report/check the exact manifest file SHA-256.",
        },
        "prompt_file_audit_summary": dict(prompt_file_audit),
        "artifact_sha256": {},
    }

    non_manifest_outputs: dict[str, bytes] = {
        "prompt_inventory.jsonl": _jsonl_bytes(inventory),
        "prompt_inventory_index.csv": _csv_bytes(INDEX_COLUMNS, index_rows),
        "claude_block_prompt_inventory.jsonl": _jsonl_bytes(claude_inventory),
        "prompt_missing_model_matrix.csv": _csv_bytes(MATRIX_COLUMNS, matrix_rows),
        "future_collection_plan.jsonl": _jsonl_bytes(future_plan),
        "missing_prompts.csv": _csv_bytes(MISSING_COLUMNS, missing_rows),
        "duplicate_prompt_groups.csv": _csv_bytes(DUPLICATE_COLUMNS, duplicate_rows),
        "quarantine_prompt_index.csv": _csv_bytes(QUARANTINE_COLUMNS, quarantine_rows),
    }
    manifest["artifact_sha256"] = {
        name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(non_manifest_outputs.items())
    }
    readme = _render_readme(manifest)
    non_manifest_outputs["README_PROMPT_BANK.md"] = readme
    manifest["artifact_sha256"]["README_PROMPT_BANK.md"] = hashlib.sha256(readme).hexdigest()
    manifest_bytes = _json_bytes(manifest)
    outputs = dict(non_manifest_outputs)
    outputs["prompt_bank_manifest.json"] = manifest_bytes
    if tuple(outputs.keys()) != OUTPUT_FILENAMES:
        # Preserve required output order explicitly; this also catches missing
        # deliverables without printing any source text.
        outputs = {name: outputs[name] for name in OUTPUT_FILENAMES}
    if not conservation["recovery_equation_passes"] or not conservation["disposition_equation_passes"]:
        raise ValueError("Track B prompt conservation equations failed")
    if present_matrix_rows != len(passage_rows):
        raise ValueError("Track B model coverage matrix does not conserve passage rows")
    return outputs


def build_artifacts(context: PromptBankContext) -> dict[str, bytes]:
    records = _assemble_records(
        context.prompt_rows,
        context.passage_rows,
        quarantine_row_indexes=context.quarantine_row_indexes,
        other_prompt_texts=context.other_prompt_texts,
        other_prompt_ids=context.other_prompt_ids,
        reconstructed_prompt_texts=context.reconstructed_prompt_texts,
        reconstructed_prompt_ids=context.reconstructed_prompt_ids,
    )
    return _render_artifacts(
        records,
        prompt_rows=context.prompt_rows,
        passage_rows=context.passage_rows,
        quarantine_row_indexes=context.quarantine_row_indexes,
        linked_component_row_hashes=context.linked_component_row_hashes,
        source_file_sha256=context.source_file_sha256,
        prompt_file_audit=context.prompt_file_audit,
        source_structure_audit=context.source_structure_audit,
        frozen_r03_counts=context.frozen_r03_counts,
    )


def _sha256_map(outputs: Mapping[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(outputs.items())}


def write_outputs(outputs: Mapping[str, bytes], output_dir: Path = OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        output_dir.chmod(0o700)
    except OSError:
        pass
    for name in OUTPUT_FILENAMES:
        if name not in outputs:
            raise ValueError("Track B output map is missing a required deliverable")
        path = output_dir / name
        if path.is_symlink():
            raise ValueError("refusing to write through a symlink in the prompt bank output directory")
        path.write_bytes(outputs[name])
        try:
            path.chmod(0o600)
        except OSError:
            pass


def run_track_b(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    context = load_source_context()
    first = build_artifacts(context)
    second = build_artifacts(context)
    first_hashes = _sha256_map(first)
    second_hashes = _sha256_map(second)
    if first_hashes != second_hashes or first != second:
        raise RuntimeError("Track B deterministic rerun SHA-256 parity failed")
    write_outputs(second, output_dir)
    manifest = json.loads(second["prompt_bank_manifest.json"].decode("utf-8"))
    return {
        "output_dir": str(output_dir),
        "deterministic_rerun_parity": True,
        "artifact_sha256_all_ten": second_hashes,
        "source_counts": manifest["source_counts"],
        "prompt_recovery_counts": manifest["prompt_recovery_counts"],
        "duplicate_counts": manifest["duplicate_counts"],
        "quarantine_counts": manifest["quarantine_counts"],
        "coverage": manifest["coverage"],
        "future_collection_counts": manifest["future_collection_counts"],
        "conservation": manifest["conservation"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    result = run_track_b(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
