"""Read-only, privacy-preserving audit of local public text pools."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .lockbox import OFFICIAL_OVERLAP_COSINE_THRESHOLD, isolated_official_overlap_gate
from .schema import CANONICAL_LABELS
from .split import PROJECT_ROOT, sha256_file


ARTIFACT_DIR = PROJECT_ROOT / "research/NTL-R03/artifacts"
QUARANTINE_INDEX = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
POOL_V1 = PROJECT_ROOT / "reproduction/data/dahal/pool_v1.parquet"
NTL_18MODEL = PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-18-model-corpus/ntl_18model_passages.parquet"
PILOT = PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-original-matched-regime-pilot/passages.csv"
ROHAN = PROJECT_ROOT / "downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data"
PASSAGES_CLEAN = ROHAN / "ref_dataset/passages_clean.csv"
EXTRA_CLAUDE = ROHAN / "extra_passages/ntl_extra_passages_claude.csv"
NTL_GENERATIONS = ROHAN / "extra_gpt_gemini/ntl_generations.csv"
NTL_CLAUDE_SESSIONS = ROHAN / "extra_gpt_gemini/ntl_claude_sessions.csv"
PROMPT_FILE_SPECS = (
    ("ntl_18model_corpus", PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-18-model-corpus/prompts.csv", "csv"),
    ("original_matched_regime_pilot", PROJECT_ROOT / "reproduction/data/n02-fast-smoke/ntl-original-matched-regime-pilot/prompts.json", "json"),
    ("rohan_passages_clean", ROHAN / "ref_dataset/prompts.csv", "csv"),
    ("rohan_extra_claude", ROHAN / "extra_passages/prompts.csv", "csv"),
    ("rohan_extra_gpt_gemini", ROHAN / "extra_gpt_gemini/prompts_used.csv", "csv"),
    ("reconstructed_train_prompts", ROHAN / "reconstructed_prompts/train_prompts_reconstructed.csv", "csv"),
)
SOURCE_CSV_COLUMNS = (
    "source_key", "source_name", "subsource", "path", "file_sha256", "row_count",
    "label_column", "recognized_canonical_label_count", "n_unmapped_label_rows",
    "n_null_label_rows", "label_audit_status", "all_18_labels_covered",
    "unmapped_label_values", "n_unique_prompts", "word_length_quantiles", "newline_rate",
    "markdown_rate", "n_exact_duplicate_rows", "n_normalized_duplicate_rows",
    "n_unique_exact_texts", "n_unique_normalized_texts", "n_exact_or_normalized_official_hits",
    "n_near_duplicate_official_hits", "n_direct_official_hits", "n_linked_official_quarantined",
    "n_direct_benchmark_exclusions", "n_component_benchmark_tainted_rows",
    "n_reconstructed_prompt_overlap_rows", "n_rows_quarantined", "n_rows_excluded_by_gate",
    "n_rows_remaining_after_gate", "n_groups_quarantined", "row_level_license_status",
    "upstream_provider_tos_clearance", "competition_rules_clearance", "disposition", "rationale",
)

MISSING_REFERENCES = (
    {
        "source_key": "n09_two_stage_lora_part_two",
        "path": "reproduction/data/dahal/ntl_open_pool.parquet",
        "expected_rows": 83827,
        "note": "Referenced N09 two-stage LoRA public pool; file is absent locally.",
    },
    {
        "source_key": "maniceet_openrouter_openai_v2",
        "path": "reproduction/data/maniceet/openrouter_openai_v2.parquet",
        "expected_rows": None,
        "note": "Referenced Maniceet OpenRouter + OpenAI v2 data; file is absent locally.",
    },
    {
        "source_key": "crtproduction_name_that_llm_open_pool",
        "path": "reproduction/data/crtproduction/name-that-llm-open-pool.parquet",
        "expected_rows": None,
        "note": "Referenced CRTProduction open pool; file is absent locally.",
    },
    {
        "source_key": "dhruvtibarewal_nlm_matched_clean",
        "path": "reproduction/data/dhruvtibarewal/nlm-matched-clean.parquet",
        "expected_rows": None,
        "note": "Referenced Dhruv Tibarewal matched-clean pool; file is absent locally.",
    },
)

MARKDOWN_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|>\s|```|\d+[.)]\s)")
SOURCE_TO_PROMPT_FILE = {
    "ntl_18model_corpus": "ntl_18model_corpus",
    "original_matched_regime_pilot": "original_matched_regime_pilot",
    "rohan_passages_clean": "rohan_passages_clean",
    "rohan_extra_claude": "rohan_extra_claude",
    "rohan_extra_gpt_gemini_generations": "rohan_extra_gpt_gemini",
    "rohan_extra_gpt_gemini_claude_sessions": "rohan_extra_gpt_gemini",
}


@dataclass
class SourceUnit:
    key: str
    path: Path
    source_name: str
    subsource: str
    frame: pd.DataFrame
    file_sha256: str


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _prompt_file_text_column(frame: pd.DataFrame) -> str | None:
    for column in ("prompt", "inferred_prompt", "prompt_body", "instruction", "brief"):
        if column in frame.columns:
            return column
    return None


def _load_prompt_file(spec: tuple[str, Path, str]) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Read prompt companion metadata without exporting any prompt text."""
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
        "file_sha256": sha256_file(path),
        "row_count": int(len(frame)),
        "unique_prompt_ids": int(len(links)),
        "unique_normalized_prompt_texts": int(len({text for values in links.values() for text in values})),
    }
    return summary, links


def _prompt_file_audit() -> tuple[dict[str, Any], dict[str, dict[str, set[str]]], set[str]]:
    summaries: dict[str, Any] = {}
    prompt_links: dict[str, dict[str, set[str]]] = {}
    text_sets: dict[str, set[str]] = {}
    for spec in PROMPT_FILE_SPECS:
        summary, links = _load_prompt_file(spec)
        name = spec[0]
        summaries[name] = summary
        prompt_links[name] = links
        text_sets[name] = {text for values in links.values() for text in values}
    pairwise = []
    names = [spec[0] for spec in PROMPT_FILE_SPECS]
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
    return (
        {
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
        },
        prompt_links,
        reconstructed,
    )


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=True)


def _load_source_units() -> tuple[list[SourceUnit], dict[str, dict[str, Any]]]:
    units: list[SourceUnit] = []
    file_manifest: dict[str, dict[str, Any]] = {}

    def add_units(
        path: Path,
        *,
        source_name: str,
        reader: str,
        group_column: str | None = None,
        key_prefix: str,
    ) -> None:
        if not path.is_file():
            file_manifest[source_name] = {
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "status": "MISSING_LOCAL",
                "file_sha256": None,
                "row_count": None,
            }
            return
        frame = pd.read_parquet(path) if reader == "parquet" else _read_csv(path)
        file_hash = sha256_file(path)
        file_manifest[source_name] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "status": "PRESENT",
            "file_sha256": file_hash,
            "row_count": int(len(frame)),
        }
        if group_column is None:
            units.append(
                SourceUnit(
                    key=key_prefix,
                    path=path,
                    source_name=source_name,
                    subsource="all_rows",
                    frame=frame.reset_index(drop=True),
                    file_sha256=file_hash,
                )
            )
            return
        if group_column not in frame.columns:
            raise ValueError(f"{source_name} is missing expected grouping column {group_column!r}")
        values = sorted(frame[group_column].dropna().astype(str).unique().tolist())
        if frame[group_column].isna().any():
            values.append("<MISSING>")
        for value in values:
            mask = frame[group_column].isna() if value == "<MISSING>" else frame[group_column].astype(str) == value
            subset = frame.loc[mask].reset_index(drop=True)
            safe_value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "empty"
            units.append(
                SourceUnit(
                    key=f"{key_prefix}:{safe_value}",
                    path=path,
                    source_name=source_name,
                    subsource=f"{group_column}={value}",
                    frame=subset,
                    file_sha256=file_hash,
                )
            )

    add_units(POOL_V1, source_name="dahal_pool_v1", reader="parquet", group_column="source", key_prefix="dahal_pool_v1")
    add_units(NTL_18MODEL, source_name="ntl_18model_corpus", reader="parquet", key_prefix="ntl_18model_corpus")
    add_units(PILOT, source_name="original_matched_regime_pilot", reader="csv", group_column="reasoning_regime", key_prefix="pilot")
    add_units(PASSAGES_CLEAN, source_name="rohan_passages_clean", reader="csv", group_column="split", key_prefix="passages_clean")
    add_units(EXTRA_CLAUDE, source_name="rohan_extra_claude", reader="csv", key_prefix="extra_claude")
    add_units(NTL_GENERATIONS, source_name="rohan_extra_gpt_gemini_generations", reader="csv", key_prefix="extra_gpt_gemini_generations")
    add_units(NTL_CLAUDE_SESSIONS, source_name="rohan_extra_gpt_gemini_claude_sessions", reader="csv", key_prefix="extra_gpt_gemini_claude_sessions")
    return units, file_manifest


def _text_column(frame: pd.DataFrame) -> str:
    if "text" not in frame.columns:
        raise ValueError("audited source is missing a text column")
    if frame["text"].isna().any() or frame["text"].map(lambda value: not isinstance(value, str)).any():
        raise ValueError("audited source contains null or non-string text; audit fails closed")
    if frame["text"].map(lambda value: not value.strip()).any():
        raise ValueError("audited source contains empty text; audit fails closed")
    return "text"


def _label_column(frame: pd.DataFrame) -> str | None:
    if "model" in frame.columns:
        return "model"
    if "label" in frame.columns:
        return "label"
    return None


def _prompt_column(frame: pd.DataFrame) -> str | None:
    for name in ("prompt_id", "source_prompt_id"):
        if name in frame.columns:
            return name
    return None


def _markdown_flags(frame: pd.DataFrame, text_column: str) -> np.ndarray:
    for column in ("markdown", "has_markdown"):
        if column not in frame.columns:
            continue
        values = frame[column]
        if pd.api.types.is_bool_dtype(values):
            return values.fillna(False).to_numpy(dtype=bool)
        parsed = values.astype(str).str.strip().str.casefold().map(
            {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
        )
        fallback = frame[text_column].map(lambda value: bool(MARKDOWN_RE.search(value)))
        return parsed.where(parsed.notna(), fallback).to_numpy(dtype=bool)
    return frame[text_column].map(lambda value: bool(MARKDOWN_RE.search(value))).to_numpy(dtype=bool)


def _word_quantiles(texts: list[str]) -> dict[str, float | int]:
    counts = np.asarray([len(text.split()) for text in texts], dtype=float)
    if counts.size == 0:
        return {"min": 0, "p10": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    q10, median, q90 = np.percentile(counts, [10, 50, 90])
    return {
        "min": int(counts.min()),
        "p10": float(q10),
        "median": float(median),
        "mean": float(counts.mean()),
        "p90": float(q90),
        "max": int(counts.max()),
    }


def _unit_base_record(
    unit: SourceUnit,
) -> tuple[dict[str, Any], list[str], list[str], list[str], set[str], set[str]]:
    frame = unit.frame
    text_column = _text_column(frame)
    texts = frame[text_column].tolist()
    raw_texts = set(texts)
    normalized_texts = [_normalize_text(text) for text in texts]
    normalized_set = set(normalized_texts)
    label_col = _label_column(frame)
    if label_col is None:
        observed_labels: set[str] = set()
        null_label_rows = len(frame)
        unmapped_label_rows = len(frame)
    else:
        observed_labels = set(frame[label_col].dropna().astype(str).tolist())
        null_label_rows = int(frame[label_col].isna().sum())
        unmapped_label_rows = int(
            (~frame[label_col].isin(CANONICAL_LABELS) & frame[label_col].notna()).sum()
        )
    recognized = observed_labels.intersection(CANONICAL_LABELS)
    unmapped = sorted(observed_labels.difference(CANONICAL_LABELS))
    unmapped_hashed = [
        f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]}"
        for value in unmapped
    ]
    prompt_col = _prompt_column(frame)
    n_prompts = int(frame[prompt_col].nunique(dropna=True)) if prompt_col else None
    newline_rate = float(np.mean(["\n" in text for text in texts])) if texts else 0.0
    markdown_rate = float(_markdown_flags(frame, text_column).mean()) if len(frame) else 0.0
    record = {
        "source_key": unit.key,
        "source_name": unit.source_name,
        "subsource": unit.subsource,
        "path": unit.path.relative_to(PROJECT_ROOT).as_posix(),
        "file_sha256": unit.file_sha256,
        "row_count": int(len(frame)),
        "label_column": label_col or "",
        "recognized_canonical_label_count": int(len(recognized)),
        "n_unmapped_label_rows": int(unmapped_label_rows),
        "n_null_label_rows": int(null_label_rows),
        "label_audit_status": (
            "NO_LABEL_COLUMN"
            if label_col is None
            else "NONCANONICAL_OR_NULL_LABELS"
            if unmapped_label_rows or null_label_rows
            else "CANONICAL_LABELS_ONLY"
        ),
        "all_18_labels_covered": bool(set(CANONICAL_LABELS).issubset(observed_labels)),
        "unmapped_label_values": json.dumps(unmapped_hashed, ensure_ascii=False, separators=(",", ":")),
        "n_unique_prompts": n_prompts,
        "word_length_quantiles": json.dumps(_word_quantiles(texts), sort_keys=True, separators=(",", ":")),
        "newline_rate": newline_rate,
        "markdown_rate": markdown_rate,
        "n_exact_duplicate_rows": int(len(texts) - len(raw_texts)),
        "n_normalized_duplicate_rows": int(len(texts) - len(normalized_set)),
        "n_unique_exact_texts": int(len(raw_texts)),
        "n_unique_normalized_texts": int(len(normalized_set)),
    }
    return record, texts, normalized_texts, sorted(recognized), raw_texts, normalized_set


def _disposition(unit: SourceUnit, record: dict[str, Any], quarantine_rows: int) -> tuple[str, str]:
    key = unit.key
    if key == "dahal_pool_v1:abdullah":
        return "exclude", "Dahal pool source abdullah is predeclared for exclusion; exact overlap against the GPT/Gemini proxy files is separately quantified."
    if key == "pilot:low":
        return "exclude", "Low-reasoning pilot rows are outside the default generation regime."
    if key == "passages_clean:proxy_v1":
        return "exclude", "Proxy-v1 rows use the free proxy quota and are predeclared for exclusion."
    if key == "passages_clean:train_regen":
        return "exclude", "train_regen reconstructs official competition prompts."
    if key == "passages_clean:new2":
        return "exclude", "new2 has a documented style-shifted prompt reconstruction risk (reported AUC 0.76)."
    if unit.source_name.startswith("rohan_extra_gpt_gemini"):
        return "exclude", "Extra GPT/Gemini proxy generations and Claude sessions are predeclared benchmark/free-proxy-quota exclusions."
    if quarantine_rows >= int(record["row_count"]) and quarantine_rows > 0:
        return "exclude", "Every row in this source unit is quarantined by the one-way official overlap gate."
    if record["unmapped_label_values"] != "[]" or record["n_unmapped_label_rows"] or record["n_null_label_rows"]:
        label_reason = "One or more row labels are not in the canonical 18-label set; resolve label provenance before admission."
        if quarantine_rows:
            label_reason += f" {quarantine_rows} rows/groups are separately excluded by the official overlap gate."
        return "unresolved", label_reason
    if quarantine_rows:
        return "unresolved", (
            f"{quarantine_rows} rows/groups are excluded by the one-way official overlap gate; "
            "remaining rows stay unresolved pending verified upstream Terms, competition Rules, "
            "and row-level provenance clearance."
        )
    return "unresolved", "Full upstream provider API Terms, competition Rules clearance, and row-level provenance/license review are not verified."


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _propagate_linked_taints(
    row_nodes: list[str],
    row_sources: list[str],
    response_normalized: list[str],
    direct_official: np.ndarray,
    direct_benchmark: np.ndarray,
    direct_reconstructed: np.ndarray,
    node_prompt_texts: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Propagate row taints across normalized-text and prompt-text components."""
    n_rows = len(row_nodes)
    arrays = (direct_official, direct_benchmark, direct_reconstructed)
    if len(row_sources) != n_rows or len(response_normalized) != n_rows or any(len(values) != n_rows for values in arrays):
        raise ValueError("taint propagation inputs must have equal row counts")
    node_sources: dict[str, str] = {}
    for node, source in zip(row_nodes, row_sources):
        prior = node_sources.setdefault(node, source)
        if prior != source:
            raise ValueError("a prompt-group node cannot belong to multiple sources")
    unique_nodes = sorted(node_sources)
    union_find = _UnionFind(unique_nodes)
    normalized_to_nodes: dict[str, set[str]] = {}
    for normalized, node in zip(response_normalized, row_nodes):
        if normalized:
            normalized_to_nodes.setdefault(normalized, set()).add(node)
    linked_response_keys = 0
    for linked_nodes in normalized_to_nodes.values():
        if len(linked_nodes) < 2:
            continue
        ordered = sorted(linked_nodes)
        for node in ordered[1:]:
            union_find.union(ordered[0], node)
        if len({node_sources[node] for node in linked_nodes}) >= 2:
            linked_response_keys += 1
    for linked_map in (node_prompt_texts or {},):
        prompt_text_to_nodes: dict[str, set[str]] = {}
        for node, prompt_texts in linked_map.items():
            if node not in node_sources:
                continue
            for prompt_text in prompt_texts:
                prompt_text_to_nodes.setdefault(prompt_text, set()).add(node)
        for linked_nodes in prompt_text_to_nodes.values():
            if len(linked_nodes) < 2:
                continue
            ordered = sorted(linked_nodes)
            for node in ordered[1:]:
                union_find.union(ordered[0], node)

    roots = [union_find.find(node) for node in row_nodes]
    component_flags: dict[str, list[bool]] = {}
    component_nodes: dict[str, set[str]] = {}
    for index, root in enumerate(roots):
        flags = component_flags.setdefault(root, [False, False, False])
        flags[0] |= bool(direct_official[index])
        flags[1] |= bool(direct_benchmark[index])
        flags[2] |= bool(direct_reconstructed[index])
        component_nodes.setdefault(root, set()).add(row_nodes[index])
    official_propagated = np.asarray(
        [component_flags[root][0] and not direct_official[index] for index, root in enumerate(roots)], dtype=bool
    )
    benchmark_propagated = np.asarray(
        [component_flags[root][1] and not direct_benchmark[index] for index, root in enumerate(roots)], dtype=bool
    )
    reconstructed_taint = np.asarray([component_flags[root][2] for root in roots], dtype=bool)
    official_component = np.asarray([component_flags[root][0] for root in roots], dtype=bool)
    benchmark_component = np.asarray([component_flags[root][1] for root in roots], dtype=bool)
    final_quarantined = official_component | benchmark_component | reconstructed_taint
    return {
        "roots": roots,
        "component_nodes": component_nodes,
        "component_flags": component_flags,
        "linked_response_keys": linked_response_keys,
        "official_component_quarantine": official_component,
        "propagated_official": official_propagated,
        "benchmark_component_taint": benchmark_component,
        "propagated_benchmark": benchmark_propagated,
        "reconstructed_taint": reconstructed_taint,
        "final_quarantined": final_quarantined,
    }


def audit_public_data(
    train_csv: str | Path = PROJECT_ROOT / "reproduction/data/official/train.csv",
    split_csv: str | Path = ARTIFACT_DIR / "split_assignments.csv",
    *,
    artifact_dir: str | Path = ARTIFACT_DIR,
    quarantine_index_path: str | Path = QUARANTINE_INDEX,
    max_features: int = 25000,
) -> dict[str, Any]:
    """Audit local sources and propagate official/benchmark taint through linkage."""

    units, file_manifest = _load_source_units()
    prompt_audit, prompt_links, reconstructed_prompt_texts = _prompt_file_audit()
    unit_records: list[dict[str, Any]] = []
    all_texts: list[str] = []
    all_group_ids: list[str] = []
    row_nodes: list[str] = []
    row_sources: list[str] = []
    row_hashes: list[str] = []
    response_normalized: list[str] = []
    direct_benchmark: list[bool] = []
    direct_reconstructed: list[bool] = []
    unit_slices: dict[str, tuple[int, int]] = {}
    raw_sets: dict[str, set[str]] = {}
    normalized_sets: dict[str, set[str]] = {}
    unit_nodes: dict[str, list[str]] = {}
    unit_row_hashes: dict[str, list[str]] = {}
    node_prompt_texts: dict[str, set[str]] = {}
    benchmark_unit_keys = {
        "dahal_pool_v1:abdullah",
        "passages_clean:proxy_v1",
    }
    unit_prompt_file = {unit.key: SOURCE_TO_PROMPT_FILE.get(unit.source_name) for unit in units}
    reconstructed_prompt_ids = set(prompt_links.get("reconstructed_train_prompts", {}))

    for unit_index, unit in enumerate(units):
        record, texts, normalized_texts, _, raw_text_set, normalized_set = _unit_base_record(unit)
        frame = unit.frame
        prompt_column = _prompt_column(frame)
        id_column = "id" if "id" in frame.columns else None
        prompt_file_name = unit_prompt_file[unit.key]
        prompt_file_map = prompt_links.get(prompt_file_name, {}) if prompt_file_name else {}
        nodes: list[str] = []
        hashes: list[str] = []
        unit_benchmark = unit.key in benchmark_unit_keys or unit.source_name.startswith(
            "rohan_extra_gpt_gemini"
        )
        start = len(all_texts)
        for local_index, (text, normalized) in enumerate(zip(texts, normalized_texts)):
            if id_column and pd.notna(frame.iloc[local_index][id_column]):
                row_identity = str(frame.iloc[local_index][id_column])
            else:
                row_identity = f"row-{local_index:08d}"
            if prompt_column and pd.notna(frame.iloc[local_index][prompt_column]):
                prompt_id = str(frame.iloc[local_index][prompt_column])
            else:
                prompt_id = row_identity
            node = f"{unit.key}::{prompt_id}"
            row_hash = _hash_text(f"{unit.key}::{row_identity}")
            prompt_norms = prompt_file_map.get(prompt_id, set())
            nodes.append(node)
            hashes.append(row_hash)
            node_prompt_texts.setdefault(node, set()).update(prompt_norms)
            all_texts.append(text)
            all_group_ids.append(f"{unit.key}::{node}")
            row_nodes.append(node)
            row_sources.append(unit.key)
            row_hashes.append(row_hash)
            response_normalized.append(normalized)
            direct_benchmark.append(unit_benchmark)
            direct_reconstructed.append(
                prompt_id in reconstructed_prompt_ids
                or bool(prompt_norms & reconstructed_prompt_texts)
            )
        unit_slices[unit.key] = (start, len(all_texts))
        raw_sets[unit.key] = raw_text_set
        normalized_sets[unit.key] = normalized_set
        unit_nodes[unit.key] = nodes
        unit_row_hashes[unit.key] = hashes
        unit_records.append(record)

    gate = isolated_official_overlap_gate(
        all_texts,
        all_group_ids,
        train_csv,
        split_csv,
    )
    direct_official = np.asarray(gate["row_exact_or_norm_hit"] | gate["row_near_dup_hit"], dtype=bool)

    taints = _propagate_linked_taints(
        row_nodes,
        row_sources,
        response_normalized,
        direct_official,
        np.asarray(direct_benchmark, dtype=bool),
        np.asarray(direct_reconstructed, dtype=bool),
        node_prompt_texts,
    )
    roots = taints["roots"]
    component_nodes = taints["component_nodes"]
    component_flags = taints["component_flags"]
    linked_text_keys = taints["linked_response_keys"]
    propagated_official = taints["propagated_official"]
    propagated_benchmark = taints["propagated_benchmark"]
    reconstructed_taint = taints["reconstructed_taint"]
    official_component_quarantine = taints["official_component_quarantine"]
    benchmark_component_taint = taints["benchmark_component_taint"]
    final_quarantined = taints["final_quarantined"]
    component_row_indexes: dict[str, list[int]] = {}
    for row_index, root in enumerate(roots):
        component_row_indexes.setdefault(root, []).append(row_index)

    matrix_records: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    index_per_unit_rows: dict[str, list[str]] = {}
    linked_component_records: list[dict[str, Any]] = []
    for root, members in component_nodes.items():
        component_indexes = component_row_indexes[root]
        source_names = sorted({row_sources[index] for index in component_indexes})
        if len(source_names) < 2:
            continue
        is_tainted = any(component_flags[root])
        component_id = _hash_text("::".join(sorted(_hash_text(node) for node in members)))
        if is_tainted:
            linked_component_records.append(
                {
                    "component_id_sha256": component_id,
                    "row_id_sha256s": sorted(row_hashes[index] for index in component_indexes),
                }
            )

    for unit_index, unit in enumerate(units):
        start, stop = unit_slices[unit.key]
        direct = direct_official[start:stop]
        official_propagated = propagated_official[start:stop]
        benchmark_direct = np.asarray(direct_benchmark[start:stop], dtype=bool)
        benchmark_propagated = propagated_benchmark[start:stop]
        reconstructed_rows = reconstructed_taint[start:stop]
        source_quarantine = final_quarantined[start:stop]
        record = unit_records[unit_index]
        record["n_exact_or_normalized_official_hits"] = int(gate["row_exact_or_norm_hit"][start:stop].sum())
        record["n_near_duplicate_official_hits"] = int(gate["row_near_dup_hit"][start:stop].sum())
        record["n_direct_official_hits"] = int(direct.sum())
        record["n_linked_official_quarantined"] = int(official_propagated.sum())
        record["n_direct_benchmark_exclusions"] = int(benchmark_direct.sum())
        record["n_component_benchmark_tainted_rows"] = int(benchmark_propagated.sum())
        record["n_reconstructed_prompt_overlap_rows"] = int(reconstructed_rows.sum())
        record["n_rows_quarantined"] = int(source_quarantine.sum())
        record["n_rows_excluded_by_gate"] = int((direct | official_propagated).sum())
        record["n_rows_remaining_after_gate"] = int(len(source_quarantine) - (direct | official_propagated).sum())
        record["n_groups_quarantined"] = int(
            len({row_nodes[start + local] for local, flag in enumerate(source_quarantine) if flag})
        )
        record["row_level_license_status"] = (
            "EXCLUDED_BENCHMARKS_QUOTA"
            if unit.key in benchmark_unit_keys or unit.source_name.startswith("rohan_extra_gpt_gemini")
            else "UNVERIFIED"
        )
        record["upstream_provider_tos_clearance"] = record["row_level_license_status"]
        record["competition_rules_clearance"] = record["row_level_license_status"]
        disposition, rationale = _disposition(unit, record, int(source_quarantine.sum()))
        if source_quarantine.any() and unit.key not in benchmark_unit_keys and not unit.source_name.startswith("rohan_extra_gpt_gemini"):
            rationale += (
                f" Quarantine includes {int(direct.sum())} direct official hits, "
                f"{int(official_propagated.sum())} linked official rows, "
                f"{int(benchmark_propagated.sum())} Benchmark-tainted rows, and "
                f"{int(reconstructed_rows.sum())} reconstructed-prompt-linked rows."
            )
        record["disposition"] = disposition
        record["rationale"] = rationale
        index_per_unit_rows[unit.key] = sorted(
            unit_row_hashes[unit.key][local]
            for local, flag in enumerate(source_quarantine)
            if flag
        )
        source_records.append(record)

        left_raw = raw_sets[unit.key]
        left_norm = normalized_sets[unit.key]
        for right in units[unit_index + 1 :]:
            matrix_records.append(
                {
                    "source_a": unit.key,
                    "source_b": right.key,
                    "exact_unique_text_overlap": int(len(left_raw & raw_sets[right.key])),
                    "normalized_unique_text_overlap": int(len(left_norm & normalized_sets[right.key])),
                }
            )

    special_pair_rows = [
        row for row in matrix_records
        if (row["source_a"] == "dahal_pool_v1:abdullah" and row["source_b"].startswith("extra_gpt_gemini_"))
        or (row["source_b"] == "dahal_pool_v1:abdullah" and row["source_a"].startswith("extra_gpt_gemini_"))
    ]
    abdullah_unit = next((unit for unit in units if unit.key == "dahal_pool_v1:abdullah"), None)
    extra_units = [unit for unit in units if unit.source_name.startswith("rohan_extra_gpt_gemini")]
    special_overlap = None if abdullah_unit is None else {
        "source_unit_pairs": special_pair_rows,
        "combined_unique_exact_text_overlap": int(len(raw_sets[abdullah_unit.key] & set().union(*(raw_sets[u.key] for u in extra_units)))) if extra_units else 0,
        "combined_unique_normalized_text_overlap": int(len(normalized_sets[abdullah_unit.key] & set().union(*(normalized_sets[u.key] for u in extra_units)))) if extra_units else 0,
        "extra_gpt_gemini_rows": int(sum(len(unit.frame) for unit in extra_units)),
    }
    pilot_units = [unit for unit in units if unit.source_name == "original_matched_regime_pilot"]
    pilot_regime_counts: dict[str, int] = {}
    pilot_markdown_count = 0
    pilot_row_count = 0
    for unit in pilot_units:
        pilot_row_count += len(unit.frame)
        if len(unit.frame):
            pilot_markdown_count += int(_markdown_flags(unit.frame, "text").sum())
            if "reasoning_regime" in unit.frame:
                for key, value in unit.frame["reasoning_regime"].value_counts().sort_index().items():
                    pilot_regime_counts[str(key)] = pilot_regime_counts.get(str(key), 0) + int(value)

    missing_references = []
    for reference in MISSING_REFERENCES:
        candidate_path = PROJECT_ROOT / reference["path"]
        missing_references.append({
            **reference,
            "status": "PRESENT_UNAUDITED_ERROR" if candidate_path.is_file() else "MISSING_LOCAL",
            "file_sha256": sha256_file(candidate_path) if candidate_path.is_file() else None,
        })
    source_frame = pd.DataFrame(source_records, columns=SOURCE_CSV_COLUMNS)
    matrix_frame = pd.DataFrame(
        matrix_records,
        columns=("source_a", "source_b", "exact_unique_text_overlap", "normalized_unique_text_overlap"),
    )
    direct_benchmark_count = int(np.asarray(direct_benchmark, dtype=bool).sum())
    benchmark_propagated_count = int(propagated_benchmark.sum())
    direct_official_count = int(direct_official.sum())
    official_propagated_count = int(propagated_official.sum())
    quarantined_hashes = sorted(row_hashes[index] for index, flag in enumerate(final_quarantined) if flag)
    disposition_counts = (
        {str(key): int(value) for key, value in source_frame["disposition"].value_counts().sort_index().items()}
        if not source_frame.empty else {}
    )
    manifest = {
        "audit_version": "NTL-R03-PUBLIC-DATA-ADMISSION-V2",
        "scope": "Read-only audit of configured local sources; no training data are created.",
        "official_overlap_gate": {
            "rows_screened": int(gate["n_rows"]),
            "exact_or_normalized_hits": int(gate["n_exact_or_norm_hits"]),
            "near_duplicate_hits": int(gate["n_near_dup_hits"]),
            "direct_official_hit_rows": direct_official_count,
            "component_propagated_official_quarantine_rows": official_propagated_count,
            "rows_quarantined_after_component_propagation": int(official_component_quarantine.sum()),
            "candidate_groups_quarantined_by_gate": int(gate["n_groups_quarantined"]),
            "cosine_threshold": OFFICIAL_OVERLAP_COSINE_THRESHOLD,
            "max_features": int(max_features),
            "idf_fit_scope": "Official 2,699 training texts only, inside the one-way gate.",
            "privacy_contract": "Only candidate-row booleans and aggregate totals leave the gate; no official IDs, prompts, labels, text, partition or similarity score is returned.",
        },
        "taint_propagation": {
            "direct_official_hit_rows": direct_official_count,
            "component_propagated_official_quarantine_rows": official_propagated_count,
            "direct_benchmark_exclusion_rows": direct_benchmark_count,
            "component_or_normalized_propagated_benchmark_taint_rows": benchmark_propagated_count,
            "reconstructed_prompt_overlap_rows": int(reconstructed_taint.sum()),
            "unquarantined_linked_official_rows": int(sum(1 for index in range(len(roots)) if official_component_quarantine[index] and not final_quarantined[index])),
            "unquarantined_benchmark_copies": int(sum(1 for index in range(len(roots)) if benchmark_component_taint[index] and not final_quarantined[index])),
        },
        "files": file_manifest,
        "prompt_file_audit": prompt_audit,
        "source_unit_count": int(len(source_records)),
        "admitted_source_units": int((source_frame["disposition"] == "admit").sum()) if not source_frame.empty else 0,
        "zero_admitted_sources_is_valid": True,
        "provider_api_terms_and_competition_rules_note": "CC BY on a Kaggle dataset does not establish upstream provider API Terms clearance. No unit is admitted while verified competition Rules and provider Terms clearance remain unavailable.",
        "pilot_notes": {
            "row_count": int(pilot_row_count),
            "reasoning_regime_counts": dict(sorted(pilot_regime_counts.items())),
            "markdown_flagged_rows": int(pilot_markdown_count),
        },
        "extra_gpt_gemini_vs_dahal_abdullah_overlap": special_overlap,
        "cross_source_normalized_text_linkage": {
            "linked_normalized_text_keys": int(linked_text_keys),
            "linked_prompt_group_components": int(
                sum(
                    1
                    for indexes in component_row_indexes.values()
                    if len({row_sources[index] for index in indexes}) > 1
                )
            ),
            "component_method": "Cross-source connected components join exact/casefold+whitespace-normalized answer text and normalized companion prompt text; near-duplicate scores do not create graph edges.",
        },
        "predeclared_r04_source_group_plan": {
            "currently_admitted_groups": [],
            "seed": "NTL-R04-SOURCE-GROUP-FOLD-V1",
            "fold_count": 5,
            "candidate_source_group_bundles": [
                {"group_id": "R04_KAGGLE_NEW_NONPROXY", "source_units": ["passages_clean:new"], "eligibility": "Only after full row-level provenance, license, upstream Terms, and competition Rules clearance."},
                {"group_id": "R04_CORPUS_NONBENCHMARK", "source_units": ["ntl_18model_corpus", "extra_claude"], "eligibility": "Only after provider and competition clearance and quarantine review."},
                {"group_id": "R04_DAHAL_NONABDULLAH", "source_units": [unit.key for unit in units if unit.source_name == "dahal_pool_v1" and unit.key != "dahal_pool_v1:abdullah"], "eligibility": "Each contributor must clear independent provenance and Terms review."},
            ],
            "fold_internal_heldout_prompt_exclusion_rules": [
                "Assign each connected source-group component to fold int(SHA-256('NTL-R04-SOURCE-GROUP-FOLD-V1::' + component_id_sha256), 16) mod 5.",
                "For fold k, exclude every row and every linked component assigned to k from fitting; use only that fold for held-out evaluation.",
                "Never split one prompt group, normalized-text equivalence class, or linked component across fit and held-out data.",
                "Re-run official overlap and Benchmark taint propagation before any source-group admission; quarantined rows and linked copies remain excluded.",
            ],
            "status": "Planning only; no source group is admitted in R03.",
        },
        "missing_or_referenced_pools": missing_references,
        "sources": source_records,
        "disposition_counts": disposition_counts,
    }

    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "public_data_admission_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    source_frame.to_csv(out_dir / "public_data_sources.csv", index=False, lineterminator="\n")
    matrix_frame.to_csv(out_dir / "cross_source_overlap_matrix.csv", index=False, lineterminator="\n")
    local_index = {
        "index_version": "NTL-R03-HASHED-QUARANTINE-INDEX-V2",
        "contains_raw_text": False,
        "contains_unhashed_external_ids": False,
        "gate_summary": {
            "n_rows": int(gate["n_rows"]),
            "n_exact_or_norm_hits": int(gate["n_exact_or_norm_hits"]),
            "n_near_dup_hits": int(gate["n_near_dup_hits"]),
            "n_direct_official_hit_rows": direct_official_count,
            "n_component_propagated_official_rows": official_propagated_count,
            "n_direct_benchmark_exclusion_rows": direct_benchmark_count,
            "n_propagated_benchmark_taint_rows": benchmark_propagated_count,
            "n_rows_quarantined": int(final_quarantined.sum()),
        },
        "quarantined_row_hashes": quarantined_hashes,
        "linked_tainted_components": [
            [item["component_id_sha256"], item["row_id_sha256s"]]
            for item in sorted(linked_component_records, key=lambda item: item["component_id_sha256"])
        ],
    }
    local_path = Path(quarantine_index_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(local_index, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    return manifest
