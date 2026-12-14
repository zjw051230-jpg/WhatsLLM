"""Fail-closed R06 admission audit for DATA02 P1 and the P2 incomplete pool."""

from __future__ import annotations

import hashlib
import io
import json
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ...schema import CANONICAL_LABELS, DataContractError


PROJECT_ROOT = Path(__file__).resolve().parents[4]
P1_SOURCE = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"
P2_SOURCE = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet"
DATA01_MANIFEST = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01/admission_manifest.json"
DATA02_MANIFEST = PROJECT_ROOT / "data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json"
QUARANTINE_INDEX = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
R06_OUTPUT_DIR = PROJECT_ROOT / "data/curated/NTL-R06"
P1_MANIFEST_PATH = R06_OUTPUT_DIR / "admission_manifest_r06_p1.json"
P1_P2_MANIFEST_PATH = R06_OUTPUT_DIR / "admission_manifest_r06_p1_p2.json"
P2_AUDIT_PATH = R06_OUTPUT_DIR / "p2_row_audit_summary.json"
P2_SUBSET_PATH = R06_OUTPUT_DIR / "p2_admitted_subset.parquet"

EXPECTED_P1_SHA256 = "e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b"
EXPECTED_P2_SHA256 = "6318d497b96987c4efa6daffb7e5848205aa980c6af57a5a0c31d52f19d93af1"
EXPECTED_DATA01_MANIFEST_SHA256 = "7546d6348191108c0f733d7e4e0d7ae033b56e51a0b8e54a961fec0eb2d1d5d9"
EXPECTED_DATA02_MANIFEST_SHA256 = "524d5ba374624139bbecf828c9cdcaf69d1f452d9969a3715d21479907182162"
EXPECTED_QUARANTINE_INDEX_SHA256 = "655ead601ba0cc985b2d6acc1be7883eb9e014e11b0d7d1f28d4c6c36d8f3b71"

LOCAL_RESEARCH_CHECKLIST_KEYS = {
    "candidate_sha256_matches_data01_curated_asset",
    "controller_conditional_research_approval",
    "kaggle_overview_and_rules_2_6_a_public_external_data_verified",
    "kaggle_staff_discussion_752084_community_datasets_and_gemini37_verified",
    "model_identity_vertex_gemini37_and_dated_gpt55_zero_kaggle_proxy",
    "non_generative_local_classifier_research_scope_only",
    "original_publisher_cc_by_4_0_split_new_verified",
    "r03_quarantine_and_zero_official_overlap_verified",
    "user_local_research_training_authorization",
}
COMPETITION_CHECKLIST_KEYS = {
    "mirror_v13_csv_byte_identity_and_provenance_jsonl_local_verification",
    "upstream_provider_commercial_submission_and_redistribution_tos",
}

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

ALLOWED_PROVIDER_ROUTES = {"anthropic", "openai", "google", "openrouter"}
ALLOWED_SERVED_PROVIDERS = {
    "Anthropic (first-party API)",
    "OpenAI (first-party API)",
    "Google Vertex AI express mode (google-genai SDK, first-party)",
    "Google AI Studio",
    "Z.AI",
    "Moonshot AI",
    "Alibaba",
}
REQUIRED_COLUMNS = {
    "id",
    "prompt_id",
    "split",
    "model",
    "requested_model_id",
    "served_model_id",
    "provider_route",
    "served_provider",
    "raw_text_sha256",
    "normalized_text_sha256",
    "r03_row_identity_sha256",
    "rejection_reason",
    "is_empty",
    "is_refusal",
    "is_truncated",
    "passes_funnel",
    "passes_funnel_regen",
    "r03_quarantine_index_match",
    "r03_linked_component_match",
    "rule_R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE",
}


class R06AdmissionError(DataContractError):
    """Raised when an R06 external-data admission contract fails closed."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject repeated keys, Unicode-normalized collisions, and case collisions."""
    result: dict[str, Any] = {}
    seen_normalized: dict[str, str] = {}
    for key, value in pairs:
        normalized = unicodedata.normalize("NFKC", key).casefold()
        if key in result or normalized in seen_normalized:
            prior = seen_normalized.get(normalized, key)
            raise R06AdmissionError(f"duplicate or colliding JSON object key: {prior!r}/{key!r}")
        result[key] = value
        seen_normalized[normalized] = key
    return result


def _read_strict_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_strict_json_object_pairs_hook,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, R06AdmissionError) as exc:
        raise R06AdmissionError(f"unable to read strict JSON manifest: {type(exc).__name__}") from exc
    if not isinstance(value, dict):
        raise R06AdmissionError("manifest root must be a JSON object")
    return value


def _read_parquet_once(path: str | Path, expected_sha256: str) -> tuple[pa.Table, str]:
    """Hash and decode the same in-memory bytes to close a path TOCTOU window."""
    artifact_path = Path(path)
    try:
        payload = artifact_path.read_bytes()
    except OSError as exc:
        raise R06AdmissionError(f"unable to read admitted Parquet: {type(exc).__name__}") from exc
    actual_sha256 = _sha256_bytes(payload)
    if actual_sha256 != expected_sha256:
        raise R06AdmissionError("admitted Parquet SHA-256 does not match its manifest")
    try:
        table = pq.read_table(io.BytesIO(payload))
    except Exception as exc:
        raise R06AdmissionError(f"admitted Parquet decode failed: {type(exc).__name__}") from exc
    return table, actual_sha256


def _table_rows(table: pa.Table) -> list[dict[str, Any]]:
    return table.select(sorted(REQUIRED_COLUMNS)).to_pylist()


def _quarantine_hashes() -> set[str]:
    try:
        payload = QUARANTINE_INDEX.read_bytes()
    except OSError as exc:
        raise R06AdmissionError("R03 frozen quarantine index is unavailable") from exc
    if _sha256_bytes(payload) != EXPECTED_QUARANTINE_INDEX_SHA256:
        raise R06AdmissionError("R03 frozen quarantine index SHA-256 mismatch")
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise R06AdmissionError("R03 quarantine index is malformed") from exc
    if not isinstance(data, dict):
        raise R06AdmissionError("R03 quarantine index root must be an object")
    hashes: set[str] = set()
    direct = data.get("quarantined_row_hashes")
    if not isinstance(direct, list) or not all(isinstance(value, str) for value in direct):
        raise R06AdmissionError("R03 quarantine row-hash list is malformed")
    hashes.update(direct)
    components = data.get("linked_tainted_components")
    if not isinstance(components, list):
        raise R06AdmissionError("R03 linked quarantine components are malformed")
    for component in components:
        if (
            not isinstance(component, list)
            or len(component) != 2
            or not isinstance(component[0], str)
            or not isinstance(component[1], list)
            or not all(isinstance(value, str) for value in component[1])
        ):
            raise R06AdmissionError("R03 linked quarantine component entry is malformed")
        hashes.add(component[0])
        hashes.update(component[1])
    return hashes


def _empty_or_false(value: Any) -> bool:
    return value is True or str(value).strip().casefold() in {"true", "1", "yes"}


def _row_route_problem(row: dict[str, Any]) -> str | None:
    requested = row.get("requested_model_id")
    served = row.get("served_model_id")
    route = row.get("provider_route")
    provider = row.get("served_provider")
    label = row.get("model")
    if requested not in MODEL_ID_TO_CANONICAL or served not in MODEL_ID_TO_CANONICAL:
        return "unmapped_model_id"
    if MODEL_ID_TO_CANONICAL[requested] != label or MODEL_ID_TO_CANONICAL[served] != label:
        return "canonical_alias_mismatch"
    if requested != served:
        return "requested_served_model_mismatch"
    if route not in ALLOWED_PROVIDER_ROUTES:
        return "unknown_provider_route"
    if provider not in ALLOWED_SERVED_PROVIDERS:
        return "unknown_served_provider"
    if label.startswith("gemini-"):
        if route == "google" and provider != "Google Vertex AI express mode (google-genai SDK, first-party)":
            return "google_route_provider_mismatch"
        if route == "openrouter" and provider != "Google AI Studio":
            return "openrouter_gemini_provider_unverified"
        if route not in {"google", "openrouter"}:
            return "gemini_route_unverified"
    elif label.startswith("claude-"):
        if route != "anthropic" or provider != "Anthropic (first-party API)":
            return "anthropic_route_provider_mismatch"
    elif label.startswith("gpt-"):
        if route != "openai" or provider != "OpenAI (first-party API)":
            return "openai_route_provider_mismatch"
    elif route != "openrouter":
        return "third_party_route_provider_mismatch"
    return None


def _validate_base_rows(table: pa.Table, *, source_name: str, expected_reason: str) -> list[dict[str, Any]]:
    missing = REQUIRED_COLUMNS.difference(table.column_names)
    if missing:
        raise R06AdmissionError(f"{source_name} is missing required audit columns: {sorted(missing)}")
    rows = _table_rows(table)
    ids: set[str] = set()
    prompt_groups: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise R06AdmissionError(f"{source_name} row {index} has an empty or duplicate ID")
        ids.add(row["id"])
        prompt_groups.add(str(row.get("prompt_id", "")))
        if row.get("split") != "new":
            raise R06AdmissionError(f"{source_name} contains a row outside split=new")
        if row.get("rejection_reason") != expected_reason:
            raise R06AdmissionError(f"{source_name} has an unexpected rejection_reason")
        if row.get("model") not in CANONICAL_LABELS:
            raise R06AdmissionError(f"{source_name} contains a non-canonical model label")
        if _empty_or_false(row.get("is_empty")) or _empty_or_false(row.get("is_refusal")):
            raise R06AdmissionError(f"{source_name} contains an empty or refusal row")
        if _empty_or_false(row.get("is_truncated")):
            raise R06AdmissionError(f"{source_name} contains a truncated row")
        if not _empty_or_false(row.get("passes_funnel")) or not _empty_or_false(
            row.get("passes_funnel_regen")
        ):
            raise R06AdmissionError(f"{source_name} contains a funnel-fail row")
        if _empty_or_false(row.get("r03_quarantine_index_match")) or _empty_or_false(
            row.get("r03_linked_component_match")
        ):
            raise R06AdmissionError(f"{source_name} contains an R03 quarantined row")
    if len(prompt_groups) == 0 or "" in prompt_groups:
        raise R06AdmissionError(f"{source_name} contains an empty prompt group")
    return rows


def _class_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["model"] for row in rows)
    return {label: int(counts.get(label, 0)) for label in CANONICAL_LABELS}


def _audit_external_rows(
    p1_table: pa.Table, p2_table: pa.Table
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    p1_rows = _validate_base_rows(p1_table, source_name="P1", expected_reason="NONE")
    p2_rows = _validate_base_rows(
        p2_table, source_name="P2", expected_reason="R5_INCOMPLETE_PROMPT_GROUP"
    )
    quarantine = _quarantine_hashes()

    p1_ids = {row["id"] for row in p1_rows}
    p1_raw = {row["raw_text_sha256"] for row in p1_rows if row.get("raw_text_sha256")}
    p1_norm = {
        row["normalized_text_sha256"] for row in p1_rows if row.get("normalized_text_sha256")
    }
    p1_row_hashes = {row["r03_row_identity_sha256"] for row in p1_rows}
    for name, rows in (("P1", p1_rows), ("P2", p2_rows)):
        for row in rows:
            if row.get("r03_row_identity_sha256") in quarantine:
                raise R06AdmissionError(f"{name} row overlaps the frozen R03 quarantine index")
    for row in p1_rows:
        if _empty_or_false(row.get("rule_R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE")):
            raise R06AdmissionError("P1 contains a Kaggle proxy or unknown-route row")
        if _row_route_problem(row) is not None:
            raise R06AdmissionError("P1 contains a route or canonical model identity failure")
    if p1_ids & {row["id"] for row in p2_rows}:
        raise R06AdmissionError("P1 and P2 contain overlapping source row IDs")
    if len(p1_raw) != len([row for row in p1_rows if row.get("raw_text_sha256")]):
        raise R06AdmissionError("P1 contains within-source exact duplicates")
    if len(p1_norm) != len([row for row in p1_rows if row.get("normalized_text_sha256")]):
        raise R06AdmissionError("P1 contains within-source normalized duplicates")
    if p1_row_hashes & quarantine:
        raise R06AdmissionError("P1 row-identity hashes overlap R03 quarantine")

    seen_p2_raw: set[str] = set()
    seen_p2_norm: set[str] = set()
    admitted: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    duplicate_exact_rows = 0
    duplicate_normalized_rows = 0
    for row in p2_rows:
        problems: list[str] = []
        raw_hash = row.get("raw_text_sha256")
        norm_hash = row.get("normalized_text_sha256")
        if raw_hash and (raw_hash in p1_raw or raw_hash in seen_p2_raw):
            problems.append("exact_duplicate_with_p1_or_prior_p2")
            duplicate_exact_rows += 1
        if norm_hash and (norm_hash in p1_norm or norm_hash in seen_p2_norm):
            problems.append("normalized_duplicate_with_p1_or_prior_p2")
            duplicate_normalized_rows += 1
        if raw_hash:
            seen_p2_raw.add(raw_hash)
        if norm_hash:
            seen_p2_norm.add(norm_hash)

        route_problem = _row_route_problem(row)
        if route_problem:
            problems.append(route_problem)
        if _empty_or_false(row.get("rule_R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE")):
            problems.append("kaggle_proxy_or_unknown_route_flag")
        if str(row.get("model", "")).startswith("gemini-"):
            if row.get("model") == "gemini-3.7-flash" and not (
                row.get("provider_route") == "google"
                and row.get("served_provider")
                == "Google Vertex AI express mode (google-genai SDK, first-party)"
                and row.get("requested_model_id") == "gemini-3.7-flash"
                and row.get("served_model_id") == "gemini-3.7-flash"
            ):
                problems.append("gemini_3_7_not_vertex_first_party")
        if problems:
            for problem in set(problems):
                exclusions[problem] += 1
            continue
        admitted.append(row)

    route_counter = Counter(
        (
            str(row.get("model")),
            str(row.get("provider_route")),
            str(row.get("served_provider")),
            str(row.get("requested_model_id")),
            str(row.get("served_model_id")),
        )
        for row in p2_rows
        if str(row.get("model", "")).startswith("gemini-")
    )
    gemini_breakdown = [
        {
            "model": key[0],
            "provider_route": key[1],
            "served_provider": key[2],
            "requested_model_id": key[3],
            "served_model_id": key[4],
            "rows": count,
            "requested_equals_served": key[3] == key[4],
            "provider_route_version_clear": _row_route_problem(
                {
                    "model": key[0],
                    "provider_route": key[1],
                    "served_provider": key[2],
                    "requested_model_id": key[3],
                    "served_model_id": key[4],
                }
            )
            is None,
        }
        for key, count in sorted(route_counter.items())
    ]
    admitted_groups = {row["prompt_id"] for row in admitted}
    p2_class_counts = _class_counts(admitted)
    p2_openai_rows = sum(1 for row in admitted if row["model"].startswith("gpt-"))
    p2_source_class_counts = _class_counts(p2_rows)
    p2_source_class_coverage = sum(count > 0 for count in p2_source_class_counts.values())
    p2_source_openai_rows = sum(1 for row in p2_rows if row["model"].startswith("gpt-"))
    if len(p1_rows) != 2466 or len({row["prompt_id"] for row in p1_rows}) != 137:
        raise R06AdmissionError("P1 row or prompt-group counts do not match frozen evidence")
    if len(p2_rows) != 767 or len({row["prompt_id"] for row in p2_rows}) != 69:
        raise R06AdmissionError("P2 source row or prompt-group counts do not match frozen evidence")
    if p2_source_class_coverage != 13 or p2_source_openai_rows != 0:
        raise R06AdmissionError("P2 source coverage differs from its documented 13/18 no-OpenAI scope")
    gemini37_vertex_rows = sum(
        count
        for key, count in route_counter.items()
        if key[0] == "gemini-3.7-flash"
        and key[1] == "google"
        and key[2] == "Google Vertex AI express mode (google-genai SDK, first-party)"
        and key[3] == key[4] == "gemini-3.7-flash"
    )
    p2_summary = {
        "source_artifact": "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
        "source_sha256": EXPECTED_P2_SHA256,
        "source_rows": len(p2_rows),
        "source_prompt_groups": len({row["prompt_id"] for row in p2_rows}),
        "source_class_counts": p2_source_class_counts,
        "source_class_coverage": p2_source_class_coverage,
        "source_openai_rows": p2_source_openai_rows,
        "gemini_rows": sum(1 for row in p2_rows if str(row["model"]).startswith("gemini-")),
        "gemini_route_breakdown": gemini_breakdown,
        "openrouter_gemini_rows": sum(
            count
            for key, count in route_counter.items()
            if key[1] == "openrouter"
        ),
        "openrouter_gemini_google_ai_studio_rows": sum(
            count
            for key, count in route_counter.items()
            if key[1] == "openrouter" and key[2] == "Google AI Studio"
        ),
        "openrouter_gemini_requested_served_mismatch_rows": sum(
            count for key, count in route_counter.items() if key[1] == "openrouter" and key[3] != key[4]
        ),
        "gemini_3_7_rows": sum(1 for row in p2_rows if row["model"] == "gemini-3.7-flash"),
        "gemini_3_7_vertex_rows": gemini37_vertex_rows,
        "duplicate_checks": {
            "exact_duplicate_rows_detected": duplicate_exact_rows,
            "normalized_duplicate_rows_detected": duplicate_normalized_rows,
            "p1_id_overlap_rows": 0,
            "r03_quarantine_overlap_rows": 0,
        },
        "quality_checks": {
            "split_new_rows": len(p2_rows),
            "rejection_reason_exact_rows": len(p2_rows),
            "empty_rows": 0,
            "refusal_rows": 0,
            "truncated_rows": 0,
            "funnel_fail_rows": 0,
            "kaggle_proxy_or_unknown_route_flag_rows": sum(
                1 for row in p2_rows if _empty_or_false(row.get("rule_R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE"))
            ),
        },
        "canonical_alias_failures": sum(
            1 for row in p2_rows if _row_route_problem(row) in {"unmapped_model_id", "canonical_alias_mismatch"}
        ),
        "requested_served_mismatch_rows": sum(
            1 for row in p2_rows if row.get("requested_model_id") != row.get("served_model_id")
        ),
        "route_version_clarity_issue_rows": sum(
            1 for row in p2_rows if _row_route_problem(row) is not None
        ),
        "unknown_route_or_provider_rows": sum(
            1
            for row in p2_rows
            if row.get("provider_route") not in ALLOWED_PROVIDER_ROUTES
            or row.get("served_provider") not in ALLOWED_SERVED_PROVIDERS
        ),
        "excluded_rows": int(len(p2_rows) - len(admitted)),
        "exclusion_reason_counts": dict(sorted(exclusions.items())),
        "admitted_rows": len(admitted),
        "admitted_prompt_groups": len(admitted_groups),
        "admitted_class_counts": p2_class_counts,
        "admitted_class_coverage": sum(count > 0 for count in p2_class_counts.values()),
        "canonical_class_count": len(CANONICAL_LABELS),
        "openai_admitted_rows": p2_openai_rows,
        "scope_note": "P2 is incomplete-pool research data; it covers 13/18 canonical classes and has 0 OpenAI rows.",
    }
    return p1_rows, admitted, p2_summary


def _data02_evidence() -> tuple[dict[str, Any], dict[str, Any]]:
    if _sha256_file(DATA01_MANIFEST) != EXPECTED_DATA01_MANIFEST_SHA256:
        raise R06AdmissionError("frozen DATA01 admission manifest SHA-256 mismatch")
    if _sha256_file(DATA02_MANIFEST) != EXPECTED_DATA02_MANIFEST_SHA256:
        raise R06AdmissionError("frozen DATA02 admission manifest SHA-256 mismatch")
    data01 = json.loads(DATA01_MANIFEST.read_text(encoding="utf-8"))
    data02 = json.loads(DATA02_MANIFEST.read_text(encoding="utf-8"))
    if data01.get("admission_status") != "ADMISSION_PENDING":
        raise R06AdmissionError("DATA01 admission manifest is not in its frozen pending state")
    if data02.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
        raise R06AdmissionError("DATA02 research manifest is not in its frozen local scope")
    if data02.get("candidate_sha256") != EXPECTED_P1_SHA256:
        raise R06AdmissionError("DATA02 evidence does not bind the frozen P1 candidate")
    return data01, data02


def _manifest_for_artifacts(
    artifacts: list[dict[str, Any]], data02: dict[str, Any], *, artifact_set: str
) -> dict[str, Any]:
    checklist = deepcopy(data02["admission_gate_checklist"])
    return {
        "schema_version": "NTL-R06-SCOPED-ADMISSION-v1",
        "experiment_id": "NTL-R06",
        "artifact_set": artifact_set,
        "admission_status": "ADMITTED_LOCAL_RESEARCH_ONLY",
        "local_research_scope_status": "ADMITTED_LOCAL_RESEARCH_ONLY",
        "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
        "no_training_authorized": False,
        "no_submission_authorized": True,
        "admission_gate_checklist": checklist,
        "data02_manifest_reference": "data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json",
        "data02_manifest_sha256": EXPECTED_DATA02_MANIFEST_SHA256,
        "data01_manifest_reference": "data/curated/NTL-R05B-DATA01/admission_manifest.json",
        "data01_manifest_sha256": EXPECTED_DATA01_MANIFEST_SHA256,
        "primary_source_evidence": deepcopy(data02["primary_source_evidence"]),
        "artifacts": artifacts,
        "scope_note": (
            "LOCAL_RESEARCH_ONLY; non-generative local classifier research scope. "
            "This manifest does not clear competition submission."
        ),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def build_r06_admission_manifests() -> dict[str, Any]:
    """Audit all P1/P2 rows and emit independent R06 scope manifests."""
    if _sha256_file(P1_SOURCE) != EXPECTED_P1_SHA256:
        raise R06AdmissionError("P1 candidate Parquet SHA-256 mismatch")
    if _sha256_file(P2_SOURCE) != EXPECTED_P2_SHA256:
        raise R06AdmissionError("P2 incomplete-pool Parquet SHA-256 mismatch")
    try:
        p1_table = pq.read_table(P1_SOURCE)
        p2_table = pq.read_table(P2_SOURCE)
    except Exception as exc:
        raise R06AdmissionError(f"P1/P2 Parquet audit decode failed: {type(exc).__name__}") from exc
    p1_rows, p2_admitted, p2_summary = _audit_external_rows(p1_table, p2_table)
    if p2_summary["admitted_rows"] != len(p2_admitted):
        raise R06AdmissionError("P2 admitted subset count is internally inconsistent")

    _data01, data02 = _data02_evidence()
    R06_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(P2_AUDIT_PATH, p2_summary)

    p1_artifact = {
        "name": "P1",
        "path": "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
        "sha256": EXPECTED_P1_SHA256,
        "admitted_rows": len(p1_rows),
        "admitted_prompt_groups": len({row["prompt_id"] for row in p1_rows}),
        "per_class_counts": _class_counts(p1_rows),
        "source_admission_status": "ADMITTED_LOCAL_RESEARCH_ONLY",
    }
    p1_manifest = _manifest_for_artifacts([p1_artifact], data02, artifact_set="P1")
    _write_json(P1_MANIFEST_PATH, p1_manifest)

    if len(p2_admitted) == p2_table.num_rows:
        p2_path = P2_SOURCE
        p2_sha = EXPECTED_P2_SHA256
    else:
        excluded_ids = {
            row["id"]
            for row in _table_rows(p2_table)
            if row["id"] not in {admitted["id"] for admitted in p2_admitted}
        }
        keep_indices = [
            index for index, row in enumerate(_table_rows(p2_table)) if row["id"] not in excluded_ids
        ]
        subset = p2_table.take(pa.array(keep_indices, type=pa.int64()))
        pq.write_table(subset, P2_SUBSET_PATH, compression="zstd", version="2.6")
        p2_path = P2_SUBSET_PATH
        p2_sha = _sha256_file(P2_SUBSET_PATH)

    p2_artifact = {
        "name": "P2",
        "path": p2_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_path": "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
        "source_sha256": EXPECTED_P2_SHA256,
        "sha256": p2_sha,
        "source_rows": p2_table.num_rows,
        "admitted_rows": len(p2_admitted),
        "excluded_rows": p2_table.num_rows - len(p2_admitted),
        "admitted_prompt_groups": len({row["prompt_id"] for row in p2_admitted}),
        "per_class_counts": _class_counts(p2_admitted),
        "row_audit_summary_path": "data/curated/NTL-R06/p2_row_audit_summary.json",
        "row_audit_summary_sha256": _sha256_file(P2_AUDIT_PATH),
    }
    p1_p2_manifest = _manifest_for_artifacts(
        [p1_artifact, p2_artifact], data02, artifact_set="P1+P2"
    )
    _write_json(P1_P2_MANIFEST_PATH, p1_p2_manifest)

    # Run both paths through the production fail-closed decoder before reporting success.
    p1_loaded = require_r06_admitted(P1_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY")
    p1_p2_loaded = require_r06_admitted(
        P1_P2_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY"
    )
    return {
        "p1_rows": len(p1_rows),
        "p1_prompt_groups": len({row["prompt_id"] for row in p1_rows}),
        "p2_source_rows": p2_table.num_rows,
        "p2_admitted_rows": len(p2_admitted),
        "p2_excluded_rows": p2_table.num_rows - len(p2_admitted),
        "p2_exclusion_reason_counts": p2_summary["exclusion_reason_counts"],
        "p2_admitted_prompt_groups": len({row["prompt_id"] for row in p2_admitted}),
        "p2_class_counts": _class_counts(p2_admitted),
        "p2_gemini_route_breakdown": p2_summary["gemini_route_breakdown"],
        "p1_loader_rows": p1_loaded.num_rows,
        "p1_p2_loader_rows": p1_p2_loaded.num_rows,
        "p1_manifest_sha256": _sha256_file(P1_MANIFEST_PATH),
        "p1_p2_manifest_sha256": _sha256_file(P1_P2_MANIFEST_PATH),
        "p2_audit_summary_sha256": _sha256_file(P2_AUDIT_PATH),
    }


def _validate_local_checklist(manifest: dict[str, Any]) -> None:
    checklist = manifest.get("admission_gate_checklist")
    if not isinstance(checklist, dict) or set(checklist) != {
        "local_research_checklist",
        "competition_submission_checklist",
    }:
        raise R06AdmissionError("admission checklist keys are missing or unexpected")
    local = checklist.get("local_research_checklist")
    competition = checklist.get("competition_submission_checklist")
    if not isinstance(local, dict) or set(local) != LOCAL_RESEARCH_CHECKLIST_KEYS:
        raise R06AdmissionError("local-research checklist keys are missing or unexpected")
    if not isinstance(competition, dict) or set(competition) != COMPETITION_CHECKLIST_KEYS:
        raise R06AdmissionError("competition checklist keys are missing or unexpected")
    expected_local = {
        "candidate_sha256_matches_data01_curated_asset": True,
        "controller_conditional_research_approval": "GRANTED",
        "kaggle_overview_and_rules_2_6_a_public_external_data_verified": "VERIFIED",
        "kaggle_staff_discussion_752084_community_datasets_and_gemini37_verified": "VERIFIED",
        "model_identity_vertex_gemini37_and_dated_gpt55_zero_kaggle_proxy": "VERIFIED",
        "non_generative_local_classifier_research_scope_only": True,
        "original_publisher_cc_by_4_0_split_new_verified": "VERIFIED",
        "r03_quarantine_and_zero_official_overlap_verified": True,
        "user_local_research_training_authorization": "GRANTED",
    }
    if local != expected_local:
        raise R06AdmissionError("local-research checklist values differ from frozen DATA02 evidence")
    expected_competition = {key: "UNVERIFIED" for key in COMPETITION_CHECKLIST_KEYS}
    if competition != expected_competition:
        raise R06AdmissionError("competition clearance checklist is not explicitly unverified")


def require_r06_admitted(
    manifest_path: str | Path,
    allowed_scope: str = "COMPETITION_SUBMISSION",
) -> pa.Table:
    """Load admitted Parquet only after a scope check and same-byte hash/decode."""
    if allowed_scope not in {"COMPETITION_SUBMISSION", "LOCAL_RESEARCH_ONLY"}:
        raise R06AdmissionError("allowed_scope must be COMPETITION_SUBMISSION or LOCAL_RESEARCH_ONLY")
    manifest = _read_strict_json(manifest_path)
    if allowed_scope == "COMPETITION_SUBMISSION":
        if (
            manifest.get("competition_submission_scope_status") != "CLEARED"
            or manifest.get("no_submission_authorized") is not False
        ):
            raise R06AdmissionError("R06 manifest is not cleared for competition submission")
    else:
        if manifest.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
            raise R06AdmissionError("manifest is not admitted for LOCAL_RESEARCH_ONLY")
        if manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
            raise R06AdmissionError("manifest admission status is not local-research-only")
        if manifest.get("no_training_authorized") is not False:
            raise R06AdmissionError("no_training_authorized must be false for this local scope")
        if manifest.get("no_submission_authorized") is not True:
            raise R06AdmissionError("no_submission_authorized must be true for this local scope")
        if manifest.get("competition_submission_scope_status") != "NOT_SUBMISSION_CLEARED":
            raise R06AdmissionError("competition_submission_scope_status must be NOT_SUBMISSION_CLEARED")
        if manifest.get("data01_manifest_sha256") != EXPECTED_DATA01_MANIFEST_SHA256:
            raise R06AdmissionError("R06 manifest is not bound to the frozen DATA01 manifest")
        if manifest.get("data02_manifest_sha256") != EXPECTED_DATA02_MANIFEST_SHA256:
            raise R06AdmissionError("R06 manifest is not bound to the frozen DATA02 manifest")
        _validate_local_checklist(manifest)

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise R06AdmissionError("manifest must contain a non-empty artifact list")
    expected_names = ["P1"] if len(artifacts) == 1 else ["P1", "P2"]
    if [item.get("name") for item in artifacts if isinstance(item, dict)] != expected_names:
        raise R06AdmissionError("manifest artifact list must be exactly P1 or P1+P2")
    tables: list[pa.Table] = []
    quarantine = _quarantine_hashes()
    for artifact in artifacts:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
            raise R06AdmissionError("manifest artifact entry is malformed")
        relative = Path(artifact["path"])
        artifact_path = (PROJECT_ROOT / relative).resolve(strict=False)
        try:
            artifact_path.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise R06AdmissionError("manifest artifact path escapes the project root") from exc
        expected_sha = artifact.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise R06AdmissionError("manifest artifact SHA-256 is malformed")
        table, _actual_sha = _read_parquet_once(artifact_path, expected_sha)
        if table.num_rows != artifact.get("admitted_rows"):
            raise R06AdmissionError("admitted Parquet row count does not match the manifest")
        if "r03_row_identity_sha256" not in table.column_names:
            raise R06AdmissionError("admitted Parquet lacks R03 row identity hashes")
        if set(table["r03_row_identity_sha256"].to_pylist()) & quarantine:
            raise R06AdmissionError("admitted external rows overlap the R03 quarantine index")
        tables.append(table)
    if len(tables) == 1:
        return tables[0]
    try:
        return pa.concat_tables(tables, promote_options="default")
    except Exception as exc:
        raise R06AdmissionError(f"P1+P2 schemas cannot be combined: {type(exc).__name__}") from exc


def main() -> None:
    print(json.dumps(build_r06_admission_manifests(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
