"""Pinned R12 data, runtime, hardware, and safe-artifact contracts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.schema import CANONICAL_LABELS

os.environ.setdefault("COPYFILE_DISABLE", "1")

R12_ID = "NTL-R12"
R12_SCIENTIFIC_SHA256 = "e697cb316efb4c540383a90deaf2c8a536266619abcb82d71c8c87aa049dc6e2"
R12_AUDIT_SHA256 = "1711020b7921445c83ae0cba8a347da128accbb266bbfd650db13121470f7745"
DEV50_REL = Path("data/curated/NTL-R06/r06_dev50_projection.parquet")
DEV50_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
R06_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
A400_REL = Path("data/anyrouter/reslut/first400_all_models_merged.csv")
SCOPE_TAG = "LOCAL_RESEARCH_ONLY"
SUBMISSION_CLEARANCE = "NOT_SUBMISSION_CLEARED"
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (20261207, 20261208)
MODEL_TO_INDEX = {label: index for index, label in enumerate(CANONICAL_LABELS)}
ALLOWED_PHYSICAL_GPUS = frozenset((0, 1, 2, 5))
EXCLUDED_PHYSICAL_GPUS = frozenset((3, 4, 6, 7))
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class R12ContractError(ValueError):
    """Raised when an R12 input or artifact violates its pinned contract."""


@dataclass(frozen=True)
class A400Validation:
    status: str
    layout: str
    prompt_count: int
    unique_prompt_count: int
    observed_rows: int
    normalized_cells: int
    complete_prompt_count: int
    per_model_gaps: Mapping[str, int]
    missing_models_needed_rows: int
    prompt_overlap_count: int
    prompt_hash_overlap_count: int
    prompt_text_overlap_count: int
    response_overlap_count: int
    snapshot_sha256: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GPUPreflight:
    gpu_id: int
    memory_used_mib: int
    foreign_compute_processes: int
    checked: bool


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise R12ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise R12ContractError(f"non-finite JSON number: {value}")


def read_json(path: str | os.PathLike[str]) -> Any:
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_json_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except R12ContractError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise R12ContractError(f"cannot safely read JSON: {Path(path).name}") from exc


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise R12ContractError("JSON value is not finite and canonicalizable") from exc


def verify_scientific_registry(project_root: str | os.PathLike[str] = ".") -> dict[str, Any]:
    """Verify the signed scientific projection without changing the source."""
    root = Path(project_root).resolve()
    registry_path = _contained_file(root, Path("research/NTL-R12/EXPERIMENT_REGISTRY.json"))
    decision_path = _contained_file(root, Path("research/NTL-R12/ASTRA_DECISION.md"))
    audit_path = _contained_file(root, Path("research/NTL-R12/PREFLIGHT_A400_AUDIT.json"))
    registry = read_json(registry_path)
    decision = decision_path.read_text(encoding="utf-8")
    allow_fields = [
        "a400_manifest_sha256",
        "a400_snapshot_sha256",
        "a400_source_folds_sha256",
        "execution_lock_sha256",
    ]
    if registry.get("experiment_id") != R12_ID:
        raise R12ContractError("unexpected experiment registry")
    if registry.get("allowed_runtime_fill_fields") != allow_fields:
        raise R12ContractError("runtime fill allowlist differs from the signed contract")
    if tuple(registry.get("canonical_labels", ())) != tuple(CANONICAL_LABELS):
        raise R12ContractError("registry label order differs from schema.py")
    if registry.get("r06_split_sha256") != R06_SPLIT_SHA256:
        raise R12ContractError("registry R06 split digest mismatch")
    projected = dict(registry)
    expected_self = projected.pop("scientific_config_sha256", None)
    for field in allow_fields:
        projected.pop(field, None)
    digest = sha256_bytes(_canonical_json_bytes(projected))
    if expected_self != R12_SCIENTIFIC_SHA256 or digest != R12_SCIENTIFIC_SHA256:
        raise R12ContractError("signed scientific configuration digest mismatch")
    if R12_SCIENTIFIC_SHA256 not in decision:
        raise R12ContractError("decision record does not independently pin the scientific digest")
    if sha256_file(audit_path) != R12_AUDIT_SHA256:
        raise R12ContractError("pinned A400 audit digest mismatch")
    return registry


def _contained_file(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise R12ContractError("input path must be project-relative")
    candidate = root / relative
    if candidate.is_symlink() or not candidate.is_file():
        raise R12ContractError(f"required input is absent or unsafe: {relative.as_posix()}")
    try:
        resolved = candidate.resolve(strict=True)
        resolved_relative = resolved.relative_to(root.resolve(strict=True))
    except (ValueError, FileNotFoundError) as exc:
        raise R12ContractError("input path escapes the project root") from exc
    if resolved_relative != relative:
        raise R12ContractError("input path traverses a symlinked parent")
    return candidate


def verify_dev50_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("id", "prompt_id", "text", "model", "r06_dev_fold")
    if tuple(frame.columns) != required:
        raise R12ContractError(f"Dev50 columns must be exactly {required}")
    if len(frame) != 900:
        raise R12ContractError("Dev50 projection must contain exactly 900 rows")
    if frame[list(required)].isna().any().any():
        raise R12ContractError("Dev50 projection contains null contract values")
    for field in ("id", "prompt_id"):
        if frame[field].astype(str).duplicated().any() and field == "id":
            raise R12ContractError("Dev50 row IDs are not unique")
        if frame[field].astype(str).str.strip().eq("").any():
            raise R12ContractError(f"Dev50 has empty {field}")
    if frame["text"].map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise R12ContractError("Dev50 passage text must be non-empty strings")
    if set(frame["model"].astype(str)) != set(CANONICAL_LABELS):
        raise R12ContractError("Dev50 canonical labels are incomplete or unknown")
    folds = pd.to_numeric(frame["r06_dev_fold"], errors="raise").astype(int)
    if set(folds.unique()) != set(FOLDS):
        raise R12ContractError("Dev50 must contain the five frozen R06 folds")
    if frame.assign(_fold=folds).groupby("prompt_id", dropna=False)["_fold"].nunique().ne(1).any():
        raise R12ContractError("a Dev50 prompt crosses frozen folds")
    if frame["prompt_id"].nunique(dropna=False) != 50:
        raise R12ContractError("Dev50 must contain exactly 50 prompts")
    counts = frame.groupby(["prompt_id", "model"], dropna=False).size()
    if len(counts) != 50 * 18 or not counts.eq(1).all():
        raise R12ContractError("Dev50 must have one passage per prompt and canonical class")
    return frame


def load_dev50_projection(project_root: str | os.PathLike[str] = ".") -> pd.DataFrame:
    root = Path(project_root).resolve()
    path = _contained_file(root, DEV50_REL)
    if sha256_file(path) != DEV50_SHA256:
        raise R12ContractError("Dev50 projection SHA-256 mismatch")
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise R12ContractError("cannot read the approved Dev50 Parquet projection") from exc
    return verify_dev50_dataframe(frame)


def load_dev50_train_fold(
    fold_id: int, project_root: str | os.PathLike[str] = "."
) -> pd.DataFrame:
    """Read only non-held-out rows returned to the caller for a smoke fit."""
    if fold_id not in FOLDS:
        raise R12ContractError("unknown R06 fold")
    root = Path(project_root).resolve()
    path = _contained_file(root, DEV50_REL)
    if sha256_file(path) != DEV50_SHA256:
        raise R12ContractError("Dev50 projection SHA-256 mismatch")
    try:
        frame = pd.read_parquet(path, filters=[("r06_dev_fold", "!=", fold_id)])
    except Exception as exc:
        raise R12ContractError("cannot read the filtered Dev50 training partition") from exc
    if "r06_dev_fold" not in frame or frame["r06_dev_fold"].astype(int).eq(fold_id).any():
        raise R12ContractError("held-out fold reached the smoke-training input")
    return frame


def official_external_row_weights(
    official_rows: int = 720,
    external_prompts: int = 400,
    classes: int = 18,
) -> tuple[float, float, float, float]:
    """Return per-row weights and N*w multipliers for the exact 1:2 masses."""
    if official_rows <= 0 or external_prompts <= 0 or classes != 18:
        raise R12ContractError("invalid source dimensions for the registered weights")
    external_rows = external_prompts * classes
    n_total = official_rows + external_rows
    w_official = 1.0 / (3.0 * official_rows)
    w_external = 2.0 / (3.0 * external_rows)
    return w_official, w_external, n_total * w_official, n_total * w_external


def build_source_row_weights(
    sources: Sequence[str], *, official_prompts: int = 40, external_prompts: int = 400
) -> np.ndarray:
    """Build row-aligned weights for one complete official/external fold."""
    source_array = np.asarray(sources, dtype=str)
    if set(source_array.tolist()) - {"official", "external"}:
        raise R12ContractError("unknown source in training row alignment")
    n_official = int(np.count_nonzero(source_array == "official"))
    n_external = int(np.count_nonzero(source_array == "external"))
    expected_official = official_prompts * 18
    expected_external = external_prompts * 18
    if n_official != expected_official or n_external != expected_external:
        raise R12ContractError("source rows do not form complete 18-class prompt groups")
    w_official, w_external, _, _ = official_external_row_weights(n_official, external_prompts)
    weights = np.where(source_array == "official", w_official, w_external).astype(np.float64)
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-14):
        raise R12ContractError("registered source weights do not sum to one")
    return weights


def split_external_prompt_clusters(
    clusters: Sequence[Sequence[str]],
    *,
    fold_ids: Sequence[int] = FOLDS,
    seed: int = 20261213,
    cluster_hashes: Sequence[Sequence[str]] | None = None,
) -> tuple[dict[str, int], dict[int, int]]:
    """Largest-first, whole-cluster assignment with seeded digest ties."""
    if not fold_ids or tuple(sorted(set(fold_ids))) != tuple(fold_ids):
        raise R12ContractError("fold IDs must be unique and ascending")
    normalized: list[tuple[tuple[str, ...], str]] = []
    seen: set[str] = set()
    if cluster_hashes is not None and len(cluster_hashes) != len(clusters):
        raise R12ContractError("cluster hash groups do not align to prompt components")
    for index, cluster in enumerate(clusters):
        members = tuple(sorted(str(item) for item in cluster))
        if not members or len(set(members)) != len(members):
            raise R12ContractError("empty or duplicate member in external cluster")
        overlap = seen.intersection(members)
        if overlap:
            raise R12ContractError("an external prompt appears in multiple clusters")
        seen.update(members)
        digest_members = tuple(sorted(map(str, cluster_hashes[index]))) if cluster_hashes is not None else members
        if cluster_hashes is not None and (not digest_members or len(digest_members) != len(members)):
            raise R12ContractError("each prompt component needs one exact prompt hash per member")
        if cluster_hashes is not None and any(not _HEX64.fullmatch(value) for value in digest_members):
            raise R12ContractError("cluster tie-break inputs must be exact SHA-256 values")
        payload = str(int(seed)).encode("ascii") + b"\0" + "\0".join(digest_members).encode("utf-8")
        normalized.append((members, sha256_bytes(payload)))
    normalized.sort(key=lambda item: (-len(item[0]), item[1]))
    loads = {int(fold): 0 for fold in fold_ids}
    assignment: dict[str, int] = {}
    for members, _digest in normalized:
        fold = min(fold_ids, key=lambda item: (loads[int(item)], int(item)))
        loads[int(fold)] += len(members)
        for prompt_id in members:
            assignment[prompt_id] = int(fold)
    return assignment, loads


def _normalize_a400(frame: pd.DataFrame) -> tuple[str, list[dict[str, Any]], int]:
    if not isinstance(frame, pd.DataFrame):
        raise R12ContractError("A400 snapshot must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        raise R12ContractError("A400 snapshot has duplicate column names")
    columns = set(map(str, frame.columns))
    prompt_col = next((name for name in ("canonical_prompt_id", "prompt_id") if name in columns), None)
    hash_col = next((name for name in ("exact_prompt_sha256", "prompt_sha256") if name in columns), None)
    prompt_text_col = next((name for name in ("user_prompt", "prompt_text", "prompt") if name in columns), None)
    if prompt_col is None or hash_col is None:
        raise R12ContractError("A400 needs canonical prompt IDs and exact prompt hashes")
    label_cols = [label for label in CANONICAL_LABELS if label in columns]
    model_col = next((name for name in ("model_id", "canonical_model", "canonical_label", "model") if name in columns), None)
    response_col = next((name for name in ("response_text", "response", "text") if name in columns), None)
    long = model_col is not None and response_col is not None
    if long:
        layout = "long"
        records = []
        for row in frame.to_dict(orient="records"):
            model = str(row[model_col])
            if model not in MODEL_TO_INDEX:
                raise R12ContractError(f"unknown A400 canonical model: {model}")
            records.append({
                "prompt_id": str(row[prompt_col]),
                "prompt_hash": str(row[hash_col]),
                "prompt_text": row.get(prompt_text_col) if prompt_text_col else None,
                "model": model,
                "response": row.get(response_col),
                "missing_models_needed": row.get("missing_models_needed"),
                "status": row.get("status", row.get("response_status")),
                "error": row.get("error", row.get("error_message")),
                "finish_reason": row.get("finish_reason"),
                "truncated": row.get("truncated", row.get("is_truncated")),
            })
        return layout, records, len(frame)
    if not label_cols:
        raise R12ContractError("A400 is neither canonical wide nor long layout")
    layout = "wide"
    if frame[prompt_col].astype(str).duplicated().any():
        raise R12ContractError("duplicate A400 prompt row")
    records = []
    for row in frame.to_dict(orient="records"):
        base = {
            "prompt_id": str(row[prompt_col]),
            "prompt_hash": str(row[hash_col]),
            "prompt_text": row.get(prompt_text_col) if prompt_text_col else None,
            "missing_models_needed": row.get("missing_models_needed"),
            "status": row.get("status", row.get("response_status")),
            "error": row.get("error", row.get("error_message")),
            "finish_reason": row.get("finish_reason"),
            "truncated": row.get("truncated", row.get("is_truncated")),
        }
        for model in CANONICAL_LABELS:
            records.append({**base, "model": model, "response": row.get(model)})
    return layout, records, len(frame)


def _has_value(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return False
    return isinstance(value, str) and bool(value.strip())


def _missing_model_marker(value: Any) -> bool:
    if not _has_value(value):
        return False
    text = str(value).strip()
    if text in {"[]", "{}", "null", "None"}:
        return False
    try:
        decoded = json.loads(text)
        return bool(decoded)
    except (json.JSONDecodeError, TypeError):
        normalized = text.strip("[]{}() \t\r\n\"")
        return bool(normalized)


def validate_a400_snapshot(
    frame: pd.DataFrame,
    *,
    dev50: pd.DataFrame,
    expected_prompt_ids: Sequence[str] | None = None,
    expected_prompt_hashes: Mapping[str, str] | None = None,
    snapshot_sha256: str | None = None,
) -> A400Validation:
    """Validate coverage and non-overlap without admitting or fitting rows."""
    verify_dev50_dataframe(dev50)
    layout, cells, observed_rows = _normalize_a400(frame)
    prompt_records: dict[str, dict[str, Any]] = {}
    cell_keys: set[tuple[str, str]] = set()
    response_seen: set[str] = set()
    model_counts = {label: 0 for label in CANONICAL_LABELS}
    prompt_texts: set[str] = set()
    response_texts: set[str] = set()
    missing_needed_prompts: set[str] = set()
    hashes_by_prompt: dict[str, str] = {}
    for record in cells:
        prompt_id = record["prompt_id"]
        prompt_hash = record["prompt_hash"]
        model = record["model"]
        if not prompt_id or prompt_id == "nan":
            raise R12ContractError("A400 has an empty canonical prompt ID")
        if _has_value(record.get("error")):
            raise R12ContractError("A400 contains a response error cell")
        status_value = record.get("status")
        if _has_value(status_value) and str(status_value).strip().lower() not in {
            "success", "succeeded", "complete", "completed", "ok"
        }:
            raise R12ContractError("A400 response cell is not marked successful")
        finish_reason = record.get("finish_reason")
        if _has_value(finish_reason) and str(finish_reason).strip().lower() in {
            "length", "error", "content_filter", "cancelled", "canceled"
        }:
            raise R12ContractError("A400 response is truncated or incomplete")
        truncated = record.get("truncated")
        if isinstance(truncated, (bool, np.bool_)) and bool(truncated):
            raise R12ContractError("A400 response is marked truncated")
        if isinstance(truncated, (int, float, np.integer, np.floating)) and not isinstance(truncated, (bool, np.bool_)) and float(truncated) != 0.0:
            raise R12ContractError("A400 response is marked truncated")
        if _has_value(truncated) and str(truncated).strip().lower() not in {"false", "0", "no"}:
            raise R12ContractError("A400 response is marked truncated")
        if not _HEX64.fullmatch(prompt_hash):
            raise R12ContractError("A400 has an invalid exact prompt SHA-256")
        if prompt_id in hashes_by_prompt and hashes_by_prompt[prompt_id] != prompt_hash:
            raise R12ContractError("one A400 prompt ID maps to multiple exact hashes")
        hashes_by_prompt[prompt_id] = prompt_hash
        if prompt_id not in prompt_records:
            prompt_records[prompt_id] = {"hash": prompt_hash, "models": set(), "nonempty_models": set()}
        prompt_records[prompt_id]["models"].add(model)
        key = (prompt_id, model)
        if key in cell_keys:
            raise R12ContractError("duplicate A400 prompt/model cell")
        cell_keys.add(key)
        if _missing_model_marker(record.get("missing_models_needed")):
            missing_needed_prompts.add(prompt_id)
        prompt_text = record.get("prompt_text")
        if _has_value(prompt_text):
            prompt_texts.add(str(prompt_text))
            recomputed = sha256_bytes(str(prompt_text).encode("utf-8"))
            if recomputed != prompt_hash:
                raise R12ContractError("A400 prompt text does not match its exact prompt hash")
        response = record.get("response")
        if _has_value(response):
            text = response.decode("utf-8") if isinstance(response, bytes) else str(response)
            if text in response_seen:
                raise R12ContractError("duplicate non-empty A400 response text")
            response_seen.add(text)
            response_texts.add(text)
            model_counts[model] += 1
            prompt_records[prompt_id]["nonempty_models"].add(model)
    if len(prompt_records) != len(hashes_by_prompt):
        raise R12ContractError("A400 prompt identity is ambiguous")
    hashes = [record["hash"] for record in prompt_records.values()]
    if len(set(hashes)) != len(hashes):
        raise R12ContractError("A400 exact prompt hashes are not unique")
    if expected_prompt_ids is not None:
        expected = tuple(map(str, expected_prompt_ids))
        actual = tuple(prompt_records)
        if actual != expected:
            raise R12ContractError("A400 prompt membership/order differs from the approved index")
    if expected_prompt_hashes is not None:
        expected_hashes = {str(key): str(value) for key, value in expected_prompt_hashes.items()}
        actual_hashes = {key: value["hash"] for key, value in prompt_records.items()}
        if actual_hashes != expected_hashes:
            raise R12ContractError("A400 exact prompt hashes differ from the approved source index")
    dev_ids = set(dev50["prompt_id"].astype(str))
    a400_ids = set(prompt_records)
    prompt_overlap = len(dev_ids.intersection(a400_ids))
    if prompt_overlap:
        raise R12ContractError("A400 canonical prompt IDs overlap Dev50")
    dev_texts = set(dev50["text"].astype(str))
    dev_text_hashes = {sha256_bytes(text.encode("utf-8")) for text in dev_texts}
    prompt_hash_overlap = len(set(hashes).intersection(dev_text_hashes))
    prompt_text_overlap = len(prompt_texts.intersection(dev_texts))
    response_overlap = len(response_texts.intersection(dev_texts))
    if prompt_hash_overlap or prompt_text_overlap or response_overlap:
        raise R12ContractError("A400 prompt or response text overlaps Dev50 passages")
    gaps = {label: max(0, 400 - model_counts[label]) for label in CANONICAL_LABELS}
    complete = 0
    for prompt_id, record in prompt_records.items():
        if (
            len(record["nonempty_models"]) == 18
            and prompt_id not in missing_needed_prompts
            and all((prompt_id, label) in cell_keys for label in CANONICAL_LABELS)
        ):
            complete += 1
    if layout == "long" and len(cell_keys) != len(cells):
        raise R12ContractError("long A400 cell row count is ambiguous")
    ready = (
        len(prompt_records) == 400
        and len(set(hashes)) == 400
        and complete == 400
        and len(cells) == 7200
        and all(gaps[label] == 0 for label in CANONICAL_LABELS)
        and not missing_needed_prompts
    )
    return A400Validation(
        status="READY_A400" if ready else "WAITING_A400",
        layout=layout,
        prompt_count=len(prompt_records),
        unique_prompt_count=len(prompt_records),
        observed_rows=observed_rows,
        normalized_cells=len(cells),
        complete_prompt_count=complete,
        per_model_gaps=gaps,
        missing_models_needed_rows=len(missing_needed_prompts),
        prompt_overlap_count=prompt_overlap,
        prompt_hash_overlap_count=prompt_hash_overlap,
        prompt_text_overlap_count=prompt_text_overlap,
        response_overlap_count=response_overlap,
        snapshot_sha256=snapshot_sha256,
    )


def a400_response_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return canonical long passage rows after a separate READY_A400 check."""
    _layout, cells, _observed_rows = _normalize_a400(frame)
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in cells:
        prompt_id = record["prompt_id"]
        model = record["model"]
        response = record.get("response")
        if not _has_value(response):
            raise R12ContractError("cannot fit an incomplete A400 snapshot")
        key = (prompt_id, model)
        if key in seen:
            raise R12ContractError("duplicate A400 prompt/model cell")
        seen.add(key)
        text = response.decode("utf-8") if isinstance(response, bytes) else str(response)
        output.append({
            "prompt_id": prompt_id,
            "prompt_sha256": record["prompt_hash"],
            "model": model,
            "label": MODEL_TO_INDEX[model],
            "text": text,
            "source": "external",
        })
    result = pd.DataFrame(output)
    if len(result) != 7200:
        raise R12ContractError("A400 training material must contain exactly 7,200 passages")
    return result


def load_a400_snapshot(
    project_root: str | os.PathLike[str] = ".", *, path: str | os.PathLike[str] | None = None
) -> tuple[pd.DataFrame, str, Path]:
    root = Path(project_root).resolve()
    relative = Path(path) if path is not None else A400_REL
    if relative.is_absolute():
        try:
            relative = relative.resolve().relative_to(root)
        except ValueError as exc:
            raise R12ContractError("A400 snapshot must remain inside the project root") from exc
    if relative != A400_REL:
        raise R12ContractError("R12 may read only the registered first-400 A400 snapshot path")
    source = _contained_file(root, relative)
    digest = sha256_file(source)
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:
        raise R12ContractError("cannot read the A400 snapshot") from exc
    return frame, digest, source


def safe_numeric_npz_write(path: str | os.PathLike[str], **arrays: Any) -> str:
    destination = Path(path)
    _ensure_output_parent(destination)
    normalized: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject or array.dtype.kind not in "biuf":
            raise R12ContractError(f"NPZ field {key!r} must be a non-object numeric array")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise R12ContractError(f"NPZ field {key!r} contains non-finite values")
        normalized[str(key)] = np.ascontiguousarray(array)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **normalized)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_file(destination)


def safe_numeric_npz_read(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            result = {name: np.asarray(archive[name]) for name in archive.files}
    except Exception as exc:
        raise R12ContractError("cannot safely read numeric NPZ") from exc
    for key, array in result.items():
        if array.dtype.hasobject or array.dtype.kind not in "biuf":
            raise R12ContractError(f"NPZ field {key!r} is not numeric")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise R12ContractError(f"NPZ field {key!r} contains non-finite values")
    return result


def safe_json_write(path: str | os.PathLike[str], value: Any, *, replace: bool = False) -> str:
    destination = Path(path)
    _ensure_output_parent(destination)
    data = _canonical_json_bytes(value)
    if not replace:
        with destination.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return sha256_file(destination)
    if destination.is_symlink():
        raise R12ContractError("refusing to replace a symlinked JSON artifact")
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return sha256_file(destination)


def _ensure_output_parent(path: Path) -> None:
    if path.exists() and path.is_symlink():
        raise R12ContractError("refusing an artifact path through a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_safetensors_write(path: str | os.PathLike[str], tensors: Mapping[str, Any]) -> str:
    destination = Path(path)
    _ensure_output_parent(destination)
    if destination.exists():
        raise FileExistsError(destination)
    values: dict[str, np.ndarray] = {}
    for name, value in tensors.items():
        array = np.asarray(value)
        if array.dtype.hasobject or array.dtype.kind not in "biuf":
            raise R12ContractError("safe tensor artifacts must contain numeric tensors only")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise R12ContractError("safe tensor artifacts cannot contain non-finite values")
        values[str(name)] = np.ascontiguousarray(array)
    try:
        from safetensors.numpy import save_file
    except ImportError as exc:
        raise R12ContractError("safetensors is required for safe model artifacts") from exc
    save_file(values, str(destination))
    return sha256_file(destination)


def safe_safetensors_read(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file

        result = load_file(str(path))
    except Exception as exc:
        raise R12ContractError("cannot safely read safetensors artifact") from exc
    if any(np.asarray(value).dtype.hasobject for value in result.values()):
        raise R12ContractError("safe tensor artifact contains an object tensor")
    return {name: np.asarray(value) for name, value in result.items()}


def parse_gpu_snapshot(
    gpu_rows: str, process_rows: str, *, requested_gpu: int
) -> GPUPreflight:
    if requested_gpu not in ALLOWED_PHYSICAL_GPUS or requested_gpu in EXCLUDED_PHYSICAL_GPUS:
        raise R12ContractError("GPU is not in the R12 physical-card allowlist")
    by_uuid: dict[str, tuple[int, int]] = {}
    for line in gpu_rows.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpu_id = int(parts[0])
            memory = int(parts[2])
        except ValueError:
            continue
        by_uuid[parts[1]] = (gpu_id, memory)
    selected = [memory for _uuid, (gpu_id, memory) in by_uuid.items() if gpu_id == requested_gpu]
    if len(selected) != 1:
        raise R12ContractError("nvidia-smi did not report the requested physical GPU")
    foreign = 0
    for line in process_rows.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or parts[0] not in by_uuid:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        gpu_id = by_uuid[parts[0]][0]
        if gpu_id == requested_gpu and pid > 0:
            foreign += 1
    if selected[0] >= 2000:
        raise R12ContractError("requested GPU has at least 2000 MiB in use")
    if foreign:
        raise R12ContractError("requested GPU has a foreign compute process")
    return GPUPreflight(requested_gpu, selected[0], foreign, True)


def gpu_zero_foreign_preflight(gpu_id: int) -> GPUPreflight:
    if gpu_id not in ALLOWED_PHYSICAL_GPUS:
        raise R12ContractError("GPU 3, 4, 6, and 7 are refused by the R12 guard")
    if os.name != "posix" or not Path("/proc").exists():
        raise R12ContractError("GPU preflight is only available on the isolated Linux worker")
    commands = (
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
    )
    outputs: list[str] = []
    for command in commands:
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            raise R12ContractError("live nvidia-smi GPU preflight failed") from exc
        outputs.append(result.stdout)
    return parse_gpu_snapshot(outputs[0], outputs[1], requested_gpu=gpu_id)


def require_isolated_remote_worker(project_root: str | os.PathLike[str]) -> Path:
    """Enforce the registered remote-only, tmux, isolated storage boundary."""
    root = Path(project_root).expanduser().resolve()
    required_root = (Path.home() / "文档" / "WLLM").resolve()
    try:
        root.relative_to(required_root)
    except ValueError as exc:
        raise R12ContractError("R12 execution must live under ~/文档/WLLM/whatsllm") from exc
    if platform.system() != "Linux" or not os.environ.get("TMUX"):
        raise R12ContractError("R12 execution requires the isolated Linux tmux worker")
    if root.name != "whatsllm":
        raise R12ContractError("remote project checkout must be ~/文档/WLLM/whatsllm")
    enforce_cpu_thread_cap()
    return root


def enforce_cpu_thread_cap() -> None:
    """Keep the combined numerical runtime comfortably below 16 threads."""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        try:
            current = int(os.environ.get(variable, "8"))
        except ValueError:
            current = 8
        os.environ[variable] = str(min(max(current, 1), 8))
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=8)
    except ImportError:
        pass
    try:
        import torch

        torch.set_num_threads(8)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass


def cuda_device_for_physical_gpu(gpu_id: int) -> str:
    if gpu_id not in ALLOWED_PHYSICAL_GPUS:
        raise R12ContractError("physical GPU is outside the R12 allowlist")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return f"cuda:{gpu_id}"
    entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
    if entries != [str(gpu_id)]:
        raise R12ContractError("CUDA_VISIBLE_DEVICES must expose only the preflighted physical GPU")
    return "cuda:0"


def verify_model_file_digests(model_dir: str | os.PathLike[str], expected: Mapping[str, str]) -> dict[str, str]:
    root = Path(model_dir).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise R12ContractError("model cache directory is absent or symlinked")
    resolved_root = root.resolve()
    approved_cache = (Path.home() / "文档" / "WLLM" / "models").resolve()
    try:
        resolved_root.relative_to(approved_cache)
    except ValueError as exc:
        raise R12ContractError("model weights must remain under ~/文档/WLLM/models") from exc
    observed: dict[str, str] = {}
    for name, expected_digest in expected.items():
        if Path(name).name != name or not _HEX64.fullmatch(str(expected_digest)):
            raise R12ContractError("invalid pinned model filename or digest")
        path = resolved_root / name
        if path.is_symlink() or not path.is_file():
            raise R12ContractError(f"safe model file is missing: {name}")
        value = sha256_file(path)
        if value != expected_digest:
            raise R12ContractError(f"safe model file digest mismatch: {name}")
        observed[name] = value
    if not any(name.endswith(".safetensors") for name in observed):
        raise R12ContractError("verified model set has no safetensors weights")
    return observed


def verify_execution_approval(path: str | os.PathLike[str], *, scope: str) -> dict[str, Any]:
    approval = read_json(path)
    if not isinstance(approval, dict):
        raise R12ContractError("execution approval must be a JSON object")
    if (
        approval.get("experiment_id") != R12_ID
        or approval.get("scope") != scope
        or approval.get("approval") != "APPROVED"
        or approval.get("scope_tag") != SCOPE_TAG
    ):
        raise R12ContractError("separate execution approval is absent or scope-mismatched")
    if approval.get("submission_clearance") != SUBMISSION_CLEARANCE:
        raise R12ContractError("execution approval changed the submission boundary")
    if (
        approval.get("new_cloud_spend_usd") != 0
        or approval.get("network_access") is not False
        or approval.get("local_model_cache_only") is not True
        or approval.get("remote_deletions") is not False
        or approval.get("protected_data_access") is not False
    ):
        raise R12ContractError("execution approval violates the zero-spend and data-safety contract")
    return approval


def verify_a400_runtime_bindings(
    *,
    registry: Mapping[str, Any],
    manifest_path: str | os.PathLike[str],
    snapshot_path: str | os.PathLike[str],
    source_folds_path: str | os.PathLike[str],
    execution_lock_path: str | os.PathLike[str],
) -> dict[str, str]:
    """Verify external evidence before filling runtime fields in memory only."""
    manifest = read_json(manifest_path)
    folds = read_json(source_folds_path)
    lock = read_json(execution_lock_path)
    if not all(isinstance(item, dict) for item in (manifest, folds, lock)):
        raise R12ContractError("runtime evidence objects must be JSON mappings")
    values = {
        "a400_manifest_sha256": sha256_file(manifest_path),
        "a400_snapshot_sha256": sha256_file(snapshot_path),
        "a400_source_folds_sha256": sha256_file(source_folds_path),
        "execution_lock_sha256": sha256_file(execution_lock_path),
    }
    if any(registry.get(key) is not None for key in values):
        raise R12ContractError("signed source registry was prefilled or modified")
    if manifest.get("experiment_id") != R12_ID or manifest.get("snapshot_sha256") != values["a400_snapshot_sha256"]:
        raise R12ContractError("A400 manifest is not bound to the validated snapshot")
    if manifest.get("scope_tag") != SCOPE_TAG or manifest.get("submission_clearance") != SUBMISSION_CLEARANCE:
        raise R12ContractError("A400 manifest changed the research-only boundary")
    if manifest.get("source_folds_sha256") != values["a400_source_folds_sha256"]:
        raise R12ContractError("A400 manifest is not bound to source folds")
    scalar_passes = {
        "controller_approval": (True, "APPROVED"),
        "licensing_review": (True, "PASS"),
        "provenance_review": (True, "PASS"),
    }
    for name, accepted in scalar_passes.items():
        value = manifest.get(name)
        if value is not True and value not in accepted:
            raise R12ContractError(f"A400 manifest gate is not affirmative: {name}")
    for name in ("protected_exclusion_certificate", "near_duplicate_audit"):
        evidence = manifest.get(name)
        if (
            not isinstance(evidence, dict)
            or evidence.get("status") != "PASS"
            or evidence.get("signature_verified") is not True
            or not _HEX64.fullmatch(str(evidence.get("sha256", "")))
        ):
            raise R12ContractError(f"A400 signed evidence is absent or invalid: {name}")
    if folds.get("snapshot_sha256") != values["a400_snapshot_sha256"]:
        raise R12ContractError("source folds are bound to another snapshot")
    if lock.get("scientific_config_sha256") != R12_SCIENTIFIC_SHA256:
        raise R12ContractError("execution lock does not bind the signed science configuration")
    required_lock = (
        "implementation_sha256", "dependencies_sha256", "test_suite_sha256", "tokenizer_sha256",
        "labels_sha256", "row_order_sha256", "dev50_projection_sha256", "r06_split_sha256",
        "a400_snapshot_sha256", "source_folds_sha256", "model_revisions", "safe_model_bundle_sha256",
        "hardware", "deterministic_settings",
    )
    if any(not lock.get(name) for name in required_lock):
        raise R12ContractError("execution lock is missing a pre-score binding")
    digest_fields = (
        "implementation_sha256", "dependencies_sha256", "test_suite_sha256", "tokenizer_sha256",
        "labels_sha256", "row_order_sha256", "dev50_projection_sha256", "r06_split_sha256",
        "a400_snapshot_sha256", "source_folds_sha256",
    )
    if not all(_HEX64.fullmatch(str(lock.get(name))) for name in digest_fields):
        raise R12ContractError("execution lock contains a malformed digest")
    expected_labels = sha256_bytes(_canonical_json_bytes(list(CANONICAL_LABELS)))
    if (
        lock.get("labels_sha256") != expected_labels
        or lock.get("dev50_projection_sha256") != DEV50_SHA256
        or lock.get("r06_split_sha256") != R06_SPLIT_SHA256
        or lock.get("a400_snapshot_sha256") != values["a400_snapshot_sha256"]
        or lock.get("source_folds_sha256") != values["a400_source_folds_sha256"]
        or not isinstance(lock.get("model_revisions"), dict)
        or not isinstance(lock.get("safe_model_bundle_sha256"), dict)
        or not isinstance(lock.get("hardware"), dict)
        or not isinstance(lock.get("deterministic_settings"), dict)
    ):
        raise R12ContractError("execution lock fields do not bind the registered data, labels, or hardware")
    runtime = dict(registry)
    runtime.update(values)
    projected = dict(runtime)
    expected = projected.pop("scientific_config_sha256", None)
    for name in registry.get("allowed_runtime_fill_fields", ()):
        projected.pop(name, None)
    if sha256_bytes(_canonical_json_bytes(projected)) != expected:
        raise R12ContractError("runtime evidence changed the signed scientific projection")
    return values


def verify_oof_alignment(
    *, ids: Sequence[int], prompts: Sequence[str], folds: Sequence[int], labels: Sequence[int]
) -> None:
    n = len(ids)
    if not (len(prompts) == len(folds) == len(labels) == n):
        raise R12ContractError("OOF alignment vectors have different lengths")
    if len(set(map(int, ids))) != n:
        raise R12ContractError("OOF row indices are not unique")
    if any(int(fold) not in FOLDS for fold in folds):
        raise R12ContractError("OOF row contains an unknown fold")
    if any(int(label) < 0 or int(label) >= 18 for label in labels):
        raise R12ContractError("OOF row contains an unknown label index")
