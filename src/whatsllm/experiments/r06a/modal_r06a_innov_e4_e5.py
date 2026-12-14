"""R06A E4/E5 hierarchical and span-attention innovation tracks.

This module is offline-safe on import.  Local execution is limited to the
``--dry-run-manifest`` preflight; model downloads and training are only exposed
through explicit Modal functions and never run on the local Mac.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
try:
    from whatsllm.schema import CANONICAL_FAMILIES
except ImportError:  # The frozen repository schema predates the family tuple.
    CANONICAL_FAMILIES = tuple(dict.fromkeys(LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS))

try:
    import modal
except ModuleNotFoundError:  # Import and unit tests remain available offline.
    modal = None  # type: ignore[assignment]


class DataContractError(ValueError):
    """Raised when an R06A input, model, or artifact violates its contract."""


PROJECT_ROOT = Path(__file__).resolve().parents[4]
APP_NAME = "whatsllm-r06a-innov-e4-e5-l40s"
VOLUME_NAME = "whatsllm-r06-cache"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
MODEL_REPO_ID = "answerdotai/ModernBERT-large"
MODEL_VOLUME_PATH = "/vol/models/modernbert-large"
MODEL_ISOLATED_MANIFEST = "/vol/models/r06a_e4_e5_download_manifest.json"
MODEL_LEGACY_MANIFEST = "/vol/models/download_manifest.json"  # read-only compatibility fallback
MAX_LENGTH = 384
HIDDEN_SIZE = 1024
NUM_SPANS = 8
ATTENTION_SIZE = 128
UID_FEATURE_COUNT = 60
UID_HIDDEN_SIZE = 64
MICROBATCH = 8
GRAD_ACCUM = 4
EFFECTIVE_BATCH = MICROBATCH * GRAD_ACCUM
EPOCHS = 4
BACKBONE_LR = 3e-5
HEAD_LR = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
L40S_USD_PER_HOUR = 1.99
BILLING_RESERVE_MULTIPLIER = 1.15

APPROVED_DATA_UPLOADS: tuple[str, ...] = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
    "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet",
)
CODE_UPLOAD_DIRECTORY = "src/whatsllm"
FORBIDDEN_PATH_MARKERS = (
    "train.csv", "holdout", "lockbox", "remote_gpu", ".modal.toml",
    ".env", "secret", "prompt_bank",
)
CODE_UPLOAD_IGNORE = (
    "**/__pycache__/**", "**/*.pyc", "**/*.pt", "**/*.parquet",
    "**/*.csv", "**/*.npz", "**/*train.csv*", "**/*holdout*",
    "**/*lockbox*", "**/*remote_gpu*", "**/*.modal.toml", "**/*secret*",
    "**/*prompt_bank*", "**/*.env", "**/.env",
)
EXPERIMENT_IDS = (
    "E4_hier_margin",
    "E4_hier_ce_only",
    "E5_span_uid_fusion",
    "E5_span_text_only",
)
WEAK_TRIPLES: dict[str, tuple[str, ...]] = {
    "gemini_flash": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "gpt_5_6": ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
}
FAMILY_ORDER = tuple(CANONICAL_FAMILIES)
FAMILY_LABELS = {
    family: tuple(label for label in CANONICAL_LABELS if LABEL_TO_FAMILY[label] == family)
    for family in FAMILY_ORDER
}
EXPECTED_FAMILY_COUNTS = {
    "anthropic": 5, "google": 4, "zai": 2, "openai": 5, "moonshot": 1, "qwen": 1,
}

RELEASE_OPTIONS = {
    "single_use_containers": True,
    "min_containers": 0,
    "scaledown_window": 2,
    "max_containers": 1,
}
CACHE_FUNCTION_OPTIONS = {"cpu": 2.0, "memory": 8192, "timeout": 900, **RELEASE_OPTIONS}
GPU_FUNCTION_OPTIONS = {
    "gpu": "L40S", "cpu": 4.0, "memory": 24576, "timeout": 2400, **RELEASE_OPTIONS,
}
MODAL_FUNCTION_OPTIONS: dict[str, dict[str, Any]] = {
    "cache_modernbert_large_e4_e5": dict(CACHE_FUNCTION_OPTIONS),
    "get_e1b_h4_oof_if_present": dict(CACHE_FUNCTION_OPTIONS),
    "run_e4_hier_margin_l40s": dict(GPU_FUNCTION_OPTIONS),
    "run_e4_hier_ce_only_l40s": dict(GPU_FUNCTION_OPTIONS),
    "run_e5_span_uid_l40s": dict(GPU_FUNCTION_OPTIONS),
    "run_e5_span_text_only_l40s": dict(GPU_FUNCTION_OPTIONS),
}


def _scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _forbidden_path(value: str | Path) -> bool:
    normalized = str(value).replace("\\", "/").casefold()
    return any(marker in normalized for marker in FORBIDDEN_PATH_MARKERS)


def _uid_matrix_from_arrow(table: Any, names: Sequence[str]) -> np.ndarray:
    """Materialize the registered 60-vector, deriving its published delta alias.

    The source M7B parquet stores the final byte-NLL difference under the
    ``dual_`` prefix while ``dual_lm_feature_names`` registers the unprefixed
    name. Its value is checked against the exact difference of the two source
    FP64 byte-NLL fields.
    """
    columns: list[np.ndarray] = []
    delta_name = "qwen3_minus_smollm2_byte_normalized_nll"
    for name in names:
        if name in table.column_names:
            field = table.schema.field(name)
            if str(field.type) != "double":
                raise DataContractError(f"M7B UID feature must be float64: {name}")
            values = table[name].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        elif name == delta_name:
            source_names = (
                "smollm2_byte_normalized_nll",
                "qwen3_byte_normalized_nll",
                "dual_qwen3_minus_smollm2_byte_normalized_nll",
            )
            if not set(source_names).issubset(table.column_names):
                raise DataContractError("M7B parquet lacks the registered UID byte-NLL delta sources")
            for source_name in source_names:
                if str(table.schema.field(source_name).type) != "double":
                    raise DataContractError(f"M7B UID delta source must be float64: {source_name}")
            first = table[source_names[0]].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            second = table[source_names[1]].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            recorded = table[source_names[2]].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            values = second - first
            if not np.array_equal(values, recorded):
                raise DataContractError("M7B stored byte-NLL delta does not match its source columns")
        else:
            raise DataContractError(f"M7B UID table lacks registered feature: {name}")
        if not np.isfinite(values).all():
            raise DataContractError(f"M7B UID feature contains NaN or infinity: {name}")
        columns.append(values)
    matrix = np.column_stack(columns).astype(np.float64, copy=False)
    if matrix.shape != (table.num_rows, UID_FEATURE_COUNT) or not np.isfinite(matrix).all():
        raise DataContractError("materialized M7B UID matrix is not N x 60 finite float64")
    return matrix


def _filtered_source_files(source_root: Path) -> list[Path]:
    root = Path("/root") if Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv").is_file() else PROJECT_ROOT.resolve()
    files: list[Path] = []
    for child in sorted(source_root.rglob("*")):
        if child.is_dir() or "__pycache__" in child.parts:
            continue
        resolved = child.resolve(strict=False)
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise DataContractError("source symlink escapes the src/whatsllm whitelist") from exc
        if relative.parts[:2] != ("src", "whatsllm"):
            raise DataContractError("source upload escapes src/whatsllm")
        if _forbidden_path(relative):
            continue
        if child.suffix.casefold() in {".pyc", ".pt", ".parquet", ".csv", ".npz"}:
            continue
        files.append(resolved)
    return files


def _validate_m7b_uid_features(
    path: Path | None = None,
    *,
    expected_rows: Any | None = None,
) -> dict[str, Any]:
    """Validate exact M7B UID IDs, scope, split binding, and 60 FP64 columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from whatsllm.experiments.r06a.m7b_uid_features import dual_lm_feature_names

    target = path or (PROJECT_ROOT / APPROVED_DATA_UPLOADS[6])
    table = pq.read_table(target)
    metadata = table.schema.metadata or {}
    if metadata.get(b"training_scope", b"").decode("ascii", errors="strict") != TRAINING_SCOPE:
        raise DataContractError("M7B UID training_scope must be LOCAL_RESEARCH_ONLY")
    if metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("M7B UID R06 split SHA-256 does not match the frozen split")
    names = tuple(dual_lm_feature_names("smollm2", "qwen3"))
    if len(names) != UID_FEATURE_COUNT:
        raise DataContractError("registered M7B feature contract is not exactly 60 columns")
    required_identity = {"id", "prompt_id", "model", "r06_dev_fold", "utf8_bytes"}
    if not required_identity.issubset(table.column_names):
        raise DataContractError("M7B UID parquet lacks required identity or feature columns")
    ids = table["id"].to_pylist()
    if table.num_rows != 4133 or len(set(map(str, ids))) != 4133 or any(value is None for value in ids):
        raise DataContractError("M7B UID table must have exactly 4,133 unique non-null IDs")
    _uid_matrix_from_arrow(table, names)
    if expected_rows is not None:
        expected = expected_rows[["id", "prompt_id", "model", "r06_dev_fold", "text"]].copy()
        actual = table.select(["id", "prompt_id", "model", "r06_dev_fold", "utf8_bytes"]).to_pandas()
        expected["id"] = expected["id"].astype(str)
        actual["id"] = actual["id"].astype(str)
        if set(actual["id"]) != set(expected["id"]):
            raise DataContractError("M7B UID IDs do not align 1:1 with Dev-50 + admitted P1 + P2")
        expected = expected.set_index("id").sort_index()
        actual = actual.set_index("id").sort_index()
        for column in ("prompt_id", "model", "r06_dev_fold"):
            left = expected[column].astype(str).to_numpy()
            right = actual[column].astype(str).to_numpy()
            if not np.array_equal(left, right):
                raise DataContractError(f"M7B UID identity field differs from admitted sources: {column}")
        expected_utf8_bytes = expected["text"].map(lambda value: len(str(value).encode("utf-8"))).to_numpy(dtype=np.int64)
        actual_utf8_bytes = actual["utf8_bytes"].to_numpy(dtype=np.int64)
        if not np.array_equal(expected_utf8_bytes, actual_utf8_bytes):
            raise DataContractError("M7B UID utf8_bytes do not match the exact admitted text rows")
    return {
        "path": str(target),
        "rows": int(table.num_rows),
        "unique_ids": len(set(map(str, ids))),
        "feature_count": len(names),
        "feature_names": list(names),
        "training_scope": TRAINING_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }


def _validate_dev50_projection() -> dict[str, Any]:
    import pyarrow.parquet as pq

    projection_path = PROJECT_ROOT / APPROVED_DATA_UPLOADS[0]
    split_path = PROJECT_ROOT / APPROVED_DATA_UPLOADS[4]
    if _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise DataContractError("R06 split assignment CSV SHA-256 differs from the frozen digest")
    table = pq.read_table(projection_path, columns=["id", "prompt_id", "model", "r06_dev_fold"])
    metadata = pq.read_metadata(projection_path).metadata or {}
    split_binding = metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict")
    if split_binding != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Dev-50 projection does not bind to the frozen split SHA-256")
    frame = table.to_pandas()
    if (
        len(frame) != 900 or frame["id"].astype(str).duplicated().any()
        or frame["prompt_id"].nunique() != 50
        or set(frame["model"].astype(str)) != set(CANONICAL_LABELS)
        or frame.groupby("r06_dev_fold").size().reindex(range(5)).tolist() != [180] * 5
        or frame.groupby("r06_dev_fold")["prompt_id"].nunique().reindex(range(5)).tolist() != [10] * 5
    ):
        raise DataContractError("Dev-50 projection violates the frozen 900-row/five-fold contract")
    return {"path": APPROVED_DATA_UPLOADS[0], "rows": 900, "prompts": 50, "r06_split_sha256": split_binding}


def validate_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Validate exactly the seven approved data files plus filtered package code."""
    import pandas as pd
    import pyarrow.parquet as pq

    if isinstance(paths, (str, os.PathLike)):
        raise DataContractError("upload paths must be a sequence")
    root = Path("/root") if Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv").is_file() else PROJECT_ROOT.resolve()
    allowed = {Path(value) for value in APPROVED_DATA_UPLOADS}
    included: set[Path] = set()
    seen: set[Path] = set()
    normalized: list[Path] = []
    saw_code_directory = False
    for supplied in paths:
        if _forbidden_path(supplied):
            raise DataContractError(f"forbidden path in Modal upload list: {supplied}")
        candidate = Path(supplied)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise DataContractError(f"upload path escapes the project root: {supplied}") from exc
        if relative in seen:
            raise DataContractError(f"duplicate upload path: {relative.as_posix()}")
        seen.add(relative)
        if relative in allowed:
            if not candidate.is_file():
                raise DataContractError(f"approved upload is missing: {relative.as_posix()}")
            included.add(relative)
            normalized.append(candidate)
        elif relative == Path(CODE_UPLOAD_DIRECTORY):
            if not candidate.is_dir():
                raise DataContractError("src/whatsllm upload directory is missing")
            saw_code_directory = True
            normalized.extend(_filtered_source_files(candidate))
        elif relative.parts[:2] == ("src", "whatsllm") and candidate.is_file():
            if not _forbidden_path(relative) and candidate.suffix.casefold() not in {".pyc", ".pt", ".parquet", ".csv", ".npz"}:
                normalized.append(candidate)
        else:
            raise DataContractError(f"unapproved Modal upload path: {relative.as_posix()}")
    missing = sorted(item.as_posix() for item in allowed - included)
    if missing or not saw_code_directory:
        raise DataContractError(f"upload must include exactly seven approved files and src/whatsllm; missing={missing}")
    for path in normalized:
        if _forbidden_path(path.relative_to(root)):
            raise DataContractError(f"forbidden path would be uploaded: {path.relative_to(root)}")

    _validate_dev50_projection()
    dev = pq.read_table(PROJECT_ROOT / APPROVED_DATA_UPLOADS[0], columns=["id", "prompt_id", "model", "r06_dev_fold", "text"]).to_pandas()
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev["model"] = dev["model"].astype(str)
    external_frames = []
    expected_rows = {"P1": 2466, "P2": 767}
    admission = json.loads((PROJECT_ROOT / APPROVED_DATA_UPLOADS[3]).read_text(encoding="utf-8"))
    artifacts = admission.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 2:
        raise DataContractError("admission manifest must name exactly P1 and P2")
    for source, relative, incomplete in (
        ("P1", APPROVED_DATA_UPLOADS[1], False),
        ("P2", APPROVED_DATA_UPLOADS[2], True),
    ):
        admission_entry = [entry for entry in artifacts if isinstance(entry, dict) and entry.get("name") == source]
        if len(admission_entry) != 1:
            raise DataContractError(f"admission manifest is missing the unique {source} artifact")
        entry = admission_entry[0]
        if entry.get("path") != relative or int(entry.get("admitted_rows", -1)) != expected_rows[source]:
            raise DataContractError(f"admitted {source} source path or row count differs from whitelist")
        source_path = PROJECT_ROOT / relative
        if _sha256_file(source_path) != entry.get("sha256"):
            raise DataContractError(f"admitted {source} SHA-256 differs from its manifest")
        frame = pq.read_table(source_path, columns=["id", "prompt_id", "model", "text", "r03_linked_component_match"]).to_pandas()
        frame = frame.loc[~frame["r03_linked_component_match"].fillna(False).astype(bool)].copy()
        if len(frame) != expected_rows[source]:
            raise DataContractError(f"admitted {source} has an unexpected post-admission row count")
        frame["id"] = frame["id"].astype(str)
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["model"] = frame["model"].astype(str)
        # The M7B derived table intentionally omits external prompt identifiers.
        frame["prompt_id"] = ""
        # P1/P2 prompts are separate from the official R06 prompt IDs and are
        # included in every outer training fold; their registered fold value is -1.
        frame["r06_dev_fold"] = -1
        if set(frame["model"]).difference(CANONICAL_LABELS):
            raise DataContractError(f"admitted {source} rows contain non-canonical labels")
        frame["source"] = source
        frame["is_incomplete_pool"] = incomplete
        external_frames.append(frame[["id", "prompt_id", "model", "r06_dev_fold", "text"]])
    external = pd.concat(external_frames, ignore_index=True)
    all_rows = pd.concat([dev[["id", "prompt_id", "model", "r06_dev_fold", "text"]], external], ignore_index=True)
    if len(all_rows) != 4133 or all_rows["id"].duplicated().any():
        raise DataContractError("Dev-50 + admitted P1 + P2 must contain exactly 4,133 unique IDs")
    _validate_m7b_uid_features(PROJECT_ROOT / APPROVED_DATA_UPLOADS[6], expected_rows=all_rows)

    return sorted(set(normalized))


def _build_upload_path_list() -> list[Path]:
    return [PROJECT_ROOT / value for value in APPROVED_DATA_UPLOADS] + [PROJECT_ROOT / CODE_UPLOAD_DIRECTORY]


def dry_run_manifest() -> dict[str, Any]:
    """Return the offline-only plan after validating the strict upload boundary."""
    _validate_dev50_projection()
    return {
        "format": "r06a_innov_e4_e5_modal_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        **_scope_metadata(),
        "approved_data_uploads": list(APPROVED_DATA_UPLOADS),
        "filtered_code_upload": CODE_UPLOAD_DIRECTORY,
        "code_upload_ignored": list(CODE_UPLOAD_IGNORE),
        "model": {"repo_id": MODEL_REPO_ID, "volume_path": MODEL_VOLUME_PATH, "hidden_size": HIDDEN_SIZE},
        "folds": {"count": 5, "train_rows": 3953, "official_train_rows": 720, "p1_rows": 2466, "p2_rows": 767, "validation_rows": 180},
        "h4": {"incomplete_relative_weight": 0.5, "official_to_external_mass_ratio": 2.0, "mean_sample_weight": 1.0},
        "training": {"max_length": MAX_LENGTH, "microbatch": MICROBATCH, "grad_accum": GRAD_ACCUM, "effective_batch": EFFECTIVE_BATCH, "epochs": EPOCHS, "updates_per_fold": 496, "backbone_lr": BACKBONE_LR, "new_head_lr": HEAD_LR, "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO},
        "arms": list(EXPERIMENT_IDS),
        "weak_triples": {key: list(value) for key, value in WEAK_TRIPLES.items()},
        "functions": MODAL_FUNCTION_OPTIONS,
        "cold_start_contract": {"reload_bf16": "<2e-3 and zero label mismatch for all folds", "fold_0_fp32_batch1_vs_batch4": "<1e-4 and zero mismatch", "fold_0_fp32_reload": "<1e-5 and zero mismatch"},
        "no_local_modal_run": True,
        "no_local_model_download": True,
        "no_local_training_or_inference": True,
        "lockbox_access": False,
        "pickle_artifacts": False,
        "manifest_paths": {"write_only": MODEL_ISOLATED_MANIFEST, "read_only_fallback": MODEL_LEGACY_MANIFEST},
    }


def _canonical_label_indices() -> dict[str, int]:
    return {label: index for index, label in enumerate(CANONICAL_LABELS)}


class E4HierarchicalHead(nn.Module):
    """Family-then-sibling factorization with normalized joint log-probabilities."""

    def __init__(self, hidden_size: int = HIDDEN_SIZE, dropout: float = 0.1):
        super().__init__()
        sizes = {family: len(FAMILY_LABELS[family]) for family in FAMILY_ORDER}
        if sizes != EXPECTED_FAMILY_COUNTS:
            raise DataContractError(f"canonical family counts changed: {sizes}")
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)
        self.family_classifier = nn.Linear(hidden_size, len(FAMILY_ORDER), dtype=torch.float32)
        with torch.no_grad():
            self.family_classifier.bias.copy_(torch.tensor([math.log(sizes[family]) for family in FAMILY_ORDER]))
        self.sibling_heads = nn.ModuleDict({
            family: nn.Linear(hidden_size, sizes[family], dtype=torch.float32)
            for family in FAMILY_ORDER if sizes[family] > 1
        })
        self.family_index = {family: index for index, family in enumerate(FAMILY_ORDER)}
        self.label_index = _canonical_label_indices()
        self.sibling_index = {
            family: {label: index for index, label in enumerate(FAMILY_LABELS[family])}
            for family in FAMILY_ORDER
        }
        self.label_to_family = dict(LABEL_TO_FAMILY)

    def forward(self, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h = F.layer_norm(cls.float(), (self.hidden_size,), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
        h = self.dropout(h)
        family_logits = self.family_classifier(h).float()
        family_logprob = F.log_softmax(family_logits, dim=-1)
        sibling_logits = {family: head(h).float() for family, head in self.sibling_heads.items()}
        joint = torch.empty((len(cls), len(CANONICAL_LABELS)), device=cls.device, dtype=torch.float32)
        for label, label_idx in self.label_index.items():
            family = self.label_to_family[label]
            value = family_logprob[:, self.family_index[family]]
            if family in sibling_logits:
                conditional = F.log_softmax(sibling_logits[family], dim=-1)
                value = value + conditional[:, self.sibling_index[family][label]]
            joint[:, label_idx] = value
        return joint, family_logits, sibling_logits


def sibling_margin_per_row(
    sibling_logits: Mapping[str, torch.Tensor], targets: torch.Tensor, *, margin: float = 0.30
) -> torch.Tensor:
    """Apply the registered hinge only to the Gemini Flash and GPT-5.6 triples."""
    if targets.ndim != 1:
        raise ValueError("targets must be a one-dimensional canonical class index tensor")
    output = torch.zeros(len(targets), dtype=torch.float32, device=targets.device)
    labels = tuple(CANONICAL_LABELS)
    for triple in WEAK_TRIPLES.values():
        family = LABEL_TO_FAMILY[triple[0]]
        if any(LABEL_TO_FAMILY[label] != family for label in triple):
            raise DataContractError("weak sibling triple spans multiple canonical families")
        logits = sibling_logits.get(family)
        if logits is None:
            raise ValueError(f"missing sibling logits for weak family {family}")
        sibling_position = {label: index for index, label in enumerate(FAMILY_LABELS[family])}
        triple_rows = [sibling_position[label] for label in triple]
        for target_label in triple:
            target_global = labels.index(target_label)
            selected = targets == target_global
            if not bool(selected.any()):
                continue
            target_sibling = sibling_position[target_label]
            other_rows = [index for index in triple_rows if index != target_sibling]
            row_logits = logits[selected]
            hinges = F.relu(float(margin) + row_logits[:, other_rows] - row_logits[:, target_sibling, None])
            output[selected] = 0.5 * hinges.sum(dim=-1)
    return output


class SpanAttentionPooler(nn.Module):
    """Four-layer scalar mix followed by masked two-level 8-span attention."""

    def __init__(self, hidden_size: int = HIDDEN_SIZE, attention_size: int = ATTENTION_SIZE, spans: int = NUM_SPANS):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.spans = int(spans)
        self.gamma_mix = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.token_projection = nn.Linear(hidden_size, attention_size, dtype=torch.float32)
        self.token_vector = nn.Parameter(torch.empty(attention_size, dtype=torch.float32))
        self.span_positions = nn.Parameter(torch.zeros(spans, hidden_size, dtype=torch.float32))
        self.span_projection = nn.Linear(hidden_size, attention_size, dtype=torch.float32)
        self.span_vector = nn.Parameter(torch.empty(attention_size, dtype=torch.float32))
        nn.init.normal_(self.token_vector, std=attention_size ** -0.5)
        nn.init.normal_(self.span_vector, std=attention_size ** -0.5)

    @staticmethod
    def _masked_attention(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        masked = scores.float().masked_fill(~mask, -torch.inf)
        has_value = mask.any(dim=dim, keepdim=True)
        safe = torch.where(has_value, masked, torch.zeros_like(masked))
        weights = torch.softmax(safe, dim=dim) * mask.to(dtype=torch.float32)
        return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor,
        special_tokens_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(hidden_states) != 4:
            raise ValueError("span pooling requires exactly the final four transformer block outputs")
        if any(tensor.ndim != 3 for tensor in hidden_states):
            raise ValueError("hidden states must have shape [batch, tokens, hidden]")
        stacked = torch.stack([state.float() for state in hidden_states], dim=0)
        mixed = torch.einsum("l,lbth->bth", torch.softmax(self.gamma_mix.float(), dim=0), stacked)
        active = attention_mask.to(dtype=torch.bool)
        if special_tokens_mask is not None:
            content = active & ~special_tokens_mask.to(dtype=torch.bool)
            no_content = ~content.any(dim=1)
            content = torch.where(no_content[:, None], active, content)
        else:
            content = active
        batch, tokens, _ = mixed.shape
        span_mask = torch.zeros((batch, self.spans, tokens), dtype=torch.bool, device=mixed.device)
        span_valid = torch.zeros((batch, self.spans), dtype=torch.bool, device=mixed.device)
        for row in range(batch):
            positions = torch.nonzero(content[row], as_tuple=False).flatten()
            length = int(positions.numel())
            if length == 0:
                continue
            bins = torch.div(torch.arange(length, device=mixed.device) * self.spans, length, rounding_mode="floor").clamp_max(self.spans - 1)
            span_mask[row, bins, positions] = True
            span_valid[row] = torch.bincount(bins, minlength=self.spans) > 0

        token_scores = torch.einsum("bth,h->bt", torch.tanh(self.token_projection(mixed.float())), self.token_vector.float())
        token_scores = token_scores[:, None, :].expand(-1, self.spans, -1)
        token_weights = self._masked_attention(token_scores, span_mask, dim=-1)
        span_vectors = torch.einsum("bst,bth->bsh", token_weights, mixed.float())
        span_vectors = span_vectors + self.span_positions.float()[None, :, :]
        span_scores = torch.einsum("bsh,h->bs", torch.tanh(self.span_projection(span_vectors)), self.span_vector.float())
        span_weights = self._masked_attention(span_scores, span_valid, dim=-1)
        pooled = torch.einsum("bs,bsh->bh", span_weights, span_vectors)
        return pooled.float(), span_valid


class E5SpanClassifier(nn.Module):
    """E5 text head with optional fold-safe gated M7B UID fusion."""

    def __init__(self, hidden_size: int = HIDDEN_SIZE, *, use_uid: bool = False):
        super().__init__()
        self.pooler = SpanAttentionPooler(hidden_size)
        self.use_uid = bool(use_uid)
        self.uid_mu = nn.Parameter(torch.zeros(UID_FEATURE_COUNT, dtype=torch.float64), requires_grad=False)
        self.uid_sigma = nn.Parameter(torch.ones(UID_FEATURE_COUNT, dtype=torch.float64), requires_grad=False)
        if use_uid:
            self.uid_projection = nn.Linear(UID_FEATURE_COUNT, UID_HIDDEN_SIZE, dtype=torch.float32)
            self.film_projection = nn.Linear(UID_HIDDEN_SIZE, 2 * hidden_size, dtype=torch.float32)
            nn.init.zeros_(self.film_projection.weight)
            nn.init.zeros_(self.film_projection.bias)
            self.gate_uid = nn.Parameter(torch.zeros(UID_HIDDEN_SIZE, dtype=torch.float32))
            self.gate_text = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
            self.gate_bias = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.classifier = nn.Linear(hidden_size, len(CANONICAL_LABELS), dtype=torch.float32)

    @torch.no_grad()
    def set_uid_standardizer(self, mu: torch.Tensor | np.ndarray, sigma: torch.Tensor | np.ndarray) -> None:
        if not self.use_uid:
            raise ValueError("UID standardization is unavailable on the text-only control")
        mu_tensor = torch.as_tensor(mu, dtype=torch.float64, device=self.uid_mu.device)
        sigma_tensor = torch.as_tensor(sigma, dtype=torch.float64, device=self.uid_sigma.device).clamp_min(1e-6)
        if mu_tensor.shape != (UID_FEATURE_COUNT,) or sigma_tensor.shape != (UID_FEATURE_COUNT,):
            raise ValueError("UID mu and sigma must each have exactly 60 values")
        if not torch.isfinite(mu_tensor).all() or not torch.isfinite(sigma_tensor).all():
            raise ValueError("UID mu and sigma must be finite")
        self.uid_mu.copy_(mu_tensor)
        self.uid_sigma.copy_(sigma_tensor)

    def fuse(self, h_bar: torch.Tensor, uid_raw: torch.Tensor) -> torch.Tensor:
        if not self.use_uid:
            raise ValueError("UID fusion requested from text-only control")
        z = ((uid_raw.to(torch.float64) - self.uid_mu) / self.uid_sigma.clamp_min(1e-6)).clamp(-5.0, 5.0).float()
        q = F.gelu(self.uid_projection(z))
        gamma_film, delta_film = self.film_projection(q).chunk(2, dim=-1)
        gate = torch.sigmoid(F.linear(q, self.gate_uid[None, :])[:, 0] + F.linear(h_bar.float(), self.gate_text[None, :])[:, 0] + self.gate_bias)
        return h_bar.float() + gate[:, None] * (0.25 * torch.tanh(gamma_film) * h_bar.float() + delta_film)

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor,
        special_tokens_mask: torch.Tensor,
        uid_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, span_valid = self.pooler(hidden_states, attention_mask, special_tokens_mask)
        if self.use_uid:
            if uid_raw is None:
                raise ValueError("E5 UID inference requires precomputed_uid_60")
            pooled = self.fuse(pooled, uid_raw)
        elif uid_raw is not None:
            raise ValueError("text-only E5 control must not receive UID features")
        return self.classifier(pooled.float()).float(), pooled, span_valid


def fit_uid_standardizer(values: Any, train_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Fit unweighted FP64 population mean/std on the supplied fold train rows."""
    matrix = np.asarray(values, dtype=np.float64)
    indices = np.asarray(list(train_indices), dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[1] != UID_FEATURE_COUNT or not len(indices):
        raise ValueError("UID matrix must be N x 60 and train_indices must be non-empty")
    train = matrix[indices]
    if not np.isfinite(train).all():
        raise ValueError("UID fold training features must be finite")
    mu = train.mean(axis=0, dtype=np.float64)
    sigma = np.maximum(train.std(axis=0, dtype=np.float64, ddof=0), 1e-6)
    return mu, sigma


def compute_h4_weights(
    labels: Sequence[str], is_external: Sequence[bool], is_incomplete_pool: Sequence[bool]
) -> np.ndarray:
    """Reuse the registered E1 H4 class/source mass implementation."""
    from .modal_r06a_explore_encoders import compute_h4_confidence_class_mass_weights

    weights = np.asarray(
        compute_h4_confidence_class_mass_weights(
            labels, is_external, is_incomplete_pool,
            incomplete_relative_weight=0.5,
            official_to_external_mass_ratio=2.0,
        ),
        dtype=np.float64,
    )
    if not np.isfinite(weights).all() or np.any(weights <= 0) or not math.isclose(float(weights.mean()), 1.0, abs_tol=1e-12):
        raise DataContractError("reused H4 weights failed finite positive mean-one contract")
    return weights


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("direct Python execution supports only --dry-run-manifest; use Modal CLI for cloud execution")
    validated = validate_upload_whitelist(_build_upload_path_list())
    manifest = dry_run_manifest()
    manifest["validated_upload_file_count"] = len(validated)
    manifest["validated_upload_bytes"] = int(sum(path.stat().st_size for path in validated))
    manifest["m7b_uid_preflight"] = _validate_m7b_uid_features()
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


def _load_remote_training_inputs() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load only the seven approved Dev-50/admitted/derived training inputs."""
    import pandas as pd
    import pyarrow.parquet as pq

    root = Path("/root") if Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv").is_file() else PROJECT_ROOT
    dev_path = root / APPROVED_DATA_UPLOADS[0]
    p1_path = root / APPROVED_DATA_UPLOADS[1]
    p2_path = root / APPROVED_DATA_UPLOADS[2]
    admission_path = root / APPROVED_DATA_UPLOADS[3]
    split_path = root / APPROVED_DATA_UPLOADS[4]
    uid_path = root / APPROVED_DATA_UPLOADS[6]
    if _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise DataContractError("remote split assignment digest differs from the frozen contract")
    projection_metadata = pq.read_metadata(dev_path).metadata or {}
    if projection_metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("remote Dev-50 projection split binding is invalid")
    dev = pq.read_table(dev_path, columns=["id", "prompt_id", "text", "model", "r06_dev_fold"]).to_pandas()
    if len(dev) != 900:
        raise DataContractError("remote Dev-50 projection must contain exactly 900 rows")
    for column in ("id", "prompt_id", "text", "model"):
        dev[column] = dev[column].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype(int)

    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    if (
        admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 manifest does not authorize local-research-only training")
    expected_sources = {
        "P1": (APPROVED_DATA_UPLOADS[1], 2466, False, p1_path),
        "P2": (APPROVED_DATA_UPLOADS[2], 767, True, p2_path),
    }
    admitted: list[Any] = []
    artifact_rows = admission.get("artifacts")
    if not isinstance(artifact_rows, list) or len(artifact_rows) != 2:
        raise DataContractError("admission manifest must contain exactly P1 and P2")
    for source, (relative, expected_count, incomplete, path) in expected_sources.items():
        matches = [row for row in artifact_rows if isinstance(row, dict) and row.get("name") == source]
        if len(matches) != 1:
            raise DataContractError(f"admission manifest lacks unique {source} record")
        entry = matches[0]
        if entry.get("path") != relative or int(entry.get("admitted_rows", -1)) != expected_count:
            raise DataContractError(f"admission manifest {source} path or row count changed")
        if _sha256_file(path) != entry.get("sha256"):
            raise DataContractError(f"admitted {source} file SHA-256 mismatch")
        frame = pq.read_table(
            path,
            columns=["id", "prompt_id", "text", "model", "r03_linked_component_match"],
        ).to_pandas()
        frame = frame.loc[~frame["r03_linked_component_match"].fillna(False).astype(bool)].copy()
        if len(frame) != expected_count:
            raise DataContractError(f"admitted {source} rows differ from the frozen count")
        for column in ("id", "prompt_id", "text", "model"):
            frame[column] = frame[column].astype(str)
        frame["prompt_id"] = ""
        # These external examples participate in every fold. The M7B table
        # records their r06_dev_fold as -1 by design.
        frame["r06_dev_fold"] = -1
        frame["is_external"] = True
        frame["is_incomplete_pool"] = incomplete
        frame["source"] = source
        admitted.append(frame[["id", "prompt_id", "text", "model", "r06_dev_fold", "is_external", "is_incomplete_pool", "source"]])

    official = dev.copy()
    official["is_external"] = False
    official["is_incomplete_pool"] = False
    official["source"] = "OFFICIAL"
    rows = pd.concat([official, *admitted], ignore_index=True)
    if len(rows) != 4133 or rows["id"].duplicated().any():
        raise DataContractError("official Dev-50 + P1 + P2 must contain 4,133 unique IDs")
    if not bool(rows["model"].astype(str).isin(CANONICAL_LABELS).all()):
        raise DataContractError("training inputs contain non-canonical model labels")

    uid_result = _validate_m7b_uid_features(uid_path, expected_rows=rows)
    from whatsllm.experiments.r06a.m7b_uid_features import dual_lm_feature_names

    uid_names = tuple(dual_lm_feature_names("smollm2", "qwen3"))
    uid_columns = set(uid_names)
    uid_columns.update(("id", "smollm2_byte_normalized_nll", "qwen3_byte_normalized_nll", "dual_qwen3_minus_smollm2_byte_normalized_nll"))
    available_uid_columns = set(pq.read_schema(uid_path).names)
    uid_table = pq.read_table(uid_path, columns=sorted(uid_columns & available_uid_columns))
    uid_ids = [str(value) for value in uid_table["id"].to_pylist()]
    uid_position = {identifier: index for index, identifier in enumerate(uid_ids)}
    if set(uid_position) != set(rows["id"].astype(str)) or len(uid_position) != len(uid_ids):
        raise DataContractError("M7B UID IDs do not align exactly to training rows")
    uid_matrix_all = _uid_matrix_from_arrow(uid_table, uid_names)
    uid_order = [uid_position[identifier] for identifier in rows["id"].astype(str).tolist()]
    uid_matrix = uid_matrix_all[uid_order]
    if uid_matrix.shape != (len(rows), UID_FEATURE_COUNT) or not np.isfinite(uid_matrix).all():
        raise DataContractError("M7B UID matrix shape or values violate the 60-feature contract")
    rows["uid_row"] = np.arange(len(rows), dtype=np.int64)
    return dev.reset_index(drop=True), rows.reset_index(drop=True), uid_matrix, uid_result


def _file_entries(root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append({"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    return entries


def _manifest_digest(files: Sequence[Mapping[str, Any]]) -> str:
    return _sha256_bytes(_canonical_json_bytes(list(files)))


def _verified_model_entry(manifest_path: Path, *, model_dir: Path) -> dict[str, Any] | None:
    """Read and SHA-verify a prior cache manifest without modifying it."""
    if not manifest_path.is_file() or not model_dir.is_dir():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    models = manifest.get("models") if isinstance(manifest, dict) else None
    if not isinstance(models, dict):
        return None
    records = [value for value in models.values() if isinstance(value, dict) and value.get("repo_id") == MODEL_REPO_ID]
    if not records:
        return None
    entry = records[0]
    recorded = entry.get("files")
    if not isinstance(recorded, list) or not recorded:
        return None
    actual = _file_entries(model_dir)
    expected_map = {item.get("path"): item for item in recorded if isinstance(item, dict)}
    actual_map = {item["path"]: item for item in actual}
    if not expected_map or set(expected_map) != set(actual_map):
        return None
    for relative, record in expected_map.items():
        if actual_map[relative].get("sha256") != record.get("sha256") or actual_map[relative].get("size_bytes") != record.get("size_bytes"):
            return None
    expected_manifest_digest = _manifest_digest(recorded)
    if entry.get("files_manifest_sha256") not in (None, expected_manifest_digest):
        return None
    revision = str(entry.get("resolved_commit_sha", entry.get("revision", "")))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None
    if not any(Path(item["path"]).suffix.casefold() in {".safetensors", ".bin"} for item in actual):
        return None
    return {
        "repo_id": MODEL_REPO_ID,
        "resolved_commit_sha": revision,
        "local_path": str(model_dir),
        "files": actual,
        "files_manifest_sha256": expected_manifest_digest,
        "verified_from": str(manifest_path),
    }


def _verify_isolated_model_manifest(manifest_path: Path, model_dir: Path) -> dict[str, Any] | None:
    try:
        isolated = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(isolated, dict) or isolated.get("repo_id") != MODEL_REPO_ID:
        return None
    if isolated.get("training_scope") != TRAINING_SCOPE or isolated.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256:
        return None
    return _verified_model_entry_from_entry(isolated, model_dir)


def _verified_model_entry_from_entry(entry: Mapping[str, Any], model_dir: Path) -> dict[str, Any] | None:
    recorded = entry.get("files")
    if not isinstance(recorded, list) or not recorded:
        return None
    actual = _file_entries(model_dir)
    expected = {item.get("path"): item for item in recorded if isinstance(item, dict)}
    actual_map = {item["path"]: item for item in actual}
    if not expected or set(expected) != set(actual_map):
        return None
    for key, value in expected.items():
        if actual_map[key].get("sha256") != value.get("sha256") or actual_map[key].get("size_bytes") != value.get("size_bytes"):
            return None
    revision = str(entry.get("resolved_commit_sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None
    if entry.get("files_manifest_sha256") != _manifest_digest(recorded):
        return None
    return {
        "repo_id": MODEL_REPO_ID,
        "resolved_commit_sha": revision,
        "local_path": str(model_dir),
        "files": actual,
        "files_manifest_sha256": _manifest_digest(recorded),
        "verified_from": str(MODEL_ISOLATED_MANIFEST),
    }


def _cache_model_remote() -> dict[str, Any]:
    """Reuse an authenticated existing ModernBERT snapshot or download to Volume."""
    from huggingface_hub import HfApi, snapshot_download

    started = time.perf_counter()
    volume_models = Path("/vol/models")
    volume_models.mkdir(parents=True, exist_ok=True)
    model_dir = Path(MODEL_VOLUME_PATH)
    isolated_path = Path(MODEL_ISOLATED_MANIFEST)
    cached = _verify_isolated_model_manifest(isolated_path, model_dir)
    if cached is None:
        cached = _verified_model_entry(Path(MODEL_LEGACY_MANIFEST), model_dir=model_dir)
    if cached is not None:
        isolated = {
            "format": "r06a_e4_e5_modernbert_download_manifest_v1",
            **_scope_metadata(),
            **cached,
            "files": cached["files"],
            "files_manifest_sha256": cached["files_manifest_sha256"],
            "verified_from": cached["verified_from"],
        }
        isolated_path.write_text(json.dumps(isolated, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _verify_isolated_model_manifest(isolated_path, model_dir)
        return {"status": "VERIFIED_CACHE_REUSED", "model": MODEL_REPO_ID, "revision": cached["resolved_commit_sha"], "files_manifest_sha256": cached["files_manifest_sha256"], "wall_seconds": time.perf_counter() - started, **_scope_metadata()}

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["HUGGINGFACE_HUB_CACHE"] = "/vol/huggingface/hub"
    api = HfApi()
    revision = str(api.model_info(MODEL_REPO_ID, revision="main").sha)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise DataContractError("Hugging Face did not resolve a full ModernBERT commit SHA")
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_REPO_ID, revision=revision, local_dir=str(model_dir))
    files = _file_entries(model_dir)
    if not files or not any(Path(item["path"]).suffix.casefold() in {".safetensors", ".bin"} for item in files):
        raise DataContractError("ModernBERT download produced no recognized model weights")
    manifest = {
        "format": "r06a_e4_e5_modernbert_download_manifest_v1",
        **_scope_metadata(),
        "repo_id": MODEL_REPO_ID,
        "resolved_commit_sha": revision,
        "local_path": str(model_dir),
        "files": files,
        "files_manifest_sha256": _manifest_digest(files),
        "verified_from": "fresh_huggingface_snapshot_download",
    }
    isolated_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if _verify_isolated_model_manifest(isolated_path, model_dir) is None:
        raise DataContractError("isolated ModernBERT manifest failed post-download SHA-256 verification")
    return {"status": "DOWNLOADED_AND_VERIFIED", "model": MODEL_REPO_ID, "revision": revision, "files_manifest_sha256": manifest["files_manifest_sha256"], "wall_seconds": time.perf_counter() - started, **_scope_metadata()}


def _load_base_model_provenance() -> dict[str, Any]:
    model_dir = Path(MODEL_VOLUME_PATH)
    entry = _verify_isolated_model_manifest(Path(MODEL_ISOLATED_MANIFEST), model_dir)
    if entry is None:
        raise DataContractError("isolated E4/E5 ModernBERT cache manifest failed full SHA-256 verification")
    return entry


class _FoldEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, arm: str, *, uid_branch: bool = False):
        super().__init__()
        self.backbone = backbone
        self.arm = arm
        self.uid_branch = uid_branch
        if arm.startswith("E4_"):
            self.head: nn.Module = E4HierarchicalHead(HIDDEN_SIZE)
        elif arm.startswith("E5_"):
            self.head = E5SpanClassifier(HIDDEN_SIZE, use_uid=uid_branch)
        else:
            raise ValueError(f"unknown E4/E5 arm: {arm}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        special_tokens_mask: torch.Tensor,
        uid_raw: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if self.arm.startswith("E5_"):
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
            # The learned scalar mix, span attention, UID fusion and classifier
            # stay FP32 even while the backbone runs under BF16 autocast.
            with torch.autocast(device_type=input_ids.device.type, enabled=False):
                logits, pooled, span_valid = self.head(outputs.hidden_states[-4:], attention_mask, special_tokens_mask, uid_raw)
            return {"logits": logits.float(), "pooled": pooled, "span_valid": span_valid}
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            joint, family_logits, siblings = self.head(outputs.last_hidden_state[:, 0, :])
        return {"log_probs": joint.float(), "family_logits": family_logits, "sibling_logits": siblings}


def _load_fold_encoder(arm: str, *, uid_branch: bool, device: torch.device) -> tuple[_FoldEncoder, Any]:
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path(MODEL_VOLUME_PATH)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    backbone = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True, attn_implementation="sdpa",
    )
    if int(getattr(backbone.config, "hidden_size", -1)) != HIDDEN_SIZE:
        raise DataContractError("ModernBERT-large hidden size does not equal 1,024")
    backbone.config.output_hidden_states = arm.startswith("E5_")
    model = _FoldEncoder(backbone, arm, uid_branch=uid_branch)
    # Preserve FP64 UID standardizer tensors while moving all parameters to GPU.
    model.to(device=device)
    return model, tokenizer


def _tokenize_batch(tokenizer: Any, texts: Sequence[str], *, max_length: int = MAX_LENGTH) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts), truncation=True, max_length=max_length, padding="max_length",
        return_attention_mask=True, return_special_tokens_mask=True, return_tensors="pt",
    )
    attention = encoded["attention_mask"]
    special = encoded.get("special_tokens_mask")
    if special is None:
        special = torch.zeros_like(attention)
        for index, ids in enumerate(encoded["input_ids"].tolist()):
            special[index] = torch.tensor(tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True))
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": attention,
        "special_tokens_mask": special,
    }


def _autocast_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(enabled and device.type == "cuda"))


def _predict_rows(
    model: _FoldEncoder,
    tokenizer: Any,
    frame: Any,
    uid_matrix_by_id: Mapping[str, np.ndarray] | None,
    *,
    batch_size: int,
    bf16: bool,
) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            part = frame.iloc[start : start + batch_size]
            encoded = _tokenize_batch(tokenizer, part["text"].astype(str).tolist())
            encoded = {key: value.to(device) for key, value in encoded.items()}
            uid_tensor = None
            if model.uid_branch:
                if uid_matrix_by_id is None:
                    raise DataContractError("E5 UID inference needs precomputed UID features")
                values = np.stack([uid_matrix_by_id[str(value)] for value in part["id"].tolist()])
                uid_tensor = torch.as_tensor(values, dtype=torch.float64, device=device)
            with _autocast_context(device, bf16):
                out = model(**encoded, uid_raw=uid_tensor)
            if model.arm.startswith("E4_"):
                probabilities = out["log_probs"].float().exp()
            else:
                probabilities = torch.softmax(out["logits"].float(), dim=-1)
            outputs.append(probabilities.float().cpu().numpy())
    result = np.concatenate(outputs, axis=0) if outputs else np.empty((0, len(CANONICAL_LABELS)), dtype=np.float32)
    if result.shape != (len(frame), len(CANONICAL_LABELS)) or not np.isfinite(result).all():
        raise DataContractError("inference returned malformed or non-finite probabilities")
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-6):
        raise DataContractError("inference probabilities do not sum to one")
    return result


def _serialize_predictions(ids: Sequence[str], labels: Sequence[str], probabilities: np.ndarray) -> bytes:
    if len(ids) != len(labels) or probabilities.shape != (len(ids), len(CANONICAL_LABELS)):
        raise DataContractError("fold prediction arrays do not align")
    output = io.BytesIO()
    np.savez_compressed(
        output,
        ids=np.asarray([str(value) for value in ids], dtype=str),
        truth_labels=np.asarray([str(value) for value in labels], dtype=str),
        predicted_labels=np.asarray([CANONICAL_LABELS[index] for index in probabilities.argmax(axis=1)], dtype=str),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        **{key: np.asarray([value], dtype=str) for key, value in _scope_metadata().items()},
    )
    return output.getvalue()


def _serialize_oof(dev: Any, probabilities: np.ndarray) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd

    if probabilities.shape != (len(dev), len(CANONICAL_LABELS)):
        raise DataContractError("OOF probabilities do not align to Dev-50 rows")
    result = dev[["id", "prompt_id", "model", "r06_dev_fold"]].copy().reset_index(drop=True)
    result["id"] = result["id"].astype(str)
    result["prompt_id"] = result["prompt_id"].astype(str)
    result["model"] = result["model"].astype(str)
    result["fold"] = result["r06_dev_fold"].astype(int)
    for index, label in enumerate(CANONICAL_LABELS):
        result[f"prob_{label}"] = probabilities[:, index].astype(np.float64)
    result["pred_model"] = [CANONICAL_LABELS[index] for index in probabilities.argmax(axis=1)]
    table = pa.Table.from_pandas(result, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({key.encode("ascii"): value.encode("ascii") for key, value in _scope_metadata().items()})
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink, compression="zstd", version="2.6")
    return sink.getvalue().to_pybytes()


def _model_state_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    state = {name: value.detach().to(device="cpu") for name, value in model.state_dict().items()}
    for name, value in state.items():
        if value.device.type != "cpu":
            raise DataContractError(f"checkpoint tensor is not on CPU: {name}")
        if value.is_floating_point() and value.dtype not in {torch.float32, torch.float64}:
            raise DataContractError(f"checkpoint tensor is not FP32/FP64 master precision: {name}")
    return state


def _checkpoint_payload(model: nn.Module, arm: str, fold: int) -> bytes:
    output = io.BytesIO()
    torch.save(
        {
            "format_version": "r06a_e4_e5_checkpoint_v1",
            "experiment_id": arm,
            "fold": int(fold),
            "state_dict": _model_state_cpu(model),
            "uid_feature_count": UID_FEATURE_COUNT if arm == "E5_span_uid_fusion" else 0,
            **_scope_metadata(),
        },
        output,
    )
    return output.getvalue()


def _optimizer_groups(model: _FoldEncoder) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_backbone = name.startswith("backbone.")
        no_decay = parameter.ndim < 2 or name.casefold().endswith("bias") or "layernorm" in name.casefold() or ".norm." in name.casefold() or name.casefold().endswith(".norm.weight")
        lr = BACKBONE_LR if is_backbone else HEAD_LR
        wd = 0.0 if no_decay else WEIGHT_DECAY
        groups.setdefault((lr, wd), []).append(parameter)
    return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]


def _scheduler_multiplier(step: int, *, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))


def _batch_inputs(
    tokenizer: Any,
    rows: Any,
    indices: Sequence[int],
    *,
    device: torch.device,
    uid_matrix: np.ndarray | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    selected = rows.iloc[list(indices)]
    inputs = _tokenize_batch(tokenizer, selected["text"].astype(str).tolist())
    inputs = {key: value.to(device) for key, value in inputs.items()}
    targets = torch.as_tensor([CANONICAL_LABELS.index(label) for label in selected["model"].astype(str).tolist()], dtype=torch.long, device=device)
    uid = None
    if uid_matrix is not None:
        positions = selected["uid_row"].to_numpy(dtype=np.int64)
        uid = torch.as_tensor(uid_matrix[positions], dtype=torch.float64, device=device)
    return inputs, targets, uid


def _train_one_fold(
    model: _FoldEncoder,
    tokenizer: Any,
    arm: str,
    fold: int,
    train_rows: Any,
    uid_matrix: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, Any]:
    labels = train_rows["model"].astype(str).tolist()
    external = train_rows["is_external"].astype(bool).tolist()
    incomplete = train_rows["is_incomplete_pool"].astype(bool).tolist()
    sample_weights = compute_h4_weights(labels, external, incomplete)
    label_array = np.asarray(labels, dtype=object)
    external_array = np.asarray(external, dtype=bool)
    incomplete_array = np.asarray(incomplete, dtype=bool)
    target_class_mass = len(labels) / float(len(CANONICAL_LABELS))
    per_class_mass: dict[str, Any] = {}
    for label in CANONICAL_LABELS:
        class_mask = label_array == label
        official_mask = class_mask & ~external_array
        external_mask = class_mask & external_array
        p1_mask = external_mask & ~incomplete_array
        p2_mask = external_mask & incomplete_array
        official_mass = float(sample_weights[official_mask].sum(dtype=np.float64))
        external_mass = float(sample_weights[external_mask].sum(dtype=np.float64))
        total_mass = official_mass + external_mass
        if not math.isclose(total_mass, target_class_mass, rel_tol=0.0, abs_tol=1e-10):
            raise DataContractError(f"H4 equal class-mass contract failed for {label}")
        if external_mask.any() and not math.isclose(official_mass / external_mass, 2.0, rel_tol=0.0, abs_tol=1e-10):
            raise DataContractError(f"H4 2:1 official/external mass contract failed for {label}")
        if p1_mask.any() and p2_mask.any() and not math.isclose(
            float(sample_weights[p1_mask][0] / sample_weights[p2_mask][0]), 2.0,
            rel_tol=0.0, abs_tol=1e-10,
        ):
            raise DataContractError(f"H4 P2/P1 per-row confidence mass contract failed for {label}")
        per_class_mass[label] = {
            "official_rows": int(official_mask.sum()),
            "p1_rows": int(p1_mask.sum()),
            "p2_rows": int(p2_mask.sum()),
            "official_mass": official_mass,
            "external_mass": external_mass,
            "total_mass": total_mass,
            "target_class_mass": target_class_mass,
            "official_to_external_mass_ratio": official_mass / external_mass if external_mass else None,
            "p1_to_p2_row_weight_ratio": float(sample_weights[p1_mask][0] / sample_weights[p2_mask][0]) if p1_mask.any() and p2_mask.any() else None,
        }
    model.train()
    optimizer = torch.optim.AdamW(_optimizer_groups(model), betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = math.ceil(len(train_rows) / EFFECTIVE_BATCH)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = int(math.ceil(total_steps * WARMUP_RATIO))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _scheduler_multiplier(step, total_steps=total_steps, warmup_steps=warmup_steps),
    )
    rng = np.random.default_rng(20261210 + int(fold))
    history: list[dict[str, float]] = []
    model.train()
    update_index = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_rows))
        epoch_weighted_loss = 0.0
        epoch_rows = 0
        for group_start in range(0, len(order), EFFECTIVE_BATCH):
            group = order[group_start : group_start + EFFECTIVE_BATCH]
            optimizer.zero_grad(set_to_none=True)
            denominator = len(group)
            for micro_start in range(0, len(group), MICROBATCH):
                batch_indices = group[micro_start : micro_start + MICROBATCH]
                inputs, targets, uid_raw = _batch_inputs(tokenizer, train_rows, batch_indices, device=device, uid_matrix=uid_matrix if model.uid_branch else None)
                weight = torch.as_tensor(sample_weights[batch_indices], dtype=torch.float32, device=device)
                with _autocast_context(device, True):
                    outputs = model(**inputs, uid_raw=uid_raw)
                if arm.startswith("E4_"):
                    log_probs = outputs["log_probs"].float()
                    row_loss = -log_probs.gather(1, targets[:, None]).squeeze(1)
                    if arm == "E4_hier_margin":
                        row_loss = row_loss + 0.20 * sibling_margin_per_row(outputs["sibling_logits"], targets)
                else:
                    logits = outputs["logits"].float()
                    row_loss = F.cross_entropy(logits, targets, reduction="none")
                weighted_sum = (row_loss * weight).sum()
                loss = weighted_sum / float(denominator)
                loss.backward()
                epoch_weighted_loss += float(weighted_sum.detach().cpu())
                epoch_rows += len(batch_indices)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            update_index += 1
        history.append({"epoch": float(epoch + 1), "weighted_loss_per_passage": epoch_weighted_loss / max(1, epoch_rows), "optimizer_updates": float(update_index)})
    if update_index != total_steps or total_steps != 496:
        raise DataContractError(f"fold optimizer update count is {update_index}, expected 496")
    weight_summary = {
        "n_training_rows": len(train_rows),
        "sum_sample_weights": float(sample_weights.sum(dtype=np.float64)),
        "mean_sample_weight": float(sample_weights.mean(dtype=np.float64)),
        "minimum_sample_weight": float(sample_weights.min()),
        "maximum_sample_weight": float(sample_weights.max()),
        "incomplete_relative_weight": 0.5,
        "official_to_external_mass_ratio": 2.0,
        "per_class": per_class_mass,
    }
    return {
        "history": history,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "warmup_steps": warmup_steps,
        "class_mass": weight_summary,
    }


def _set_fold_uid_standardizer(model: _FoldEncoder, train_rows: Any, uid_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not model.uid_branch:
        return None
    indices = train_rows["uid_row"].to_numpy(dtype=np.int64)
    mu, sigma = fit_uid_standardizer(uid_matrix, indices)
    model.head.set_uid_standardizer(mu, sigma)  # type: ignore[attr-defined]
    return mu, sigma


def _read_verified_fold(
    fold_dir: Path,
    *,
    arm: str,
    fold: int,
    base_model_revision: str,
    base_model_manifest_sha256: str,
) -> tuple[bytes, bytes, dict[str, Any], dict[str, Any]]:
    checkpoint_path = fold_dir / "checkpoint.pt"
    prediction_path = fold_dir / "predictions.npz"
    report_path = fold_dir / "fold_report.json"
    manifest_path = fold_dir / "artifact_manifest.json"
    sidecar_path = fold_dir / "artifact_manifest.sha256"
    required = (checkpoint_path, prediction_path, report_path, manifest_path, sidecar_path)
    if not all(path.is_file() for path in required):
        raise DataContractError("incomplete Volume fold; refusing partial reuse")
    checkpoint_bytes = checkpoint_path.read_bytes()
    prediction_bytes = prediction_path.read_bytes()
    report_bytes = report_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sidecar_path.read_text(encoding="ascii").strip()
    if manifest_sha != _sha256_bytes(manifest_bytes):
        raise DataContractError("Volume artifact manifest sidecar SHA-256 mismatch")
    try:
        report = json.loads(report_bytes.decode("utf-8"))
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError("Volume fold report or manifest is malformed") from exc
    for key, value in _scope_metadata().items():
        if report.get(key) != value or manifest.get(key) != value:
            raise DataContractError(f"Volume fold scope mismatch: {key}")
    if (
        report.get("experiment_id") != arm or report.get("fold") != fold
        or manifest.get("experiment_id") != arm or manifest.get("fold") != fold
        or report.get("checkpoint_dtype") != "float32_master_plus_fp64_uid_stats"
        or manifest.get("checkpoint_dtype") != "float32_master_plus_fp64_uid_stats"
        or report.get("base_model_revision") != base_model_revision
        or manifest.get("base_model_revision") != base_model_revision
        or report.get("base_model_manifest_sha256") != base_model_manifest_sha256
        or manifest.get("base_model_manifest_sha256") != base_model_manifest_sha256
    ):
        raise DataContractError("Volume fold provenance or checkpoint dtype mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise DataContractError("Volume artifact manifest has no file table")
    for name, payload in (("checkpoint.pt", checkpoint_bytes), ("predictions.npz", prediction_bytes), ("fold_report.json", report_bytes)):
        record = files.get(name)
        if not isinstance(record, dict) or record.get("sha256") != _sha256_bytes(payload) or record.get("size_bytes") != len(payload):
            raise DataContractError(f"Volume fold SHA-256 or size mismatch: {name}")
    try:
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DataContractError("Volume checkpoint failed weights_only=True loading") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("experiment_id") != arm or checkpoint.get("fold") != fold:
        raise DataContractError("Volume checkpoint arm/fold provenance mismatch")
    for key, value in _scope_metadata().items():
        if checkpoint.get(key) != value:
            raise DataContractError(f"Volume checkpoint scope mismatch: {key}")
    with np.load(io.BytesIO(prediction_bytes), allow_pickle=False) as saved:
        if tuple(saved["probabilities"].shape) != (180, len(CANONICAL_LABELS)):
            raise DataContractError("reused fold predictions have an unexpected shape")
    return checkpoint_bytes, prediction_bytes, report, manifest


def _load_checkpoint_bytes(model: _FoldEncoder, checkpoint_bytes: bytes, *, arm: str, fold: int) -> dict[str, Any]:
    try:
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DataContractError("saved checkpoint bytes failed weights_only=True loading") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("experiment_id") != arm or checkpoint.get("fold") != fold:
        raise DataContractError("saved checkpoint bytes do not identify the expected arm and fold")
    for key, value in _scope_metadata().items():
        if checkpoint.get(key) != value:
            raise DataContractError(f"saved checkpoint scope mismatch: {key}")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict) or not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise DataContractError("checkpoint state_dict must contain only named tensors")
    model.load_state_dict(state, strict=True)
    return checkpoint


def _cold_start_evidence(
    model: _FoldEncoder,
    tokenizer: Any,
    arm: str,
    fold: int,
    validation: Any,
    uid_by_id: Mapping[str, np.ndarray] | None,
    checkpoint_bytes: bytes,
    stored_probabilities: np.ndarray,
) -> dict[str, Any]:
    """Reload actual serialized bytes safely, then run batch-1/batch-4 inference."""
    checkpoint = _load_checkpoint_bytes(model, checkpoint_bytes, arm=arm, fold=fold)
    reloaded_bf16 = _predict_rows(model, tokenizer, validation, uid_by_id, batch_size=4, bf16=True)
    reload_diff = float(np.max(np.abs(reloaded_bf16.astype(np.float64) - stored_probabilities.astype(np.float64))))
    reload_mismatch = float(np.mean(reloaded_bf16.argmax(axis=1) != stored_probabilities.argmax(axis=1)))
    evidence: dict[str, Any] = {
        "reload_vs_oof_bf16_max_abs_diff": reload_diff,
        "reload_vs_oof_bf16_label_mismatch_rate": reload_mismatch,
        "checkpoint_loaded_with_weights_only": True,
        "uid_branch": arm == "E5_span_uid_fusion",
        "checkpoint_sha256": _sha256_bytes(checkpoint_bytes),
    }
    if fold == 0:
        fp32_batch1 = _predict_rows(model, tokenizer, validation, uid_by_id, batch_size=1, bf16=False)
        fp32_batch4 = _predict_rows(model, tokenizer, validation, uid_by_id, batch_size=4, bf16=False)
        evidence["batch1_vs_batch4_fp32_max_abs_diff"] = float(np.max(np.abs(fp32_batch1 - fp32_batch4)))
        evidence["batch1_vs_batch4_fp32_label_mismatch_rate"] = float(np.mean(fp32_batch1.argmax(axis=1) != fp32_batch4.argmax(axis=1)))
        _load_checkpoint_bytes(model, checkpoint_bytes, arm=arm, fold=fold)
        fp32_reloaded = _predict_rows(model, tokenizer, validation, uid_by_id, batch_size=4, bf16=False)
        evidence["fp32_batch4_vs_reloaded_batch4_max_abs_diff"] = float(np.max(np.abs(fp32_batch4 - fp32_reloaded)))
        evidence["fp32_batch4_vs_reloaded_batch4_label_mismatch_rate"] = float(np.mean(fp32_batch4.argmax(axis=1) != fp32_reloaded.argmax(axis=1)))
    passed = reload_diff < 2e-3 and reload_mismatch == 0.0
    if fold == 0:
        passed = passed and evidence["batch1_vs_batch4_fp32_max_abs_diff"] < 1e-4
        passed = passed and evidence["batch1_vs_batch4_fp32_label_mismatch_rate"] == 0.0
        passed = passed and evidence["fp32_batch4_vs_reloaded_batch4_max_abs_diff"] < 1e-5
        passed = passed and evidence["fp32_batch4_vs_reloaded_batch4_label_mismatch_rate"] == 0.0
    evidence["passed"] = bool(passed)
    evidence["uid_standardizer_in_checkpoint"] = ("head.uid_mu" in checkpoint["state_dict"] and "head.uid_sigma" in checkpoint["state_dict"]) if arm == "E5_span_uid_fusion" else None
    if arm == "E5_span_uid_fusion" and evidence["uid_standardizer_in_checkpoint"] is not True:
        evidence["passed"] = False
    return evidence


def validate_cold_start_parity_contract(fold_evidence: Mapping[int | str, Mapping[str, Any]]) -> dict[str, Any]:
    if {int(fold) for fold in fold_evidence} != set(range(5)):
        return {"passed": False, "folds_checked": len(fold_evidence), "fold_results": {}}
    normalized = {int(fold): dict(value) for fold, value in fold_evidence.items()}
    checks: dict[int, bool] = {}
    for fold, evidence in normalized.items():
        reload_diff = evidence.get("reload_vs_oof_bf16_max_abs_diff")
        reload_mismatch = evidence.get("reload_vs_oof_bf16_label_mismatch_rate")
        valid = (
            isinstance(reload_diff, (int, float)) and math.isfinite(float(reload_diff)) and float(reload_diff) < 2e-3
            and reload_mismatch == 0.0
        )
        if fold == 0:
            batch_diff = evidence.get("batch1_vs_batch4_fp32_max_abs_diff")
            reload_fp32 = evidence.get("fp32_batch4_vs_reloaded_batch4_max_abs_diff")
            valid = valid and isinstance(batch_diff, (int, float)) and math.isfinite(float(batch_diff)) and float(batch_diff) < 1e-4
            valid = valid and evidence.get("batch1_vs_batch4_fp32_label_mismatch_rate") == 0.0
            valid = valid and isinstance(reload_fp32, (int, float)) and math.isfinite(float(reload_fp32)) and float(reload_fp32) < 1e-5
            valid = valid and evidence.get("fp32_batch4_vs_reloaded_batch4_label_mismatch_rate") == 0.0
        valid = valid and evidence.get("checkpoint_loaded_with_weights_only") is True
        if evidence.get("uid_branch") is True:
            valid = valid and evidence.get("uid_standardizer_in_checkpoint") is True
        checks[fold] = bool(valid)
    return {
        "passed": all(checks.values()),
        "folds_checked": len(normalized),
        "fold_results": {str(fold): normalized[fold] for fold in range(5)},
        "contract_checks": {str(fold): checks[fold] for fold in range(5)},
        "reload_bf16_max_abs_tolerance": 2e-3,
        "fold_0_fp32_batch_max_abs_tolerance": 1e-4,
        "fold_0_fp32_reload_max_abs_tolerance": 1e-5,
        "all_fold_label_mismatch_rate": 0.0,
    }


def _run_arm_remote(arm: str, *, reuse_volume_folds: bool = True) -> dict[str, Any]:
    """Train or SHA-verify the five folds for one E4/E5 arm on L40S."""
    if arm not in EXPERIMENT_IDS:
        raise ValueError(f"unknown innovation arm: {arm}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pandas as pd

    started = time.perf_counter()
    MODEL_VOLUME.reload()
    base = _load_base_model_provenance()
    dev, rows, uid_matrix, uid_info = _load_remote_training_inputs()
    external_rows = rows.loc[rows["is_external"]].copy()
    official_rows = rows.loc[~rows["is_external"]].copy()
    if len(external_rows) != 3233 or len(official_rows) != 900:
        raise DataContractError("outer fold source counts differ from registered H4 sizes")
    uid_by_id = {str(identifier): uid_matrix[index] for index, identifier in enumerate(rows["id"].astype(str).tolist())}
    uid_branch = arm == "E5_span_uid_fusion"
    volume_run_root = Path("/vol/runs/NTL-R06A") / arm
    volume_run_root.mkdir(parents=True, exist_ok=True)
    oof_by_id: dict[str, np.ndarray] = {}
    evidence_by_fold: dict[int, dict[str, Any]] = {}
    reports_by_fold: dict[int, dict[str, Any]] = {}
    output_files: dict[str, bytes] = {}
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    if "L40" not in device_name.upper():
        raise DataContractError(f"Modal function expected Nvidia L40S, received {device_name}")

    for fold in range(5):
        fold_started = time.perf_counter()
        validation = official_rows.loc[official_rows["r06_dev_fold"] == fold].reset_index(drop=True)
        train_rows = pd.concat(
            [official_rows.loc[official_rows["r06_dev_fold"] != fold], external_rows],
            ignore_index=True,
        )
        train_rows["uid_row"] = train_rows["uid_row"].astype(np.int64)
        if len(validation) != 180 or validation["prompt_id"].nunique() != 10 or len(train_rows) != 3953:
            raise DataContractError(f"fold {fold} train/validation rows do not match frozen R06 counts")
        if int((~train_rows["is_external"].astype(bool)).sum()) != 720:
            raise DataContractError(f"fold {fold} must have exactly 720 official training rows")
        fold_dir = volume_run_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        seed = 20261210 + fold
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        model, tokenizer = _load_fold_encoder(arm, uid_branch=uid_branch, device=device)
        reused = False
        checkpoint_bytes: bytes
        prediction_bytes: bytes
        report: dict[str, Any]
        if reuse_volume_folds and all((fold_dir / name).is_file() for name in ("checkpoint.pt", "predictions.npz", "fold_report.json", "artifact_manifest.json", "artifact_manifest.sha256")):
            checkpoint_bytes, prediction_bytes, report, _manifest = _read_verified_fold(
                fold_dir, arm=arm, fold=fold,
                base_model_revision=str(base["resolved_commit_sha"]),
                base_model_manifest_sha256=str(base["files_manifest_sha256"]),
            )
            _load_checkpoint_bytes(model, checkpoint_bytes, arm=arm, fold=fold)
            with np.load(io.BytesIO(prediction_bytes), allow_pickle=False) as archive:
                fold_ids = archive["ids"].astype(str).tolist()
                fold_probabilities = archive["probabilities"].astype(np.float32)
                fold_truth = archive["truth_labels"].astype(str).tolist()
                for key, value in _scope_metadata().items():
                    if archive[key].tolist() != [value]:
                        raise DataContractError(f"reused NPZ scope mismatch: {key}")
            expected_validation = validation["id"].astype(str).tolist()
            if fold_ids != expected_validation or fold_truth != validation["model"].astype(str).tolist():
                raise DataContractError(f"reused predictions do not align to fold {fold} validation IDs")
            reused = True
        else:
            standardizer = _set_fold_uid_standardizer(model, train_rows, uid_matrix)
            optimizer_report = _train_one_fold(model, tokenizer, arm, fold, train_rows, uid_matrix, device=device)
            fold_probabilities = _predict_rows(model, tokenizer, validation, uid_by_id if uid_branch else None, batch_size=4, bf16=True)
            fold_ids = validation["id"].astype(str).tolist()
            fold_truth = validation["model"].astype(str).tolist()
            prediction_bytes = _serialize_predictions(fold_ids, fold_truth, fold_probabilities)
            checkpoint_bytes = _checkpoint_payload(model, arm, fold)
            evidence = _cold_start_evidence(
                model, tokenizer, arm, fold, validation,
                uid_by_id if uid_branch else None,
                checkpoint_bytes, fold_probabilities,
            )
            if not evidence.get("passed"):
                raise DataContractError(f"cold-start parity failed for {arm}/fold_{fold}: {evidence}")
            report = {
                **_scope_metadata(),
                "format_version": "r06a_innov_e4_e5_fold_report_v1",
                "experiment_id": arm,
                "fold": fold,
                "architecture": "hierarchical_family_then_sibling" if arm.startswith("E4_") else "four_layer_eight_span_attention",
                "model_repo_id": MODEL_REPO_ID,
                "base_model_revision": base["resolved_commit_sha"],
                "base_model_manifest_sha256": base["files_manifest_sha256"],
                "fit_scope": "outer_train_only",
                "inference_input_columns": ["id", "text", "precomputed_uid_60"] if uid_branch else ["id", "text"],
                "checkpoint_dtype": "float32_master_plus_fp64_uid_stats",
                "precision": "FP32 master weights with BF16 autocast; logits.float() before CE",
                "seed": seed,
                "official_train_rows": 720,
                "external_train_rows": 3233,
                "p1_train_rows": 2466,
                "p2_train_rows": 767,
                "validation_rows": 180,
                "validation_prompts": int(validation["prompt_id"].nunique()),
                "weighting": "H4",
                "training_class_mass": optimizer_report["class_mass"],
                "optimizer": {
                    "name": "AdamW",
                    "backbone_learning_rate": BACKBONE_LR,
                    "new_head_learning_rate": HEAD_LR,
                    "weight_decay": WEIGHT_DECAY,
                    "weight_decay_exceptions": "Explicit param groups set wd=0.0 for all bias tensors, LayerNorm tensors, and rank<2 parameters; wd=0.01 for remaining matrix weights.",
                    "warmup_ratio": WARMUP_RATIO,
                    "warmup_steps": optimizer_report["warmup_steps"],
                    "max_grad_norm": MAX_GRAD_NORM,
                    "microbatch": MICROBATCH,
                    "grad_accum": GRAD_ACCUM,
                    "effective_batch_size": EFFECTIVE_BATCH,
                    "optimizer_steps_per_epoch": optimizer_report["steps_per_epoch"],
                    "total_optimizer_steps": optimizer_report["total_steps"],
                    "schedule": "linear_warmup_then_linear_decay",
                },
                "max_length": MAX_LENGTH,
                "epochs_completed": EPOCHS,
                "checkpoint_selection": "fixed_final_epoch_no_outer_validation_peeking",
                "uid_standardizer_fit_scope": "fold_train_only_unweighted_fp64_population_mean_and_std" if uid_branch else None,
                "uid_mu": standardizer[0].tolist() if standardizer else None,
                "uid_sigma": standardizer[1].tolist() if standardizer else None,
                "uid_feature_contract": uid_info if uid_branch else None,
                "cold_start_parity": evidence,
                "wall_seconds": float(time.perf_counter() - fold_started),
                "checkpoint_sha256": _sha256_bytes(checkpoint_bytes),
                "predictions_sha256": _sha256_bytes(prediction_bytes),
                "device": "cuda",
                "device_name": device_name,
            }
            report_bytes = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
            (fold_dir / "checkpoint.pt").write_bytes(checkpoint_bytes)
            (fold_dir / "predictions.npz").write_bytes(prediction_bytes)
            (fold_dir / "fold_report.json").write_bytes(report_bytes)
            manifest = {
                **_scope_metadata(),
                "format_version": "r06a_innov_e4_e5_artifact_manifest_v1",
                "experiment_id": arm,
                "fold": fold,
                "model_repo_id": MODEL_REPO_ID,
                "base_model_revision": base["resolved_commit_sha"],
                "base_model_manifest_sha256": base["files_manifest_sha256"],
                "checkpoint_dtype": "float32_master_plus_fp64_uid_stats",
                "files": {
                    "checkpoint.pt": {"sha256": _sha256_bytes(checkpoint_bytes), "size_bytes": len(checkpoint_bytes)},
                    "predictions.npz": {"sha256": _sha256_bytes(prediction_bytes), "size_bytes": len(prediction_bytes)},
                    "fold_report.json": {"sha256": _sha256_bytes(report_bytes), "size_bytes": len(report_bytes)},
                },
            }
            manifest_bytes = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
            (fold_dir / "artifact_manifest.json").write_bytes(manifest_bytes)
            (fold_dir / "artifact_manifest.sha256").write_text(_sha256_bytes(manifest_bytes) + "\n", encoding="ascii")
            MODEL_VOLUME.commit()

        # Reuse and new training both receive a real checkpoint-byte reload parity run.
        if reused:
            evidence = _cold_start_evidence(
                model, tokenizer, arm, fold, validation,
                uid_by_id if uid_branch else None,
                checkpoint_bytes, fold_probabilities,
            )
            recorded = report.get("cold_start_parity")
            if evidence.get("passed") is not True or not isinstance(recorded, dict) or recorded.get("passed") is not True:
                raise DataContractError(f"reused fold lacks passing cold-start evidence: {arm}/fold_{fold}")
        else:
            evidence = report["cold_start_parity"]

        evidence_by_fold[fold] = evidence
        reports_by_fold[fold] = report
        if set(fold_ids) & set(oof_by_id):
            raise DataContractError(f"duplicate validation IDs across folds for {arm}")
        oof_by_id.update({identifier: probability for identifier, probability in zip(fold_ids, fold_probabilities, strict=True)})
        output_prefix = f"runs/NTL-R06A/{arm}/fold_{fold}"
        output_files[f"{output_prefix}/predictions.npz"] = (fold_dir / "predictions.npz").read_bytes()
        output_files[f"{output_prefix}/fold_report.json"] = (fold_dir / "fold_report.json").read_bytes()
        output_files[f"{output_prefix}/artifact_manifest.json"] = (fold_dir / "artifact_manifest.json").read_bytes()
        del model, tokenizer
        torch.cuda.empty_cache()

    cold_summary = validate_cold_start_parity_contract(evidence_by_fold)
    if not cold_summary["passed"]:
        raise DataContractError(f"five-fold cold-start contract failed for {arm}")
    dev_ids = dev["id"].astype(str).tolist()
    if set(oof_by_id) != set(dev_ids) or len(oof_by_id) != 900:
        raise DataContractError(f"{arm} OOF does not cover exactly the 900 Dev-50 rows")
    oof_probabilities = np.stack([oof_by_id[identifier] for identifier in dev_ids]).astype(np.float64)
    oof_payload = _serialize_oof(dev, oof_probabilities)
    (volume_run_root / "oof.parquet").write_bytes(oof_payload)
    MODEL_VOLUME.commit()
    output_files[f"runs/NTL-R06A/{arm}/oof.parquet"] = oof_payload
    return {
        "format": "r06a_innov_e4_e5_gpu_result_v1",
        **_scope_metadata(),
        "experiment_id": arm,
        "model_repo_id": MODEL_REPO_ID,
        "base_model_revision": base["resolved_commit_sha"],
        "base_model_manifest_sha256": base["files_manifest_sha256"],
        "device": device_name,
        "gpu_invocation_wall_seconds": float(time.perf_counter() - started),
        "reused_verified_volume_fold_count": sum("learning_curve" not in report for report in reports_by_fold.values()),
        "cold_start_parity": cold_summary,
        "fold_reports": {str(fold): report for fold, report in reports_by_fold.items()},
        "files": output_files,
    }


def _load_optional_e1b_h4_oof_remote() -> dict[str, Any]:
    """Read a prior E1b OOF from the mounted Volume without modifying it."""
    MODEL_VOLUME.reload()
    path = Path("/vol/runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet")
    if not path.is_file():
        return {"status": "NOT_PRESENT"}
    payload = path.read_bytes()
    return {"status": "PRESENT", "path": str(path), "sha256": _sha256_bytes(payload), "bytes": payload}


def _oof_frame(value: Any, *, name: str) -> tuple[Any, dict[bytes, bytes]]:
    import pandas as pd
    import pyarrow.parquet as pq

    if isinstance(value, pd.DataFrame):
        return value.copy(), {}
    if not isinstance(value, (bytes, bytearray)):
        raise DataContractError(f"{name} OOF must be a DataFrame or parquet bytes")
    try:
        table = pq.read_table(io.BytesIO(value))
    except Exception as exc:
        raise DataContractError(f"{name} OOF parquet is malformed") from exc
    return table.to_pandas(), table.schema.metadata or {}


def _bare_probability_frame(oof: Any) -> Any:
    """Map stored prob_ columns to evaluate_predictions' bare-label contract."""
    import pandas as pd

    prefixed = [f"prob_{label}" for label in CANONICAL_LABELS]
    if set(["id", *prefixed]).issubset(oof.columns):
        values = oof[prefixed].to_numpy(dtype=np.float64)
    elif set(["id", *CANONICAL_LABELS]).issubset(oof.columns):
        values = oof[list(CANONICAL_LABELS)].to_numpy(dtype=np.float64)
    else:
        raise DataContractError("OOF comparator lacks all 18 canonical probability columns")
    result = pd.DataFrame(values, columns=list(CANONICAL_LABELS))
    result.insert(0, "id", oof["id"].astype(str).tolist())
    return result


def _weak_triple_recall_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    per_class = metrics.get("per_class_recall", {})
    result: dict[str, Any] = {}
    for name, labels in WEAK_TRIPLES.items():
        values = {label: per_class.get(label) for label in labels}
        finite = [float(value) for value in values.values() if isinstance(value, (int, float))]
        result[name] = {
            "labels": list(labels),
            "per_label_recall": values,
            "mean_recall": float(np.mean(finite)) if len(finite) == len(labels) else None,
        }
    return result


def _load_local_comparator(relative: str, *, name: str) -> bytes:
    import pyarrow.parquet as pq

    path = PROJECT_ROOT / relative
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    for key, expected in _scope_metadata().items():
        if metadata.get(key.encode("ascii")) != expected.encode("ascii"):
            raise DataContractError(f"{name} local comparator scope metadata mismatch: {key}")
    return path.read_bytes()


def _verify_pulled_fold_artifacts(files: Mapping[str, bytes], arm: str, oof: Any, ids: Sequence[str], probabilities: np.ndarray) -> None:
    """Verify returned fold manifests and reconcile NPZ predictions to OOF."""
    required_names = ("predictions.npz", "fold_report.json", "artifact_manifest.json")
    has_fold_files = any(
        f"runs/NTL-R06A/{arm}/fold_{fold}/{name}" in files
        for fold in range(5) for name in required_names
    )
    if not has_fold_files:
        return  # The direct synthetic smoke may intentionally supply only OOF parquet.
    id_positions = {identifier: index for index, identifier in enumerate(ids)}
    for fold in range(5):
        prefix = f"runs/NTL-R06A/{arm}/fold_{fold}"
        paths = {name: f"{prefix}/{name}" for name in required_names}
        if any(path not in files for path in paths.values()):
            raise DataContractError(f"{arm}/fold_{fold} compact artifacts are incomplete")
        try:
            report = json.loads(files[paths["fold_report.json"]].decode("utf-8"))
            manifest = json.loads(files[paths["artifact_manifest.json"]].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataContractError(f"{arm}/fold_{fold} report or manifest is malformed") from exc
        for key, expected in _scope_metadata().items():
            if report.get(key) != expected or manifest.get(key) != expected:
                raise DataContractError(f"{arm}/fold_{fold} scope metadata mismatch: {key}")
        if (
            report.get("experiment_id") != arm or report.get("fold") != fold
            or manifest.get("experiment_id") != arm or manifest.get("fold") != fold
            or report.get("cold_start_parity", {}).get("passed") is not True
        ):
            raise DataContractError(f"{arm}/fold_{fold} provenance or cold-start status is invalid")
        manifest_files = manifest.get("files")
        if not isinstance(manifest_files, dict):
            raise DataContractError(f"{arm}/fold_{fold} artifact manifest has no file table")
        for name in ("predictions.npz", "fold_report.json"):
            payload = files[paths[name]]
            record = manifest_files.get(name)
            if not isinstance(record, dict) or record.get("sha256") != _sha256_bytes(payload) or record.get("size_bytes") != len(payload):
                raise DataContractError(f"{arm}/fold_{fold}/{name} SHA-256 mismatch")
        if report.get("predictions_sha256") != manifest_files["predictions.npz"].get("sha256"):
            raise DataContractError(f"{arm}/fold_{fold} report and artifact manifest disagree on prediction SHA")
        with np.load(io.BytesIO(files[paths["predictions.npz"]]), allow_pickle=False) as archive:
            fold_ids = archive["ids"].astype(str).tolist()
            fold_truth = archive["truth_labels"].astype(str).tolist()
            fold_probabilities = archive["probabilities"].astype(np.float64)
            for key, value in _scope_metadata().items():
                if archive[key].tolist() != [value]:
                    raise DataContractError(f"{arm}/fold_{fold} NPZ scope mismatch: {key}")
        expected = oof.loc[oof["r06_dev_fold"].astype(int) == fold]
        expected_ids = expected["id"].astype(str).tolist()
        if fold_ids != expected_ids or fold_truth != expected["model"].astype(str).tolist():
            raise DataContractError(f"{arm}/fold_{fold} NPZ IDs or labels differ from OOF")
        expected_probabilities = probabilities[[id_positions[identifier] for identifier in expected_ids]]
        if fold_probabilities.shape != expected_probabilities.shape or not np.allclose(fold_probabilities, expected_probabilities, atol=1e-7, rtol=0.0):
            raise DataContractError(f"{arm}/fold_{fold} NPZ probabilities differ from OOF")


def _analyze_compact_outputs(
    files: Mapping[str, bytes],
    gpu_results: Sequence[Mapping[str, Any]] = (),
    cache_result: Mapping[str, Any] | None = None,
    *,
    truth_df: Any | None = None,
    comparison_oofs: Mapping[str, Any] | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict[str, Any], str, str]:
    """Analyze all arms against B03_D2 and optionally E1b_H4 on CPU.

    The probability DataFrame passed to ``evaluate_predictions`` always uses
    bare canonical label names; serialized OOF files intentionally retain the
    project's ``prob_{label}`` schema.
    """
    import pandas as pd
    from whatsllm.metrics import evaluate_predictions, paired_prompt_cluster_bootstrap

    local_truth = truth_df
    arm_oofs: dict[str, Any] = {}
    for arm in EXPERIMENT_IDS:
        relative = f"runs/NTL-R06A/{arm}/oof.parquet"
        if relative not in files:
            raise DataContractError(f"compact outputs are missing {arm} OOF parquet")
        frame, metadata = _oof_frame(files[relative], name=arm)
        if metadata:
            for key, expected in _scope_metadata().items():
                if metadata.get(key.encode("ascii")) != expected.encode("ascii"):
                    raise DataContractError(f"{arm} OOF scope mismatch: {key}")
        required = {"id", "prompt_id", "model", "r06_dev_fold", "pred_model"}
        if not required.issubset(frame.columns):
            raise DataContractError(f"{arm} OOF lacks required truth or prediction columns")
        frame["id"] = frame["id"].astype(str)
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["model"] = frame["model"].astype(str)
        if local_truth is None:
            local_truth = frame[["id", "prompt_id", "model"]].copy()
        arm_oofs[arm] = frame
    if local_truth is None or not {"id", "prompt_id", "model"}.issubset(local_truth.columns):
        raise DataContractError("analysis truth must contain id, prompt_id, and model")
    truth = local_truth[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
    truth["id"] = truth["id"].astype(str)
    truth["prompt_id"] = truth["prompt_id"].astype(str)
    truth["model"] = truth["model"].astype(str)
    if truth["id"].duplicated().any() or set(truth["model"]).difference(CANONICAL_LABELS):
        raise DataContractError("analysis truth IDs or labels are invalid")
    ids = truth["id"].tolist()

    prediction_frames: dict[str, Any] = {}
    metrics_by_prediction: dict[str, Any] = {}
    probabilities_by_prediction: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    for arm, frame in arm_oofs.items():
        if len(frame) != len(truth) or set(frame["id"]) != set(ids):
            raise DataContractError(f"{arm} OOF IDs differ from analysis truth")
        aligned = frame.set_index("id").loc[ids].reset_index()
        if aligned["model"].astype(str).tolist() != truth["model"].tolist():
            raise DataContractError(f"{arm} OOF labels differ from analysis truth")
        probs_df = _bare_probability_frame(aligned)
        # This explicitly catches the historical prefix bug before metrics run.
        if list(probs_df.columns) != ["id", *CANONICAL_LABELS]:
            raise DataContractError("evaluate_predictions probability columns must be id + bare canonical labels")
        probabilities = probs_df[list(CANONICAL_LABELS)].to_numpy(dtype=np.float64)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise DataContractError(f"{arm} OOF probabilities are invalid")
        _verify_pulled_fold_artifacts(files, arm, aligned, ids, probabilities)
        predicted = pd.DataFrame({"id": ids, "model": [CANONICAL_LABELS[i] for i in probabilities.argmax(axis=1)]})
        if predicted["model"].tolist() != aligned["pred_model"].astype(str).tolist():
            raise DataContractError(f"{arm} pred_model disagrees with probability argmax")
        metric = evaluate_predictions(truth, predicted, probs_df)
        metric["weak_triple_recall"] = _weak_triple_recall_summary(metric)
        metrics_by_prediction[arm] = metric
        prediction_frames[arm] = predicted
        probabilities_by_prediction[arm] = probabilities
        metric_rows.append({
            **_scope_metadata(),
            "prediction_id": arm,
            "balanced_accuracy_18": metric["balanced_accuracy_18"],
            "macro_f1": metric["macro_f1"],
            "multi_class_log_loss": metric.get("multi_class_log_loss"),
            "gemini_flash_mean_recall": metric["weak_triple_recall"]["gemini_flash"]["mean_recall"],
            "gpt_5_6_mean_recall": metric["weak_triple_recall"]["gpt_5_6"]["mean_recall"],
            "n_rows": metric["n_rows"],
        })

    comparators: dict[str, Any] = {}
    if comparison_oofs is not None:
        comparators.update(comparison_oofs)
    if "B03_D2" not in comparators:
        comparators["B03_D2"] = _load_local_comparator(APPROVED_DATA_UPLOADS[5], name="B03_D2")
    if "E1b_H4" not in comparators:
        local_e1b = PROJECT_ROOT / "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet"
        if local_e1b.is_file():
            comparators["E1b_H4"] = _load_local_comparator("runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet", name="E1b_H4")
    for comparator_name, value in comparators.items():
        if comparator_name not in {"B03_D2", "E1b_H4"}:
            raise DataContractError(f"unsupported comparator name: {comparator_name}")
        if comparator_name == "E1b_H4" and value is None:
            continue
        comparator, metadata = _oof_frame(value, name=comparator_name)
        if metadata:
            for key, expected in _scope_metadata().items():
                if metadata.get(key.encode("ascii")) != expected.encode("ascii"):
                    raise DataContractError(f"{comparator_name} comparator scope mismatch: {key}")
        comparator["id"] = comparator["id"].astype(str)
        if len(comparator) != len(truth) or set(comparator["id"]) != set(ids):
            raise DataContractError(f"{comparator_name} comparator IDs differ from Dev-50 truth")
        aligned = comparator.set_index("id").loc[ids].reset_index()
        if "model" in aligned.columns and aligned["model"].astype(str).tolist() != truth["model"].tolist():
            raise DataContractError(f"{comparator_name} comparator labels differ from truth")
        probs_df = _bare_probability_frame(aligned)
        probabilities = probs_df[list(CANONICAL_LABELS)].to_numpy(dtype=np.float64)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise DataContractError(f"{comparator_name} probabilities are invalid")
        predicted = pd.DataFrame({"id": ids, "model": [CANONICAL_LABELS[i] for i in probabilities.argmax(axis=1)]})
        metric = evaluate_predictions(truth, predicted, probs_df)
        metric["weak_triple_recall"] = _weak_triple_recall_summary(metric)
        metrics_by_prediction[comparator_name] = metric
        prediction_frames[comparator_name] = predicted
        probabilities_by_prediction[comparator_name] = probabilities
        metric_rows.append({
            **_scope_metadata(),
            "prediction_id": comparator_name,
            "balanced_accuracy_18": metric["balanced_accuracy_18"],
            "macro_f1": metric["macro_f1"],
            "multi_class_log_loss": metric.get("multi_class_log_loss"),
            "gemini_flash_mean_recall": metric["weak_triple_recall"]["gemini_flash"]["mean_recall"],
            "gpt_5_6_mean_recall": metric["weak_triple_recall"]["gpt_5_6"]["mean_recall"],
            "n_rows": metric["n_rows"],
        })

    bootstrap_results: dict[str, Any] = {}
    bootstrap_rows: list[dict[str, Any]] = []
    for comparator_name in ("B03_D2", "E1b_H4"):
        if comparator_name not in prediction_frames:
            continue
        comparator_metric = metrics_by_prediction[comparator_name]
        for arm in EXPERIMENT_IDS:
            result = paired_prompt_cluster_bootstrap(
                truth,
                prediction_frames[comparator_name],
                prediction_frames[arm],
                n_resamples=int(bootstrap_resamples),
                seed=BOOTSTRAP_SEED,
            )
            key = f"{arm}_vs_{comparator_name}"
            bootstrap_results[key] = {
                "control": comparator_name,
                "treatment": arm,
                "delta_definition": "treatment_minus_control",
                **result,
            }
            delta = result["delta_b_minus_a"]
            treatment_metric = metrics_by_prediction[arm]
            bootstrap_rows.append({
                **_scope_metadata(),
                "comparison": key,
                "control": comparator_name,
                "treatment": arm,
                "delta_definition": "treatment_minus_control",
                "n_prompt_clusters": result["n_prompt_clusters"],
                "n_resamples": result["n_resamples"],
                "n_scoreable_draws": result["n_scoreable_draws"],
                "delta_mean": delta["mean"],
                "delta_ci95_low": delta["ci95_low"],
                "delta_ci95_high": delta["ci95_high"],
                "gemini_flash_delta_mean_recall": (
                    treatment_metric["weak_triple_recall"]["gemini_flash"]["mean_recall"]
                    - comparator_metric["weak_triple_recall"]["gemini_flash"]["mean_recall"]
                ),
                "gpt_5_6_delta_mean_recall": (
                    treatment_metric["weak_triple_recall"]["gpt_5_6"]["mean_recall"]
                    - comparator_metric["weak_triple_recall"]["gpt_5_6"]["mean_recall"]
                ),
            })
    summary = {
        "format": "r06a_innov_e4_e5_summary_v1",
        **_scope_metadata(),
        "app": APP_NAME,
        "gpu": "Nvidia L40S",
        "gpu_usd_per_hour": L40S_USD_PER_HOUR,
        "gpu_results": [
            {
                "experiment_id": result.get("experiment_id"),
                "model_repo_id": result.get("model_repo_id"),
                "base_model_revision": result.get("base_model_revision"),
                "gpu_invocation_wall_seconds": result.get("gpu_invocation_wall_seconds"),
                "reused_verified_volume_fold_count": result.get("reused_verified_volume_fold_count"),
                "cold_start_parity_passed": result.get("cold_start_parity", {}).get("passed"),
            }
            for result in gpu_results
        ],
        "cache_result": dict(cache_result or {}),
        "prediction_metrics": metrics_by_prediction,
        "paired_prompt_cluster_bootstrap": bootstrap_results,
        "paired_bootstrap_resamples": int(bootstrap_resamples),
        "paired_bootstrap_seed": BOOTSTRAP_SEED,
        "weak_triples": {name: list(labels) for name, labels in WEAK_TRIPLES.items()},
        "analysis_contract": {
            "evaluate_predictions_probability_columns": ["id", *CANONICAL_LABELS],
            "serialized_oof_probability_columns": [f"prob_{label}" for label in CANONICAL_LABELS],
            "comparators": [name for name in ("B03_D2", "E1b_H4") if name in prediction_frames],
        },
    }
    metrics_csv = pd.DataFrame(metric_rows).to_csv(index=False, lineterminator="\n")
    bootstrap_csv = pd.DataFrame(bootstrap_rows).to_csv(index=False, lineterminator="\n")
    return summary, metrics_csv, bootstrap_csv


def _write_compact_pullback(files: Mapping[str, bytes]) -> list[str]:
    expected = {
        f"runs/NTL-R06A/{arm}/oof.parquet"
        for arm in EXPERIMENT_IDS
    }
    expected.update(
        f"runs/NTL-R06A/{arm}/fold_{fold}/{name}"
        for arm in EXPERIMENT_IDS for fold in range(5)
        for name in ("predictions.npz", "fold_report.json", "artifact_manifest.json")
    )
    if set(files) != expected:
        raise DataContractError(f"compact pullback file set mismatch; missing={sorted(expected - set(files))}, extra={sorted(set(files) - expected)}")
    written: list[str] = []
    for relative, payload in files.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.parts[:2] != ("runs", "NTL-R06A") or path.parts[2] not in EXPERIMENT_IDS:
            raise DataContractError(f"Modal returned a path outside the E4/E5 pullback contract: {relative}")
        if path.name not in {"oof.parquet", "predictions.npz", "fold_report.json", "artifact_manifest.json"}:
            raise DataContractError(f"Modal returned an unexpected E4/E5 file: {relative}")
        if path.name == "oof.parquet" and len(path.parts) != 4:
            raise DataContractError(f"invalid OOF output path: {relative}")
        if path.name != "oof.parquet" and (len(path.parts) != 5 or path.parts[3] not in {f"fold_{i}" for i in range(5)}):
            raise DataContractError(f"invalid fold output path: {relative}")
        target = PROJECT_ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        written.append(path.as_posix())
    return sorted(written)


def _write_cost_ledger(
    *, started_at_utc: str, completed_at_utc: str,
    cache_result: Mapping[str, Any], gpu_results: Sequence[Mapping[str, Any]],
) -> None:
    """Append this invocation to ``jobs`` while preserving every ledger key."""
    path = PROJECT_ROOT / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
    if path.is_file():
        try:
            ledger = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing Modal cost ledger is malformed; refusing replacement") from exc
        if not isinstance(ledger, dict):
            raise DataContractError("existing Modal cost ledger must be a JSON object")
    else:
        ledger = {"format_version": "modal_cost_ledger_v1", "jobs": []}
    if "jobs" not in ledger:
        ledger["jobs"] = []
    if not isinstance(ledger["jobs"], list):
        raise DataContractError("existing Modal cost ledger jobs field must be a list")
    gpu_seconds = float(sum(float(result["gpu_invocation_wall_seconds"]) for result in gpu_results))
    run_id = f"r06a_e4_e5_{int(time.time())}"
    ledger["jobs"].append({
        "job_id": run_id,
        "profile": "modal_new_01",
        "app_name": APP_NAME,
        "gpu_type": "L40S",
        "start_time_iso": started_at_utc,
        "end_time_iso": completed_at_utc,
        "wall_seconds": gpu_seconds,
        "hourly_rate_usd": L40S_USD_PER_HOUR,
        "formula_cost_usd": gpu_seconds / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER,
        "status": "COMPLETED_PASS",
        "notes": "Four separate E4/E5 L40S functions; folds were committed immediately and SHA-verified before reuse.",
        "cpu_cache_wall_seconds": float(cache_result.get("wall_seconds", 0.0)),
        **_scope_metadata(),
    })
    path.write_text(json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _run_modal_job() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("Modal is not installed; use --dry-run-manifest for offline validation")
    if str(getattr(modal, "__version__", "")) != EXPECTED_MODAL_VERSION:
        raise RuntimeError(f"Modal {EXPECTED_MODAL_VERSION} is required; found {getattr(modal, '__version__', 'unknown')}")
    validate_upload_whitelist(_build_upload_path_list())
    started_time = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_time))
    cache_result = cache_modernbert_large_e4_e5.remote()
    gpu_functions = (
        run_e4_hier_margin_l40s,
        run_e4_hier_ce_only_l40s,
        run_e5_span_uid_l40s,
        run_e5_span_text_only_l40s,
    )
    gpu_results = [function.remote(reuse_volume_folds=True) for function in gpu_functions]
    combined_files: dict[str, bytes] = {}
    for result in gpu_results:
        returned = result.get("files")
        if not isinstance(returned, dict):
            raise DataContractError("Modal innovation function did not return compact files")
        overlap = set(combined_files) & set(returned)
        if overlap:
            raise DataContractError(f"Modal E4/E5 outputs collide: {sorted(overlap)}")
        combined_files.update(returned)
    e1b_fallback = get_e1b_h4_oof_if_present.remote()
    comparisons: dict[str, Any] = {
        "B03_D2": _load_local_comparator(APPROVED_DATA_UPLOADS[5], name="B03_D2"),
    }
    local_e1b = PROJECT_ROOT / "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet"
    if local_e1b.is_file():
        comparisons["E1b_H4"] = _load_local_comparator("runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet", name="E1b_H4")
    elif e1b_fallback.get("status") == "PRESENT":
        payload = e1b_fallback.get("bytes")
        if not isinstance(payload, bytes) or e1b_fallback.get("sha256") != _sha256_bytes(payload):
            raise DataContractError("E1b_H4 Volume fallback SHA-256 mismatch")
        comparisons["E1b_H4"] = payload
    summary, metrics_csv, bootstrap_csv = _analyze_compact_outputs(
        combined_files, gpu_results, cache_result, comparison_oofs=comparisons,
    )
    pulled_back = _write_compact_pullback(combined_files)
    artifacts_root = PROJECT_ROOT / "research/NTL-R06A/artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    artifact_payloads = {
        "innov_e4_e5_summary.json": json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n",
        "innov_e4_e5_metrics.csv": metrics_csv.encode("utf-8"),
        "innov_e4_e5_paired_bootstrap.csv": bootstrap_csv.encode("utf-8"),
    }
    for name, payload in artifact_payloads.items():
        (artifacts_root / name).write_bytes(payload)
    completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time()))
    _write_cost_ledger(started_at_utc=started_at, completed_at_utc=completed_at, cache_result=cache_result, gpu_results=gpu_results)
    return {
        "status": "COMPLETED",
        **_scope_metadata(),
        "pulled_back_files": pulled_back,
        "summary_artifacts": sorted(artifact_payloads),
        "gpu_invocation_wall_seconds": float(sum(result["gpu_invocation_wall_seconds"] for result in gpu_results)),
        "estimated_l40s_cost_usd": float(sum(result["gpu_invocation_wall_seconds"] for result in gpu_results)) / 3600.0 * L40S_USD_PER_HOUR,
        "e1b_h4_comparison_source": "local" if local_e1b.is_file() else e1b_fallback.get("status"),
    }


if modal is not None:
    app = modal.App("whatsllm-r06a-innov-e4-e5-l40s")
    MODEL_VOLUME = modal.Volume.from_name("whatsllm-r06-cache", create_if_missing=True)
    IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.6.0",
            "transformers==4.51.3",
            "accelerate==1.6.0",
            "huggingface_hub==0.30.2",
            "numpy==2.2.2",
            "pandas==2.2.3",
            "pyarrow==19.0.1",
            "scikit-learn==1.6.1",
            "scipy==1.15.1",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25",
        )
        .env({"PYTHONPATH": "/root/src"})
        .add_local_dir(
            str(PROJECT_ROOT / CODE_UPLOAD_DIRECTORY),
            remote_path="/root/src/whatsllm",
            copy=False,
            ignore=list(CODE_UPLOAD_IGNORE),
        )
    )
    for _relative in APPROVED_DATA_UPLOADS:
        IMAGE = IMAGE.add_local_file(str(PROJECT_ROOT / _relative), remote_path=f"/root/{_relative}", copy=False)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CACHE_FUNCTION_OPTIONS)
    def cache_modernbert_large_e4_e5() -> dict[str, Any]:
        result = _cache_model_remote()
        MODEL_VOLUME.commit()
        return result

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CACHE_FUNCTION_OPTIONS)
    def get_e1b_h4_oof_if_present() -> dict[str, Any]:
        return _load_optional_e1b_h4_oof_remote()

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e4_hier_margin_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_arm_remote("E4_hier_margin", reuse_volume_folds=reuse_volume_folds)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e4_hier_ce_only_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_arm_remote("E4_hier_ce_only", reuse_volume_folds=reuse_volume_folds)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e5_span_uid_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_arm_remote("E5_span_uid_fusion", reuse_volume_folds=reuse_volume_folds)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e5_span_text_only_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_arm_remote("E5_span_text_only", reuse_volume_folds=reuse_volume_folds)

    @app.local_entrypoint()
    def modal_r06a_innov_e4_e5() -> dict[str, Any]:
        return _run_modal_job()
else:
    class _OfflineApp:
        def __init__(self, name: str):
            self.name = name

    app = _OfflineApp(APP_NAME)
    MODEL_VOLUME = None
    IMAGE = None
    cache_modernbert_large_e4_e5 = None
    get_e1b_h4_oof_if_present = None
    run_e4_hier_margin_l40s = None
    run_e4_hier_ce_only_l40s = None
    run_e5_span_uid_l40s = None
    run_e5_span_text_only_l40s = None


def main(argv: Sequence[str] | None = None) -> int:
    return _local_cli(argv)


if __name__ == "__main__" and "--dry-run-manifest" in sys.argv:
    raise SystemExit(main())



