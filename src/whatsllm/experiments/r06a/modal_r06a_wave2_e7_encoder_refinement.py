"""R06A Wave-2 E7 two-stage encoder refinement.

Local execution is deliberately limited to ``--dry-run-manifest``/``--dry-run``
and offline contract helpers. Model snapshots are resolved/downloaded only in a Modal CPU
container and read with ``local_files_only=True`` in one-shot L40S jobs. The
memo does not name a historical bge-m3 commit; E7b therefore resolves ``main``
once in the CPU cache job, records that 40-character commit plus every file
digest, and never follows the moving reference in GPU workers.

The E7a/E7c native sequence-classifier contract does not specify an explicit
module path for the final dropout. Stage 2 instruments the native forward and
fails closed unless it can prove that a dropout module directly feeds the
final 18-way affine layer. It uses that dropout's input for the four masks and
discards the native final logits. This preserves each backbone's native head
path while avoiding a guessed replacement point.

Cross-track ledger reconciliation uses the conservative reading that a row
without a parseable timestamp is post-observation spend, and that missing CPU
cost metadata is zero rather than an inferred charge from wall time. GPU
reserve estimates are converted to real-cost estimates with the fixed 1.25
multiplier. During ``modal run`` the one ephemeral E7 caller app may still be
visible in the local-entrypoint ``finally`` block; post-exit verification is
stricter and rejects any E7 app row.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    # A direct offline dry-run must not initialize or contact Modal, even when
    # the SDK happens to be installed in the local verification environment.
    modal = None if any(flag in sys.argv for flag in ("--dry-run-manifest", "--verify-drained")) else __import__("modal")
except ModuleNotFoundError:
    modal = None


class DataContractError(ValueError):
    """Raised when E7 data, lineage, artifact, or compute contracts fail."""


class UploadBudgetError(DataContractError):
    """Raised when a per-job Mac upload is at or above the hard byte cap."""


def _resolve_project_root(
    module_file: str | Path | None = None,
    *,
    container_root: str | Path = "/root",
) -> Path:
    """Find the checkout safely in both the explicit Modal layout and local tree."""
    marker = Path("research/NTL-R06/artifacts/r06_split_assignments.csv")
    container = Path(container_root)
    if container == Path("/root") and Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv").is_file():
        return Path("/root")
    if container != Path("/root") and (container / marker).is_file():
        return container

    module_path = Path(module_file if module_file is not None else __file__).resolve()
    candidate = module_path.parent
    for _depth in range(7):
        if (candidate / marker).is_file():
            return candidate
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    raise DataContractError(
        "cannot resolve project root: frozen research/NTL-R06 split assignments were not found"
    )


PROJECT_ROOT = _resolve_project_root()
APP_NAME = "whatsllm-r06a-wave2-e7-encoder-refinement"
VOLUME_NAME = "whatsllm-r06-cache"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
GLOBAL_SEED = 20261207
MAX_UPLOAD_BYTES = 10_000_000
MAX_DRAIN_VERIFY_SECONDS = 90.0
MAX_LENGTH = 512
EFFECTIVE_BATCH_SIZE = 32
STAGE1_EPOCHS = 3
STAGE1_UPDATES_PER_EPOCH = 124
STAGE1_UPDATES = STAGE1_EPOCHS * STAGE1_UPDATES_PER_EPOCH
STAGE2_EPOCHS = 2
STAGE2_UPDATES_PER_EPOCH = 23
STAGE2_UPDATES = STAGE2_EPOCHS * STAGE2_UPDATES_PER_EPOCH
STAGE2_WARMUP_STEPS = 5
L40S_USD_PER_HOUR = 1.99
BILLING_RESERVE_MULTIPLIER = 1.15
MAX_VARIANT_GPU_SECONDS = 2_000.0
INFLIGHT_DEADLINE_MARGIN_SECONDS = 15.0
INVOCATION_SHUTDOWN_RESERVE_SECONDS = 30.0
MAX_RESERVED_GPU_GIB = 42.0
MAX_CHUNK_FORECAST_SECONDS = 2_550.0
CHUNK_FLUSH_MARGIN_SECONDS = 120.0
MODAL_INITIAL_CREDIT_USD = 30.0
MODAL_BASELINE_SPENT_USD = 13.85
MODAL_SOFT_SPEND_STOP_USD = 27.50
OBSERVED_FORMULA_TO_REAL_MULTIPLIER = 1.25
MODAL_REAL_COST_MULTIPLIER = OBSERVED_FORMULA_TO_REAL_MULTIPLIER
WAVE2_FORMULA_BUDGET_USD = 10.50
E1A_EXPERIMENT_ID = "E1a_modernbert_large_d2_512"
E1C_EXPERIMENT_ID = "E1c_deberta_v3_large_d2_512"
APP_INCLUDE_SOURCE = False
IMAGE_ENV = {"PYTHONPATH": "/root/src:/root/src/whatsllm/experiments/r06a"}

APPROVED_DATA_UPLOADS: tuple[str, ...] = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
)
CODE_UPLOAD_DIRECTORY = "src/whatsllm"
IGNORED_CODE_DIRS = {"__pycache__", ".git", ".mypy_cache", ".pytest_cache"}

# E7a/E7c use the exact resolved E1 revisions already recorded in the local
# R06A artifact summary. E7b is pinned by its immutable CPU-cache manifest.
VARIANTS: dict[str, dict[str, Any]] = {
    "E7a": {
        "key": "modernbert_large",
        "repo_id": "answerdotai/ModernBERT-large",
        "pinned_revision": "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
        "learning_rate": 2e-5,
        "microbatch": 16,
        "grad_accum": 2,
        "llrd_decay": 1.00,
        "use_fast_tokenizer": True,
        "attention_implementation": "sdpa",
        "comparison_id": E1A_EXPERIMENT_ID,
    },
    "E7b": {
        "key": "bge_m3",
        "repo_id": "BAAI/bge-m3",
        "pinned_revision": None,
        "learning_rate": 2e-5,
        "microbatch": 8,
        "grad_accum": 4,
        "llrd_decay": 0.90,
        "use_fast_tokenizer": True,
        "attention_implementation": "sdpa",
        "comparison_id": E1A_EXPERIMENT_ID,
    },
    "E7c": {
        "key": "deberta_v3_large",
        "repo_id": "microsoft/deberta-v3-large",
        "pinned_revision": "64a8c8eab3e352a784c658aef62be1662607476f",
        "learning_rate": 1.5e-5,
        "microbatch": 8,
        "grad_accum": 4,
        "llrd_decay": 0.92,
        "use_fast_tokenizer": False,
        "attention_implementation": "eager",
        "comparison_id": E1C_EXPERIMENT_ID,
    },
}

RELEASE_CONFIG = {
    "single_use_containers": True,
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}
CPU_FUNCTION_OPTIONS = {"cpu": 2.0, "memory": 8192, "timeout": 900, **RELEASE_CONFIG}
GPU_FUNCTION_OPTIONS = {
    "gpu": "L40S", "cpu": 4.0, "memory": 32768, "timeout": int(MAX_VARIANT_GPU_SECONDS),
    **RELEASE_CONFIG,
}
MODAL_FUNCTION_OPTIONS = {
    "cache_e7_models": dict(CPU_FUNCTION_OPTIONS),
    "preflight_e7_volume": dict(CPU_FUNCTION_OPTIONS),
    "run_e7_fold_chunk": dict(GPU_FUNCTION_OPTIONS),
    "assemble_e7_variant": dict(CPU_FUNCTION_OPTIONS),
}
RUNTIME_IMAGE_SPEC = {
    "python": "3.11",
    "torch": "2.6.0",
    "transformers": "4.51.3",
    "accelerate": "1.6.0",
    "huggingface_hub": "0.30.2",
    "numpy": "2.2.2",
    "pandas": "2.2.3",
    "pyarrow": "19.0.1",
    "scikit_learn": "1.6.1",
    "scipy": "1.15.1",
    "sentencepiece": "0.2.0",
    "protobuf": "5.29.3",
    "safetensors": "0.5.3",
}


@dataclass(frozen=True)
class UploadRecord:
    """One transmitted file occurrence; repeated paths count more than once."""

    path: str
    size_bytes: int
    transmission: str = "explicit"


def account_upload_bytes(
    entries: Sequence[UploadRecord | tuple[str, int] | Mapping[str, Any]],
    *,
    cap_bytes: int = MAX_UPLOAD_BYTES,
) -> int:
    """Return total transmitted bytes and reject totals >= the strict cap.

    This counts occurrences, not unique paths, so a source file sent through an
    explicit image mount and Modal's callable-module mount is charged twice.
    """
    if cap_bytes <= 0:
        raise ValueError("upload byte cap must be positive")
    total = 0
    for item in entries:
        if isinstance(item, UploadRecord):
            size = item.size_bytes
        elif isinstance(item, Mapping):
            size = int(item["size_bytes"])
        else:
            if len(item) != 2:
                raise ValueError("upload tuples must contain (path, size_bytes)")
            size = int(item[1])
        if size < 0:
            raise ValueError("upload file size cannot be negative")
        total += size
    if total >= cap_bytes:
        raise UploadBudgetError(
            f"aggregate Mac upload is {total} bytes; it must be strictly below {cap_bytes}"
        )
    return total


def _assert_strict_file_path(root: Path, relative: str, *, label: str) -> Path:
    """Resolve an approved file and reject every symlink from root to the file."""
    root_path = Path(os.path.abspath(root))
    candidate = root_path / relative
    try:
        resolved_root = root_path.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except OSError as exc:
        raise DataContractError(f"{label} is missing or inaccessible: {relative}") from exc
    if resolved_root != root_path or resolved_candidate != candidate:
        raise DataContractError(f"{label} contains a symlinked ancestor or path alias: {relative}")
    cursor = candidate
    while cursor != root_path:
        if cursor.is_symlink():
            raise DataContractError(f"{label} contains a symlinked path component: {relative}")
        cursor = cursor.parent
        if root_path not in cursor.parents and cursor != root_path:
            raise DataContractError(f"{label} escapes the project root: {relative}")
    if candidate.is_symlink() or not candidate.is_file():
        raise DataContractError(f"{label} is not a regular file: {relative}")
    return candidate


def _upload_records(root: Path = PROJECT_ROOT) -> list[UploadRecord]:
    """List explicit authorized files; no implicit callable or directory mount."""
    root = Path(os.path.abspath(root))
    records: list[UploadRecord] = []
    for relative in APPROVED_DATA_UPLOADS:
        candidate = _assert_strict_file_path(root, relative, label="approved upload")
        records.append(UploadRecord(relative, candidate.stat().st_size, "approved_data"))

    source_root = root / CODE_UPLOAD_DIRECTORY
    try:
        if source_root.resolve(strict=True) != source_root:
            raise DataContractError("src/whatsllm or one of its ancestors is a symlink")
    except OSError as exc:
        raise DataContractError("src/whatsllm source tree is missing") from exc
    if not source_root.is_dir() or source_root.is_symlink():
        raise DataContractError("src/whatsllm source tree is missing or is a symlink")
    eligible: list[Path] = []
    for candidate in sorted(source_root.rglob("*")):
        if candidate.is_symlink():
            raise DataContractError(f"symlinks are prohibited in the upload source tree: {candidate}")
        if candidate.is_dir():
            continue
        if not candidate.is_file() or candidate.suffix != ".py":
            continue
        if any(part in IGNORED_CODE_DIRS for part in candidate.relative_to(source_root).parts):
            continue
        relative = candidate.relative_to(root)
        eligible.append(_assert_strict_file_path(root, relative.as_posix(), label="source upload"))
    if not eligible:
        raise DataContractError("no eligible Python source files are available for the Modal image")
    for candidate in eligible:
        relative = candidate.relative_to(root).as_posix()
        records.append(UploadRecord(relative, candidate.stat().st_size, "explicit_source_file"))
    account_upload_bytes(records)
    return records


def _image_upload_records(root: Path = PROJECT_ROOT) -> dict[str, list[UploadRecord]]:
    """Return exact per-image file occurrences for the single shared image."""
    image_records = {"shared": _upload_records(root)}
    account_image_upload_bytes(image_records)
    return image_records


def account_image_upload_bytes(image_records: Mapping[str, Sequence[UploadRecord]]) -> int:
    """Count each add_local_file occurrence over every image that can be built."""
    return account_upload_bytes([record for records in image_records.values() for record in records])


def _scope_metadata(split_sha: str = EXPECTED_SPLIT_SHA256) -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    }


def _variant_budget_allows_fold(
    *,
    remaining_variant_gpu_seconds: float,
    elapsed_variant_gpu_seconds: float,
    projected_next_fold_seconds: float,
) -> bool:
    """Whether a worker may start a fold without crossing its passed budget."""
    values = (remaining_variant_gpu_seconds, elapsed_variant_gpu_seconds, projected_next_fold_seconds)
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in values):
        raise DataContractError("variant GPU budget values must be finite and nonnegative")
    return float(elapsed_variant_gpu_seconds) + float(projected_next_fold_seconds) <= float(remaining_variant_gpu_seconds)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _assert_dev_split_join(
    dev: Any,
    assignments: Any,
    *,
    expected_rows: int = 900,
    expected_prompts: int = 50,
) -> None:
    """Require every Dev row's prompt/fold pair to match authenticated assignments."""
    required_dev = {"id", "prompt_id", "r06_dev_fold"}
    required_assignments = {"id", "prompt_id"}
    if not required_dev.issubset(dev.columns) or not required_assignments.issubset(assignments.columns):
        raise DataContractError("Dev/split join is missing ID, prompt_id, or fold columns")
    if len(dev) != expected_rows:
        raise DataContractError("Dev/split join row count differs from the frozen contract")
    selected = assignments.copy()
    if "partition" in selected.columns:
        selected = selected.loc[selected["partition"].astype(str) == "dev_50"].copy()
    if "fold" not in selected.columns and "r06_dev_fold" in selected.columns:
        selected["fold"] = selected["r06_dev_fold"]
    if "fold" not in selected.columns:
        raise DataContractError("frozen split assignments lack a fold column")
    if len(selected) != expected_rows:
        raise DataContractError("frozen Dev-50 split rows do not match the registered row count")
    dev_ids = dev["id"].astype(str)
    dev_prompts = dev["prompt_id"].astype(str)
    dev_folds = dev["r06_dev_fold"].astype(int)
    assignment_ids = selected["id"].astype(str)
    assignment_prompts = selected["prompt_id"].astype(str)
    try:
        assignment_folds = selected["fold"].astype(int)
    except (TypeError, ValueError) as exc:
        raise DataContractError("frozen split assignments contain a non-integer fold") from exc
    if (
        dev_ids.duplicated().any()
        or assignment_ids.duplicated().any()
        or dev_prompts.nunique() != expected_prompts
        or assignment_prompts.nunique() != expected_prompts
        or set(assignment_ids) != set(dev_ids)
    ):
        raise DataContractError("Dev IDs or prompts do not match the authenticated split row set")
    indexed = selected.assign(
        id=assignment_ids,
        prompt_id=assignment_prompts,
        fold=assignment_folds,
    ).set_index("id")
    if not indexed.index.is_unique:
        raise DataContractError("authenticated Dev-50 assignment IDs are not unique")
    aligned = indexed.loc[dev_ids.tolist()].reset_index()
    if (
        aligned["prompt_id"].astype(str).tolist() != dev_prompts.tolist()
        or aligned["fold"].astype(int).tolist() != dev_folds.tolist()
    ):
        raise DataContractError("Dev ID/prompt/fold rows drift from r06_split_assignments.csv")
    prompt_rows = dev[["prompt_id", "r06_dev_fold"]].copy()
    prompt_rows["prompt_id"] = prompt_rows["prompt_id"].astype(str)
    if prompt_rows.groupby("prompt_id")["r06_dev_fold"].nunique().ne(1).any():
        raise DataContractError("a Dev prompt maps to more than one frozen fold")


def _validate_dev50_projection(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Check only approved Dev-50 index fields and the frozen assignment file."""
    import pandas as pd
    import pyarrow.parquet as pq

    root = Path(os.path.abspath(root))
    split_path = _assert_strict_file_path(root, APPROVED_DATA_UPLOADS[4], label="approved split input")
    projection_path = _assert_strict_file_path(root, APPROVED_DATA_UPLOADS[0], label="approved Dev-50 projection")
    split_sha = _sha256_file(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("R06 split assignment SHA-256 differs from the frozen digest")
    try:
        table = pq.read_table(projection_path, columns=["id", "prompt_id", "r06_dev_fold"])
        metadata = pq.read_metadata(projection_path).metadata or {}
        projection_index = table.to_pandas()
        assignments = pd.read_csv(
            split_path,
            usecols=lambda column: column in {"id", "prompt_id", "partition", "fold", "r06_dev_fold"},
        )
        ids = projection_index["id"].astype(str).tolist()
        prompts = projection_index["prompt_id"].astype(str).tolist()
    except Exception as exc:
        raise DataContractError(f"Dev-50 projection index read failed: {type(exc).__name__}") from exc
    projection_index["prompt_id"] = projection_index["prompt_id"].astype(str)
    projection_index["r06_dev_fold"] = projection_index["r06_dev_fold"].astype(int)
    _assert_dev_split_join(projection_index, assignments)
    if (
        len(ids) != 900
        or len(set(ids)) != 900
        or len(set(prompts)) != 50
        or metadata.get(b"r06_split_sha256") != EXPECTED_SPLIT_SHA256.encode("ascii")
        or metadata.get(b"holdout_100_excluded") != b"true"
    ):
        raise DataContractError("Dev-50 projection rows, split binding, or sealed-scope metadata failed")
    return {
        "path": APPROVED_DATA_UPLOADS[0],
        "rows": len(ids),
        "prompts": len(set(prompts)),
        "split_file_sha256": split_sha,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "holdout_100_excluded": True,
    }


def dry_run_manifest(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Build the offline upload manifest; never imports or calls Modal."""
    root = Path(os.path.abspath(root))
    projection = _validate_dev50_projection(root)
    image_records = _image_upload_records(root)
    records = [record for grouped in image_records.values() for record in grouped]
    total_bytes = account_image_upload_bytes(image_records)
    return {
        "format": "r06a_wave2_e7_encoder_refinement_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        **_scope_metadata(),
        "approved_data_uploads": list(APPROVED_DATA_UPLOADS),
        "source_upload_policy": "individual .py files under src/whatsllm only; no project or callable-source mount",
        "modal_app_include_source": APP_INCLUDE_SOURCE,
        "image_environment": dict(IMAGE_ENV),
        "image_uploads": {
            image_name: [
                {"path": item.path, "size_bytes": item.size_bytes, "transmission": item.transmission}
                for item in grouped
            ]
            for image_name, grouped in image_records.items()
        },
        "upload_manifest": [
            {"path": item.path, "size_bytes": item.size_bytes, "transmission": item.transmission}
            for item in records
        ],
        "upload_file_occurrences": len(records),
        "upload_bytes": total_bytes,
        "upload_cap_bytes_exclusive": MAX_UPLOAD_BYTES,
        "projection_preflight": projection,
        "variants": {
            name: {
                "repo_id": str(config["repo_id"]),
                "pinned_revision": config["pinned_revision"] or "resolve-once-in-Modal-CPU-and-seal-commit-SHA",
                "learning_rate": config["learning_rate"],
                "microbatch": config["microbatch"],
                "grad_accum": config["grad_accum"],
                "effective_batch_size": config["microbatch"] * config["grad_accum"],
                "llrd_decay": config["llrd_decay"],
            }
            for name, config in VARIANTS.items()
        },
        "training": {
            "max_length": MAX_LENGTH,
            "stage1": {"data": "D2 official+admitted P1/P2", "epochs": 3, "updates_per_epoch": 124},
            "stage2": {"data": "official outer-train only", "epochs": 2, "updates_per_epoch": 23, "warmup_steps": 5},
            "rdrop": {"forward_passes": 2, "dropout_masks_per_forward": 4, "dropout_p": 0.15, "symmetric_kl_weight": 0.5},
            "l2_sp": {"coefficient": 0.01, "normalization": "mean normalized squared Frobenius over trainable matrices"},
        },
        "timing_stop": {
            "five_fold_seconds_per_variant_including_probe_and_commits": MAX_VARIANT_GPU_SECONDS,
            "inflight_deadline_margin_seconds": INFLIGHT_DEADLINE_MARGIN_SECONDS,
            "invocation_timeout_seconds": int(GPU_FUNCTION_OPTIONS["timeout"]),
            "invocation_shutdown_reserve_seconds": INVOCATION_SHUTDOWN_RESERVE_SECONDS,
            "worst_case_variant_gpu_seconds_including_shutdown_reserve": MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS,
            "peak_reserved_gib_exclusive": MAX_RESERVED_GPU_GIB,
            "chunk_forecast_seconds_including_flush_margin": MAX_CHUNK_FORECAST_SECONDS,
            "flush_margin_seconds": CHUNK_FLUSH_MARGIN_SECONDS,
        },
        "planned_cost": {
            "gpu_type": "L40S",
            "formula_gpu_ceiling_usd": round(3 * (MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS) / 3600 * L40S_USD_PER_HOUR, 6),
            "formula_gpu_ceiling_with_15_percent_reserve_usd": round(3 * (MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS) / 3600 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER, 6),
            "per_variant_formula_ceiling_usd": round((MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS) / 3600 * L40S_USD_PER_HOUR, 6),
            "no_local_modal_or_model_access": True,
        },
        "functions": MODAL_FUNCTION_OPTIONS,
        "fold_dispatch": [[0], [1, 2], [3, 4]],
        "safetensors_only": True,
        "pickle_or_joblib": False,
        "lockbox_access": False,
    }


def compute_d2_weights(
    labels: Sequence[str],
    is_external: Sequence[bool],
    *,
    canonical_labels: Sequence[str],
) -> np.ndarray:
    """Section 2 D2 weights with exact 2:1 official-to-external class mass."""
    labels_array = np.asarray([str(value) for value in labels], dtype=object)
    external = np.asarray(is_external, dtype=bool)
    canonical = tuple(canonical_labels)
    if len(labels_array) == 0 or len(labels_array) != len(external):
        raise DataContractError("D2 labels and source flags must be non-empty aligned vectors")
    if not canonical or set(labels_array.tolist()) != set(canonical):
        raise DataContractError("D2 rows must include exactly the canonical classes")
    if any(not isinstance(value, (bool, np.bool_)) for value in is_external):
        raise DataContractError("D2 source flags must be boolean")
    n_fit = len(labels_array)
    class_count = len(canonical)
    weights = np.empty(n_fit, dtype=np.float64)
    for label in canonical:
        class_mask = labels_array == label
        official = class_mask & ~external
        external_mask = class_mask & external
        n_official = int(official.sum())
        n_external = int(external_mask.sum())
        if n_official == 0 or n_external == 0:
            raise DataContractError(f"D2 class {label!r} needs official and external examples")
        weights[official] = 2.0 * n_fit / (3.0 * class_count * n_official)
        weights[external_mask] = n_fit / (3.0 * class_count * n_external)
    expected_sum = float(n_fit)
    if not np.isfinite(weights).all() or not math.isclose(float(weights.sum()), expected_sum, rel_tol=0, abs_tol=1e-8):
        raise DataContractError("D2 weights do not preserve total fit-set mass")
    for label in canonical:
        class_mask = labels_array == label
        class_mass = float(weights[class_mask].sum(dtype=np.float64))
        if not math.isclose(class_mass, n_fit / class_count, rel_tol=0, abs_tol=1e-8):
            raise DataContractError(f"D2 class mass is not equalized for {label!r}")
    return weights


def validate_stage_fit_scope(
    stage: str,
    fit_ids: Sequence[Any],
    *,
    allowed_official_ids: Sequence[Any],
    external_ids: Sequence[Any] = (),
) -> None:
    """Reject outer-k leakage and any external row entering official-only Stage 2."""
    selected = [str(value) for value in fit_ids]
    official = {str(value) for value in allowed_official_ids}
    external = {str(value) for value in external_ids}
    if len(selected) != len(set(selected)):
        raise DataContractError("training ID set contains duplicates")
    if stage == "stage1":
        allowed = official | external
    elif stage == "stage2":
        if set(selected) & external:
            raise DataContractError("Stage 2 may not use external rows")
        allowed = official
    else:
        raise DataContractError(f"unknown training stage: {stage}")
    if not set(selected).issubset(allowed):
        raise DataContractError(f"{stage} fit IDs contain outer-k or otherwise unauthorized rows")


def _layer_index(name: str) -> int | None:
    patterns = (
        r"(?:^|\.)layer\.(\d+)(?:\.|$)",
        r"(?:^|\.)layers\.(\d+)(?:\.|$)",
        r"(?:^|\.)block\.(\d+)(?:\.|$)",
        r"(?:^|\.)blocks\.(\d+)(?:\.|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            return int(match.group(1))
    return None


def _is_embedding_parameter(name: str) -> bool:
    lowered = name.casefold()
    return any(token in lowered for token in ("embedding", "embeddings", "embed_tokens", "word_embeddings", "wte."))


def layerwise_learning_rates(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    peak_lr: float,
    decay: float,
) -> dict[str, float]:
    """Map every trainable tensor to its LLRD learning rate."""
    entries = [(name, parameter) for name, parameter in named_parameters if parameter.requires_grad]
    indices = [index for name, _ in entries if (index := _layer_index(name)) is not None]
    if not entries or not indices:
        raise DataContractError("LLRD could not find any trainable transformer blocks")
    layer_count = max(indices) + 1
    result: dict[str, float] = {}
    for name, _parameter in entries:
        index = _layer_index(name)
        if index is not None:
            multiplier = float(decay) ** (layer_count - 1 - index)
        elif _is_embedding_parameter(name):
            multiplier = float(decay) ** layer_count
        else:
            multiplier = 1.0
        result[name] = float(peak_lr) * multiplier
    return result


def build_llrd_parameter_groups(
    model: nn.Module,
    *,
    peak_lr: float,
    decay: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Create optimizer groups using the registered embedding/block/head LRs."""
    rates = layerwise_learning_rates(model.named_parameters(), peak_lr=peak_lr, decay=decay)
    buckets: dict[float, list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            buckets.setdefault(rates[name], []).append(parameter)
    return [
        {"params": parameters, "lr": lr, "weight_decay": float(weight_decay), "initial_lr": lr}
        for lr, parameters in sorted(buckets.items())
    ]


def capture_l2sp_anchor(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy trainable matrix anchors as detached tensors."""
    anchor = {
        name: parameter.detach().to(dtype=torch.float32).clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.ndim >= 2
    }
    if not anchor:
        raise DataContractError("L2-SP requires at least one trainable weight matrix")
    if any(value.requires_grad for value in anchor.values()):
        raise DataContractError("L2-SP anchor unexpectedly tracks gradients")
    return anchor


def l2sp_penalty(
    model: nn.Module,
    anchor: Mapping[str, torch.Tensor],
    *,
    coefficient: float = 0.01,
) -> torch.Tensor:
    """Compute the mean normalized matrix displacement from the fork."""
    by_name = dict(model.named_parameters())
    terms: list[torch.Tensor] = []
    for name, saved in anchor.items():
        parameter = by_name.get(name)
        if parameter is None or not parameter.requires_grad or parameter.ndim < 2:
            raise DataContractError(f"L2-SP anchor does not match a trainable matrix: {name}")
        saved = saved.detach().to(device=parameter.device, dtype=torch.float32)
        current = parameter.float()
        numerator = torch.sum((current - saved) ** 2)
        denominator = torch.sum(saved ** 2) + 1e-8
        terms.append(numerator / denominator)
    if not terms:
        raise DataContractError("L2-SP anchor has no matrices")
    return float(coefficient) * torch.stack(terms).mean()


def multisample_dropout_logits(
    features: torch.Tensor,
    classifier: nn.Module,
    *,
    probability: float = 0.15,
    samples: int = 4,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply independent masks and return [samples, batch, classes] logits."""
    if samples <= 0 or not 0.0 <= probability < 1.0:
        raise ValueError("dropout samples and probability are invalid")
    logits = []
    for _ in range(samples):
        if generator is None:
            dropped = F.dropout(features, p=probability, training=True)
        else:
            keep = torch.rand(features.shape, device=features.device, generator=generator) >= probability
            dropped = features * keep.to(features.dtype) / (1.0 - probability)
        logits.append(classifier(dropped))
    return torch.stack(logits, dim=0)


def rdrop_multisample_row_loss(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    targets: torch.Tensor,
    *,
    kl_weight: float = 0.5,
) -> torch.Tensor:
    """Return the per-row E7 R-Drop loss in FP32."""
    if logits_p.ndim != 3 or logits_q.shape != logits_p.shape:
        raise ValueError("R-Drop logits must be matching [samples, rows, classes] tensors")
    if logits_p.shape[0] != 4:
        raise ValueError("E7 requires exactly four multi-sample dropout masks per forward")
    targets = targets.long()
    p_logits = logits_p.float()
    q_logits = logits_q.float()
    ce_p = torch.stack([F.cross_entropy(item, targets, reduction="none") for item in p_logits]).mean(0)
    ce_q = torch.stack([F.cross_entropy(item, targets, reduction="none") for item in q_logits]).mean(0)
    mean_p = p_logits.mean(0)
    mean_q = q_logits.mean(0)
    log_p = F.log_softmax(mean_p, dim=-1)
    log_q = F.log_softmax(mean_q, dim=-1)
    prob_p = log_p.exp()
    prob_q = log_q.exp()
    kl_pq = torch.sum(prob_p * (log_p - log_q), dim=-1)
    kl_qp = torch.sum(prob_q * (log_q - log_p), dim=-1)
    return (ce_p + ce_q) / 2.0 + float(kl_weight) * (kl_pq + kl_qp) / 2.0


def normalize_checkpoint_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone all floating tensors to CPU bf16 and preserve integer dtypes."""
    if not state:
        raise DataContractError("checkpoint state is empty")
    normalized: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise DataContractError(f"checkpoint contains a non-tensor value: {name}")
        tensor = value.detach().to(device="cpu").contiguous().clone()
        if tensor.is_floating_point():
            tensor = tensor.to(torch.bfloat16)
        normalized[str(name)] = tensor
    validate_checkpoint_dtypes(normalized)
    return normalized


def validate_checkpoint_dtypes(
    state: Mapping[str, torch.Tensor],
    *,
    expected_float_dtype: torch.dtype = torch.bfloat16,
    reference_dtypes: Mapping[str, torch.dtype] | None = None,
) -> None:
    """Reject non-bf16 floating checkpoints and changed integer buffer types."""
    if not state:
        raise DataContractError("checkpoint state is empty")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise DataContractError(f"checkpoint value is not a tensor: {name}")
        if value.is_floating_point() and value.dtype != expected_float_dtype:
            raise DataContractError(f"checkpoint floating tensor has wrong dtype: {name}={value.dtype}")
        if reference_dtypes is not None and not value.is_floating_point():
            if name not in reference_dtypes or value.dtype != reference_dtypes[name]:
                raise DataContractError(f"checkpoint integer/bool tensor dtype changed: {name}")


def tensor_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash sorted tensor names, shapes, dtypes, and raw bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_oof_contract(
    frame: Any,
    metadata: Mapping[bytes | str, bytes | str],
    *,
    expected_rows: int | None = None,
    expected_fold: int | None = None,
) -> None:
    """Validate stored OOF columns, probability simplex, and scope metadata."""
    from whatsllm.schema import CANONICAL_LABELS

    required = ["id", "prompt_id", "r06_dev_fold", "model", "pred_model", *[f"prob_{x}" for x in CANONICAL_LABELS]]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataContractError(f"OOF table is missing required columns: {missing}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise DataContractError(f"OOF row count must be {expected_rows}")
    ids = frame["id"].astype(str)
    if ids.duplicated().any():
        raise DataContractError("OOF table has duplicate IDs")
    if expected_fold is not None and set(frame["r06_dev_fold"].astype(int)) != {int(expected_fold)}:
        raise DataContractError("OOF table contains rows from the wrong outer fold")
    labels = set(frame["model"].astype(str))
    predicted = set(frame["pred_model"].astype(str))
    if labels.difference(CANONICAL_LABELS) or predicted.difference(CANONICAL_LABELS):
        raise DataContractError("OOF truth or prediction includes a noncanonical class")
    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    probabilities = frame[probability_columns].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5, rtol=0)
    ):
        raise DataContractError("OOF probabilities are not finite normalized simplex rows")

    def get_meta(name: str) -> str | None:
        value = metadata.get(name, metadata.get(name.encode("ascii")))
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return None if value is None else str(value)

    if get_meta("training_scope") != TRAINING_SCOPE:
        raise DataContractError("OOF Arrow metadata lacks LOCAL_RESEARCH_ONLY scope")
    if get_meta("competition_submission_scope_status") != SUBMISSION_SCOPE:
        raise DataContractError("OOF Arrow metadata lacks NOT_SUBMISSION_CLEARED scope")
    if get_meta("r06_split_sha256") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("OOF Arrow metadata lacks the frozen R06 split digest")
    if not get_meta("experiment_id"):
        raise DataContractError("OOF Arrow metadata lacks experiment_id")
    if get_meta("label_order") != json.dumps(list(CANONICAL_LABELS), separators=(",", ":")):
        raise DataContractError("OOF Arrow label_order metadata differs from canonical order")


def evaluation_probability_frame(ids: Sequence[Any], probabilities: np.ndarray):
    """Adapt stored ``prob_`` values to the bare-label metrics contract."""
    import pandas as pd
    from whatsllm.schema import CANONICAL_LABELS

    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.shape != (len(ids), len(CANONICAL_LABELS)):
        raise DataContractError("evaluation probability shape differs from ID and label dimensions")
    result = pd.DataFrame(matrix, columns=list(CANONICAL_LABELS))
    result.insert(0, "id", [str(value) for value in ids])
    if list(result.columns) != ["id", *CANONICAL_LABELS]:
        raise DataContractError("evaluate_predictions probabilities must use bare canonical labels")
    return result


def _runtime_project_root() -> Path:
    """Resolve Modal's explicit /root mounts or walk the local source parents."""
    return _resolve_project_root(Path(__file__))


def _load_remote_inputs(root: Path | None = None):
    """Read only the five whitelisted Dev-50, admission, and split inputs."""
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    root = Path(os.path.abspath(root or _runtime_project_root()))
    projection_path = _assert_strict_file_path(root, APPROVED_DATA_UPLOADS[0], label="approved Dev-50 projection")
    split_path = _assert_strict_file_path(root, APPROVED_DATA_UPLOADS[4], label="approved split input")
    split_sha = _sha256_file(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("uploaded frozen split assignment SHA-256 differs")
    table = pq.read_table(projection_path)
    metadata = table.schema.metadata or {}
    if (
        table.num_rows != 900
        or metadata.get(b"r06_split_sha256") != EXPECTED_SPLIT_SHA256.encode("ascii")
        or metadata.get(b"holdout_100_excluded") != b"true"
    ):
        raise DataContractError("uploaded Dev-50 projection metadata or row count failed")
    expected_columns = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if set(table.column_names) != expected_columns:
        raise DataContractError("Dev-50 projection columns differ from the registered schema")
    dev = table.to_pandas()
    if dev[["id", "prompt_id", "text", "model", "r06_dev_fold"]].isna().any().any():
        raise DataContractError("Dev-50 projection contains null identity, text, label, or fold fields")
    for column in ("id", "prompt_id", "text", "model"):
        dev[column] = dev[column].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype(int)
    assignments = pd.read_csv(
        split_path,
        usecols=lambda column: column in {"id", "prompt_id", "partition", "fold", "r06_dev_fold"},
    )
    _assert_dev_split_join(dev, assignments)
    if (
        dev["id"].duplicated().any()
        or dev["text"].str.len().eq(0).any()
        or dev["prompt_id"].nunique() != 50
        or set(dev["r06_dev_fold"]) != set(range(5))
        or set(dev["model"]) != set(CANONICAL_LABELS)
        or dev.groupby("r06_dev_fold").size().reindex(range(5)).tolist() != [180] * 5
        or dev.groupby("r06_dev_fold")["prompt_id"].nunique().reindex(range(5)).tolist() != [10] * 5
        or dev["model"].value_counts().reindex(CANONICAL_LABELS, fill_value=0).tolist() != [50] * 18
    ):
        raise DataContractError("Dev-50 IDs, prompts, labels, or frozen fold mapping failed")
    prompt_contract = dev.assign(_prompt=dev["prompt_id"], _label=dev["model"]).groupby("_prompt").agg(
        rows=("_label", "size"), labels=("_label", "nunique"), folds=("r06_dev_fold", "nunique")
    )
    if len(prompt_contract) != 50 or not (prompt_contract["rows"] == 18).all() or not (prompt_contract["labels"] == 18).all() or not (prompt_contract["folds"] == 1).all():
        raise DataContractError("every Dev-50 prompt must contain one row per canonical label in exactly one fold")

    admission_path = _assert_strict_file_path(root, APPROVED_DATA_UPLOADS[3], label="approved admission manifest")
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    if (
        admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 admission manifest does not authorize local research training")
    expected = {
        "P1": (APPROVED_DATA_UPLOADS[1], 2466),
        "P2": (APPROVED_DATA_UPLOADS[2], 767),
    }
    artifacts = admission.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 2:
        raise DataContractError("admission manifest must contain exactly P1 and P2")
    by_name = {str(item.get("name")): item for item in artifacts if isinstance(item, dict)}
    if set(by_name) != set(expected):
        raise DataContractError("admission manifest has missing or unknown source entries")
    external_frames = []
    input_digests = {
        "dev_projection_sha256": _sha256_file(projection_path),
        "split_sha256": split_sha,
        "code_sha256": _sha256_file(Path(__file__).resolve()),
    }
    for source, (relative, expected_rows) in expected.items():
        entry = by_name[source]
        source_path = _assert_strict_file_path(root, relative, label=f"approved {source} pool")
        digest = _sha256_file(source_path)
        if entry.get("path") != relative or entry.get("admitted_rows") != expected_rows or entry.get("sha256") != digest:
            raise DataContractError(f"admitted {source} file identity, rows, or digest differs")
        table = pq.read_table(source_path, columns=["id", "text", "model", "r03_linked_component_match"])
        if table.num_rows != expected_rows:
            raise DataContractError(f"admitted {source} source row count differs")
        frame = table.to_pandas()
        if frame[["id", "text", "model"]].isna().any().any():
            raise DataContractError(f"admitted {source} contains null IDs, text, or labels")
        linked = frame["r03_linked_component_match"].fillna(False).astype(bool)
        frame = frame.loc[~linked].copy()
        frame["id"] = frame["id"].astype(str)
        frame["text"] = frame["text"].astype(str)
        frame["model"] = frame["model"].astype(str)
        frame["is_external"] = True
        frame["source"] = source
        external_frames.append(frame[["id", "text", "model", "is_external", "source"]])
        input_digests[f"{source.lower()}_sha256"] = digest
    external = pd.concat(external_frames, ignore_index=True)
    if len(external) != 3233 or external["id"].duplicated().any():
        raise DataContractError("admitted external rows must be exactly 3,233 unique records after exclusions")
    if set(external["model"]).difference(CANONICAL_LABELS) or set(external["id"]) & set(dev["id"]):
        raise DataContractError("external labels or IDs overlap the official Dev-50 projection")
    if external["text"].str.len().eq(0).any():
        raise DataContractError("admitted external text contains empty rows")
    input_digests["admission_manifest_sha256"] = _sha256_file(admission_path)
    return root, dev.reset_index(drop=True), external.reset_index(drop=True), input_digests


def _assert_no_cross_boundary_text(training: Any, validation: Any) -> None:
    training_text = set(training["text"].astype(str))
    validation_text = set(validation["text"].astype(str))
    overlap = training_text & validation_text
    if overlap:
        raise DataContractError("duplicate text crosses an outer-fold assessment boundary")


def _hash_ids(values: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        payload = str(value).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _validate_safetensors_file_keys(path: Path) -> list[str]:
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return list(handle.keys())
    except Exception as exc:
        raise DataContractError(f"safetensors file cannot be opened: {path}") from exc


def _validate_existing_safetensors(local_dir: Path) -> list[str]:
    """Open every safetensors file in a snapshot and require non-empty keys."""
    existing_st = sorted(p for p in local_dir.rglob("*.safetensors") if p.is_file())
    if not existing_st:
        raise DataContractError(f"HF snapshot has no safetensors files: {local_dir}")
    validated: list[str] = []
    for st_path in existing_st:
        keys = _validate_safetensors_file_keys(st_path)
        if len(keys) == 0:
            raise DataContractError(f"safetensors file is empty: {st_path}")
        validated.append(st_path.relative_to(local_dir).as_posix())
    return validated


def _ensure_safetensors_weights(local_dir: Path) -> dict[str, Any]:
    """Convert a single HF PyTorch state dict without replacing source files."""

    existing_st = sorted(p for p in local_dir.rglob("*.safetensors") if p.is_file())
    if existing_st:
        return {
            "converted_from_pytorch_bin": False,
            "validated_safetensors_files": _validate_existing_safetensors(local_dir),
        }

    bin_path = local_dir / "pytorch_model.bin"
    if not bin_path.is_file():
        raise DataContractError("HF snapshot lacks safetensors weights and pytorch_model.bin")

    raw = torch.load(bin_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping) or len(raw) == 0:
        raise DataContractError("pytorch_model.bin must contain a non-empty state-dict mapping")
    if not isinstance(raw, dict):
        raw = dict(raw)

    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[tuple[int, int, int]] = set()
    seen_storage_ptrs: set[int] = set()
    keys = list(raw.keys())
    for key in keys:
        tensor = raw.pop(key)
        if not isinstance(key, str):
            raise DataContractError("pytorch_model.bin state-dict keys must be strings")
        if not isinstance(tensor, torch.Tensor):
            raise DataContractError(f"pytorch_model.bin value for {key!r} is not a tensor")

        storage = tensor.untyped_storage()
        storage_ptr = int(storage.data_ptr())
        storage_identity = (storage_ptr, int(tensor.storage_offset()), int(storage.nbytes()))
        converted = tensor.detach().cpu().contiguous()
        if storage_identity in seen_ptrs or storage_ptr in seen_storage_ptrs:
            converted = converted.clone()
        seen_ptrs.add(storage_identity)
        seen_storage_ptrs.add(storage_ptr)
        tensors[key] = converted

    del raw

    from safetensors.torch import save_file

    target_path = local_dir / "model.safetensors"
    if not target_path.exists():
        tmp_path = local_dir / f".model.safetensors.tmp.{uuid.uuid4().hex[:8]}"
        try:
            save_file(tensors, str(tmp_path))
            if set(_validate_safetensors_file_keys(tmp_path)) != set(tensors):
                raise DataContractError("staged safetensors key set differs from pytorch_model.bin")
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    if set(_validate_safetensors_file_keys(target_path)) != set(tensors):
        raise DataContractError("converted safetensors key set differs from pytorch_model.bin")

    return {
        "converted_from_pytorch_bin": True,
        "source_pytorch_bin_sha256": _sha256_file(bin_path),
        "safetensors_file": "model.safetensors",
        "tensor_count": len(tensors),
    }


def _model_file_entries(directory: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise DataContractError("HF snapshot may not contain symlinked files")
        if path.is_file():
            entries.append({"path": path.relative_to(directory).as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    if not entries or not any(Path(item["path"]).suffix == ".safetensors" for item in entries):
        raise DataContractError("HF snapshot lacks safetensors weights or files")
    return entries


def _verify_model_manifest(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    repo_id = str(model_manifest.get("repo_id", ""))
    revision = str(model_manifest.get("resolved_commit_sha", ""))
    local_dir = Path(str(model_manifest.get("local_dir", "")))
    records = model_manifest.get("files")
    for key, expected in _scope_metadata().items():
        if model_manifest.get(key) != expected:
            raise DataContractError(f"cached HF snapshot scope mismatch: {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not local_dir.is_dir() or not isinstance(records, list) or not records:
        raise DataContractError("cached HF snapshot manifest lacks immutable revision or file inventory")
    _validate_existing_safetensors(local_dir)
    actual = _model_file_entries(local_dir)
    expected_map = {str(item.get("path")): item for item in records if isinstance(item, dict)}
    actual_map = {item["path"]: item for item in actual}
    if set(actual_map) != set(expected_map):
        raise DataContractError("HF snapshot file inventory differs from its SHA manifest")
    for relative, item in expected_map.items():
        if actual_map[relative]["sha256"] != item.get("sha256") or actual_map[relative]["size_bytes"] != item.get("size_bytes"):
            raise DataContractError(f"HF snapshot digest mismatch: {relative}")
    declared_manifest_sha = model_manifest.get("files_manifest_sha256")
    actual_manifest_sha = _sha256_bytes(_canonical_json_bytes(actual))
    if declared_manifest_sha and declared_manifest_sha != actual_manifest_sha:
        raise DataContractError("HF snapshot file-manifest digest is inconsistent")
    return {
        "repo_id": repo_id,
        "resolved_commit_sha": revision,
        "local_dir": local_dir.as_posix(),
        "files": actual,
        "files_manifest_sha256": actual_manifest_sha,
        "_verified": True,
        **_scope_metadata(),
    }


def _model_descriptor(verified: Mapping[str, Any]) -> dict[str, Any]:
    """Return the small revision record sent through the local Modal controller."""
    return {
        "repo_id": str(verified["repo_id"]),
        "resolved_commit_sha": str(verified["resolved_commit_sha"]),
        "local_dir": str(verified["local_dir"]),
        "files_manifest_sha256": str(verified["files_manifest_sha256"]),
        "file_count": len(verified["files"]),
        "snapshot_bytes": sum(int(item["size_bytes"]) for item in verified["files"]),
        **_scope_metadata(),
    }


def _load_cached_model_manifest(variant: str, revision: str) -> dict[str, Any]:
    """Read and SHA-verify one snapshot manifest directly from the Modal Volume."""
    if variant not in VARIANTS or not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        raise DataContractError("cached snapshot request lacks a registered variant or immutable revision")
    key = str(VARIANTS[variant]["key"])
    manifest_path = Path("/vol/models/r06a_e7") / key / f"{revision}-manifest.json"
    if not manifest_path.is_file():
        raise DataContractError(f"GPU Volume lacks the CPU-cached HF manifest for {variant}")
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    if record.get("variant") != variant or record.get("resolved_commit_sha") != revision:
        raise DataContractError("GPU Volume HF manifest identity or revision differs")
    return _verify_model_manifest(record)


def _cpu_import_smoke_check() -> dict[str, Any]:
    """Import every scoring/model dependency in the cheap CPU cache container."""
    import torch as torch_runtime
    import transformers
    import safetensors
    import sklearn
    import sentencepiece
    from whatsllm.metrics import CANONICAL_LABELS as metric_labels
    from whatsllm.metrics import evaluate_predictions

    if len(metric_labels) != 18 or not callable(evaluate_predictions):
        raise DataContractError("CPU scoring import smoke check found an invalid metrics contract")
    if torch_runtime.cuda.is_available():
        raise DataContractError("CPU import smoke check unexpectedly acquired a CUDA device")
    return {
        "status": "PASS",
        "imports": ["torch", "transformers", "safetensors", "whatsllm.metrics.evaluate_predictions", "whatsllm.metrics.CANONICAL_LABELS", "sklearn", "sentencepiece"],
        "torch": str(torch_runtime.__version__),
        "transformers": str(transformers.__version__),
        "safetensors": str(getattr(safetensors, "__version__", "installed")),
        "sklearn": str(sklearn.__version__),
        "sentencepiece": str(getattr(sentencepiece, "__version__", "installed")),
    }


def _cache_e7_models_remote() -> dict[str, Any]:
    """Resolve/download all three pinned HF snapshots inside a Modal CPU job."""
    started = time.perf_counter()
    if torch.cuda.is_available():
        raise DataContractError("HF snapshot cache function must run on CPU")
    import_smoke = _cpu_import_smoke_check()
    from huggingface_hub import HfApi, snapshot_download

    cache_root = Path("/vol/models/r06a_e7")
    cache_root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    models: dict[str, Any] = {}
    for variant, config in VARIANTS.items():
        key = str(config["key"])
        model_root = cache_root / key
        model_root.mkdir(parents=True, exist_ok=True)
        existing = sorted(model_root.glob("*-manifest.json"))
        verified_existing = None
        for manifest_path in existing:
            try:
                record = json.loads(manifest_path.read_text(encoding="utf-8"))
                verified_existing = _verify_model_manifest(record)
                if (
                    record.get("repo_id") != config["repo_id"]
                    or (config.get("pinned_revision") and record.get("resolved_commit_sha") != config["pinned_revision"])
                ):
                    verified_existing = None
            except (OSError, json.JSONDecodeError, DataContractError):
                verified_existing = None
            if verified_existing is not None:
                break
        if verified_existing is not None:
            models[variant] = _model_descriptor(verified_existing)
            continue

        requested = config.get("pinned_revision") or "main"
        info = api.model_info(str(config["repo_id"]), revision=str(requested))
        resolved = str(info.sha)
        if not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise DataContractError(f"HF returned a non-immutable commit for {variant}")
        if config.get("pinned_revision") and resolved != config["pinned_revision"]:
            raise DataContractError(f"HF commit differs from the recorded E1 pin for {variant}")
        local_dir = model_root / resolved
        local_dir.mkdir(parents=True, exist_ok=True)
        has_safetensors = any(path.is_file() for path in local_dir.rglob("*.safetensors"))
        has_pytorch_model = (local_dir / "pytorch_model.bin").is_file()
        has_config = (local_dir / "config.json").is_file()
        tokenizer_files = ("tokenizer.json", "vocab.txt", "spm.model", "sentencepiece.bpe.model")
        has_tokenizer = any((local_dir / name).is_file() for name in tokenizer_files)
        if (not has_safetensors and not has_pytorch_model) or not has_config or not has_tokenizer:
            ignore_patterns = [
                "onnx/*", "imgs/*", "*.onnx*", "tf_model.h5", "flax_model.msgpack",
                "rust_model.ot", "colbert_linear.pt", "sparse_linear.pt",
            ]
            if has_pytorch_model:
                ignore_patterns.append("pytorch_model.bin")
            snapshot_download(
                repo_id=str(config["repo_id"]),
                revision=resolved,
                local_dir=str(local_dir),
                local_files_only=False,
                ignore_patterns=ignore_patterns,
            )
        conversion_meta = _ensure_safetensors_weights(local_dir)
        files = _model_file_entries(local_dir)
        record = {
            "format": "r06a_e7_hf_snapshot_manifest_v1",
            "variant": variant,
            "repo_id": str(config["repo_id"]),
            "requested_revision": str(requested),
            "resolved_commit_sha": resolved,
            "local_dir": local_dir.as_posix(),
            "files": files,
            "files_manifest_sha256": _sha256_bytes(_canonical_json_bytes(files)),
            "weights_conversion": conversion_meta,
            **_scope_metadata(),
        }
        manifest_path = model_root / f"{resolved}-manifest.json"
        _write_new_file(manifest_path, json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
        models[variant] = _model_descriptor(_verify_model_manifest(record))
    volume = _modal_volume()
    volume.commit()
    return {
        "status": "VERIFIED_OR_DOWNLOADED",
        "models": models,
        "cpu_import_smoke": import_smoke,
        "wall_seconds": time.perf_counter() - started,
    }


def _modal_volume():
    if modal is None:
        raise RuntimeError("Modal SDK is unavailable")
    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _write_new_file(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise DataContractError(f"immutable output already exists: {path}") from exc


def _config_digest(variant: str, revision: str, input_digests: Mapping[str, str]) -> str:
    config = {
        "format": "r06a_wave2_e7_config_v1",
        "variant": variant,
        "repo_id": VARIANTS[variant]["repo_id"],
        "base_revision": revision,
        "variant_recipe": {key: value for key, value in VARIANTS[variant].items()},
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "input_digests": dict(sorted(input_digests.items())),
        "runtime_image_spec": RUNTIME_IMAGE_SPEC,
        "runtime_image_spec_sha256": _sha256_bytes(_canonical_json_bytes(RUNTIME_IMAGE_SPEC)),
        "sequence_length": {"max_length": MAX_LENGTH, "truncation_side": "right", "padding_side": "right", "padding": "dynamic"},
        "stage1": {"epochs": STAGE1_EPOCHS, "updates_per_epoch": STAGE1_UPDATES_PER_EPOCH, "peak_lr": VARIANTS[variant]["learning_rate"], "warmup_ratio": 0.10},
        "stage2": {"epochs": STAGE2_EPOCHS, "updates_per_epoch": STAGE2_UPDATES_PER_EPOCH, "peak_lr": 5e-6, "warmup_steps": STAGE2_WARMUP_STEPS},
        "batch": {"physical": VARIANTS[variant]["microbatch"], "gradient_accumulation": VARIANTS[variant]["grad_accum"], "effective": EFFECTIVE_BATCH_SIZE},
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay_all_parameters": 0.01, "max_grad_norm": 1.0},
        "precision": {"master": "float32", "autocast": "bfloat16", "loss": "float32", "saved_floating_weights": "bfloat16"},
        "rdrop": {"forward_passes": 2, "dropout_masks_per_forward": 4, "dropout_p": 0.15, "symmetric_kl_weight": 0.5},
        "l2_sp": {"coefficient": 0.01, "matrix_normalized_mean": True},
        "seed_rule": {"outer": "20261207 + k", "epoch": "stage_seed + zero_based_epoch", "stage2_offset": 1000},
    }
    return _sha256_bytes(_canonical_json_bytes(config))


def _tokenizer_files_manifest(model_manifest: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    records = model_manifest.get("files", [])
    selected = [
        dict(item)
        for item in records
        if any(token in str(item.get("path", "")).casefold() for token in ("tokenizer", "vocab", "sentencepiece", "spiece", "merges"))
    ]
    if not selected:
        raise DataContractError("HF snapshot file manifest does not identify tokenizer assets")
    selected = sorted(selected, key=lambda item: str(item["path"]))
    return selected, _sha256_bytes(_canonical_json_bytes(selected))


def _versioned_fold_config(
    *,
    variant: str,
    fold: int,
    revision: str,
    model_type: str,
    tokenizer_files: Sequence[Mapping[str, Any]],
    tokenizer_digest: str,
    input_digests: Mapping[str, str],
    stage1_fit_id_sha256: str,
    stage2_fit_id_sha256: str,
    prediction_id_sha256: str,
) -> dict[str, Any]:
    return {
        "format": "r06a_wave2_e7_config_v1",
        "experiment_id": variant,
        "outer_fold": int(fold),
        "outer_seed": GLOBAL_SEED + int(fold),
        "stage2_seed": GLOBAL_SEED + int(fold) + 1000,
        "model_type": model_type,
        "pretrained_repo": VARIANTS[variant]["repo_id"],
        "base_model_revision": revision,
        "classification_head": (
            {"representation": "first_token_hidden", "dropout_before_dense": 0.1, "dense": "hidden_to_hidden", "activation": "tanh", "dropout_before_logits": 0.1, "logits": 18, "new_linear_init": "N(0,0.02^2); bias=0"}
            if variant == "E7b"
            else {"representation": "native_sequence_classifier", "head_source": "E1 native sequence-classification settings"}
        ),
        "tokenizer_files": list(tokenizer_files),
        "tokenizer_files_sha256": tokenizer_digest,
        "sequence_length": {"max_length": MAX_LENGTH, "truncation_side": "right", "padding_side": "right", "dynamic_padding": True},
        "stage1": {"scope": "D2 official + admitted P1/P2", "epochs": STAGE1_EPOCHS, "updates_per_epoch": STAGE1_UPDATES_PER_EPOCH, "peak_lr": VARIANTS[variant]["learning_rate"], "llrd_decay": VARIANTS[variant]["llrd_decay"], "microbatch": VARIANTS[variant]["microbatch"], "gradient_accumulation": VARIANTS[variant]["grad_accum"]},
        "stage2": {"scope": "official outer-train only", "epochs": STAGE2_EPOCHS, "updates_per_epoch": STAGE2_UPDATES_PER_EPOCH, "peak_lr": 5e-6, "warmup_steps": STAGE2_WARMUP_STEPS, "rdrop_forwards": 2, "dropout_masks_per_forward": 4, "dropout_probability": 0.15, "symmetric_kl_weight": 0.5, "l2_sp_coefficient": 0.01},
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay_all_parameters": 0.01, "max_grad_norm": 1.0},
        "precision": {"master": "float32", "autocast": "bfloat16", "loss": "float32", "checkpoint_floating": "bfloat16", "checkpoint_integer": "unchanged"},
        "runtime": {"modal_version": EXPECTED_MODAL_VERSION, "image_spec": RUNTIME_IMAGE_SPEC, "image_spec_sha256": _sha256_bytes(_canonical_json_bytes(RUNTIME_IMAGE_SPEC)), "modal_image_id": os.environ.get("MODAL_IMAGE_ID")},
        "input_digests": dict(input_digests),
        "fit_id_sha256": {"stage1_d2": stage1_fit_id_sha256, "stage2_official_only": stage2_fit_id_sha256},
        "prediction_id_sha256": prediction_id_sha256,
        **_scope_metadata(),
    }


def _volume_e1_oof_path(experiment_id: str) -> Path:
    return Path("/vol/runs/NTL-R06A") / experiment_id / "oof.parquet"


def _load_verified_e1_oof(experiment_id: str, dev: Any):
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    path = _volume_e1_oof_path(experiment_id)
    if not path.is_file():
        raise DataContractError(f"verified E1 comparator OOF is absent from Volume: {experiment_id}")
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    expected_metadata = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key.encode("ascii"), b"").decode("utf-8") != expected:
            raise DataContractError(f"E1 comparator OOF metadata failed: {key}")
    frame = table.to_pandas()
    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    if not set(["id", "prompt_id", "r06_dev_fold", "model", "pred_model", *probability_columns]).issubset(frame.columns):
        raise DataContractError("E1 comparator OOF lacks the registered OOF columns")
    frame["id"] = frame["id"].astype(str)
    if frame["id"].duplicated().any() or len(frame) != 900:
        raise DataContractError("E1 comparator OOF IDs or row count are invalid")
    frame = frame.set_index("id").loc[dev["id"].astype(str)].reset_index()
    for column in ("prompt_id", "model", "r06_dev_fold"):
        left = frame[column].astype(str).tolist()
        right = dev[column].astype(str).tolist()
        if left != right:
            raise DataContractError(f"E1 comparator {column} identity differs from the frozen projection")
    probabilities = frame[probability_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise DataContractError("E1 comparator probabilities are invalid")
    return frame, probabilities, _sha256_file(path)


def _preflight_e7_volume_remote() -> dict[str, Any]:
    started = time.perf_counter()
    root, dev, _external, input_digests = _load_remote_inputs()
    _, _, e1a_digest = _load_verified_e1_oof(E1A_EXPERIMENT_ID, dev)
    _, _, e1c_digest = _load_verified_e1_oof(E1C_EXPERIMENT_ID, dev)
    return {
        "status": "READY",
        "root": root.as_posix(),
        "input_digests": input_digests,
        "e1a_oof_sha256": e1a_digest,
        "e1c_oof_sha256": e1c_digest,
        "wall_seconds": time.perf_counter() - started,
    }


def _torch_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


class BgeM3Classifier(nn.Module):
    """Registered E7b XLM-R first-token classification head."""

    def __init__(self, encoder: nn.Module, hidden_size: int, num_labels: int):
        super().__init__()
        self.encoder = encoder
        self.input_dropout = nn.Dropout(0.1)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.output_dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.reset_new_head()

    def reset_new_head(self) -> None:
        for module in (self.dense, self.classifier):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)

    def classifier_features(self, **inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(**inputs)
        hidden = outputs.last_hidden_state[:, 0, :]
        hidden = self.input_dropout(hidden)
        return torch.tanh(self.dense(hidden))

    def forward(self, **inputs: torch.Tensor):
        features = self.classifier_features(**inputs)
        logits = self.classifier(self.output_dropout(features))
        return type("ClassifierOutput", (), {"logits": logits})()


def _model_from_snapshot(variant: str, model_manifest: Mapping[str, Any], device: torch.device):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from whatsllm.schema import CANONICAL_LABELS

    checked = dict(model_manifest) if model_manifest.get("_verified") is True else _verify_model_manifest(model_manifest)
    local_dir = checked["local_dir"]
    config = VARIANTS[variant]
    tokenizer = AutoTokenizer.from_pretrained(
        local_dir,
        local_files_only=True,
        use_fast=bool(config["use_fast_tokenizer"]),
        trust_remote_code=False,
    )
    tokenizer.truncation_side = "right"
    tokenizer.padding_side = "right"
    if variant == "E7b":
        encoder = AutoModel.from_pretrained(
            local_dir,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            attn_implementation=str(config["attention_implementation"]),
        )
        hidden_size = int(encoder.config.hidden_size)
        model = BgeM3Classifier(encoder, hidden_size, len(CANONICAL_LABELS))
    else:
        id2label = {index: label for index, label in enumerate(CANONICAL_LABELS)}
        label2id = {label: index for index, label in enumerate(CANONICAL_LABELS)}
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir,
            local_files_only=True,
            trust_remote_code=False,
            num_labels=len(CANONICAL_LABELS),
            id2label=id2label,
            label2id=label2id,
            problem_type="single_label_classification",
            ignore_mismatched_sizes=True,
            use_safetensors=True,
            attn_implementation=str(config["attention_implementation"]),
        )
    model.to(device=device, dtype=torch.float32)
    return model, tokenizer


def _find_output_classifier(model: nn.Module, num_labels: int) -> tuple[str, nn.Module]:
    candidates = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear) and module.out_features == num_labels]
    if not candidates:
        raise DataContractError("native sequence classifier has no final 18-way affine layer")
    return candidates[-1]


def _is_dropout_module(module: nn.Module) -> bool:
    return isinstance(module, nn.Dropout) or (hasattr(module, "p") and "dropout" in module.__class__.__name__.casefold()) or (hasattr(module, "drop_prob") and "drop" in module.__class__.__name__.casefold())


def _capture_native_classifier_input(
    model: nn.Module,
    inputs: Mapping[str, torch.Tensor],
    *,
    discover: bool = False,
    target_dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, nn.Module]:
    """Capture the proven input to the last dropout feeding the 18-way layer."""
    from whatsllm.schema import CANONICAL_LABELS

    classifier_name, classifier = _find_output_classifier(model, len(CANONICAL_LABELS))
    candidate_inputs: list[tuple[nn.Module, torch.Tensor, Any]] = []
    classifier_inputs: list[torch.Tensor] = []
    handles = []
    if discover:
        for _name, module in model.named_modules():
            if _is_dropout_module(module):
                def pre_hook(_module, args, selected=module):
                    if args and isinstance(args[0], torch.Tensor):
                        candidate_inputs.append((selected, args[0], None))
                def out_hook(_module, _args, output, selected=module):
                    for index in range(len(candidate_inputs) - 1, -1, -1):
                        if candidate_inputs[index][0] is selected and candidate_inputs[index][2] is None:
                            candidate_inputs[index] = (selected, candidate_inputs[index][1], output)
                            break
                handles.append(module.register_forward_pre_hook(pre_hook))
                handles.append(module.register_forward_hook(out_hook))
    else:
        if target_dropout is None:
            raise DataContractError("native Stage-2 path lacks its proven final dropout")
        def target_pre_hook(_module, args):
            if args and isinstance(args[0], torch.Tensor):
                candidate_inputs.append((target_dropout, args[0], None))
        handles.append(target_dropout.register_forward_pre_hook(target_pre_hook))
    def classifier_pre_hook(_module, args):
        if args and isinstance(args[0], torch.Tensor):
            classifier_inputs.append(args[0])
    handles.append(classifier.register_forward_pre_hook(classifier_pre_hook))
    try:
        model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    if not candidate_inputs:
        raise DataContractError(f"native head {classifier_name} has no instrumentable final dropout")
    if discover:
        matches = []
        for module, module_input, module_output in candidate_inputs:
            if not isinstance(module_output, torch.Tensor):
                continue
            if classifier_inputs and (
                module_output is classifier_inputs[-1]
                or (module_output.shape == classifier_inputs[-1].shape and torch.equal(module_output.detach(), classifier_inputs[-1].detach()))
            ):
                matches.append((module, module_input))
        if not matches:
            raise DataContractError("cannot prove native final dropout directly feeds the final affine classifier")
        selected_dropout, features = matches[-1]
    else:
        selected_dropout, features, _ = candidate_inputs[-1]
    if features.ndim != 2 or features.shape[-1] != classifier.in_features:
        raise DataContractError("captured native classifier input has an unexpected shape")
    return features, selected_dropout


def _stage2_forward_logits(model: nn.Module, variant: str, inputs: Mapping[str, torch.Tensor], state: dict[str, Any]):
    from whatsllm.schema import CANONICAL_LABELS

    if variant == "E7b":
        features = model.classifier_features(**inputs)
        return multisample_dropout_logits(features, model.classifier, probability=0.15, samples=4)
    if state.get("final_dropout") is None:
        features, dropout = _capture_native_classifier_input(model, inputs, discover=True)
        state["final_dropout"] = dropout
    else:
        features, _ = _capture_native_classifier_input(
            model,
            inputs,
            discover=False,
            target_dropout=state["final_dropout"],
        )
    _classifier_name, classifier = _find_output_classifier(model, len(CANONICAL_LABELS))
    return multisample_dropout_logits(features, classifier, probability=0.15, samples=4)


def _batch_inputs(tokenizer: Any, texts: Sequence[str], device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    if "input_ids" not in encoded or encoded["input_ids"].ndim != 2:
        raise DataContractError("native tokenizer failed to return padded input_ids")
    return {key: value.to(device) for key, value in encoded.items() if isinstance(value, torch.Tensor)}


def _linear_lr_scale(update_index: int, total_updates: int, warmup_steps: int) -> float:
    if update_index < warmup_steps:
        return float(update_index + 1) / float(max(1, warmup_steps))
    return max(0.0, float(total_updates - update_index) / float(max(1, total_updates - warmup_steps)))


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, step_index: int, total_updates: int, warmup_steps: int) -> None:
    scale = _linear_lr_scale(step_index, total_updates, warmup_steps)
    for group in optimizer.param_groups:
        group["lr"] = float(group["initial_lr"]) * scale


def _check_inflight_deadline(
    deadline_monotonic: float | None,
    *,
    stage: str,
    update_index: int | None = None,
) -> None:
    if deadline_monotonic is None:
        return
    now = time.perf_counter()
    if now >= deadline_monotonic:
        evidence: dict[str, Any] = {
            "stage": stage,
            "elapsed_past_deadline_seconds": float(now - deadline_monotonic),
        }
        if update_index is not None:
            evidence["update_index"] = int(update_index)
        raise TimingGateStop(
            "In-flight E7 GPU training crossed remaining variant GPU allowance",
            evidence,
        )


def _accumulated_update(
    model: nn.Module,
    tokenizer: Any,
    batch: Any,
    *,
    weights: torch.Tensor,
    variant: str,
    stage: str,
    optimizer: torch.optim.Optimizer,
    update_index: int,
    total_updates: int,
    warmup_steps: int,
    device: torch.device,
    anchor: Mapping[str, torch.Tensor] | None = None,
    deadline_monotonic: float | None = None,
) -> float:
    from whatsllm.schema import CANONICAL_LABELS

    config = VARIANTS[variant]
    _set_optimizer_lr(optimizer, update_index, total_updates, warmup_steps)
    optimizer.zero_grad(set_to_none=True)
    ids = batch["id"].astype(str).tolist()
    texts = batch["text"].astype(str).tolist()
    targets = torch.as_tensor([CANONICAL_LABELS.index(value) for value in batch["model"].astype(str)], dtype=torch.long, device=device)
    sample_weights = weights.to(device=device, dtype=torch.float32)
    microbatch = int(config["microbatch"])
    if microbatch * int(config["grad_accum"]) != EFFECTIVE_BATCH_SIZE:
        raise DataContractError("variant physical batch times accumulation differs from effective batch 32")
    accumulated_rows = 0
    loss_sum_value = 0.0
    native_state = {"final_dropout": None}
    for start in range(0, len(ids), microbatch):
        _check_inflight_deadline(
            deadline_monotonic,
            stage=stage,
            update_index=update_index,
        )
        end = min(start + microbatch, len(ids))
        inputs = _batch_inputs(tokenizer, texts[start:end], device)
        _check_inflight_deadline(
            deadline_monotonic,
            stage=stage,
            update_index=update_index,
        )
        target = targets[start:end]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if stage == "stage2":
                logits_p = _stage2_forward_logits(model, variant, inputs, native_state)
                _check_inflight_deadline(
                    deadline_monotonic,
                    stage=stage,
                    update_index=update_index,
                )
                logits_q = _stage2_forward_logits(model, variant, inputs, native_state)
                row_loss = rdrop_multisample_row_loss(logits_p, logits_q, target, kl_weight=0.5)
            else:
                logits = model(**inputs).logits
                row_loss = F.cross_entropy(logits.float(), target, reduction="none")
        weighted_sum = torch.sum(row_loss.float() * sample_weights[start:end])
        _check_inflight_deadline(
            deadline_monotonic,
            stage=stage,
            update_index=update_index,
        )
        weighted_sum.backward()
        _check_inflight_deadline(
            deadline_monotonic,
            stage=stage,
            update_index=update_index,
        )
        loss_sum_value += float(weighted_sum.detach().cpu())
        accumulated_rows += end - start
    if accumulated_rows != len(ids) or accumulated_rows <= 0:
        raise DataContractError("optimizer update accumulated an invalid row count")
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(float(accumulated_rows))
    if stage == "stage2":
        if anchor is None:
            raise DataContractError("Stage 2 optimizer update lacks the fork anchor")
        penalty = l2sp_penalty(model, anchor, coefficient=0.01)
        penalty.backward()
        loss_sum_value += float(penalty.detach().cpu()) * accumulated_rows
    _check_inflight_deadline(
        deadline_monotonic,
        stage=stage,
        update_index=update_index,
    )
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    _check_inflight_deadline(
        deadline_monotonic,
        stage=stage,
        update_index=update_index,
    )
    optimizer.step()
    return loss_sum_value / float(accumulated_rows)


def _token_length_bins(tokenizer: Any, texts: Sequence[str]) -> np.ndarray:
    """Assign deterministic quartile bins under the registered 512-token policy."""
    encoded = tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
        add_special_tokens=True,
    )
    lengths = np.asarray([len(input_ids) for input_ids in encoded["input_ids"]], dtype=np.int64)
    if lengths.shape != (len(texts),) or np.any(lengths <= 0):
        raise DataContractError("tokenizer returned invalid length metadata for timing bins")
    order = np.argsort(lengths, kind="stable")
    bins = np.empty(len(texts), dtype=np.int8)
    for index, group in enumerate(np.array_split(order, 4)):
        bins[group] = index
    return bins


def _stratified_epoch_permutation(length_bins: Sequence[int], *, epoch_seed: int, preflight_updates: int) -> np.ndarray:
    """Seeded permutation with representative length-bin updates at its prefix."""
    bins = np.asarray(length_bins, dtype=np.int64)
    if bins.ndim != 1 or not len(bins) or set(bins.tolist()).difference(range(4)):
        raise DataContractError("epoch length bins must be a non-empty vector in 0..3")
    rng = np.random.default_rng(epoch_seed)
    queues = [rng.permutation(np.flatnonzero(bins == index)).tolist() for index in range(4)]
    prefix: list[int] = []
    order = [0, 1, 2, 3] if epoch_seed % 2 == 0 else [3, 2, 1, 0]
    for update in range(preflight_updates):
        bucket = order[update % len(order)]
        if len(queues[bucket]) < EFFECTIVE_BATCH_SIZE:
            bucket = max(range(4), key=lambda candidate: len(queues[candidate]))
        if len(queues[bucket]) < EFFECTIVE_BATCH_SIZE:
            raise DataContractError("length quartile is too small to stage a full timing update")
        prefix.extend(queues[bucket][:EFFECTIVE_BATCH_SIZE])
        del queues[bucket][:EFFECTIVE_BATCH_SIZE]
    tail = [index for queue in queues for index in queue]
    tail = rng.permutation(np.asarray(tail, dtype=np.int64)).tolist()
    permutation = np.asarray(prefix + tail, dtype=np.int64)
    if len(permutation) != len(bins) or len(np.unique(permutation)) != len(bins):
        raise DataContractError("stratified epoch order is not a full row permutation")
    return permutation


def _update_batches(frame: Any, *, epoch_seed: int, length_bins: Sequence[int]) -> list[np.ndarray]:
    rng = np.random.default_rng(epoch_seed)
    requested_probe_updates = 12 if len(frame) == 3953 else 7 if len(frame) == 720 else 0
    if requested_probe_updates:
        permutation = _stratified_epoch_permutation(length_bins, epoch_seed=epoch_seed, preflight_updates=requested_probe_updates)
    else:
        permutation = rng.permutation(len(frame))
    batches = [permutation[start : start + EFFECTIVE_BATCH_SIZE] for start in range(0, len(frame), EFFECTIVE_BATCH_SIZE)]
    if len(batches) not in (STAGE1_UPDATES_PER_EPOCH, STAGE2_UPDATES_PER_EPOCH):
        raise DataContractError(f"unexpected number of effective updates: {len(batches)}")
    return batches


def _train_stage1(
    model: nn.Module,
    tokenizer: Any,
    official: Any,
    external: Any,
    *,
    variant: str,
    seed: int,
    device: torch.device,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    import pandas as pd
    from whatsllm.schema import CANONICAL_LABELS

    official = official.copy()
    official["is_external"] = False
    official["source"] = "official"
    external = external.copy()
    external["is_external"] = True
    fit = pd.concat([official, external], ignore_index=True)
    if len(fit) != 3953 or fit["id"].duplicated().any():
        raise DataContractError("D2 Stage 1 must contain 720 official plus 3,233 external rows")
    weights_np = compute_d2_weights(fit["model"].tolist(), fit["is_external"].tolist(), canonical_labels=CANONICAL_LABELS)
    weights = torch.as_tensor(weights_np, dtype=torch.float32)
    length_bins = _token_length_bins(tokenizer, fit["text"].astype(str).tolist())
    optimizer = torch.optim.AdamW(
        build_llrd_parameter_groups(
            model,
            peak_lr=float(VARIANTS[variant]["learning_rate"]),
            decay=float(VARIANTS[variant]["llrd_decay"]),
            weight_decay=0.01,
        ),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    model.train()
    start = time.perf_counter()
    update_durations: list[float] = []
    losses: list[float] = []
    update_index = 0
    for epoch in range(STAGE1_EPOCHS):
        batches = _update_batches(fit, epoch_seed=seed + epoch, length_bins=length_bins)
        for indices in batches:
            _check_inflight_deadline(
                deadline_monotonic,
                stage="stage1",
                update_index=update_index,
            )
            update_started = time.perf_counter()
            batch = fit.iloc[indices].reset_index(drop=True)
            batch_weights = weights[torch.as_tensor(indices, dtype=torch.long)]
            loss = _accumulated_update(
                model, tokenizer, batch,
                weights=batch_weights,
                variant=variant,
                stage="stage1",
                optimizer=optimizer,
                update_index=update_index,
                total_updates=STAGE1_UPDATES,
                warmup_steps=math.ceil(0.10 * STAGE1_UPDATES),
                device=device,
                deadline_monotonic=deadline_monotonic,
            )
            _check_inflight_deadline(
                deadline_monotonic,
                stage="stage1",
                update_index=update_index,
            )
            update_durations.append(time.perf_counter() - update_started)
            losses.append(loss)
            update_index += 1
            if update_index == 12:
                elapsed = time.perf_counter() - start
                warmup_seconds = float(sum(update_durations[:4]))
                steady_mean = float(np.mean(update_durations[4:12]))
                projected = 5.0 * (
                    warmup_seconds + steady_mean * float(STAGE1_UPDATES - 4)
                ) * BILLING_RESERVE_MULTIPLIER
                peak_gib = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
                if peak_gib > MAX_RESERVED_GPU_GIB or projected > MAX_VARIANT_GPU_SECONDS:
                    raise TimingGateStop("Stage-1 twelve-update preflight exceeded an E7 timing/memory stop", {
                        "stage1_sample_updates": 12,
                        "warmup_updates": 4,
                        "steady_sample_updates": 8,
                        "warmup_seconds": warmup_seconds,
                        "steady_mean_update_seconds": steady_mean,
                        "sample_mean_update_seconds": steady_mean,
                        "projected_stage1_five_fold_seconds_with_reserve": projected,
                        "peak_reserved_gib": float(peak_gib),
                        "elapsed_probe_seconds": elapsed,
                    })
    return {
        "updates": update_index,
        "mean_loss": float(np.mean(losses)),
        "preflight_sample_mean_update_seconds": float(np.mean(update_durations[4:12])),
        "preflight_length_bins": [int(length_bins[int(indexes[0])]) for indexes in _update_batches(fit, epoch_seed=seed, length_bins=length_bins)[:12]],
        "update_seconds": update_durations,
        "wall_seconds": float(time.perf_counter() - start),
        "d2_weights_sha256": _sha256_bytes(np.asarray(weights_np, dtype="<f8").tobytes()),
        "fit_id_sha256": _hash_ids(fit["id"].tolist()),
    }


def _train_stage2(
    model: nn.Module,
    tokenizer: Any,
    official: Any,
    *,
    variant: str,
    seed: int,
    device: torch.device,
    anchor: Mapping[str, torch.Tensor],
    stage1_wall_seconds: float,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    import pandas as pd

    if "is_external" in official and official["is_external"].astype(bool).any():
        raise DataContractError("Stage 2 input contains external rows")
    official = official.copy()
    official["is_external"] = False
    if len(official) != 720 or official["id"].duplicated().any():
        raise DataContractError("Stage 2 must use exactly the 720 official outer-train rows")
    _torch_rng(seed)
    optimizer = torch.optim.AdamW(
        build_llrd_parameter_groups(
            model,
            peak_lr=5e-6,
            decay=float(VARIANTS[variant]["llrd_decay"]),
            weight_decay=0.01,
        ),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    weights = torch.ones(len(official), dtype=torch.float32)
    length_bins = _token_length_bins(tokenizer, official["text"].astype(str).tolist())
    model.train()
    start = time.perf_counter()
    update_durations: list[float] = []
    losses: list[float] = []
    update_index = 0
    for epoch in range(STAGE2_EPOCHS):
        batches = _update_batches(official, epoch_seed=seed + epoch, length_bins=length_bins)
        for indices in batches:
            _check_inflight_deadline(
                deadline_monotonic,
                stage="stage2",
                update_index=update_index,
            )
            update_started = time.perf_counter()
            batch = official.iloc[indices].reset_index(drop=True)
            loss = _accumulated_update(
                model, tokenizer, batch,
                weights=weights[torch.as_tensor(indices, dtype=torch.long)],
                variant=variant,
                stage="stage2",
                optimizer=optimizer,
                update_index=update_index,
                total_updates=STAGE2_UPDATES,
                warmup_steps=STAGE2_WARMUP_STEPS,
                device=device,
                anchor=anchor,
                deadline_monotonic=deadline_monotonic,
            )
            _check_inflight_deadline(
                deadline_monotonic,
                stage="stage2",
                update_index=update_index,
            )
            update_durations.append(time.perf_counter() - update_started)
            losses.append(loss)
            update_index += 1
            if update_index == 7:
                warmup_seconds = float(update_durations[0])
                steady_mean = float(np.mean(update_durations[1:7]))
                fixed_load_and_commit = 2.0 * float(stage1_wall_seconds) / STAGE1_UPDATES
                projection = 5.0 * (
                    float(stage1_wall_seconds)
                    + warmup_seconds
                    + steady_mean * float(STAGE2_UPDATES - 1)
                    + fixed_load_and_commit
                ) * BILLING_RESERVE_MULTIPLIER
                peak_gib = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
                if peak_gib > MAX_RESERVED_GPU_GIB or projection > MAX_VARIANT_GPU_SECONDS:
                    raise TimingGateStop("Stage-2 seven-update preflight exceeded an E7 timing/memory stop", {
                        "stage2_sample_updates": 7,
                        "warmup_updates": 1,
                        "steady_sample_updates": 6,
                        "warmup_seconds": warmup_seconds,
                        "steady_mean_update_seconds": steady_mean,
                        "sample_mean_update_seconds": steady_mean,
                        "projected_five_fold_seconds_with_reserve": projection,
                        "peak_reserved_gib": float(peak_gib),
                    })
    return {
        "updates": update_index,
        "mean_loss": float(np.mean(losses)),
        "preflight_sample_mean_update_seconds": float(np.mean(update_durations[1:7])),
        "preflight_length_bins": [int(length_bins[int(indexes[0])]) for indexes in _update_batches(official, epoch_seed=seed, length_bins=length_bins)[:7]],
        "update_seconds": update_durations,
        "wall_seconds": float(time.perf_counter() - start),
        "fit_id_sha256": _hash_ids(official["id"].tolist()),
    }


class TimingGateStop(RuntimeError):
    """Raised when the registered E7 preflight stop threshold is crossed."""

    def __init__(self, message: str, evidence: Mapping[str, Any]):
        super().__init__(message)
        self.evidence = dict(evidence)


def _copy_immutable_checkpoint(
    source: Path,
    dest: Path,
    *,
    trusted_mount_roots: Sequence[Path] = (Path("/vol"),),
) -> None:
    """Copy a regular checkpoint without following links or replacing a path."""
    source = Path(source)
    dest = Path(dest)

    def reject_symlink_components(path: Path, *, label: str) -> None:
        absolute = Path(os.path.abspath(path))
        matching_roots = [
            Path(os.path.abspath(root))
            for root in trusted_mount_roots
            if (
                absolute == Path(os.path.abspath(root))
                or Path(os.path.abspath(root)) in absolute.parents
            )
        ]
        if matching_roots:
            abs_root = max(matching_roots, key=lambda root: len(root.parts))
            current = abs_root
            components = absolute.relative_to(abs_root).parts
        else:
            current = Path(absolute.anchor)
            components = absolute.parts[1:]
        for component in components:
            current = current / component
            try:
                component_stat = current.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise DataContractError(f"cannot inspect {label} path component: {current}") from exc
            if stat.S_ISLNK(component_stat.st_mode):
                raise DataContractError(f"checkpoint {label} path contains a symlink: {current}")

    try:
        source_stat = source.lstat()
    except OSError as exc:
        raise DataContractError(f"checkpoint copy source is not a regular file: {source}") from exc
    if stat.S_ISLNK(source_stat.st_mode) or not stat.S_ISREG(source_stat.st_mode):
        raise DataContractError(f"checkpoint copy source is not a regular file: {source}")
    reject_symlink_components(source.parent, label="source")

    try:
        dest.lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise DataContractError(f"cannot inspect checkpoint destination: {dest}") from exc
    else:
        raise DataContractError(f"immutable checkpoint already exists: {dest}")

    reject_symlink_components(dest.parent, label="destination")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DataContractError(f"cannot create checkpoint destination directory: {dest.parent}") from exc
    reject_symlink_components(dest.parent, label="destination")

    source_fd: int | None = None
    dest_fd: int | None = None
    try:
        source_fd = os.open(str(source), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        opened_source_stat = os.fstat(source_fd)
        if (
            not stat.S_ISREG(opened_source_stat.st_mode)
            or opened_source_stat.st_dev != source_stat.st_dev
            or opened_source_stat.st_ino != source_stat.st_ino
        ):
            raise DataContractError(f"checkpoint copy source changed or is not regular: {source}")

        dest_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
        )
        dest_fd = os.open(str(dest), dest_flags, 0o644)
        with os.fdopen(source_fd, "rb") as source_handle:
            source_fd = None
            with os.fdopen(dest_fd, "wb") as dest_handle:
                dest_fd = None
                shutil.copyfileobj(source_handle, dest_handle)
                dest_handle.flush()
                os.fsync(dest_handle.fileno())
    except DataContractError:
        raise
    except OSError as exc:
        raise DataContractError(f"checkpoint copy failed without replacing an existing path: {dest}") from exc
    finally:
        if source_fd is not None:
            os.close(source_fd)
        if dest_fd is not None:
            os.close(dest_fd)

    if _sha256_file(dest) != _sha256_file(source):
        raise DataContractError(f"checkpoint copy digest differs from source: {dest}")


def _verify_safetensors_match_state(path: Path, state: Mapping[str, torch.Tensor]) -> None:
    """Check copied checkpoint tensors against the expected state one at a time."""
    from safetensors import safe_open

    expected = normalize_checkpoint_state(state)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(expected):
                raise DataContractError("copied safetensors keys differ from the expected checkpoint state")
            for name, expected_tensor in expected.items():
                copied_tensor = handle.get_tensor(name)
                if (
                    copied_tensor.dtype != expected_tensor.dtype
                    or copied_tensor.shape != expected_tensor.shape
                    or not torch.equal(copied_tensor, expected_tensor)
                ):
                    raise DataContractError(f"copied safetensors tensor differs from expected state: {name}")
    except DataContractError:
        raise
    except Exception as exc:
        raise DataContractError(f"copied safetensors checkpoint could not be verified: {path}") from exc


def _serialize_safetensors(path: Path, state: Mapping[str, torch.Tensor], metadata: Mapping[str, str]) -> None:
    from safetensors.torch import save_file

    normalized = normalize_checkpoint_state(state)
    tensor_metadata = {str(key): str(value) for key, value in metadata.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise DataContractError(f"immutable checkpoint already exists: {path}")
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    save_file(normalized, str(temp_path), metadata=tensor_metadata)
    with temp_path.open("rb+") as handle:
        os.fsync(handle.fileno())
    temp_path.rename(path)


def _load_safetensors_into_model(path: Path, model: nn.Module) -> str:
    from safetensors.torch import load_file

    state = load_file(str(path), device="cpu")
    validate_checkpoint_dtypes(state, reference_dtypes={name: value.dtype for name, value in model.state_dict().items()})
    expected = model.state_dict()
    if set(state) != set(expected):
        raise DataContractError("safetensors checkpoint keys differ from model state")
    restored = {}
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape:
            raise DataContractError(f"safetensors checkpoint shape mismatch: {name}")
        restored[name] = tensor.float() if tensor.is_floating_point() else tensor
    model.load_state_dict(restored, strict=True)
    return _sha256_file(path)


def _predict_probabilities(model: nn.Module, tokenizer: Any, texts: Sequence[str], device: torch.device, *, batch_size: int = 16) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            inputs = _batch_inputs(tokenizer, batch_texts, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**inputs).logits.float()
            outputs.append(torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64))
    result = np.concatenate(outputs, axis=0) if outputs else np.empty((0, 18), dtype=np.float64)
    if result.shape != (len(texts), 18) or not np.isfinite(result).all():
        raise DataContractError("reloaded encoder emitted malformed probabilities")
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-5, rtol=0):
        raise DataContractError("reloaded encoder probabilities do not sum to one")
    return result


def _load_fold_checkpoint_model(variant: str, model_manifest: Mapping[str, Any], checkpoint_path: Path, device: torch.device):
    model, tokenizer = _model_from_snapshot(variant, model_manifest, device)
    _load_safetensors_into_model(checkpoint_path, model)
    return model, tokenizer


def _build_fold_oof(dev_fold: Any, probability_a: np.ndarray, probability_b: np.ndarray):
    import pandas as pd
    from whatsllm.schema import CANONICAL_LABELS

    if len(dev_fold) != 180 or dev_fold["id"].astype(str).duplicated().any():
        raise DataContractError("fold OOF must contain exactly 180 unique validation IDs")
    if probability_a.shape != (180, 18) or probability_b.shape != (180, 18):
        raise DataContractError("arm A/B probability shapes must be 180 by 18")
    frame = dev_fold[["id", "prompt_id", "r06_dev_fold", "model"]].copy().reset_index(drop=True)
    frame["id"] = frame["id"].astype(str)
    frame["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[probability_b.argmax(axis=1)]
    frame["arm_a_pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[probability_a.argmax(axis=1)]
    for index, label in enumerate(CANONICAL_LABELS):
        frame[f"prob_{label}"] = probability_b[:, index]
        frame[f"arm_a_prob_{label}"] = probability_a[:, index]
    return frame


def _parquet_bytes(frame: Any, *, experiment_id: str, metadata_extra: Mapping[str, str] | None = None) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({key.encode("ascii"): value.encode("utf-8") for key, value in _scope_metadata().items()})
    metadata[b"experiment_id"] = experiment_id.encode("utf-8")
    metadata[b"label_order"] = json.dumps(list(CANONICAL_LABELS), separators=(",", ":")).encode("ascii")
    for key, value in (metadata_extra or {}).items():
        metadata[str(key).encode("ascii")] = str(value).encode("utf-8")
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _validate_fold_manifest(directory: Path, *, variant: str, fold: int, attempt_id: str) -> dict[str, Any]:
    manifest_path = directory / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise DataContractError(f"fold {fold} lacks a committed immutable artifact manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("variant") != variant or manifest.get("fold") != int(fold) or manifest.get("attempt_id") != attempt_id:
        raise DataContractError("fold artifact manifest variant, fold, or attempt mismatch")
    for key, expected in _scope_metadata().items():
        if manifest.get(key) != expected:
            raise DataContractError(f"fold artifact manifest scope mismatch: {key}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise DataContractError("fold artifact manifest lacks a file inventory")
    for name, entry in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != int(entry.get("size_bytes", -1)) or _sha256_file(path) != entry.get("sha256"):
            raise DataContractError(f"fold artifact digest mismatch: {name}")
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise DataContractError("fold artifact lacks its versioned config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("format") != "r06a_wave2_e7_config_v1"
        or config.get("experiment_id") != variant
        or config.get("outer_fold") != int(fold)
        or config.get("base_model_revision") != manifest.get("base_model_revision")
        or config.get("input_digests") != manifest.get("input_digests")
        or config.get("input_digests", {}).get("code_sha256") != manifest.get("code_sha256")
    ):
        raise DataContractError("fold config, code digest, or manifest provenance mismatch")
    return manifest


def _write_fold_artifacts(
    *,
    directory: Path,
    variant: str,
    fold: int,
    attempt_id: str,
    config_digest: str,
    base_revision: str,
    seed: int,
    input_digests: Mapping[str, str],
    fork_sha256: str,
    config: Mapping[str, Any],
    prediction_bytes: bytes,
    report: Mapping[str, Any],
    fork_state: Mapping[str, torch.Tensor],
    refined_state: Mapping[str, torch.Tensor],
    fork_checkpoint_path: Path | None = None,
    refined_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    fork_path = directory / "arm_a_fork.safetensors"
    refined_path = directory / "arm_b_refined.safetensors"
    checkpoint_metadata = {
        "variant": variant,
        "fold": str(fold),
        "base_model_revision": base_revision,
        "config_digest": config_digest,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }
    if fork_checkpoint_path is None:
        _serialize_safetensors(fork_path, fork_state, checkpoint_metadata | {"arm": "A_fork"})
    else:
        _copy_immutable_checkpoint(fork_checkpoint_path, fork_path)
        _verify_safetensors_match_state(fork_path, fork_state)
    if _sha256_file(fork_path) != fork_sha256:
        raise DataContractError("saved arm-A fork bytes differ from the shared A/B fork checkpoint")
    if refined_checkpoint_path is None:
        _serialize_safetensors(refined_path, refined_state, checkpoint_metadata | {"arm": "B_refined"})
    else:
        _copy_immutable_checkpoint(refined_checkpoint_path, refined_path)
        _verify_safetensors_match_state(refined_path, refined_state)
    _write_new_file(directory / "config.json", json.dumps(config, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
    _write_new_file(directory / "fold_oof.parquet", prediction_bytes)
    report_value = {
        **dict(report),
        "format": "r06a_wave2_e7_fold_report_v1",
        "variant": variant,
        "fold": int(fold),
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "base_model_revision": base_revision,
        "runtime_image_spec_sha256": config.get("runtime", {}).get("image_spec_sha256"),
        "code_sha256": config.get("input_digests", {}).get("code_sha256"),
        "seed": int(seed),
        "input_digests": dict(input_digests),
        "fork_state_sha256": fork_sha256,
        **_scope_metadata(),
    }
    _write_new_file(directory / "fold_report.json", json.dumps(report_value, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[path.name] = {"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    manifest = {
        "format": "r06a_wave2_e7_fold_artifact_manifest_v1",
        "experiment_id": variant,
        "variant": variant,
        "fold": int(fold),
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "base_model_revision": base_revision,
        "seed": int(seed),
        "label_order": list(__import__("whatsllm.schema", fromlist=["CANONICAL_LABELS"]).CANONICAL_LABELS),
        "input_digests": dict(input_digests),
        "files": files,
        **_scope_metadata(),
    }
    payload = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    _write_new_file(directory / "artifact_manifest.json", payload)
    return _validate_fold_manifest(directory, variant=variant, fold=fold, attempt_id=attempt_id)


def _outer_fold_remote(
    variant: str,
    fold: int,
    attempt_id: str,
    base_revision: str,
    remaining_variant_gpu_seconds: float,
) -> dict[str, Any]:
    import pandas as pd
    from whatsllm.schema import CANONICAL_LABELS

    wall_started = time.perf_counter()
    if not math.isfinite(float(remaining_variant_gpu_seconds)) or remaining_variant_gpu_seconds <= 0:
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "fold": int(fold),
            "attempt_id": attempt_id,
            "timing_stop": {"reason": "variant_gpu_budget_exhausted_before_fold"},
            "gpu_invocation_wall_seconds": time.perf_counter() - wall_started,
            **_scope_metadata(),
        }
    fold_deadline = wall_started + max(
        0.0,
        float(remaining_variant_gpu_seconds)
        - min(INFLIGHT_DEADLINE_MARGIN_SECONDS, 0.25 * float(remaining_variant_gpu_seconds)),
    )

    def timing_stop_result(evidence: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "fold": int(fold),
            "attempt_id": attempt_id,
            "timing_stop": dict(evidence),
            "gpu_invocation_wall_seconds": time.perf_counter() - wall_started,
            **_scope_metadata(),
        }

    def deadline_stop(stage: str) -> dict[str, Any] | None:
        try:
            _check_inflight_deadline(fold_deadline, stage=stage)
        except TimingGateStop as exc:
            return timing_stop_result(exc.evidence)
        return None

    root, dev, external, input_digests = _load_remote_inputs()
    if variant not in VARIANTS or int(fold) not in range(5):
        raise DataContractError("unknown E7 variant or outer fold")
    checked_model = _load_cached_model_manifest(variant, base_revision)
    base_revision = checked_model["resolved_commit_sha"]
    tokenizer_files, tokenizer_digest = _tokenizer_files_manifest(checked_model)
    config_digest = _config_digest(variant, base_revision, input_digests)
    attempt_root = Path("/vol/runs/NTL-R06A/W2") / config_digest / variant / f"attempt_{attempt_id}"
    fold_dir = attempt_root / f"outer_{int(fold)}"
    if fold_dir.exists():
        raise DataContractError("immutable E7 fold path already exists; use a fresh attempt ID")
    validation = dev.loc[dev["r06_dev_fold"].astype(int) == int(fold)].reset_index(drop=True)
    official = dev.loc[dev["r06_dev_fold"].astype(int) != int(fold)].reset_index(drop=True)
    if len(validation) != 180 or len(official) != 720 or official["prompt_id"].nunique() != 40:
        raise DataContractError("frozen outer fold must be 720 train rows, 180 validation rows, and 40 prompts")
    _assert_no_cross_boundary_text(official, validation)
    training_text = pd.concat([official[["text"]], external[["text"]]], ignore_index=True)
    _assert_no_cross_boundary_text(training_text, validation)
    validate_stage_fit_scope("stage1", official["id"].tolist() + external["id"].tolist(), allowed_official_ids=official["id"].tolist(), external_ids=external["id"].tolist())
    validate_stage_fit_scope("stage2", official["id"].tolist(), allowed_official_ids=official["id"].tolist(), external_ids=external["id"].tolist())

    stopped = deadline_stop("before_model_load")
    if stopped is not None:
        return stopped
    _torch_rng(GLOBAL_SEED + int(fold))
    if not torch.cuda.is_available():
        raise DataContractError("E7 training requires the Modal L40S CUDA container")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    model_load_started = time.perf_counter()
    model, tokenizer = _model_from_snapshot(variant, checked_model, device)
    model_load_seconds = time.perf_counter() - model_load_started
    try:
        stage1 = _train_stage1(
            model, tokenizer, official, external,
            variant=variant,
            seed=GLOBAL_SEED + int(fold),
            device=device,
            deadline_monotonic=fold_deadline,
        )
    except TimingGateStop as exc:
        return timing_stop_result(exc.evidence)

    stopped = deadline_stop("before_fork_checkpoint")
    if stopped is not None:
        return stopped
    fork_state = normalize_checkpoint_state(model.state_dict())
    fork_sha256 = tensor_state_sha256(fork_state)
    scratch = Path("/tmp") / f"r06a_e7_{variant}_{fold}_{uuid.uuid4().hex}.safetensors"
    checkpoint_metadata = {
        "variant": variant,
        "fold": str(fold),
        "base_model_revision": base_revision,
        "config_digest": config_digest,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }
    _serialize_safetensors(scratch, fork_state, checkpoint_metadata | {"arm": "A_fork"})
    fork_file_sha = _sha256_file(scratch)

    # Compare a rounded live arm-A state with a cold pinned-base reload. The
    # cold-loaded arm is then continued as arm B from the exact same fork file.
    canary_texts = validation["text"].astype(str).tolist()[:16]
    rounded_fork = {name: tensor.float() if tensor.is_floating_point() else tensor for name, tensor in fork_state.items()}
    model.load_state_dict(rounded_fork, strict=True)
    stopped = deadline_stop("before_arm_a_rounded_canary_prediction")
    if stopped is not None:
        return stopped
    a_canary_rounded = _predict_probabilities(model, tokenizer, canary_texts, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stopped = deadline_stop("before_fork_reload")
    if stopped is not None:
        return stopped
    reload_started = time.perf_counter()
    model, tokenizer = _load_fold_checkpoint_model(variant, checked_model, scratch, device)
    model_load_seconds += time.perf_counter() - reload_started
    stopped = deadline_stop("after_fork_reload")
    if stopped is not None:
        return stopped
    if _sha256_file(scratch) != fork_file_sha or tensor_state_sha256(normalize_checkpoint_state(model.state_dict())) != tensor_state_sha256(fork_state):
        raise DataContractError("A/B arms did not reload the common serialized bf16 fork")
    stopped = deadline_stop("before_arm_a_canary_reload_prediction")
    if stopped is not None:
        return stopped
    a_canary_reload = _predict_probabilities(model, tokenizer, canary_texts, device)
    parity_a = float(np.max(np.abs(a_canary_rounded - a_canary_reload))) if len(canary_texts) else 0.0
    if parity_a >= 2e-3 or int(np.sum(a_canary_rounded.argmax(1) != a_canary_reload.argmax(1))):
        raise DataContractError("arm-A bf16 cold common-fork reload parity failed")
    stopped = deadline_stop("before_probability_a")
    if stopped is not None:
        return stopped
    probability_a = _predict_probabilities(model, tokenizer, validation["text"].astype(str).tolist(), device)

    anchor = capture_l2sp_anchor(model)
    if any(value.requires_grad for value in anchor.values()):
        raise DataContractError("Stage-2 L2-SP anchor must be detached")
    _torch_rng(GLOBAL_SEED + int(fold) + 1000)
    stopped = deadline_stop("before_stage2")
    if stopped is not None:
        return stopped
    try:
        stage2 = _train_stage2(
            model, tokenizer, official,
            variant=variant,
            seed=GLOBAL_SEED + int(fold) + 1000,
            device=device,
            anchor=anchor,
            stage1_wall_seconds=float(stage1["wall_seconds"]),
            deadline_monotonic=fold_deadline,
        )
    except TimingGateStop as exc:
        return timing_stop_result(exc.evidence)

    # Serialize the refined arm, reload both arms, and run predictions only
    # from their serialized bf16 states.
    stopped = deadline_stop("before_temp_b_checkpoint")
    if stopped is not None:
        return stopped
    temp_b = Path("/tmp") / f"r06a_e7_{variant}_{fold}_{uuid.uuid4().hex}_b.safetensors"
    refined_state = normalize_checkpoint_state(model.state_dict())
    _serialize_safetensors(temp_b, refined_state, checkpoint_metadata | {"arm": "B_refined"})
    # Compare the rounded live state to a fresh model built from the pinned base
    # and the saved bf16 file; one model is resident at a time to protect VRAM.
    rounded_model_state = {
        name: value.float() if value.is_floating_point() else value
        for name, value in refined_state.items()
    }
    model.load_state_dict(rounded_model_state, strict=True)
    stopped = deadline_stop("before_arm_b_rounded_canary_prediction")
    if stopped is not None:
        return stopped
    b_canary_rounded = _predict_probabilities(model, tokenizer, canary_texts, device)
    del anchor
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stopped = deadline_stop("before_temp_b_reload")
    if stopped is not None:
        return stopped
    reload_started = time.perf_counter()
    model, tokenizer = _load_fold_checkpoint_model(variant, checked_model, temp_b, device)
    model_load_seconds += time.perf_counter() - reload_started
    stopped = deadline_stop("after_temp_b_reload")
    if stopped is not None:
        return stopped
    stopped = deadline_stop("before_arm_b_canary_reload_prediction")
    if stopped is not None:
        return stopped
    b_canary_reload = _predict_probabilities(model, tokenizer, canary_texts, device)
    parity_b = float(np.max(np.abs(b_canary_rounded - b_canary_reload))) if len(canary_texts) else 0.0
    argmax_changes = int(np.sum(a_canary_rounded.argmax(1) != a_canary_reload.argmax(1))) + int(np.sum(b_canary_rounded.argmax(1) != b_canary_reload.argmax(1)))
    if max(parity_a, parity_b) >= 2e-3 or argmax_changes:
        raise DataContractError("bf16 checkpoint reload parity failed on 16 canary texts")
    # A predictions were computed from the fork reload above. B predictions are
    # now generated only from the fresh pinned-base + refined-checkpoint reload.
    stopped = deadline_stop("before_probability_b")
    if stopped is not None:
        return stopped
    probability_b = _predict_probabilities(model, tokenizer, validation["text"].astype(str).tolist(), device)
    if variant == "E7a" and (len(probability_a) != 180 or len(probability_b) != 180):
        raise DataContractError("E7a A/B predictions do not cover all validation IDs")

    backbone_model = model.encoder if variant == "E7b" else model
    model_type = str(getattr(getattr(backbone_model, "config", None), "model_type", type(backbone_model).__name__))
    fold_config = _versioned_fold_config(
        variant=variant,
        fold=fold,
        revision=base_revision,
        model_type=model_type,
        tokenizer_files=tokenizer_files,
        tokenizer_digest=tokenizer_digest,
        input_digests=input_digests,
        stage1_fit_id_sha256=stage1["fit_id_sha256"],
        stage2_fit_id_sha256=stage2["fit_id_sha256"],
        prediction_id_sha256=_hash_ids(validation["id"].tolist()),
    )

    prediction_frame = _build_fold_oof(validation, probability_a, probability_b)
    oof_metadata = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "label_order": json.dumps(list(CANONICAL_LABELS), separators=(",", ":")),
    }
    prediction_bytes = _parquet_bytes(prediction_frame, experiment_id=variant, metadata_extra=oof_metadata)
    stopped = deadline_stop("before_fold_artifact_seal")
    if stopped is not None:
        return stopped
    peak_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    if peak_gib > MAX_RESERVED_GPU_GIB:
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "fold": int(fold),
            "attempt_id": attempt_id,
            "timing_stop": {"reason": "peak_reserved_gib", "peak_reserved_gib": peak_gib},
            "gpu_invocation_wall_seconds": time.perf_counter() - wall_started,
            **_scope_metadata(),
        }
    wall_seconds = time.perf_counter() - wall_started
    projected_five = wall_seconds * 5.0 + 2.0 * model_load_seconds + 2.0 * CHUNK_FLUSH_MARGIN_SECONDS
    projected_five *= 1.15
    if fold == 0 and projected_five > MAX_VARIANT_GPU_SECONDS:
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "fold": int(fold),
            "attempt_id": attempt_id,
            "timing_stop": {
                "reason": "projected_five_fold_seconds_with_reserve",
                "fold0_wall_seconds": wall_seconds,
                "model_load_seconds": model_load_seconds,
                "projected_five_fold_seconds_with_reserve": projected_five,
                "peak_reserved_gib": peak_gib,
            },
            "gpu_invocation_wall_seconds": time.perf_counter() - wall_started,
            **_scope_metadata(),
        }
    report = {
        "base_model_revision": base_revision,
        "base_model_files_manifest_sha256": _sha256_bytes(_canonical_json_bytes(checked_model["files"])),
        "tokenizer_files_sha256": tokenizer_digest,
        "model_type": model_type,
        "runtime_image_spec_sha256": _sha256_bytes(_canonical_json_bytes(RUNTIME_IMAGE_SPEC)),
        "model_load_seconds": model_load_seconds,
        "stage1": {key: value for key, value in stage1.items() if key != "update_seconds"},
        "stage2": {key: value for key, value in stage2.items() if key != "update_seconds"},
        "fold_wall_seconds": wall_seconds,
        "projected_five_fold_seconds_with_reserve": projected_five,
        "peak_reserved_gib": peak_gib,
        "bf16_reload_parity": {"arm_a_max_abs_probability_error": parity_a, "arm_b_max_abs_probability_error": parity_b, "argmax_changes": argmax_changes, "canary_rows": len(canary_texts)},
        "prediction_id_sha256": _hash_ids(validation["id"].tolist()),
        "stage1_fit_id_sha256": stage1["fit_id_sha256"],
        "stage2_fit_id_sha256": stage2["fit_id_sha256"],
        "stage2_seed": GLOBAL_SEED + int(fold) + 1000,
    }
    attempt_root.mkdir(parents=True, exist_ok=True)
    manifest = _write_fold_artifacts(
        directory=fold_dir,
        variant=variant,
        fold=fold,
        attempt_id=attempt_id,
        config_digest=config_digest,
        base_revision=base_revision,
        seed=GLOBAL_SEED + int(fold),
        input_digests=input_digests,
        fork_sha256=fork_file_sha,
        config=fold_config,
        prediction_bytes=prediction_bytes,
        report=report,
        fork_state=fork_state,
        refined_state=refined_state,
        fork_checkpoint_path=scratch,
        refined_checkpoint_path=temp_b,
    )
    stopped = deadline_stop("before_volume_commit")
    if stopped is not None:
        return stopped
    _modal_volume().commit()
    verified = _validate_fold_manifest(fold_dir, variant=variant, fold=fold, attempt_id=attempt_id)
    return {
        "status": "FOLD_COMMITTED",
        "variant": variant,
        "fold": fold,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "fold_wall_seconds": wall_seconds,
        "projected_five_fold_seconds_with_reserve": projected_five,
        "peak_reserved_gib": peak_gib,
        "manifest_sha256": _sha256_file(fold_dir / "artifact_manifest.json"),
        "verified_file_count": len(verified["files"]),
        "gpu_invocation_wall_seconds": time.perf_counter() - wall_started,
        **_scope_metadata(),
    }


def _run_e7_fold_chunk_remote(
    variant: str,
    folds: Sequence[int],
    attempt_id: str,
    base_revision: str,
    remaining_variant_gpu_seconds: float,
):
    chunk_started = time.perf_counter()
    if variant not in VARIANTS or list(folds) not in ([0], [1, 2], [3, 4]):
        raise DataContractError("E7 GPU dispatch must be one of [0], [1,2], or [3,4]")
    if not math.isfinite(float(remaining_variant_gpu_seconds)) or remaining_variant_gpu_seconds <= 0:
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "folds": [],
            "fold_results": [],
            "timing_stop": {"reason": "variant_gpu_budget_exhausted_before_invocation"},
            "gpu_invocation_wall_seconds": time.perf_counter() - chunk_started,
            **_scope_metadata(),
        }
    projected_next_fold_seconds = 0.0
    if len(folds) == 2:
        fold0_report = Path("/vol/runs/NTL-R06A/W2")
        candidates = list(fold0_report.glob(f"*/{variant}/attempt_{attempt_id}/outer_0/fold_report.json"))
        if len(candidates) != 1:
            raise DataContractError("chunk dispatch cannot find exactly one completed fold-0 timing report")
        report = json.loads(candidates[0].read_text(encoding="utf-8"))
        projected_next_fold_seconds = max(
            float(report.get("projected_five_fold_seconds_with_reserve", 0.0)) / 5.0,
            float(report.get("fold_wall_seconds", 0.0)) * BILLING_RESERVE_MULTIPLIER,
        )
        estimate = float(report.get("fold_wall_seconds", 0.0)) * len(folds) + CHUNK_FLUSH_MARGIN_SECONDS
        if estimate > MAX_CHUNK_FORECAST_SECONDS:
            return {
                "status": "TIMING_STOP",
                "variant": variant,
                "folds": [],
                "fold_results": [],
                "timing_stop": {"reason": "chunk_forecast_seconds", "forecast_seconds": estimate},
                "gpu_invocation_wall_seconds": time.perf_counter() - chunk_started,
                **_scope_metadata(),
            }
    results = []
    for fold in folds:
        elapsed_chunk = time.perf_counter() - chunk_started
        fold_projection = 0.0 if int(fold) == 0 else projected_next_fold_seconds
        if not _variant_budget_allows_fold(
            remaining_variant_gpu_seconds=remaining_variant_gpu_seconds,
            elapsed_variant_gpu_seconds=elapsed_chunk,
            projected_next_fold_seconds=fold_projection,
        ):
            return {
                "status": "TIMING_STOP",
                "variant": variant,
                "folds": [item.get("fold") for item in results],
                "fold_results": results,
                "timing_stop": {
                    "reason": "remaining_variant_gpu_seconds",
                    "remaining_variant_gpu_seconds": float(remaining_variant_gpu_seconds),
                    "elapsed_chunk_seconds": elapsed_chunk,
                    "projected_next_fold_seconds": fold_projection,
                    "next_fold_not_started": int(fold),
                },
                "gpu_invocation_wall_seconds": time.perf_counter() - chunk_started,
                **_scope_metadata(),
            }
        remaining_for_fold = max(0.0, float(remaining_variant_gpu_seconds) - elapsed_chunk)
        result = _outer_fold_remote(variant, int(fold), attempt_id, base_revision, remaining_for_fold)
        results.append(result)
        if result.get("status") != "FOLD_COMMITTED":
            return {
                "status": result.get("status", "INCOMPLETE"),
                "variant": variant,
                "folds": [item.get("fold") for item in results],
                "fold_results": results,
                "gpu_invocation_wall_seconds": sum(float(item.get("gpu_invocation_wall_seconds", 0.0)) for item in results),
                **_scope_metadata(),
            }
        elapsed_chunk = time.perf_counter() - chunk_started
        if elapsed_chunk > float(remaining_variant_gpu_seconds):
            return {
                "status": "TIMING_STOP",
                "variant": variant,
                "folds": [item["fold"] for item in results],
                "fold_results": results,
                "timing_stop": {
                    "reason": "remaining_variant_gpu_seconds_exhausted_after_fold",
                    "completed_chunk_seconds": elapsed_chunk,
                    "remaining_variant_gpu_seconds_at_entry": float(remaining_variant_gpu_seconds),
                },
                "gpu_invocation_wall_seconds": elapsed_chunk,
                **_scope_metadata(),
            }
    return {
        "status": "CHUNK_COMMITTED",
        "variant": variant,
        "folds": list(folds),
        "fold_results": results,
        "gpu_invocation_wall_seconds": time.perf_counter() - chunk_started,
        **_scope_metadata(),
    }


def _read_fold_oof(path: Path, *, expected_variant: str, expected_fold: int):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    for key, value in _scope_metadata().items():
        if metadata.get(key.encode("ascii"), b"").decode("utf-8") != value:
            raise DataContractError(f"fold OOF Arrow scope metadata mismatch: {key}")
    if metadata.get(b"experiment_id", b"").decode("utf-8") != expected_variant:
        raise DataContractError("fold OOF Arrow experiment_id differs from its variant")
    frame = table.to_pandas()
    validate_oof_contract(frame, metadata, expected_rows=180, expected_fold=expected_fold)
    if not set(f"arm_a_prob_{label}" for label in __import__("whatsllm.schema", fromlist=["CANONICAL_LABELS"]).CANONICAL_LABELS).issubset(frame.columns):
        raise DataContractError("fold OOF lacks arm-A fork probabilities")
    if set(frame["r06_dev_fold"].astype(int)) != {expected_fold}:
        raise DataContractError("fold OOF has a mismatched outer fold")
    return frame


def _metrics_for_probability_matrix(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    import pandas as pd
    from whatsllm.metrics import evaluate_predictions
    from whatsllm.schema import CANONICAL_LABELS

    ids = truth["id"].astype(str).tolist()
    if probabilities.shape != (len(ids), len(CANONICAL_LABELS)):
        raise DataContractError("metric probability matrix does not align with truth IDs")
    predicted = pd.DataFrame({"id": ids, "model": np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]})
    probs_df = evaluation_probability_frame(ids, probabilities)
    if list(probs_df.columns) != ["id", *CANONICAL_LABELS]:
        raise DataContractError("metrics adapter failed the bare-label probability schema")
    result = evaluate_predictions(truth[["id", "model"]].copy(), predicted, probs_df)
    return {key: result[key] for key in ("n_rows", "balanced_accuracy_18", "macro_f1", "multi_class_log_loss", "per_class_recall") if key in result}


def _assemble_e7_variant_remote(
    variant: str,
    attempt_id: str,
    config_digest: str,
    base_revision: str,
) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq
    import pyarrow as pa
    from whatsllm.schema import CANONICAL_LABELS

    root, dev, _external, input_digests = _load_remote_inputs()
    checked_model = _load_cached_model_manifest(variant, base_revision)
    expected_digest = _config_digest(variant, checked_model["resolved_commit_sha"], input_digests)
    if config_digest != expected_digest:
        raise DataContractError("aggregate config digest differs from its exact inputs and HF revision")
    attempt_root = Path("/vol/runs/NTL-R06A/W2") / config_digest / variant / f"attempt_{attempt_id}"
    fold_frames = []
    fold_manifest_hashes = {}
    seen_ids: set[str] = set()
    for fold in range(5):
        fold_dir = attempt_root / f"outer_{fold}"
        manifest = _validate_fold_manifest(fold_dir, variant=variant, fold=fold, attempt_id=attempt_id)
        fold_manifest_hashes[str(fold)] = _sha256_file(fold_dir / "artifact_manifest.json")
        frame = _read_fold_oof(fold_dir / "fold_oof.parquet", expected_variant=variant, expected_fold=fold)
        expected_ids = set(dev.loc[dev["r06_dev_fold"].astype(int) == fold, "id"].astype(str))
        if set(frame["id"].astype(str)) != expected_ids or seen_ids.intersection(frame["id"].astype(str)):
            raise DataContractError(f"outer fold {fold} prediction IDs do not match the frozen mapping")
        seen_ids.update(frame["id"].astype(str))
        fold_frames.append(frame)
    if len(seen_ids) != 900 or seen_ids != set(dev["id"].astype(str)):
        raise DataContractError("all five sealed folds must cover exactly the 900 Dev-50 IDs")
    combined = pd.concat(fold_frames, ignore_index=True).set_index("id").loc[dev["id"].astype(str)].reset_index()
    combined["r06_dev_fold"] = combined["r06_dev_fold"].astype(int)
    validate_oof_contract(combined, {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "experiment_id": variant,
        "label_order": json.dumps(list(CANONICAL_LABELS), separators=(",", ":")),
    }, expected_rows=900)

    # Seal recoverable prediction and timing outputs before any comparator
    # evaluation. A later metrics-contract failure must not strand the folds.
    oof_path = attempt_root / "oof.parquet"
    oof_bytes = _parquet_bytes(
        combined,
        experiment_id=variant,
        metadata_extra={"fold_manifest_sha256": _sha256_bytes(_canonical_json_bytes(fold_manifest_hashes))},
    )
    _write_new_file(oof_path, oof_bytes)
    timing = {
        "format": "r06a_wave2_e7_timing_v1",
        "variant": variant,
        "attempt_id": attempt_id,
        "fold_wall_seconds": {
            str(fold): json.loads((attempt_root / f"outer_{fold}" / "fold_report.json").read_text(encoding="utf-8"))["fold_wall_seconds"]
            for fold in range(5)
        },
        "gpu_formula_cost_usd": sum(
            float(json.loads((attempt_root / f"outer_{fold}" / "fold_report.json").read_text(encoding="utf-8"))["fold_wall_seconds"])
            for fold in range(5)
        ) / 3600.0 * L40S_USD_PER_HOUR,
        "gpu_formula_cost_with_15_percent_reserve_usd": sum(
            float(json.loads((attempt_root / f"outer_{fold}" / "fold_report.json").read_text(encoding="utf-8"))["fold_wall_seconds"])
            for fold in range(5)
        ) / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER,
        **_scope_metadata(),
    }
    _write_new_file(attempt_root / "timing.json", json.dumps(timing, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
    aggregate_data_files = {}
    for name in ("oof.parquet", "timing.json"):
        path = attempt_root / name
        aggregate_data_files[name] = {"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    aggregate_data_manifest = {
        "format": "r06a_wave2_e7_aggregate_data_manifest_v1",
        "variant": variant,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "base_model_revision": checked_model["resolved_commit_sha"],
        "fold_manifests": fold_manifest_hashes,
        "files": aggregate_data_files,
        "label_order": list(CANONICAL_LABELS),
        **_scope_metadata(),
    }
    aggregate_data_manifest_path = attempt_root / "aggregate_data_manifest.json"
    _write_new_file(
        aggregate_data_manifest_path,
        json.dumps(aggregate_data_manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n",
    )
    _modal_volume().commit()

    # Quality scores become available only after every fold manifest has been
    # verified above. A/B and E1 OOFs are then compared on exact aligned IDs.
    truth = dev[["id", "prompt_id", "r06_dev_fold", "model"]].copy()
    b_matrix = combined[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    a_matrix = combined[[f"arm_a_prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    reference_frame, reference_matrix, reference_sha = _load_verified_e1_oof(str(VARIANTS[variant]["comparison_id"]), dev)
    metrics = {
        "format": "r06a_wave2_e7_metrics_v1",
        "variant": variant,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "base_model_revision": checked_model["resolved_commit_sha"],
        "fold_manifest_sha256": fold_manifest_hashes,
        "comparator_oof_sha256": reference_sha,
        "arm_a_fork": _metrics_for_probability_matrix(truth, a_matrix),
        "arm_b_refined": _metrics_for_probability_matrix(truth, b_matrix),
        "historical_reference": _metrics_for_probability_matrix(truth, reference_matrix),
        "pairwise_deltas": {},
        "prediction_count_extremes": {
            "arm_a": {"minimum": int(np.bincount(a_matrix.argmax(axis=1), minlength=18).min()), "maximum": int(np.bincount(a_matrix.argmax(axis=1), minlength=18).max())},
            "arm_b": {"minimum": int(np.bincount(b_matrix.argmax(axis=1), minlength=18).min()), "maximum": int(np.bincount(b_matrix.argmax(axis=1), minlength=18).max())},
        },
        **_scope_metadata(),
    }
    metric_values = {key: metrics[key] for key in ("arm_a_fork", "arm_b_refined", "historical_reference")}
    pairs = [("arm_b_refined", "arm_a_fork"), ("arm_b_refined", "historical_reference"), ("arm_a_fork", "historical_reference")]
    for left, right in pairs:
        metrics["pairwise_deltas"][f"{left}_minus_{right}"] = {
            "balanced_accuracy_18": float(metric_values[left]["balanced_accuracy_18"] - metric_values[right]["balanced_accuracy_18"]),
            "multi_class_log_loss": float(metric_values[left]["multi_class_log_loss"] - metric_values[right]["multi_class_log_loss"]),
            "macro_f1": float(metric_values[left]["macro_f1"] - metric_values[right]["macro_f1"]),
        }
    b_vs_a = metrics["pairwise_deltas"]["arm_b_refined_minus_arm_a_fork"]
    b_vs_reference = metrics["pairwise_deltas"]["arm_b_refined_minus_historical_reference"]
    if variant == "E7a":
        gate_checks = {
            "delta_ba_vs_e1a_at_least_0_010": b_vs_reference["balanced_accuracy_18"] >= 0.010,
            "delta_ba_vs_arm_a_at_least_0_005": b_vs_a["balanced_accuracy_18"] >= 0.005,
            "delta_ll_vs_e1a_at_most_zero": b_vs_reference["multi_class_log_loss"] <= 0.0,
        }
    else:
        gate_checks = {
            "delta_ba_vs_arm_a_at_least_0_005": b_vs_a["balanced_accuracy_18"] >= 0.005,
            "delta_ll_vs_arm_a_at_most_zero": b_vs_a["multi_class_log_loss"] <= 0.0,
        }
    metrics["registered_gate"] = {
        "checks": gate_checks,
        "status": "PASS" if all(gate_checks.values()) else "FAIL",
    }
    for arm, matrix in (("arm_a", a_matrix), ("arm_b", b_matrix)):
        recalls = metrics["arm_a_fork" if arm == "arm_a" else "arm_b_refined"]["per_class_recall"]
        weak = sorted((float(value), label) for label, value in recalls.items())[:5]
        metrics[f"{arm}_five_weakest_recalls"] = [{"label": label, "recall": recall} for recall, label in weak]

    # Keep only standard Section 2 OOF fields in the canonical probability
    # columns; A probabilities remain available as explicit diagnostic extras.
    _write_new_file(attempt_root / "metrics.json", json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
    aggregate_files = {}
    for name in ("oof.parquet", "metrics.json", "timing.json", "aggregate_data_manifest.json"):
        path = attempt_root / name
        aggregate_files[name] = {"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    aggregate_manifest = {
        "format": "r06a_wave2_e7_variant_artifact_manifest_v1",
        "variant": variant,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "base_model_revision": checked_model["resolved_commit_sha"],
        "fold_manifests": fold_manifest_hashes,
        "files": aggregate_files,
        "label_order": list(CANONICAL_LABELS),
        **_scope_metadata(),
    }
    _write_new_file(attempt_root / "artifact_manifest.json", json.dumps(aggregate_manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")
    _modal_volume().commit()
    for name, entry in aggregate_files.items():
        path = attempt_root / name
        if _sha256_file(path) != entry["sha256"]:
            raise DataContractError(f"aggregate artifact failed post-commit SHA verification: {name}")
    return {
        "status": "ALL_FOLDS_SEALED_AND_EVALUATED",
        "variant": variant,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "metrics": metrics,
        "timing": timing,
        "artifact_manifest_sha256": _sha256_file(attempt_root / "artifact_manifest.json"),
        **_scope_metadata(),
    }


def _export_e7_variant_artifacts_remote(
    variant: str,
    attempt_id: str,
    config_digest: str,
    *,
    include_aggregate: bool = True,
) -> dict[str, Any]:
    """Return SHA-verified sealed OOF, reports, and manifests for local download."""
    if variant not in VARIANTS or not re.fullmatch(r"[0-9a-f]{64}", str(config_digest)):
        raise DataContractError("artifact export request has an unknown variant or config digest")
    attempt_root = Path("/vol/runs/NTL-R06A/W2") / config_digest / variant / f"attempt_{attempt_id}"
    exported: dict[str, dict[str, Any]] = {}

    def add_file(key: str, path: Path, expected: Mapping[str, Any] | None = None) -> None:
        if not path.is_file() or path.is_symlink():
            raise DataContractError(f"sealed export file is missing or symlinked: {path.name}")
        payload = path.read_bytes()
        actual_sha = _sha256_bytes(payload)
        if expected is not None and (
            int(expected.get("size_bytes", -1)) != len(payload)
            or str(expected.get("sha256", "")) != actual_sha
        ):
            raise DataContractError(f"sealed export digest differs for {key}")
        exported[key] = {"size_bytes": len(payload), "sha256": actual_sha, "bytes": payload}

    for fold in range(5):
        fold_dir = attempt_root / f"outer_{fold}"
        manifest = _validate_fold_manifest(fold_dir, variant=variant, fold=fold, attempt_id=attempt_id)
        for name in ("fold_oof.parquet", "fold_report.json", "config.json"):
            add_file(f"outer_{fold}/{name}", fold_dir / name, manifest["files"].get(name))
        add_file(f"outer_{fold}/artifact_manifest.json", fold_dir / "artifact_manifest.json")

    aggregate_status = "NOT_REQUESTED"
    if include_aggregate:
        data_manifest_path = attempt_root / "aggregate_data_manifest.json"
        if data_manifest_path.is_file():
            data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
            if data_manifest.get("config_digest") != config_digest or data_manifest.get("variant") != variant:
                raise DataContractError("aggregate data manifest identity differs from the export request")
            for name, expected in data_manifest.get("files", {}).items():
                add_file(f"aggregate/{name}", attempt_root / name, expected)
            add_file("aggregate/aggregate_data_manifest.json", data_manifest_path)
            aggregate_status = "PREDICTIONS_AND_TIMING_SEALED"

        final_manifest_path = attempt_root / "artifact_manifest.json"
        if final_manifest_path.is_file():
            final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
            if final_manifest.get("config_digest") != config_digest or final_manifest.get("variant") != variant:
                raise DataContractError("aggregate artifact manifest identity differs from the export request")
            for name, expected in final_manifest.get("files", {}).items():
                add_file(f"aggregate/{name}", attempt_root / name, expected)
            add_file("aggregate/artifact_manifest.json", final_manifest_path)
            aggregate_status = "ALL_AGGREGATES_SEALED"

    return {
        "status": "ARTIFACTS_EXPORTED",
        "variant": variant,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "aggregate_status": aggregate_status,
        "files": exported,
        "file_count": len(exported),
        "total_bytes": sum(int(item["size_bytes"]) for item in exported.values()),
        **_scope_metadata(),
    }


def _persist_downloaded_e7_artifacts(
    bundle: Mapping[str, Any],
    *,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Persist verified remote files to both the run tree and research artifacts."""
    if bundle.get("status") != "ARTIFACTS_EXPORTED" or not isinstance(bundle.get("files"), Mapping):
        raise DataContractError("remote artifact bundle is incomplete")
    variant = str(bundle.get("variant", ""))
    attempt_id = str(bundle.get("attempt_id", ""))
    if variant not in VARIANTS or not re.fullmatch(r"[0-9]+_[0-9a-f]{10}", attempt_id):
        raise DataContractError("remote artifact bundle identity is malformed")
    root = Path(os.path.abspath(root))
    run_root = root / "reproduction/runs/NTL-R06A" / f"attempt_{attempt_id}" / variant
    research_root = root / "research/NTL-R06A/artifacts/r06a_wave2_e7" / f"attempt_{attempt_id}" / variant
    destinations = (run_root, research_root)
    written: dict[str, Any] = {}
    for relative, item in bundle["files"].items():
        rel = Path(str(relative))
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise DataContractError("remote artifact bundle contains a path escape")
        payload = item.get("bytes") if isinstance(item, Mapping) else None
        if not isinstance(payload, bytes):
            raise DataContractError(f"remote artifact payload is not bytes: {relative}")
        digest = _sha256_bytes(payload)
        if digest != item.get("sha256") or len(payload) != int(item.get("size_bytes", -1)):
            raise DataContractError(f"remote artifact payload failed SHA/size verification: {relative}")
        for base in destinations:
            target = base / rel
            if target.exists():
                if target.is_symlink() or not target.is_file() or _sha256_file(target) != digest:
                    raise DataContractError(f"local immutable artifact path conflicts with downloaded bytes: {target}")
            else:
                _write_new_file(target, payload)
        written[str(relative)] = {"size_bytes": len(payload), "sha256": digest}
    return {
        "run_directory": run_root.as_posix(),
        "research_artifacts_directory": research_root.as_posix(),
        "files": written,
        "file_count": len(written),
        "total_bytes": sum(int(item["size_bytes"]) for item in written.values()),
        "aggregate_status": str(bundle.get("aggregate_status", "NOT_REQUESTED")),
    }


def _write_final_comparison_report(download_result: Mapping[str, Any]) -> dict[str, Any]:
    """Write a local comparison pointer only after aggregate files were downloaded."""
    if download_result.get("aggregate_status") != "ALL_AGGREGATES_SEALED":
        return {"status": "SKIPPED_AGGREGATE_NOT_SEALED"}
    run_root = Path(str(download_result["run_directory"]))
    research_root = Path(str(download_result["research_artifacts_directory"]))
    metrics_path = run_root / "aggregate/metrics.json"
    oof_path = run_root / "aggregate/oof.parquet"
    timing_path = run_root / "aggregate/timing.json"
    manifest_path = run_root / "aggregate/artifact_manifest.json"
    if not all(path.is_file() for path in (metrics_path, oof_path, timing_path, manifest_path)):
        raise DataContractError("downloaded aggregate set is incomplete before comparison report")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = {
        "format": "r06a_wave2_e7_local_comparison_report_v1",
        "variant": metrics.get("variant"),
        "attempt_id": metrics.get("attempt_id"),
        "config_digest": metrics.get("config_digest"),
        "registered_gate": metrics.get("registered_gate"),
        "downloaded_artifact_sha256": {
            "oof.parquet": _sha256_file(oof_path),
            "metrics.json": _sha256_file(metrics_path),
            "timing.json": _sha256_file(timing_path),
            "artifact_manifest.json": _sha256_file(manifest_path),
        },
        "comparison_report_written_after_verified_download": True,
        **_scope_metadata(),
    }
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    local_paths = (run_root / "final_comparison.json", research_root / "final_comparison.json")
    for path in local_paths:
        if path.exists():
            if path.is_symlink() or _sha256_file(path) != _sha256_bytes(payload):
                raise DataContractError("immutable local final comparison report already differs")
        else:
            _write_new_file(path, payload)
    return {"status": "WRITTEN_AFTER_DOWNLOAD", "paths": [path.as_posix() for path in local_paths], "sha256": _sha256_bytes(payload)}


def _append_cost_ledger(
    *,
    started_at_utc: str,
    completed_at_utc: str,
    cache_result: Mapping[str, Any],
    preflight_result: Mapping[str, Any],
    gpu_results: Sequence[Mapping[str, Any]],
    final_results: Sequence[Mapping[str, Any]],
    credit_observation: Mapping[str, Any] | None,
    root: Path = PROJECT_ROOT,
) -> None:
    """Append E7 timing/cost fields without replacing unrelated ledger keys."""
    path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
    if path.is_file():
        try:
            ledger = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing Modal cost ledger is malformed; refusing overwrite") from exc
        if not isinstance(ledger, dict):
            raise DataContractError("existing Modal cost ledger must be an object")
    else:
        ledger = {"format_version": "modal_cost_ledger_v1", "jobs": []}
    if "jobs" not in ledger:
        ledger["jobs"] = []
    if not isinstance(ledger["jobs"], list):
        raise DataContractError("existing Modal cost ledger jobs field must be a list")
    seconds = float(sum(float(item.get("gpu_invocation_wall_seconds", 0.0)) for item in gpu_results))
    formula_cost = seconds / 3600.0 * L40S_USD_PER_HOUR
    previous_wave2_formula = _wave2_formula_usd_from_ledger(ledger)
    now = int(time.time())
    ledger["jobs"].append({
        "job_id": f"r06a_wave2_e7_{now}_{uuid.uuid4().hex[:8]}",
        "wave": "W2",
        "profile": "modal_new_01",
        "app_name": APP_NAME,
        "gpu_type": "L40S",
        "start_time_iso": started_at_utc,
        "end_time_iso": completed_at_utc,
        "wall_seconds": seconds,
        "hourly_rate_usd": L40S_USD_PER_HOUR,
        "formula_cost_usd": formula_cost,
        "formula_cost_with_15_percent_reserve_usd": formula_cost * BILLING_RESERVE_MULTIPLIER,
        "formula_cost_with_25_percent_real_cost_multiplier_usd": formula_cost * OBSERVED_FORMULA_TO_REAL_MULTIPLIER,
        "wave2_formula_usd_after_job": previous_wave2_formula + formula_cost,
        "status": "COMPLETED_PASS" if len(final_results) == 3 and all(item.get("status") == "ALL_FOLDS_SEALED_AND_EVALUATED" for item in final_results) else "INCOMPLETE_OR_STOPPED",
        "cpu_cache_wall_seconds": float(cache_result.get("wall_seconds", 0.0)),
        "cpu_preflight_wall_seconds": float(preflight_result.get("wall_seconds", 0.0)),
        "ui_balance_observation_age_seconds": None if credit_observation is None else float(credit_observation["age_seconds"]),
        "remaining_credit_usd": None if credit_observation is None else float(credit_observation["remaining_credit_usd"]),
        "remaining_wave2_headroom_usd": None if credit_observation is None else float(credit_observation["remaining_wave2_headroom_usd"]),
        "credit_gate": None if credit_observation is None else dict(credit_observation),
        "gpu_jobs": list(gpu_results),
        **_scope_metadata(),
    })
    ledger["wave2_formula_usd"] = previous_wave2_formula + formula_cost
    path.write_text(json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _wave2_formula_usd_from_ledger(ledger: Mapping[str, Any]) -> float:
    """Reconcile aggregate totals with distinct Wave-2 jobs and runs."""
    rows = _ledger_records(ledger)
    aggregate_values: list[float] = []
    explicit = ledger.get("wave2_formula_usd")
    if explicit is not None:
        aggregate_values.append(_validated_ledger_amount(explicit, label="Wave-2 formula total"))
    profiles = ledger.get("profiles", {})
    profile = profiles.get("modal_new_01", {}) if isinstance(profiles, Mapping) else {}
    profile_value = profile.get("wave2_formula_usd") if isinstance(profile, Mapping) else None
    if profile_value is not None:
        aggregate_values.append(_validated_ledger_amount(profile_value, label="profile Wave-2 formula total"))
    row_total = sum(_ledger_raw_formula_usd(row) for row in rows if _is_wave2_record(row))
    if not math.isfinite(row_total):
        raise DataContractError("Wave-2 row formula total in Modal ledger is non-finite")
    # Aggregate fields can cover historical rows absent from the detailed lists;
    # row totals also include distinct recent entries not yet reflected there.
    return max([row_total, *aggregate_values])


def _read_modal_cost_ledger(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("Modal cost ledger is missing or malformed; refusing GPU dispatch") from exc
    if not isinstance(ledger, dict) or not isinstance(ledger.get("profiles"), Mapping):
        raise DataContractError("Modal cost ledger lacks its profile accounting")
    profile = ledger["profiles"].get("modal_new_01")
    if not isinstance(profile, Mapping) or profile.get("status") != "ACTIVE":
        raise DataContractError("Modal ledger does not identify modal_new_01 as the active profile")
    return ledger


_LEDGER_TIMESTAMP_FIELDS = (
    "end_time_utc", "completed_at_utc", "end_time_iso", "started_at_utc", "start_time_iso",
)
_LEDGER_RAW_FORMULA_FIELDS = (
    "raw_gpu_formula_usd", "formula_cost_usd", "estimated_gpu_cost_usd",
    "estimated_cost_usd", "gpu_formula_usd",
)
_LEDGER_RESERVED_FORMULA_FIELDS = (
    "gpu_formula_with_15pct_reserve_usd",
    "estimated_cost_with_15_percent_reserve_usd",
    "estimated_cost_with_15pct_reserve_usd",
    "estimated_cost_with_reserve_usd",
)
_LEDGER_CPU_COST_FIELDS = ("cpu_cost_estimate_usd", "cpu_cost_usd", "estimated_cpu_cost_usd")
_LEDGER_EXPLICIT_REAL_FIELDS = ("real_cost_estimate_usd", "real_cost_usd")


def _validated_ledger_amount(value: Any, *, label: str) -> float:
    try:
        amount = float(value)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"Modal ledger {label} is malformed") from exc
    if not math.isfinite(amount) or amount < 0:
        raise DataContractError(f"Modal ledger {label} must be finite and nonnegative")
    return amount


def _first_ledger_amount(
    item: Mapping[str, Any], fields: Sequence[str], *, label: str, default: float = 0.0
) -> tuple[float, bool]:
    """Validate all available aliases and return the first configured value."""
    found: list[tuple[str, float]] = []
    for field in fields:
        if field not in item or item[field] is None:
            continue
        found.append((field, _validated_ledger_amount(item[field], label=f"{label} ({field})")))
    return (found[0][1], True) if found else (default, False)


def _ledger_records(ledger: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Read jobs and runs, de-duplicating only shared exact ID/timestamp pairs."""
    jobs = ledger.get("jobs", [])
    runs = ledger.get("runs", [])
    if not isinstance(jobs, list) or not isinstance(runs, list):
        raise DataContractError("Modal ledger jobs and runs must be lists")
    for row in (*jobs, *runs):
        if not isinstance(row, Mapping):
            raise DataContractError("Modal ledger jobs/runs contain a non-object row")

    job_pairs: set[tuple[str, str]] = set()
    for item in jobs:
        identifier = item.get("job_id") or item.get("task_id")
        timestamp = next((item.get(field) for field in _LEDGER_TIMESTAMP_FIELDS if item.get(field) is not None), None)
        if identifier is not None and timestamp is not None:
            job_pairs.add((str(identifier), str(timestamp)))

    records: list[Mapping[str, Any]] = list(jobs)
    for item in runs:
        identifier = item.get("job_id") or item.get("task_id")
        timestamp = next((item.get(field) for field in _LEDGER_TIMESTAMP_FIELDS if item.get(field) is not None), None)
        pair = None if identifier is None or timestamp is None else (str(identifier), str(timestamp))
        if pair is not None and pair in job_pairs:
            continue
        records.append(item)
    return records


def _ledger_timestamp(item: Mapping[str, Any]) -> datetime | None:
    raw_timestamp = next((item.get(field) for field in _LEDGER_TIMESTAMP_FIELDS if item.get(field) is not None), None)
    if raw_timestamp is None:
        return None
    try:
        timestamp = datetime.fromisoformat(str(raw_timestamp).replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            raise ValueError("timezone required")
        return timestamp.astimezone(timezone.utc)
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal ledger spend timestamp is malformed") from exc


def _ledger_raw_formula_usd(item: Mapping[str, Any]) -> float:
    value, _present = _first_ledger_amount(
        item, _LEDGER_RAW_FORMULA_FIELDS, label="raw GPU formula cost"
    )
    return value


def _ledger_real_cost_estimate_usd(item: Mapping[str, Any]) -> float:
    raw_formula, _raw_present = _first_ledger_amount(
        item, _LEDGER_RAW_FORMULA_FIELDS, label="raw GPU formula cost"
    )
    reserved_formula, reserve_present = _first_ledger_amount(
        item, _LEDGER_RESERVED_FORMULA_FIELDS, label="15-percent-reserved GPU formula cost"
    )
    if not reserve_present:
        reserved_formula = raw_formula * BILLING_RESERVE_MULTIPLIER
    cpu_cost, cpu_present = _first_ledger_amount(
        item, _LEDGER_CPU_COST_FIELDS, label="CPU cost"
    )
    if not cpu_present and not reserve_present:
        # No CPU amount is invented when the ledger has neither an explicit CPU
        # estimate nor a reserve-inclusive total; the zero fallback stays zero.
        cpu_cost *= BILLING_RESERVE_MULTIPLIER
    explicit_real, _explicit_present = _first_ledger_amount(
        item, _LEDGER_EXPLICIT_REAL_FIELDS, label="explicit real-cost estimate"
    )
    estimated_real = reserved_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + cpu_cost
    if not math.isfinite(estimated_real) or estimated_real < 0:
        raise DataContractError("Modal ledger computed real-cost estimate is invalid")
    return max(explicit_real, estimated_real)


def _is_wave2_record(item: Mapping[str, Any]) -> bool:
    if str(item.get("wave", "")).strip().upper() in {"W2", "WAVE2", "WAVE-2", "WAVE_2"}:
        return True
    identity = " ".join(
        str(item.get(key, ""))
        for key in ("job_id", "task_id", "app_name", "app", "experiment", "experiment_id", "track", "diagnostic_tag")
    ).casefold()
    return "wave2" in identity or "wave-2" in identity or bool(re.search(r"(?:^|[^a-z0-9])e[6-9](?:[^a-z0-9]|$)", identity))


def _ledger_spend_since_observation(
    ledger: Mapping[str, Any], observed_at: datetime
) -> tuple[float, float]:
    """Return (all spend, non-Wave-2 spend) recorded after the UI observation.

    A row with spend but no usable timestamp cannot safely be excluded from the
    post-observation debit, so it is treated as post-observation. Wave-2 costs
    are separately represented by the cumulative formula projection and are
    not added twice to the soft-stop baseline.
    """
    total_since = 0.0
    non_wave2_since = 0.0
    for item in _ledger_records(ledger):
        spend = _ledger_real_cost_estimate_usd(item)
        if spend == 0:
            continue
        timestamp = _ledger_timestamp(item)
        is_after_observation = timestamp is None or timestamp > observed_at.astimezone(timezone.utc)
        if is_after_observation:
            total_since += spend
            if not _is_wave2_record(item):
                non_wave2_since += spend
    if not math.isfinite(total_since) or not math.isfinite(non_wave2_since):
        raise DataContractError("Modal ledger post-observation spend is non-finite")
    return total_since, non_wave2_since


def _credit_observation_from_environment(
    *,
    root: Path = PROJECT_ROOT,
    current_run_actual_gpu_seconds: float = 0.0,
    pending_gpu_seconds: float | None = None,
) -> dict[str, float | str]:
    """Require a fresh UI balance plus the live ledger and strict Wave-2 projection."""
    observed_raw = os.environ.get("WLLM_MODAL_CREDIT_OBSERVED_AT_UTC", "")
    remaining_raw = os.environ.get("WLLM_MODAL_REMAINING_CREDIT_USD", "")
    if not observed_raw or not remaining_raw:
        raise DataContractError(
            "Modal dispatch requires WLLM_MODAL_CREDIT_OBSERVED_AT_UTC and "
            "WLLM_MODAL_REMAINING_CREDIT_USD from a recent Modal UI balance observation"
        )
    try:
        observed = datetime.fromisoformat(observed_raw.replace("Z", "+00:00"))
        if observed.tzinfo is None:
            raise ValueError("timezone required")
        now = datetime.now(timezone.utc)
        age = (now - observed.astimezone(timezone.utc)).total_seconds()
        remaining = float(remaining_raw)
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal credit observation inputs are malformed") from exc
    if age < 0 or age > 86400:
        raise DataContractError(f"Modal credit observation is stale or future-dated ({age:.0f}s)")
    if not math.isfinite(remaining) or remaining < 0:
        raise DataContractError("Modal UI remaining credit must be finite and nonnegative")
    try:
        actual_seconds = float(current_run_actual_gpu_seconds)
        pending_seconds = (
            3 * (MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS)
            if pending_gpu_seconds is None
            else float(pending_gpu_seconds)
        )
    except (TypeError, ValueError) as exc:
        raise DataContractError("current and pending E7 GPU seconds are malformed") from exc
    if any(not math.isfinite(value) or value < 0 for value in (actual_seconds, pending_seconds)):
        raise DataContractError("current and pending E7 GPU seconds must be finite and nonnegative")

    ledger = _read_modal_cost_ledger(root)
    profile = ledger["profiles"]["modal_new_01"]
    try:
        profile_spent = float(profile.get("real_ui_spent_usd", MODAL_BASELINE_SPENT_USD))
        soft_stop = float(profile.get("wave2_real_spend_soft_stop_usd", MODAL_SOFT_SPEND_STOP_USD))
        formula_cap = float(profile.get("wave2_formula_budget_cap_usd", WAVE2_FORMULA_BUDGET_USD))
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal credit ledger contains malformed balance or spending limits") from exc
    if not all(math.isfinite(value) and value >= 0 for value in (profile_spent, soft_stop, formula_cap)):
        raise DataContractError("Modal credit ledger contains non-finite or negative balance/spending limits")
    for key in (
        "real_ui_remaining_credit_usd",
        "billing_cli_reported_usd",
        "conservative_cumulative_usd",
        "wave2_formula_usd",
    ):
        if profile.get(key) is None:
            continue
        try:
            profile_value = float(profile[key])
        except (TypeError, ValueError) as exc:
            raise DataContractError(f"Modal ledger profile credit field {key} is malformed") from exc
        if not math.isfinite(profile_value) or profile_value < 0:
            raise DataContractError(f"Modal ledger profile credit field {key} must be finite and nonnegative")
    ledger_spend_since, non_wave2_spend_since = _ledger_spend_since_observation(ledger, observed)
    remaining_after_ledger = remaining - ledger_spend_since
    if not math.isfinite(remaining_after_ledger) or remaining_after_ledger < 0:
        raise DataContractError(
            "post-observation Modal ledger spend exceeds the observed remaining UI credit"
        )
    ledger_spent = max(
        MODAL_BASELINE_SPENT_USD,
        profile_spent,
        MODAL_INITIAL_CREDIT_USD - remaining,
    ) + non_wave2_spend_since
    if not math.isfinite(ledger_spent):
        raise DataContractError("Modal ledger spending baseline is non-finite")
    previous_wave2_formula = _wave2_formula_usd_from_ledger(ledger)
    current_and_pending_formula = (actual_seconds + pending_seconds) / 3600.0 * L40S_USD_PER_HOUR
    projected_wave2_formula = previous_wave2_formula + current_and_pending_formula
    projected_real_cost = current_and_pending_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER
    projected_wave2_real_spend = ledger_spent + projected_wave2_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER
    ledger_remaining_headroom = soft_stop - ledger_spent
    if projected_wave2_formula > formula_cap:
        raise DataContractError(
            f"projected Wave-2 formula cost ${projected_wave2_formula:.4f} exceeds ${formula_cap:.2f}"
        )
    if projected_wave2_real_spend >= soft_stop:
        raise DataContractError(
            f"13.85 + 1.25 * wave2_formula_usd must remain < ${soft_stop:.2f}; projection is ${projected_wave2_real_spend:.2f}"
        )
    if projected_real_cost >= remaining_after_ledger or projected_real_cost >= ledger_remaining_headroom:
        raise DataContractError(
            f"remaining UI credit and ledger headroom must each exceed projected real cost ${projected_real_cost:.2f}"
        )
    return {
        "observed_at_utc": observed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "age_seconds": age,
        "remaining_credit_usd": remaining_after_ledger,
        "observed_remaining_credit_usd": remaining,
        "ledger_spend_since_observation_usd": ledger_spend_since,
        "remaining_wave2_headroom_usd": ledger_remaining_headroom,
        "ledger_spent_usd": ledger_spent,
        "recorded_wave2_formula_usd": previous_wave2_formula,
        "projected_wave2_formula_usd": projected_wave2_formula,
        "projected_wave2_real_spend_usd": projected_wave2_real_spend,
        "pending_gpu_seconds": pending_seconds,
        "formula_budget_cap_usd": formula_cap,
        "projected_real_cost_usd": projected_real_cost,
    }


def _invoke_gpu_remote(
    function_handle: Any,
    *,
    variant: str,
    folds: Sequence[int],
    attempt_id: str,
    base_revision: str,
    remaining_variant_gpu_seconds: float,
) -> dict[str, Any]:
    """Capture successful and failed Modal call wall time for budget and ledger."""
    started = time.perf_counter()
    remaining_seconds = float(remaining_variant_gpu_seconds)
    if not math.isfinite(remaining_seconds):
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "folds": list(folds),
            "timing_stop": {"reason": "invocation_timeout_below_one_second"},
            "invocation_timeout_seconds": None,
            "gpu_call_wall_seconds": time.perf_counter() - started,
            "gpu_container_wall_seconds": 0.0,
            "gpu_invocation_wall_seconds": time.perf_counter() - started,
            **_scope_metadata(),
        }
    invocation_timeout = math.floor(remaining_seconds)
    if invocation_timeout < 1:
        elapsed = time.perf_counter() - started
        return {
            "status": "TIMING_STOP",
            "variant": variant,
            "folds": list(folds),
            "timing_stop": {"reason": "invocation_timeout_below_one_second"},
            "invocation_timeout_seconds": int(invocation_timeout),
            "gpu_call_wall_seconds": elapsed,
            "gpu_container_wall_seconds": 0.0,
            "gpu_invocation_wall_seconds": elapsed,
            **_scope_metadata(),
        }
    invocation_timeout = min(int(GPU_FUNCTION_OPTIONS["timeout"]), invocation_timeout)
    with_options = getattr(function_handle, "with_options", None)
    if modal is not None and not callable(with_options):
        raise DataContractError("Modal GPU function handle does not support a per-invocation timeout")
    try:
        target = with_options(timeout=invocation_timeout) if callable(with_options) else function_handle
        result = target.remote(
            variant,
            list(folds),
            attempt_id,
            base_revision,
            float(remaining_variant_gpu_seconds),
        )
        if not isinstance(result, Mapping):
            raise DataContractError("Modal GPU function returned a non-object payload")
        payload = dict(result)
        remote_seconds = float(payload.get("gpu_invocation_wall_seconds", 0.0))
        if not math.isfinite(remote_seconds) or remote_seconds < 0:
            remote_seconds = 0.0
        elapsed = time.perf_counter() - started
        payload["gpu_container_wall_seconds"] = remote_seconds
        payload["gpu_call_wall_seconds"] = elapsed
        payload["gpu_invocation_wall_seconds"] = max(remote_seconds, elapsed)
        payload["invocation_timeout_seconds"] = invocation_timeout
        payload.setdefault("variant", variant)
        payload.setdefault("folds", list(folds))
        return payload
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "status": "REMOTE_CALL_FAILURE",
            "variant": variant,
            "folds": list(folds),
            "failure_type": type(exc).__name__,
            "failure_message": str(exc)[:500],
            "gpu_call_wall_seconds": elapsed,
            "gpu_container_wall_seconds": 0.0,
            "gpu_invocation_wall_seconds": elapsed,
            "invocation_timeout_seconds": invocation_timeout,
            **_scope_metadata(),
        }


def _pending_e7_gpu_seconds(
    variant: str,
    remaining_variant_gpu_seconds: float,
    completed_variants: set[str],
    *,
    remaining_chunks_for_variant: int = 1,
) -> float:
    order = ("E7a", "E7b", "E7c")
    if variant not in order:
        raise DataContractError("pending E7 budget requested for an unknown variant")
    current_index = order.index(variant)
    total = max(0.0, float(remaining_variant_gpu_seconds)) + max(
        1, int(remaining_chunks_for_variant)
    ) * INVOCATION_SHUTDOWN_RESERVE_SECONDS
    for later in order[current_index + 1 :]:
        if later not in completed_variants:
            total += MAX_VARIANT_GPU_SECONDS + 3.0 * INVOCATION_SHUTDOWN_RESERVE_SECONDS
    return total


def _gpu_seconds_recorded(results: Sequence[Mapping[str, Any]], *, variant: str | None = None) -> float:
    return float(sum(
        max(0.0, float(item.get("gpu_invocation_wall_seconds", 0.0)))
        for item in results
        if variant is None or item.get("variant") == variant
    ))


def _modal_json_rows(stdout: str, *, entity: str) -> list[Mapping[str, Any]]:
    """Decode documented list-like Modal CLI JSON shapes; reject unknown shapes."""
    try:
        payload = json.loads(stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"modal {entity} list returned malformed JSON") from exc
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        rows = None
        for key in (entity, f"{entity}s", "items", "data", "results"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                rows = candidate
                break
        if rows is None:
            raise DataContractError(f"modal {entity} list JSON has no recognized row array")
    else:
        raise DataContractError(f"modal {entity} list JSON must be an array or object")
    if not all(isinstance(row, Mapping) for row in rows):
        raise DataContractError(f"modal {entity} list contains a non-object row")
    return rows


def _verify_modal_drained(
    *, timeout_seconds: float = MAX_DRAIN_VERIFY_SECONDS, post_exit: bool = False
) -> dict[str, Any]:
    """Run both read-only drain commands independently within a 90s budget.

    Modal 1.5.0 can keep this caller's ephemeral app visible until ``modal run``
    exits. The local-entrypoint check permits one ephemeral E7 row but rejects
    deployed apps, stale/non-caller active apps, and any active container.
    ``--verify-drained`` is post-exit: terminal zero-task rows are accepted,
    while active, deployed, ephemeral, or task-bearing E7 rows are rejected.
    """
    try:
        requested_timeout = float(timeout_seconds)
    except (TypeError, ValueError):
        requested_timeout = math.nan
    if not math.isfinite(requested_timeout) or requested_timeout <= 0:
        return {"status": "DRAIN_CHECK_FAILED", "verified": False, "failure_message": "timeout must be finite and positive"}
    # This check has a fixed upper bound and never runs with less than the
    # required 90 seconds total / 45 seconds per independent CLI attempt.
    budget = MAX_DRAIN_VERIFY_SECONDS
    cli = shutil.which("modal") or "modal"
    commands = (
        ("containers", [cli, "container", "list", "--json"]),
        ("apps", [cli, "app", "list", "--json"]),
    )
    started = time.monotonic()
    results: dict[str, dict[str, Any]] = {}
    for entity, command in commands:
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=budget / len(commands),
            )
        except subprocess.TimeoutExpired:
            results[entity] = {"failure_type": "TimeoutError", "failure_message": f"modal {entity} list exceeded its independent CLI timeout"}
            continue
        except OSError as exc:
            results[entity] = {"failure_type": type(exc).__name__, "failure_message": str(exc)[:300]}
            continue
        if completed.returncode != 0:
            results[entity] = {
                "failure_type": "ModalCLIError",
                "returncode": int(completed.returncode),
                "failure_message": f"modal {entity} list exited unsuccessfully",
            }
        else:
            results[entity] = {"stdout": completed.stdout}

    elapsed = time.monotonic() - started
    failures = [
        {"entity": entity, **result}
        for entity, result in results.items()
        if "failure_type" in result
    ]
    container_count: int | None = None
    deployed_e7_count = 0
    non_caller_active_e7_count = 0
    ephemeral_caller_e7_count = 0
    e7_app_row_count = 0
    nonzero_e7_task_row_count = 0
    post_exit_forbidden_e7_row_count = 0

    try:
        if "stdout" in results.get("containers", {}):
            container_rows = _modal_json_rows(results["containers"]["stdout"], entity="container")
            terminal_states = {"stopped", "terminated", "completed", "cancelled", "canceled", "failed", "finished", "inactive"}

            def row_state(row: Mapping[str, Any]) -> str:
                raw_state = row.get("status", row.get("state", row.get("phase", "")))
                if isinstance(raw_state, Mapping):
                    raw_state = raw_state.get("name", raw_state.get("value", ""))
                return str(raw_state).strip().casefold()

            # The CLI container list is active-only; rows without a terminal
            # marker remain active, including unknown states.
            container_count = sum(1 for row in container_rows if row_state(row) not in terminal_states)
        if "stdout" in results.get("apps", {}):
            app_rows = _modal_json_rows(results["apps"]["stdout"], entity="app")
            terminal_states = {"stopped", "terminated", "completed", "cancelled", "canceled", "failed", "finished", "inactive"}
            active_states = {"running", "active", "pending", "starting", "created", "provisioning", "initializing", "deployed", "detached", "deploying", "published"}
            for row in app_rows:
                identity = " ".join(str(row.get(key, "")) for key in ("name", "app_name", "description", "id")).casefold()
                normalized_identity = re.sub(r"[^a-z0-9]+", "-", identity)
                is_e7_app = APP_NAME.casefold() in identity or ("r06a" in normalized_identity and "e7" in normalized_identity)
                if not is_e7_app:
                    continue
                e7_app_row_count += 1
                try:
                    task_count = int(row.get("tasks", 0) or 0)
                except (TypeError, ValueError) as exc:
                    raise DataContractError("modal app list has an invalid E7 task count") from exc
                if task_count < 0:
                    raise DataContractError("modal app list has a negative E7 task count")
                if task_count > 0:
                    nonzero_e7_task_row_count += 1
                state = row_state(row)
                ephemeral = state == "ephemeral" or bool(row.get("ephemeral")) or bool(row.get("is_ephemeral"))
                deployed = state in {"deployed", "published"} or bool(row.get("deployed")) or bool(row.get("is_deployed"))
                if deployed:
                    deployed_e7_count += 1
                    continue
                if post_exit and not (state in terminal_states and task_count == 0 and not ephemeral):
                    post_exit_forbidden_e7_row_count += 1
                if state in terminal_states and not ephemeral:
                    continue
                if ephemeral:
                    ephemeral_caller_e7_count += 1
                elif state in active_states:
                    non_caller_active_e7_count += 1
                else:
                    raise DataContractError("modal app list has an E7 row with an unrecognized state")
    except DataContractError as exc:
        failures.append({"entity": "json_validation", "failure_type": type(exc).__name__, "failure_message": str(exc)})

    if container_count and container_count > 0:
        failures.append({"entity": "containers", "failure_type": "DrainViolation", "failure_message": f"{container_count} active container row(s) remain"})
    if deployed_e7_count > 0:
        failures.append({"entity": "apps", "failure_type": "DrainViolation", "failure_message": f"{deployed_e7_count} deployed E7 app(s) remain"})
    if non_caller_active_e7_count > 0:
        failures.append({"entity": "apps", "failure_type": "DrainViolation", "failure_message": f"{non_caller_active_e7_count} non-caller active E7 app(s) remain"})
    if ephemeral_caller_e7_count > 1:
        failures.append({"entity": "apps", "failure_type": "DrainViolation", "failure_message": f"{ephemeral_caller_e7_count} active ephemeral E7 apps remain"})
    if nonzero_e7_task_row_count > 0:
        failures.append({"entity": "apps", "failure_type": "DrainViolation", "failure_message": f"{nonzero_e7_task_row_count} E7 app row(s) still have tasks"})
    if post_exit and post_exit_forbidden_e7_row_count > 0:
        failures.append({"entity": "apps", "failure_type": "PostExitAppVisible", "failure_message": f"{post_exit_forbidden_e7_row_count} active, deployed, ephemeral, or task-bearing E7 app row(s) remain after CLI exit"})

    success = (
        not failures
        and container_count == 0
        and deployed_e7_count == 0
        and non_caller_active_e7_count == 0
        and ephemeral_caller_e7_count <= 1
        and nonzero_e7_task_row_count == 0
        and (not post_exit or post_exit_forbidden_e7_row_count == 0)
    )
    if success:
        status = (
            "VERIFIED_ZERO_ACTIVE_CONTAINERS_AND_APPS"
            if ephemeral_caller_e7_count == 0
            else "VERIFIED_ZERO_BILLABLE_CONTAINERS_AND_STALE_APPS"
        )
        return {
            "status": status,
            "verified": True,
            "active_container_count": container_count,
            "running_e7_app_count": deployed_e7_count + non_caller_active_e7_count + ephemeral_caller_e7_count,
            "deployed_e7_app_count": deployed_e7_count,
            "non_caller_active_e7_app_count": non_caller_active_e7_count,
            "ephemeral_caller_apps_pending_cli_exit": ephemeral_caller_e7_count,
            "nonzero_e7_task_row_count": nonzero_e7_task_row_count,
            "post_exit_forbidden_e7_row_count": post_exit_forbidden_e7_row_count,
            "post_exit_verification": post_exit,
            "elapsed_seconds": elapsed,
            "timeout_seconds": budget,
            "per_cli_attempt_timeout_seconds": budget / len(commands),
        }
    status = "DRAIN_CHECK_TIMEOUT" if any(item.get("failure_type") == "TimeoutError" for item in failures) else "DRAIN_CHECK_FAILED"
    return {
        "status": status,
        "verified": False,
        "active_container_count": container_count,
        "running_e7_app_count": deployed_e7_count + non_caller_active_e7_count + ephemeral_caller_e7_count,
        "deployed_e7_app_count": deployed_e7_count,
        "non_caller_active_e7_app_count": non_caller_active_e7_count,
        "ephemeral_caller_apps_pending_cli_exit": ephemeral_caller_e7_count,
        "nonzero_e7_task_row_count": nonzero_e7_task_row_count,
        "post_exit_forbidden_e7_row_count": post_exit_forbidden_e7_row_count,
        "post_exit_verification": post_exit,
        "elapsed_seconds": elapsed,
        "timeout_seconds": budget,
        "per_cli_attempt_timeout_seconds": budget / len(commands),
        "failures": failures,
    }


def _run_modal_job() -> dict[str, Any]:
    started = time.time()
    started_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    cache_result: dict[str, Any] = {"status": "NOT_STARTED", "wall_seconds": 0.0}
    preflight_result: dict[str, Any] = {"status": "SKIPPED", "wall_seconds": 0.0}
    gpu_results: list[dict[str, Any]] = []
    final_results: list[dict[str, Any]] = []
    artifact_downloads: list[dict[str, Any]] = []
    credit_observation: dict[str, Any] | None = None
    orchestration_failure: dict[str, str] | None = None
    drain_result: dict[str, Any] = {"status": "NOT_RUN", "verified": False}
    try:
        if modal is None:
            raise RuntimeError("Modal SDK unavailable; use --dry-run-manifest for offline validation")
        if str(getattr(modal, "__version__", "")) != EXPECTED_MODAL_VERSION:
            raise RuntimeError(f"Modal {EXPECTED_MODAL_VERSION} is required; found {getattr(modal, '__version__', 'unknown')}")
        image_uploads = _image_upload_records(PROJECT_ROOT)
        account_image_upload_bytes(image_uploads)
        cache_started = time.perf_counter()
        try:
            cache_result = cache_e7_models.remote()
        except Exception as exc:
            cache_result = {"status": "REMOTE_CALL_FAILURE", "failure_type": type(exc).__name__, "failure_message": str(exc)[:500], "wall_seconds": time.perf_counter() - cache_started}
        if cache_result.get("status") == "VERIFIED_OR_DOWNLOADED":
            preflight_started = time.perf_counter()
            try:
                preflight_result = preflight_e7_volume.remote()
            except Exception as exc:
                preflight_result = {"status": "REMOTE_CALL_FAILURE", "failure_type": type(exc).__name__, "failure_message": str(exc)[:500], "wall_seconds": time.perf_counter() - preflight_started}

        credit_stopped = False
        for variant in (tuple(VARIANTS) if preflight_result.get("status") == "READY" else ()):
            attempt_id = f"{int(time.time())}_{uuid.uuid4().hex[:10]}"
            base_revision = str(cache_result["models"][variant]["resolved_commit_sha"])
            fold0: Mapping[str, Any] | None = None
            variant_stopped = False
            chunks = ([0], [1, 2], [3, 4])
            for chunk_idx, chunk in enumerate(chunks):
                prior_variant_seconds = _gpu_seconds_recorded(gpu_results, variant=variant)
                remaining_variant = max(0.0, MAX_VARIANT_GPU_SECONDS - prior_variant_seconds)
                if remaining_variant <= 0:
                    gpu_results.append({"status": "TIMING_STOP", "variant": variant, "folds": list(chunk), "timing_stop": {"reason": "variant_gpu_budget_exhausted_before_dispatch"}, "gpu_invocation_wall_seconds": 0.0})
                    variant_stopped = True
                    break
                if chunk != [0]:
                    if fold0 is None:
                        variant_stopped = True
                        break
                    expected_fold_seconds = max(
                        float(fold0["projected_five_fold_seconds_with_reserve"]) / 5.0,
                        float(fold0["fold_wall_seconds"]) * BILLING_RESERVE_MULTIPLIER,
                    )
                    chunk_forecast = len(chunk) * expected_fold_seconds + CHUNK_FLUSH_MARGIN_SECONDS
                    if chunk_forecast > MAX_CHUNK_FORECAST_SECONDS or chunk_forecast > remaining_variant:
                        gpu_results.append({
                            "status": "TIMING_STOP",
                            "variant": variant,
                            "folds": list(chunk),
                            "timing_stop": {
                                "reason": "chunk_or_variant_forecast",
                                "chunk_forecast_seconds": chunk_forecast,
                                "remaining_variant_gpu_seconds": remaining_variant,
                            },
                            "gpu_invocation_wall_seconds": 0.0,
                        })
                        variant_stopped = True
                        break

                completed_variants = {
                    str(item.get("variant"))
                    for item in final_results
                    if item.get("status") == "ALL_FOLDS_SEALED_AND_EVALUATED"
                }
                pending_seconds = _pending_e7_gpu_seconds(
                    variant,
                    remaining_variant,
                    completed_variants,
                    remaining_chunks_for_variant=len(chunks) - chunk_idx,
                )
                try:
                    credit_observation = _credit_observation_from_environment(
                        root=PROJECT_ROOT,
                        current_run_actual_gpu_seconds=_gpu_seconds_recorded(gpu_results),
                        pending_gpu_seconds=pending_seconds,
                    )
                except DataContractError as exc:
                    gpu_results.append({
                        "status": "CREDIT_STOP",
                        "variant": variant,
                        "folds": list(chunk),
                        "failure_type": type(exc).__name__,
                        "failure_message": str(exc),
                        "gpu_invocation_wall_seconds": 0.0,
                    })
                    credit_stopped = True
                    variant_stopped = True
                    break
                call = _invoke_gpu_remote(
                    run_e7_fold_chunk,
                    variant=variant,
                    folds=chunk,
                    attempt_id=attempt_id,
                    base_revision=base_revision,
                    remaining_variant_gpu_seconds=remaining_variant,
                )
                gpu_results.append(call)
                if call.get("status") != "CHUNK_COMMITTED":
                    variant_stopped = True
                    break
                if chunk == [0]:
                    fold_results = call.get("fold_results", [])
                    if len(fold_results) != 1:
                        variant_stopped = True
                        break
                    fold0 = fold_results[0]
                    if (
                        float(fold0.get("projected_five_fold_seconds_with_reserve", math.inf)) > MAX_VARIANT_GPU_SECONDS
                        or float(fold0.get("peak_reserved_gib", math.inf)) > MAX_RESERVED_GPU_GIB
                    ):
                        variant_stopped = True
                        break

            committed_folds = sorted(
                fold
                for result in gpu_results
                if result.get("variant") == variant
                for fold in result.get("folds", [])
                if isinstance(fold, int)
            )
            if credit_stopped:
                break
            if variant_stopped or committed_folds != [0, 1, 2, 3, 4] or fold0 is None:
                continue

            config_digest = str(fold0["config_digest"])
            # Preserve sealed fold outputs locally before aggregate scoring can
            # raise a metrics contract error.
            try:
                fold_bundle = export_e7_variant_artifacts.remote(
                    variant, attempt_id, config_digest, include_aggregate=False
                )
                fold_download = _persist_downloaded_e7_artifacts(fold_bundle, root=PROJECT_ROOT)
                artifact_downloads.append({"phase": "folds_before_postprocessing", **fold_download})
            except Exception as exc:
                final_results.append({"status": "FOLD_DOWNLOAD_FAILURE", "variant": variant, "attempt_id": attempt_id, "failure_type": type(exc).__name__, "failure_message": str(exc)[:500]})
                continue

            try:
                aggregate = assemble_e7_variant.remote(variant, attempt_id, config_digest, base_revision)
            except Exception as exc:
                aggregate = {"status": "REMOTE_CALL_FAILURE", "variant": variant, "attempt_id": attempt_id, "failure_type": type(exc).__name__, "failure_message": str(exc)[:500]}
            try:
                aggregate_bundle = export_e7_variant_artifacts.remote(
                    variant, attempt_id, config_digest, include_aggregate=True
                )
                aggregate_download = _persist_downloaded_e7_artifacts(aggregate_bundle, root=PROJECT_ROOT)
                artifact_downloads.append({"phase": "aggregates_after_scoring", **aggregate_download})
                aggregate["downloaded_artifacts"] = aggregate_download
                aggregate["final_comparison_report"] = _write_final_comparison_report(aggregate_download)
                if (
                    aggregate.get("status") == "ALL_FOLDS_SEALED_AND_EVALUATED"
                    and aggregate_download.get("aggregate_status") != "ALL_AGGREGATES_SEALED"
                ):
                    aggregate["status"] = "AGGREGATE_DOWNLOAD_INCOMPLETE"
            except Exception as exc:
                aggregate["download_failure"] = {"failure_type": type(exc).__name__, "failure_message": str(exc)[:500]}
                if aggregate.get("status") == "ALL_FOLDS_SEALED_AND_EVALUATED":
                    aggregate["status"] = "ARTIFACT_DOWNLOAD_FAILURE"
            final_results.append(aggregate)
            if aggregate.get("status") != "ALL_FOLDS_SEALED_AND_EVALUATED":
                continue
    except Exception as exc:
        orchestration_failure = {"failure_type": type(exc).__name__, "failure_message": str(exc)[:500]}
    finally:
        completed = time.time()
        completed_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(completed))
        try:
            _append_cost_ledger(
                started_at_utc=started_iso,
                completed_at_utc=completed_iso,
                cache_result=cache_result,
                preflight_result=preflight_result,
                gpu_results=gpu_results,
                final_results=final_results,
                credit_observation=credit_observation,
            )
        except Exception as exc:
            if orchestration_failure is None:
                orchestration_failure = {"failure_type": "CostLedgerAppendFailure", "failure_message": str(exc)[:500]}
        try:
            drain_result = _verify_modal_drained()
        except Exception as exc:
            drain_result = {
                "status": "DRAIN_CHECK_FAILED",
                "verified": False,
                "failure_type": type(exc).__name__,
                "failure_message": str(exc)[:500],
            }

    completed_variant_names = [
        str(item.get("variant"))
        for item in final_results
        if item.get("status") == "ALL_FOLDS_SEALED_AND_EVALUATED"
    ]
    if orchestration_failure is not None:
        summary_status = "ORCHESTRATION_FAILURE"
    elif len(completed_variant_names) == len(VARIANTS):
        summary_status = "COMPLETED"
    elif cache_result.get("status") != "VERIFIED_OR_DOWNLOADED":
        summary_status = "CACHE_FAILURE"
    elif preflight_result.get("status") != "READY":
        summary_status = "PREFLIGHT_FAILURE"
    else:
        summary_status = "INCOMPLETE"
    summary = {
        "status": summary_status,
        "started_at_utc": started_iso,
        "completed_at_utc": completed_iso,
        "cache": cache_result,
        "preflight": preflight_result,
        "gpu_invocations": gpu_results,
        "completed_variants": final_results,
        "artifact_downloads": artifact_downloads,
        "orchestration_failure": orchestration_failure,
        "container_drain_check": drain_result,
        **_scope_metadata(),
    }
    print(json.dumps({
        "status": summary_status,
        "orchestration_failure": orchestration_failure,
        "cache": {
            "status": cache_result.get("status"),
            "failure_message": cache_result.get("failure_message"),
        },
        "preflight": {
            "status": preflight_result.get("status"),
            "failure_message": preflight_result.get("failure_message"),
        },
        "completed_variants": completed_variant_names,
        "gpu_invocation_count": sum("gpu_invocation_wall_seconds" in item for item in gpu_results),
        "gpu_failures": [
            {
                "variant": r.get("variant"),
                "folds": r.get("folds"),
                "status": r.get("status"),
                "failure_type": r.get("failure_type"),
                "failure_message": r.get("failure_message"),
            }
            for r in gpu_results
            if r.get("status") != "CHUNK_COMMITTED"
        ],
        "completed_variants_summary": [
            {
                "variant": r.get("variant"),
                "status": r.get("status"),
                "failure_type": r.get("failure_type"),
                "failure_message": r.get("failure_message"),
            }
            for r in final_results
        ],
        "container_drain_check": drain_result,
    }, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)
    return summary


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-manifest", "--dry-run", action="store_true")
    mode.add_argument("--verify-drained", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_drained:
        result = _verify_modal_drained(post_exit=True)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        return 0 if result.get("verified") is True else 1
    print(json.dumps(dry_run_manifest(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


def _create_modal_app(modal: Any) -> Any:
    """Construct an app with automatic source upload explicitly disabled."""
    return modal.App(APP_NAME, include_source=False)


if modal is not None:
    app = _create_modal_app(modal)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0",
            "huggingface_hub==0.30.2", "numpy==2.2.2", "pandas==2.2.3",
            "pyarrow==19.0.1", "scikit-learn==1.6.1", "scipy==1.15.1",
            "sentencepiece==0.2.0", "protobuf==5.29.3", "safetensors==0.5.3",
        )
        .env({"PYTHONPATH": "/root/src:/root/src/whatsllm/experiments/r06a"})
    )
    # Exactly one shared image is used by all CPU/GPU functions. This loop is
    # the complete add_local_file set accounted by the dry-run manifest.
    if bool(modal.is_local()):
        for image_name, records in _image_upload_records(PROJECT_ROOT).items():
            if image_name != "shared":
                raise DataContractError(f"unconfigured Modal image upload set: {image_name}")
            for record in records:
                local_path = PROJECT_ROOT / record.path
                remote_path = f"/root/{record.path}"
                IMAGE = IMAGE.add_local_file(str(local_path), remote_path=remote_path, copy=False)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def cache_e7_models() -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return _cache_e7_models_remote()
        except Exception as exc:
            return {"status": "REMOTE_FAILURE", "failure_type": type(exc).__name__, "failure_message": str(exc)[:500], "wall_seconds": time.perf_counter() - started}

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def preflight_e7_volume() -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return _preflight_e7_volume_remote()
        except Exception as exc:
            return {"status": "REMOTE_FAILURE", "failure_type": type(exc).__name__, "failure_message": str(exc)[:500], "wall_seconds": time.perf_counter() - started}

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e7_fold_chunk(
        variant: str,
        folds: Sequence[int],
        attempt_id: str,
        base_revision: str,
        remaining_variant_gpu_seconds: float,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = _run_e7_fold_chunk_remote(variant, folds, attempt_id, base_revision, remaining_variant_gpu_seconds)
            result["gpu_invocation_wall_seconds"] = time.perf_counter() - started
            return result
        except Exception as exc:
            return {
                "status": "REMOTE_FAILURE",
                "variant": variant,
                "folds": list(folds),
                "failure_type": type(exc).__name__,
                "failure_message": str(exc)[:500],
                "gpu_invocation_wall_seconds": time.perf_counter() - started,
                **_scope_metadata(),
            }

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def export_e7_variant_artifacts(
        variant: str,
        attempt_id: str,
        config_digest: str,
        *,
        include_aggregate: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return _export_e7_variant_artifacts_remote(
                variant,
                attempt_id,
                config_digest,
                include_aggregate=include_aggregate,
            )
        except Exception as exc:
            return {
                "status": "REMOTE_FAILURE",
                "variant": variant,
                "attempt_id": attempt_id,
                "failure_type": type(exc).__name__,
                "failure_message": str(exc)[:500],
                "wall_seconds": time.perf_counter() - started,
            }

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def assemble_e7_variant(variant: str, attempt_id: str, config_digest: str, base_revision: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return _assemble_e7_variant_remote(variant, attempt_id, config_digest, base_revision)
        except Exception as exc:
            return {"status": "REMOTE_FAILURE", "variant": variant, "failure_type": type(exc).__name__, "failure_message": str(exc)[:500], "wall_seconds": time.perf_counter() - started}

    @app.local_entrypoint()
    def modal_r06a_wave2_e7_encoder_refinement() -> dict[str, Any]:
        return _run_modal_job()
else:
    app = None
    MODEL_VOLUME = None
    IMAGE = None
    cache_e7_models = None
    preflight_e7_volume = None
    run_e7_fold_chunk = None
    assemble_e7_variant = None
    export_e7_variant_artifacts = None


def main(argv: Sequence[str] | None = None) -> int:
    return _local_cli(argv)


if __name__ == "__main__" and any(flag in sys.argv for flag in ("--dry-run-manifest", "--dry-run", "--verify-drained")):
    raise SystemExit(main())
