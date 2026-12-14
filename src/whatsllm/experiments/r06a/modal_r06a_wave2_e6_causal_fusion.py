"""NTL-R06A Wave-2 E6 causal fusion, implemented as an offline-safe Modal job.

Only ``--dry-run-manifest`` and ``--verify-drained`` are available from a normal local Python process.
All real tokenization audits, model downloads, fitting, inference and cold
reloads are Modal container functions.  The 320-token fallback is admitted
only when it covers every Dev row.  L2-SP follows E7: average the normalized
penalty over trainable two-dimensional weights; exclude bias and norm vectors.
The adapter is installed only after the exact FP32 export size has been
computed from the frozen projection shapes.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DataContractError(ValueError):
    """Raised when an E6 input, model, artifact, or budget contract fails."""


class TimingBudgetExceeded(RuntimeError):
    """Raised when an inclusive fold or Modal invocation reaches its cap."""


CAP_BYTES = 10_000_000
MAX_ADAPTER_ARTIFACT_BYTES = 90_000_000
FOLD_SECONDS_CAP = 780
CHUNK_FORECAST_SECONDS_CAP = 2_550
MODAL_TIMEOUT_SECONDS = 2_700
MODAL_DRAIN_CLI_TIMEOUT_SECONDS = 45
FIVE_FOLD_SECONDS_CAP = 3_975
MAX_RESERVED_GIB = 42.0
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
EXPECTED_DEV_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
VOLUME_NAME = "whatsllm-r06-cache"
VOLUME_MOUNT = "/vol"
APP_NAME = "whatsllm-r06a-wave2-e6-causal-fusion"
DOWNLOAD_MANIFEST_PATH = "/vol/models/r06a_wave2_e6_download_manifest.json"
L40S_USD_PER_HOUR = 1.99
BILLING_RESERVE_MULTIPLIER = 1.15
OBSERVED_FORMULA_TO_REAL_MULTIPLIER = 1.25
WAVE2_GPU_RAW_CEILING_USD = 10.50
REAL_SOFT_STOP_USD = 27.50
REAL_HARD_STOP_USD = 28.50
MIN_CREDIT_BUFFER_USD = 1.50
BALANCE_MAX_AGE_SECONDS = 86400
CPU_VARIANT_COST_RESERVE_USD = 0.15
GLOBAL_SEED = 20261207
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_DROPOUT = 0.05
TARGET_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EFFECTIVE_BATCH_SIZE = 32
MICROBATCH_SIZE = 4
GRAD_ACCUMULATION = 8
LENGTH_BUCKET_WINDOW = 128
STAGE1_UPDATES = 124
STAGE2_UPDATES = 46
STAGE1_WARMUP_UPDATES = 13
STAGE2_WARMUP_UPDATES = 5
STAGE1_EPOCHS = 1
STAGE2_EPOCHS = 2
L2SP_COEFFICIENT = 0.01
UPLOAD_RELATIVE_PATHS = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
)
# These are the exact package files imported directly or transitively by the
# runner and metrics module. Modal source auto-mounting is disabled.
CODE_RELATIVE_PATHS = (
    "src/whatsllm/__init__.py",
    "src/whatsllm/schema.py",
    "src/whatsllm/csv_utils.py",
    "src/whatsllm/split.py",
    "src/whatsllm/lockbox.py",
    "src/whatsllm/metrics.py",
    "src/whatsllm/experiments/__init__.py",
    "src/whatsllm/experiments/r06a/__init__.py",
    "src/whatsllm/experiments/r06a/modal_r06a_wave2_e6_causal_fusion.py",
)
REMOTE_BASE_PACKAGES = (
    "numpy==2.2.2", "pandas==2.2.3", "pyarrow==19.0.1", "huggingface_hub==0.30.2",
    "safetensors==0.5.3", "scikit-learn==1.6.1", "scipy==1.15.1",
    "sentencepiece==0.2.0", "protobuf==5.29.3",
)
REMOTE_PYTHON_PACKAGES = (*REMOTE_BASE_PACKAGES, "transformers==4.51.3", "torch==2.6.0", "accelerate==1.6.0")
REMOTE_PYTHONPATH = "/root/src:/root/src/whatsllm/experiments/r06a"
APPROVED_RELATIVE_PATHS = frozenset((*UPLOAD_RELATIVE_PATHS, *CODE_RELATIVE_PATHS))
MODEL_SPECS: dict[str, dict[str, str]] = {
    "e6a": {
        "experiment_id": "E6a_qwen3_8b_causal_fusion",
        "repo_id": "Qwen/Qwen3-8B-Base",
        "cache_key": "qwen3_8b_base",
        "canonical_local_path": "/vol/models/qwen3-8b-base",
    },
    "e6b": {
        "experiment_id": "E6b_olmo2_1124_7b_causal_fusion",
        "repo_id": "allenai/OLMo-2-1124-7B",
        "cache_key": "olmo2_1124_7b",
        "canonical_local_path": "/vol/models/olmo2-1124-7b",
    },
}
WAVE1_GROUP_MEMBERS: dict[str, tuple[tuple[str, str], ...]] = {
    "G1_lexical": (("R06_D2_b03_p1p2_2to1", "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet"),),
    "G2_modernbert": (
        ("R06_D2_modernbert_p1p2_2to1_l4", "runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet"),
        ("E1a_modernbert_large_d2_512", "runs/NTL-R06A/E1a_modernbert_large_d2_512/oof.parquet"),
        ("E1b_modernbert_large_h4_conf_512", "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet"),
        ("E4_hier_margin", "runs/NTL-R06A/E4_hier_margin/oof.parquet"),
        ("E5_span_uid_fusion", "runs/NTL-R06A/E5_span_uid_fusion/oof.parquet"),
    ),
    "G3_deberta": (("E1c_deberta_v3_large_d2_512", "runs/NTL-R06A/E1c_deberta_v3_large_d2_512/oof.parquet"),),
    "G4_causal_lora": (("E2a_qwen3_4b_lora_d2_512", "runs/NTL-R06A/E2a_qwen3_4b_lora_d2_512/oof.parquet"),),
    "G5_uid90": (
        ("M7B_tri_90_lr", "runs/NTL-R06A/M7B_tri_90/oof_lr.parquet"),
        ("M7B_tri_90_hgb", "runs/NTL-R06A/M7B_tri_90/oof_hgb.parquet"),
    ),
    "G6_byte_ngram": (("M7C0_byte_C0", "runs/NTL-R06A/M7C0_byte_C0/oof.parquet"),),
    "G7_gen_shared_trunk": (
        ("M7C1_qwen3_1p7b_C1n_l40s", "runs/NTL-R06A/M7C1_qwen3_1p7b_C1n_l40s/oof.parquet"),
        ("M7C2_qwen3_1p7b_discrim_l40s", "runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s/oof.parquet"),
    ),
}
E2A_OOF_RELATIVE = "runs/NTL-R06A/E2a_qwen3_4b_lora_d2_512/oof.parquet"
# Frozen Wave-1 OOFs are accepted only at these paths and byte digests. The
# old OOFs intentionally lack some newer metadata/identity fields; their
# per-file adapters below preserve those frozen layouts without weakening E6's
# own Arrow schema. The 2.1923 B03_D2 result is retained as a historical
# discrepancy note; the digest-pinned file reproduces 2.1775 through the
# repository metric and 2.1672 after explicit 1e-12 clipping.
WAVE1_OOF_SHA256_BY_PATH = {
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet": "10263a46379991eb8e1427fb8dcb26dc866d1f2b7c7c9f3bb2adba799814bd55",
    "runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet": "0354988409e8b8ce77cf2c4480a2bd952f05dc017a986c33e96640b12257cbd6",
    "runs/NTL-R06A/E1a_modernbert_large_d2_512/oof.parquet": "74f6c9d285aa861c434f0a5f31aee7aa8854ec5a3d97973d2f3d1210c6369dac",
    "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet": "5dd2eac13d06461c259a5c87ab9a368f004b042992de4be3e9ca9991b6b9acbd",
    "runs/NTL-R06A/E4_hier_margin/oof.parquet": "3f932740f5c929938cff67a38297b14a9b3d1eaa21f4e2a6ff2493e27766fedd",
    "runs/NTL-R06A/E5_span_uid_fusion/oof.parquet": "3cbc2f133c3f6c38acfc26794d4fef5e6e8d4742ff0a2bc62c499e7ffc3b8cad",
    "runs/NTL-R06A/E1c_deberta_v3_large_d2_512/oof.parquet": "1efd5c9a99d501915e649da69aaa9327bbd02974a91b7f4904aaa899c000a1a6",
    E2A_OOF_RELATIVE: "4d4db34b1c3f30ef7d8557240198c7cd4c169c0b990a6fc66dddde6c183307cf",
    "runs/NTL-R06A/M7B_tri_90/oof_lr.parquet": "e33bd9b8bbe6288a4afac1adde711c599c8f492e51b33dc639887bca7aba636e",
    "runs/NTL-R06A/M7B_tri_90/oof_hgb.parquet": "6450ad6236d6efaee27c078f4586676521dc40224cee07e0de1c32f77f21bead",
    "runs/NTL-R06A/M7C0_byte_C0/oof.parquet": "e958e4546c0bce7bbbbb3097553884a305b08a500023ba523258dfabbc20b7a5",
    "runs/NTL-R06A/M7C1_qwen3_1p7b_C1n_l40s/oof.parquet": "b7d320b2553d575b53cf63677ae8476cea5cf7964123edf43454d10c474720a5",
    "runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s/oof.parquet": "9ee2e5a43ff2f8530f3ecdb242811e4bb1ac7ffc97bc7498ee2ad9d0f24b33d2",
}
WAVE1_OOF_SCHEMA_ADAPTERS = {
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet": {"fold_columns": ("dev_fold",), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet": {"fold_columns": ("fold",), "probability_columns": "indexed", "pred_model_required": True},
    "runs/NTL-R06A/E1a_modernbert_large_d2_512/oof.parquet": {"fold_columns": ("r06_dev_fold", "fold"), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet": {"fold_columns": ("r06_dev_fold", "fold"), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/E4_hier_margin/oof.parquet": {"fold_columns": ("r06_dev_fold", "fold"), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/E5_span_uid_fusion/oof.parquet": {"fold_columns": ("r06_dev_fold", "fold"), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/E1c_deberta_v3_large_d2_512/oof.parquet": {"fold_columns": ("r06_dev_fold", "fold"), "probability_columns": "canonical", "pred_model_required": True},
    E2A_OOF_RELATIVE: {"fold_columns": ("r06_dev_fold",), "probability_columns": "canonical", "pred_model_required": False},
    "runs/NTL-R06A/M7B_tri_90/oof_lr.parquet": {"fold_columns": ("dev_fold",), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/M7B_tri_90/oof_hgb.parquet": {"fold_columns": ("dev_fold",), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/M7C0_byte_C0/oof.parquet": {"fold_columns": ("dev_fold",), "probability_columns": "canonical", "pred_model_required": True},
    "runs/NTL-R06A/M7C1_qwen3_1p7b_C1n_l40s/oof.parquet": {"fold_columns": ("r06_dev_fold",), "probability_columns": "canonical", "pred_model_required": False},
    "runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s/oof.parquet": {"fold_columns": ("r06_dev_fold",), "probability_columns": "canonical", "pred_model_required": False},
}
LEGACY_B03_D2_LOG_LOSS = 2.1923342312198155
EXPECTED_B03_D2_EVALUATE_PREDICTIONS_LOG_LOSS = 2.177502499414166
EXPECTED_B03_D2_CLIPPED_LOG_LOSS = 2.1672466091171674
EXPECTED_WAVE1_EQUAL_METRICS = {"balanced_accuracy_18": 0.4122222222222222, "multi_class_log_loss": 1.7618096502505922, "macro_f1": 0.3984037183691089}


def _resolve_project_root() -> Path:
    """Resolve local source root or the approved ``/root`` Modal data root.

    A Modal image places this file under ``/root/src/whatsllm/...``. The
    approved split file is the root discriminator; parent lookup is bounded
    so alternate Modal source layouts cannot raise IndexError.
    """
    remote_split = Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv")
    if remote_split.is_file():
        return Path("/root")
    parents = Path(__file__).resolve().parents
    source_root = parents[4] if len(parents) > 4 else Path("/")
    if source_root == Path("/"):
        return Path("/root") if remote_split.is_file() else Path("/")
    return source_root


PROJECT_ROOT = _resolve_project_root()
if Path("/root/src/whatsllm").is_dir():
    sys.path.insert(0, "/root/src")
elif (PROJECT_ROOT / "src").is_dir():
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    from whatsllm.schema import CANONICAL_LABELS
except ModuleNotFoundError:  # Import remains usable for isolated helper tests.
    CANONICAL_LABELS = tuple(
        "claude-fable-5 claude-opus-4-6 claude-opus-4-8 claude-opus-5 "
        "claude-sonnet-5 gemini-3.1-pro-preview gemini-3.6-flash gemini-3.7-flash "
        "gemini-3.8-flash glm-5.3 glm-5.3-flash gpt-5.5 gpt-5.6-luna "
        "gpt-5.6-sol gpt-5.6-terra gpt-6-astra kimi-k3 qwen3.8-max"
    ).split()

try:
    import modal  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Local synthetic tests need no Modal SDK.
    modal = None  # type: ignore[assignment]

MODEL_VOLUME = None


@dataclass(frozen=True)
class UploadManifestEntry:
    relative_path: str
    size_bytes: int
    mount: str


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
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_regular_file(root: Path, relative_path: str) -> Path:
    root = root.resolve(strict=True)
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise DataContractError(f"upload path is not relative and contained: {relative_path}")
    candidate = root / relative
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        try:
            mode = cursor.lstat().st_mode
        except OSError as exc:
            raise DataContractError(f"approved upload is missing: {relative_path}") from exc
        if stat.S_ISLNK(mode):
            raise DataContractError(f"symlink in approved upload path: {relative_path}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DataContractError(f"upload path escapes the project root: {relative_path}") from exc
    if not stat.S_ISREG(resolved.stat().st_mode):
        raise DataContractError(f"Modal upload must be a regular file: {relative_path}")
    if resolved.suffix.casefold() != ".py" and relative_path.startswith("src/"):
        raise DataContractError("only .py files under src/whatsllm may be uploaded")
    return resolved


def build_upload_manifest(project_root: Path = PROJECT_ROOT) -> list[UploadManifestEntry]:
    """Count every explicit file copy in both Modal images for one job."""
    entries: list[UploadManifestEntry] = []
    for mount in ("cpu_image_file", "gpu_image_file"):
        for relative in UPLOAD_RELATIVE_PATHS + CODE_RELATIVE_PATHS:
            path = _safe_regular_file(project_root, relative)
            entries.append(UploadManifestEntry(relative, int(path.stat().st_size), mount))
    validate_upload_manifest(entries)
    return entries


def validate_upload_manifest(entries: Sequence[UploadManifestEntry | Mapping[str, Any]]) -> None:
    """Reject paths, mount types, or implicit files outside the exact allowlist."""
    if isinstance(entries, (str, bytes)):
        raise DataContractError("upload manifest must be a sequence of file entries")
    observed: list[tuple[str, str]] = []
    for item in entries:
        if isinstance(item, UploadManifestEntry):
            relative, mount = item.relative_path, item.mount
        elif isinstance(item, Mapping):
            relative, mount = str(item.get("relative_path", "")), str(item.get("mount", ""))
        else:
            raise DataContractError("upload manifest entries must be mappings or UploadManifestEntry values")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or relative not in APPROVED_RELATIVE_PATHS:
            raise DataContractError(f"unapproved Modal upload path: {relative}")
        if mount not in {"cpu_image_file", "gpu_image_file"}:
            raise DataContractError(f"unapproved Modal mount type: {mount}")
        observed.append((relative, mount))
    expected = [
        (path, mount)
        for mount in ("cpu_image_file", "gpu_image_file")
        for path in UPLOAD_RELATIVE_PATHS + CODE_RELATIVE_PATHS
    ]
    if sorted(observed) != sorted(expected):
        raise DataContractError("upload manifest does not match the exact explicit and implicit file roster")


def account_upload_bytes(file_sizes: Iterable[int], *, cap_bytes: int = CAP_BYTES) -> int:
    """Sum every transmitted file occurrence and reject aggregate >= cap."""
    if cap_bytes <= 0:
        raise ValueError("upload byte cap must be positive")
    sizes = [int(value) for value in file_sizes]
    if any(value < 0 for value in sizes):
        raise DataContractError("upload file sizes cannot be negative")
    total = sum(sizes)
    if total >= cap_bytes:
        raise DataContractError(f"aggregate Modal upload is {total} bytes; must be < {cap_bytes}")
    return total


def planned_cost() -> dict[str, Any]:
    seconds = FIVE_FOLD_SECONDS_CAP
    raw = seconds / 3600.0 * L40S_USD_PER_HOUR
    reserved = raw * BILLING_RESERVE_MULTIPLIER
    return {
        "variant_gpu_seconds_cap": seconds,
        "two_variant_gpu_seconds_cap": 2 * seconds,
        "gpu_rate_usd_per_hour": L40S_USD_PER_HOUR,
        "two_variant_raw_gpu_cost_usd": 2 * raw,
        "two_variant_gpu_cost_with_15pct_reserve_usd": 2 * reserved,
        "wave2_raw_gpu_ceiling_usd": WAVE2_GPU_RAW_CEILING_USD,
        "cpu_cache_audit_cost": "recorded separately from actual Modal CPU wall time; platform rate is not assumed",
    }


def dry_run_manifest(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Build an offline-only upload and cost plan without reading data contents."""
    entries = build_upload_manifest(project_root)
    total = account_upload_bytes(entry.size_bytes for entry in entries)
    return {
        "format": "ntl_r06a_wave2_e6_causal_fusion_manifest_v1",
        "volume": VOLUME_NAME,
        "models": {key: {k: v for k, v in spec.items() if k != "canonical_local_path"} for key, spec in MODEL_SPECS.items()},
        "approved_uploads": [asdict(entry) for entry in entries],
        "aggregate_upload_bytes": total,
        "upload_bytes_by_image": {
            mount.removesuffix("_image_file"): sum(entry.size_bytes for entry in entries if entry.mount == mount)
            for mount in ("cpu_image_file", "gpu_image_file")
        },
        "modal_image": {
            "include_source": False,
            "pythonpath": REMOTE_PYTHONPATH,
            "packages": list(REMOTE_PYTHON_PACKAGES),
        },
        "upload_cap_bytes_exclusive": CAP_BYTES,
        "upload_headroom_bytes": CAP_BYTES - 1 - total,
        "planned_cost": planned_cost(),
        "functions": {
            "cache_and_audit": {"cpu": 2, "timeout": 1800, "single_use_containers": True, "min_containers": 0, "max_containers": 1, "scaledown_window": 2},
            "fold0_preflight": {"gpu": "L40S", "timeout": MODAL_TIMEOUT_SECONDS, "single_use_containers": True, "min_containers": 0, "max_containers": 1, "scaledown_window": 2},
            "fold_chunks": {"gpu": "L40S", "timeout": MODAL_TIMEOUT_SECONDS, "single_use_containers": True, "min_containers": 0, "max_containers": 1, "scaledown_window": 2},
            "aggregate_after_local_fold_pull": {"cpu": 2, "timeout": 900, "single_use_containers": True, "min_containers": 0, "max_containers": 1, "scaledown_window": 2},
        },
        "recipes": {"default_max_content_tokens": 512, "reduced_max_content_tokens": 320, "effective_batch": EFFECTIVE_BATCH_SIZE, "microbatch": MICROBATCH_SIZE, "gradient_accumulation": GRAD_ACCUMULATION},
        "timing_gates": {"fold0_inclusive_seconds": FOLD_SECONDS_CAP, "five_folds_plus_probes_seconds": FIVE_FOLD_SECONDS_CAP, "chunk_forecast_seconds": CHUNK_FORECAST_SECONDS_CAP, "modal_timeout_seconds": MODAL_TIMEOUT_SECONDS, "peak_reserved_gib": MAX_RESERVED_GIB},
        "scope": _scope_metadata(),
        "no_local_modal_call": True,
        "no_local_model_download_or_training": True,
        "no_pickle_or_joblib": True,
    }


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-manifest", action="store_true")
    mode.add_argument("--verify-drained", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_drained:
        result = _check_modal_cli_container_drain(verify_drained=True)
    else:
        result = dry_run_manifest()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


def enforce_elapsed_budget(
    started_at: float,
    cap_seconds: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    label: str = "operation",
) -> float:
    """Check an inclusive wall-clock cap; equality is a stop, not an admit."""
    elapsed = float(clock()) - float(started_at)
    if elapsed >= float(cap_seconds):
        raise TimingBudgetExceeded(f"{label} reached {elapsed:.3f}s; inclusive cap is {cap_seconds}s")
    return elapsed


def enforce_next_fold_variant_budget(
    invocation_started: float,
    remaining_variant_gpu_seconds: float,
    projected_next_fold_seconds: float,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """Abort before a fold if its measured chunk time plus forecast exhausts the variant cap."""
    values = (remaining_variant_gpu_seconds, projected_next_fold_seconds)
    if not all(math.isfinite(float(value)) for value in values):
        raise DataContractError("remaining variant GPU budget and next-fold forecast must be finite")
    if not 0.0 < float(remaining_variant_gpu_seconds) <= FIVE_FOLD_SECONDS_CAP:
        raise DataContractError("remaining variant GPU budget is outside the registered five-fold cap")
    if float(projected_next_fold_seconds) <= 0.0:
        raise DataContractError("next-fold forecast must be positive")
    elapsed = float(clock()) - float(invocation_started)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise DataContractError("variant GPU wall clock produced an invalid elapsed duration")
    if elapsed + float(projected_next_fold_seconds) >= float(remaining_variant_gpu_seconds):
        raise TimingBudgetExceeded(
            "actual chunk wall time plus projected next fold reaches the remaining variant GPU budget"
        )
    return elapsed


def _check_runtime_budgets(
    invocation_started: float,
    fold_started: float | None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    enforce_elapsed_budget(invocation_started, CHUNK_FORECAST_SECONDS_CAP, clock=clock, label="Modal invocation")
    if fold_started is not None:
        enforce_elapsed_budget(fold_started, FOLD_SECONDS_CAP, clock=clock, label="fold")


def content_token_ids(tokenizer: Any, text: str, *, max_length: int) -> list[int]:
    """Apply the shared no-special-token, right-truncated content policy."""
    if max_length not in {320, 512}:
        raise DataContractError("E6 supports only the registered 512 and 320 token recipes")
    token_ids = tokenizer.encode(str(text), add_special_tokens=False)
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    result = [int(value) for value in token_ids[:max_length]]
    if not result:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            raise DataContractError("zero-content text requires the actual tokenizer's EOS fallback")
        result = [int(eos)]
    return result


def length_bucketed_order(lengths: Sequence[int], *, seed: int, window: int = LENGTH_BUCKET_WINDOW) -> np.ndarray:
    if window <= 0:
        raise ValueError("length bucket window must be positive")
    values = np.asarray(lengths, dtype=np.int64)
    if values.ndim != 1 or np.any(values <= 0):
        raise DataContractError("all E6 content sequences must have positive token length")
    shuffled = np.random.default_rng(int(seed)).permutation(len(values))
    ordered: list[int] = []
    for start in range(0, len(shuffled), window):
        chunk = shuffled[start : start + window].tolist()
        ordered.extend(sorted(chunk, key=lambda index: (int(values[index]), index)))
    return np.asarray(ordered, dtype=np.int64)


def compute_d2_weights(
    official_labels: Sequence[str], external_labels: Sequence[str],
    *, canonical_labels: Sequence[str] = CANONICAL_LABELS,
) -> np.ndarray:
    """Use the Section-2 2:1 official/external class-mass formula in FP64."""
    official = np.asarray([str(value) for value in official_labels], dtype=object)
    external = np.asarray([str(value) for value in external_labels], dtype=object)
    labels = tuple(map(str, canonical_labels))
    if len(labels) != 18 or not len(official) or not len(external):
        raise DataContractError("D2 weights require 18 canonical labels and both sources")
    if set(official).difference(labels) or set(external).difference(labels):
        raise DataContractError("D2 weights received a non-canonical label")
    n = len(official) + len(external)
    result = np.empty(n, dtype=np.float64)
    for label in labels:
        off_mask = official == label
        ext_mask = external == label
        if not off_mask.any() or not ext_mask.any():
            raise DataContractError(f"D2 source support is incomplete for {label}")
        result[: len(official)][off_mask] = 2.0 * n / (54.0 * int(off_mask.sum()))
        result[len(official) :][ext_mask] = n / (54.0 * int(ext_mask.sum()))
        off_mass = result[: len(official)][off_mask].sum(dtype=np.float64)
        ext_mass = result[len(official) :][ext_mask].sum(dtype=np.float64)
        if not math.isclose(float(off_mass / ext_mass), 2.0, rel_tol=0.0, abs_tol=1e-12):
            raise DataContractError(f"D2 official/external mass ratio is invalid for {label}")
    if not math.isclose(float(result.sum(dtype=np.float64)), float(n), rel_tol=0.0, abs_tol=1e-9):
        raise DataContractError("D2 row weights do not sum to the actual fit-set size")
    return result


def stage_training_indices(n_official: int, n_external: int, stage: int) -> np.ndarray:
    """Stage 1 is official+admitted external; Stage 2 is official-only."""
    if n_official <= 0 or n_external < 0 or stage not in {1, 2}:
        raise DataContractError("invalid E6 stage training partition")
    if stage == 1:
        return np.arange(n_official + n_external, dtype=np.int64)
    return np.arange(n_official, dtype=np.int64)


def _projection_paths(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    pieces = path.split(".")
    parent = root
    for piece in pieces[:-1]:
        parent = getattr(parent, piece)
    return parent, pieces[-1]


def resolve_transformer_blocks(model: nn.Module) -> tuple[str, Sequence[nn.Module]]:
    candidates = (
        "layers", "model.layers", "transformer.blocks", "model.transformer.blocks",
        "decoder.layers", "transformer.h", "model.decoder.layers",
    )
    for candidate in candidates:
        current: Any = model
        try:
            for component in candidate.split("."):
                current = getattr(current, component)
        except AttributeError:
            continue
        if isinstance(current, (nn.ModuleList, nn.Sequential, list, tuple)) and len(current):
            return candidate, current
    raise DataContractError("base transformer does not expose a supported ordered decoder block list")


def _find_projection(block: nn.Module, target: str, block_index: int) -> tuple[str, nn.Linear]:
    candidates = [
        (name, module) for name, module in block.named_modules()
        if name and name.rsplit(".", 1)[-1] == target and isinstance(module, nn.Linear)
    ]
    if len(candidates) != 1:
        raise DataContractError(
            f"block {block_index} must expose exactly one linear {target}; found {len(candidates)}"
        )
    return candidates[0]


def _top12_projection_plan(model: nn.Module) -> tuple[str, Sequence[nn.Module], list[tuple[int, str, nn.Linear]]]:
    block_path, blocks = resolve_transformer_blocks(model)
    if len(blocks) < 12:
        raise DataContractError(f"E6 requires at least 12 transformer blocks; found {len(blocks)}")
    plan: list[tuple[int, str, nn.Linear]] = []
    for index in range(len(blocks) - 12, len(blocks)):
        block = blocks[index]
        for target in TARGET_NAMES:
            relative, projection = _find_projection(block, target, index)
            plan.append((index, relative, projection))
    if len(plan) != 12 * 7:
        raise AssertionError("top-12 LoRA plan does not contain exactly 84 linear replacements")
    return block_path, blocks, plan


def adapter_head_size_formula(model: nn.Module, *, hidden_size: int | None = None) -> int:
    """Return exact FP32 tensor bytes before allocating adapters or the head."""
    _, _, plan = _top12_projection_plan(model)
    if hidden_size is None:
        hidden_size = int(getattr(model.config, "hidden_size", getattr(model.config, "d_model", 0)))
    if hidden_size <= 0:
        raise DataContractError("causal base config has no valid hidden size")
    adapter_values = sum(LORA_RANK * (int(module.in_features) + int(module.out_features)) for _, _, module in plan)
    # 64xH attention projection, 64-vector, 18xH classifier, 18 biases,
    # LayerNorm gamma/beta and seven fusion/pooling logits.
    head_values = 84 * int(hidden_size) + 89
    return 4 * (adapter_values + head_values)


class LoRALinear(nn.Module):
    """Pure-PyTorch FP32 LoRA around a frozen base projection."""

    def __init__(self, base_linear: nn.Linear, *, rank: int = LORA_RANK, alpha: float = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError("LoRALinear requires a torch.nn.Linear target")
        if rank != 16 or alpha != 32.0 or not 0.0 <= dropout < 1.0:
            raise DataContractError("E6 LoRA must use r=16, alpha=32 and a valid dropout")
        base_linear.requires_grad_(False)
        self.base_linear = base_linear
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout))
        device = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_linear.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, self.rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_linear(inputs)
        adapter_input = self.lora_dropout(inputs).to(dtype=torch.float32)
        delta = F.linear(F.linear(adapter_input, self.lora_A), self.lora_B) * self.scaling
        return base_output + delta.to(dtype=base_output.dtype)


def install_top12_lora(model: nn.Module, *, max_artifact_bytes: int = MAX_ADAPTER_ARTIFACT_BYTES) -> tuple[str, ...]:
    """Freeze the backbone, size-check, then replace seven projections in top 12 blocks."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    size_estimate = adapter_head_size_formula(model)
    if size_estimate > max_artifact_bytes:
        raise DataContractError(f"adapter+head estimate {size_estimate} exceeds {max_artifact_bytes} bytes")
    block_path, blocks, plan = _top12_projection_plan(model)
    names: list[str] = []
    for block_index, relative, base_linear in plan:
        block = blocks[block_index]
        parent, leaf = _projection_paths(block, relative)
        if getattr(parent, leaf) is not base_linear:
            raise DataContractError("projection identity changed while preparing top-12 replacement plan")
        setattr(parent, leaf, LoRALinear(base_linear))
        names.append(f"{block_path}.{block_index}.{relative}")
    if len(names) != 84 or len({name.rsplit(".", 1)[-1] for name in names}) != 7:
        raise AssertionError("exactly 12 blocks x seven unique targets must be wrapped")
    model.config.use_cache = False
    model.config.output_hidden_states = False
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise DataContractError("base transformer lacks gradient checkpointing support")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tuple(names)


class CausalFusionHead(nn.Module):
    """Last-four softmax fusion with masked mean/attention/last pooling."""

    def __init__(self, hidden_size: int, num_labels: int = 18):
        super().__init__()
        if hidden_size <= 0 or num_labels != 18:
            raise ValueError("E6 head requires a positive hidden size and 18 labels")
        self.layer_mix_logits = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.pool_gate_logits = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.attention_projection = nn.Linear(hidden_size, 64, bias=False, dtype=torch.float32)
        self.attention_vector = nn.Linear(64, 1, bias=False, dtype=torch.float32)
        self.layer_norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.dropout = nn.Dropout(0.10)
        self.classifier = nn.Linear(hidden_size, num_labels, dtype=torch.float32)
        for module in (self.attention_projection, self.attention_vector, self.classifier):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.ones_(self.layer_norm.weight)
        nn.init.zeros_(self.layer_norm.bias)

    def layer_mix_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_mix_logits.float(), dim=0)

    def pool_gate_weights(self) -> torch.Tensor:
        return torch.softmax(self.pool_gate_logits.float(), dim=0)

    @staticmethod
    def _effective_mask(attention_mask: torch.Tensor, content_mask: torch.Tensor | None) -> torch.Tensor:
        active = attention_mask.to(dtype=torch.bool)
        content = active if content_mask is None else active & content_mask.to(dtype=torch.bool)
        if torch.any(~active.any(dim=1)):
            raise DataContractError("every text requires at least one active token")
        empty = ~content.any(dim=1)
        if bool(empty.any()):
            first_active = active.to(dtype=torch.int64).argmax(dim=1)
            rows = torch.arange(active.shape[0], device=active.device)[empty]
            content = content.clone()
            content[rows] = False
            content[rows, first_active[empty]] = True
        return content

    def forward(
        self,
        last_four_hidden_states: Sequence[torch.Tensor] | torch.Tensor,
        attention_mask: torch.Tensor,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(last_four_hidden_states, torch.Tensor):
            states = last_four_hidden_states
        else:
            if len(last_four_hidden_states) != 4:
                raise DataContractError("fusion head requires exactly the last four block outputs")
            states = torch.stack(tuple(last_four_hidden_states), dim=0)
        if states.ndim != 4 or states.shape[0] != 4:
            raise DataContractError("last-four hidden states must have shape 4 x batch x tokens x hidden")
        active = self._effective_mask(attention_mask, content_mask)
        mixed = torch.einsum("l,lbth->bth", self.layer_mix_weights(), states.float())
        mask = active.to(dtype=torch.float32)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_pool = (mixed * mask.unsqueeze(-1)).sum(dim=1) / count
        attention_scores = self.attention_vector(torch.tanh(self.attention_projection(mixed))).squeeze(-1)
        attention_scores = attention_scores.masked_fill(~active, torch.finfo(attention_scores.dtype).min)
        attention_weights = torch.softmax(attention_scores.float(), dim=1)
        attention_pool = torch.einsum("bt,bth->bh", attention_weights, mixed)
        positions = torch.arange(active.shape[1], device=active.device).expand_as(active)
        last_index = positions.masked_fill(~active, -1).max(dim=1).values
        last_pool = mixed[torch.arange(mixed.shape[0], device=mixed.device), last_index]
        gates = self.pool_gate_weights()
        pooled = gates[0] * mean_pool + gates[1] * attention_pool + gates[2] * last_pool
        return self.classifier(self.dropout(self.layer_norm(pooled.float()))).float()


def _adapter_modules(model: nn.Module) -> dict[str, LoRALinear]:
    result = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    if len(result) != 84:
        raise DataContractError(f"adapted backbone must contain exactly 84 LoRALinear modules; found {len(result)}")
    return result


def trainable_named_parameters(model: nn.Module, head: CausalFusionHead) -> dict[str, nn.Parameter]:
    result: dict[str, nn.Parameter] = {}
    for module_name, module in _adapter_modules(model).items():
        result[f"adapter.{module_name}.lora_A"] = module.lora_A
        result[f"adapter.{module_name}.lora_B"] = module.lora_B
    result.update({f"head.{name}": parameter for name, parameter in head.named_parameters()})
    if any(parameter.dtype != torch.float32 for parameter in result.values()):
        raise DataContractError("every E6 adapter and fusion-head master parameter must be FP32")
    if any(not parameter.requires_grad for parameter in result.values()):
        raise DataContractError("an E6 adapter or head parameter is unexpectedly frozen")
    return result


def trainable_parameter_formula(model: nn.Module, head: CausalFusionHead) -> int:
    modules = _adapter_modules(model)
    adapter_count = sum(module.rank * (module.base_linear.in_features + module.base_linear.out_features) for module in modules.values())
    head_count = sum(parameter.numel() for parameter in head.parameters())
    formula = adapter_count + head_count
    actual = sum(parameter.numel() for parameter in trainable_named_parameters(model, head).values())
    if formula != actual:
        raise DataContractError(f"adapter/head tensor formula {formula} differs from actual {actual}")
    return formula


def exact_adapter_head_bytes(model: nn.Module, head: CausalFusionHead) -> int:
    return 4 * trainable_parameter_formula(model, head)


def _reset_adapters_and_head(model: nn.Module, head: CausalFusionHead, seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    with torch.no_grad():
        for module in _adapter_modules(model).values():
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            module.lora_B.zero_()
        for module in (head.attention_projection, head.attention_vector, head.classifier):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        head.layer_mix_logits.zero_()
        head.pool_gate_logits.zero_()
        head.layer_norm.weight.fill_(1.0)
        head.layer_norm.bias.zero_()


def _adapter_head_state(model: nn.Module, head: CausalFusionHead) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in _adapter_modules(model).items():
        state[f"adapter.{name}.lora_A"] = module.lora_A.detach().to(device="cpu", dtype=torch.float32).contiguous()
        state[f"adapter.{name}.lora_B"] = module.lora_B.detach().to(device="cpu", dtype=torch.float32).contiguous()
    state.update({f"head.{name}": value.detach().to(device="cpu", dtype=torch.float32).contiguous() for name, value in head.state_dict().items()})
    if any(not key.startswith(("adapter.", "head.")) for key in state):
        raise DataContractError("frozen base tensors are forbidden in the E6 export")
    if sum(value.numel() for value in state.values()) * 4 != exact_adapter_head_bytes(model, head):
        raise DataContractError("adapter/head export tensors differ from the exact size formula")
    return state


def export_adapter_head(model: nn.Module, head: CausalFusionHead, *, max_bytes: int = MAX_ADAPTER_ARTIFACT_BYTES) -> bytes:
    expected_bytes = exact_adapter_head_bytes(model, head)
    if expected_bytes > max_bytes:
        raise DataContractError(f"adapter/head tensor bytes {expected_bytes} exceed {max_bytes}")
    try:
        from safetensors.torch import save
    except ModuleNotFoundError as exc:
        raise DataContractError("safetensors is required for the non-executable E6 export") from exc
    payload = save(_adapter_head_state(model, head))
    if len(payload) > max_bytes:
        raise DataContractError(f"final safetensors artifact is {len(payload)} bytes; limit is {max_bytes}")
    return payload


def load_adapter_head_payload(payload: bytes, model: nn.Module, head: CausalFusionHead) -> None:
    """Load only safetensors adapter/head keys; never accept a base checkpoint."""
    try:
        from safetensors.torch import load
        loaded = load(payload)
    except (ModuleNotFoundError, ValueError, RuntimeError) as exc:
        raise DataContractError("E6 adapter/head artifact is not valid safetensors") from exc
    expected = _adapter_head_state(model, head)
    if set(loaded) != set(expected) or any(not key.startswith(("adapter.", "head.")) for key in loaded):
        raise DataContractError("adapter/head safetensors keys differ from the allowlist")
    modules = _adapter_modules(model)
    with torch.no_grad():
        for name, module in modules.items():
            for suffix, parameter in (("lora_A", module.lora_A), ("lora_B", module.lora_B)):
                key = f"adapter.{name}.{suffix}"
                value = loaded[key]
                if value.dtype != torch.float32 or tuple(value.shape) != tuple(parameter.shape):
                    raise DataContractError(f"adapter tensor shape or dtype mismatch for {key}")
                parameter.copy_(value.to(device=parameter.device))
        head_state = {}
        for name, parameter in head.state_dict().items():
            key = f"head.{name}"
            value = loaded[key]
            if value.dtype != torch.float32 or tuple(value.shape) != tuple(parameter.shape):
                raise DataContractError(f"head tensor shape or dtype mismatch for {key}")
            head_state[name] = value.to(device=parameter.device)
        head.load_state_dict(head_state, strict=True)


def normalized_l2sp_penalty(
    current: Mapping[str, torch.Tensor], anchor: Mapping[str, torch.Tensor], *, coefficient: float = L2SP_COEFFICIENT,
) -> torch.Tensor:
    """E7-style mean normalized 2-D matrix penalty, excluding bias/norm vectors."""
    names = [name for name, value in current.items() if value.ndim >= 2]
    if not names or set(names) != {name for name, value in anchor.items() if value.ndim >= 2}:
        raise DataContractError("L2-SP current and anchor matrix allowlists differ")
    terms = []
    for name in names:
        value = current[name].float()
        fork = anchor[name].to(device=value.device, dtype=torch.float32)
        if value.shape != fork.shape:
            raise DataContractError(f"L2-SP anchor shape differs for {name}")
        denominator = torch.maximum(fork.square().sum(), fork.new_tensor(1e-4 * fork.numel()))
        terms.append((value - fork).square().sum() / denominator)
    return float(coefficient) * torch.stack(terms).mean()


def _capture_last_four(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    block_path, blocks = resolve_transformer_blocks(model)
    del block_path
    if len(blocks) < 4:
        raise DataContractError("at least four blocks are needed for E6 fusion")
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, block in enumerate(blocks[-4:], start=len(blocks) - 4):
        def capture(_module: nn.Module, _inputs: tuple[Any, ...], output: Any, *, key: int = index) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(hidden, torch.Tensor):
                raise DataContractError(f"decoder block {key} did not return a hidden tensor")
            captured[key] = hidden
        handles.append(block.register_forward_hook(capture))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    states = tuple(captured[index] for index in sorted(captured))
    if len(states) != 4:
        raise DataContractError("model forward did not yield all four selected decoder outputs")
    return states


def _padded_batch(
    sequences: Sequence[Sequence[int]], indices: Sequence[int], *, pad_id: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [sequences[int(index)] for index in indices]
    if not rows or any(not row for row in rows):
        raise DataContractError("E6 batches require non-empty content token rows")
    width = max(map(len, rows))
    input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for row_index, row in enumerate(rows):
        input_ids[row_index, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        attention_mask[row_index, : len(row)] = True
    return input_ids, attention_mask


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _set_lora_dropout(model: nn.Module, train: bool) -> None:
    for module in _adapter_modules(model).values():
        module.lora_dropout.train(train)


def _build_optimizer(model: nn.Module, head: CausalFusionHead, *, stage: int) -> tuple[torch.optim.Optimizer, list[nn.Parameter], float, float, int, int]:
    named = trainable_named_parameters(model, head)
    adapter_parameters = [value for name, value in named.items() if name.startswith("adapter.")]
    head_parameters = [value for name, value in named.items() if name.startswith("head.")]
    adapter_lr, head_lr = ((1e-4, 3e-4) if stage == 1 else (2e-5, 5e-5))
    total_steps, warmup = ((STAGE1_UPDATES, STAGE1_WARMUP_UPDATES) if stage == 1 else (STAGE2_UPDATES, STAGE2_WARMUP_UPDATES))
    groups = []
    for kind, parameters, lr in (("adapter", adapter_parameters, adapter_lr), ("head", head_parameters, head_lr)):
        matrices = [parameter for parameter in parameters if parameter.ndim >= 2]
        vectors = [parameter for parameter in parameters if parameter.ndim < 2]
        if matrices:
            groups.append({"params": matrices, "lr": lr, "weight_decay": 0.01, "e6_parameter_kind": kind})
        if vectors:
            groups.append({"params": vectors, "lr": lr, "weight_decay": 0.0, "e6_parameter_kind": kind})
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    trainable = list(named.values())
    return optimizer, trainable, float(adapter_lr), float(head_lr), int(total_steps), int(warmup)


def _lr_scale(update_index: int, total_steps: int, warmup_steps: int) -> float:
    if update_index < warmup_steps:
        return float(update_index + 1) / float(warmup_steps)
    return max(0.0, float(total_steps - update_index) / float(max(1, total_steps - warmup_steps)))


def _run_stage(
    model: nn.Module,
    head: CausalFusionHead,
    sequences: Sequence[Sequence[int]],
    labels: np.ndarray,
    weights: np.ndarray,
    *,
    stage: int,
    seed: int,
    device: torch.device,
    pad_id: int,
    anchor: Mapping[str, torch.Tensor] | None = None,
    max_updates: int | None = None,
    invocation_started: float | None = None,
    fold_started: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    if stage not in {1, 2} or len(sequences) != len(labels) or len(labels) != len(weights):
        raise DataContractError("training rows, labels, weights or stage do not align")
    if stage == 2 and anchor is None:
        raise DataContractError("Stage 2 requires its detached Stage-1 fork anchor")
    if stage == 1 and anchor is not None:
        raise DataContractError("Stage 1 cannot receive a Stage-2 anchor")
    optimizer, trainable, adapter_lr, head_lr, total_steps, warmup = _build_optimizer(model, head, stage=stage)
    if max_updates is not None and not 0 < max_updates <= total_steps:
        raise DataContractError("partial preflight update count must be inside the registered stage schedule")
    label_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)
    # HF gradient checkpointing executes only in train mode. Keep all frozen
    # backbone dropout modules off; the registered LoRA and head dropout stay on.
    model.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()
    head.train()
    _set_lora_dropout(model, True)
    rng_seed = int(seed)
    update_count = 0
    loss_total = 0.0
    padded_tokens_per_update: list[int] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = clock()
    epochs = STAGE1_EPOCHS if stage == 1 else STAGE2_EPOCHS
    scheduled_groups: list[np.ndarray] = []
    for epoch in range(epochs):
        order = length_bucketed_order([len(row) for row in sequences], seed=rng_seed + epoch)
        for group_start in range(0, len(order), EFFECTIVE_BATCH_SIZE):
            scheduled_groups.append(order[group_start : group_start + EFFECTIVE_BATCH_SIZE])
    if len(scheduled_groups) != total_steps:
        raise DataContractError(f"Stage {stage} row counts yield {len(scheduled_groups)} updates; expected {total_steps}")
    if max_updates is None:
        selected_schedule_positions = list(range(total_steps))
    else:
        # Preflight measures short, middle and long length buckets using the
        # production microbatch/backward kernels, while each probe starts from
        # pristine fold weights and is discarded before the real fold.
        selected_schedule_positions = np.rint(np.linspace(0, total_steps - 1, max_updates)).astype(np.int64).tolist()
        if len(set(selected_schedule_positions)) != max_updates:
            raise DataContractError("preflight could not sample distinct scheduled update positions")
    selected_groups = [scheduled_groups[index] for index in selected_schedule_positions]
    for schedule_position, group_indices in zip(selected_schedule_positions, selected_groups):
        if invocation_started is not None:
            _check_runtime_budgets(invocation_started, fold_started, clock=clock)
        denominator = len(group_indices)
        optimizer.zero_grad(set_to_none=True)
        group_weighted_sum = 0.0
        padded_tokens_this_update = 0
        for micro_start in range(0, len(group_indices), MICROBATCH_SIZE):
            selected_indices = group_indices[micro_start : micro_start + MICROBATCH_SIZE]
            input_ids, attention = _padded_batch(sequences, selected_indices, pad_id=pad_id, device=device)
            padded_tokens_this_update += int(input_ids.shape[0] * input_ids.shape[1])
            selected = torch.as_tensor(selected_indices, dtype=torch.long, device=device)
            with _autocast_context(device):
                hidden = _capture_last_four(model, input_ids, attention)
            with torch.autocast(device_type=device.type, enabled=False):
                logits = head(hidden, attention, attention).float()
                per_row = F.cross_entropy(logits, label_tensor[selected], reduction="none")
                weighted_sum = (per_row * weight_tensor[selected]).sum()
                (weighted_sum / float(denominator)).backward()
            group_weighted_sum += float(weighted_sum.detach().cpu())
            del input_ids, attention, selected, hidden, logits, per_row, weighted_sum
        if stage == 2:
            current = trainable_named_parameters(model, head)
            penalty = normalized_l2sp_penalty(current, anchor or {}, coefficient=L2SP_COEFFICIENT)
            penalty.backward()
            del current, penalty
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scale = _lr_scale(int(schedule_position), total_steps, warmup)
        for group in optimizer.param_groups:
            kind = str(group["e6_parameter_kind"])
            group["lr"] = (adapter_lr if kind == "adapter" else head_lr) * scale
        optimizer.step()
        update_count += 1
        loss_total += group_weighted_sum / float(denominator)
        padded_tokens_per_update.append(padded_tokens_this_update)
        if invocation_started is not None:
            _check_runtime_budgets(invocation_started, fold_started, clock=clock)
    if max_updates is None and update_count != total_steps:
        raise DataContractError(f"Stage {stage} expected {total_steps} updates, observed {update_count}")
    if max_updates is not None and update_count != max_updates:
        raise DataContractError(f"Stage {stage} preflight expected {max_updates} updates, observed {update_count}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "stage": stage,
        "updates": int(update_count),
        "scheduled_updates": int(total_steps),
        "scheduled_update_positions": selected_schedule_positions,
        "warmup_updates": int(warmup),
        "seconds": float(clock() - started),
        "mean_weighted_row_loss": float(loss_total / max(update_count, 1)),
        "padded_tokens_per_update": {
            "p50": float(np.percentile(padded_tokens_per_update, 50)),
            "p95": float(np.percentile(padded_tokens_per_update, 95)),
            "max": int(max(padded_tokens_per_update, default=0)),
        },
        "peak_lr_adapter": float(adapter_lr),
        "peak_lr_head": float(head_lr),
    }


def _detached_anchor(model: nn.Module, head: CausalFusionHead) -> dict[str, torch.Tensor]:
    named = trainable_named_parameters(model, head)
    return {name: parameter.detach().clone() for name, parameter in named.items() if parameter.ndim >= 2}


def _encode_rows(tokenizer: Any, texts: Sequence[str], *, max_length: int) -> tuple[list[list[int]], int]:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        raise DataContractError("actual tokenizer has neither pad nor EOS token")
    encoded = [content_token_ids(tokenizer, text, max_length=max_length) for text in texts]
    return encoded, int(pad_id)


def _predict_probabilities(
    model: nn.Module,
    head: CausalFusionHead,
    sequences: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    invocation_started: float | None = None,
    fold_started: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> np.ndarray:
    model.eval()
    head.eval()
    _set_lora_dropout(model, False)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), MICROBATCH_SIZE):
            if invocation_started is not None:
                _check_runtime_budgets(invocation_started, fold_started, clock=clock)
            indices = list(range(start, min(len(sequences), start + MICROBATCH_SIZE)))
            input_ids, attention = _padded_batch(sequences, indices, pad_id=pad_id, device=device)
            with _autocast_context(device):
                hidden = _capture_last_four(model, input_ids, attention)
            with torch.autocast(device_type=device.type, enabled=False):
                logits = head(hidden, attention, attention).float()
                probs = torch.softmax(logits, dim=1)
            values = probs.detach().cpu().numpy().astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                raise DataContractError("E6 produced non-finite probabilities")
            outputs.append(values)
            del input_ids, attention, hidden, logits, probs
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = np.concatenate(outputs, axis=0) if outputs else np.empty((0, 18), dtype=np.float64)
    _validate_probability_matrix(result, expected_rows=len(sequences))
    return result


def _validate_probability_matrix(probabilities: np.ndarray, *, expected_rows: int | None = None) -> None:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 18 or (expected_rows is not None and values.shape[0] != expected_rows):
        raise DataContractError("E6 probabilities must be N x 18 in canonical order")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise DataContractError("E6 probabilities must be finite and within [0,1]")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1e-5):
        raise DataContractError("E6 probability rows must sum to one within 1e-5")


def _make_oof_frame(rows: Any, probabilities: np.ndarray, *, experiment_id: str) -> Any:
    import pandas as pd

    values = np.asarray(probabilities, dtype=np.float64)
    _validate_probability_matrix(values, expected_rows=len(rows))
    result = pd.DataFrame({
        "id": rows["id"].astype(str).to_numpy(),
        "prompt_id": rows["prompt_id"].astype(str).to_numpy(),
        "r06_dev_fold": rows["r06_dev_fold"].astype(int).to_numpy(),
        "model": rows["model"].astype(str).to_numpy(),
    })
    for index, label in enumerate(CANONICAL_LABELS):
        result[f"prob_{label}"] = values[:, index]
    result["pred_model"] = [CANONICAL_LABELS[index] for index in values.argmax(axis=1)]
    columns = ["id", "prompt_id", "r06_dev_fold", "model", "pred_model", *[f"prob_{label}" for label in CANONICAL_LABELS]]
    result = result[columns]
    validate_oof_frame(result, expected_rows=len(rows))
    result.attrs["experiment_id"] = experiment_id
    return result


def validate_oof_frame(frame: Any, *, expected_rows: int | None = None) -> None:
    required = ["id", "prompt_id", "r06_dev_fold", "model", "pred_model", *[f"prob_{label}" for label in CANONICAL_LABELS]]
    if list(frame.columns) != required:
        raise DataContractError("OOF columns must be identity fields followed by canonical prob_ columns")
    if expected_rows is not None and len(frame) != expected_rows:
        raise DataContractError(f"OOF has {len(frame)} rows; expected {expected_rows}")
    if frame["id"].astype(str).duplicated().any():
        raise DataContractError("OOF IDs must be unique")
    if frame[["prompt_id", "r06_dev_fold", "model", "pred_model"]].isna().any().any():
        raise DataContractError("OOF identity and label columns cannot contain nulls")
    if set(frame["model"].astype(str)).difference(CANONICAL_LABELS) or set(frame["pred_model"].astype(str)).difference(CANONICAL_LABELS):
        raise DataContractError("OOF contains a non-canonical truth or predicted label")
    probs = frame[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    _validate_probability_matrix(probs, expected_rows=len(frame))
    expected_pred = np.asarray(CANONICAL_LABELS, dtype=object)[probs.argmax(axis=1)]
    if not np.array_equal(expected_pred.astype(str), frame["pred_model"].astype(str).to_numpy()):
        raise DataContractError("OOF pred_model must be canonical-order argmax with first-label tie breaking")


def _serialize_oof_parquet(frame: Any, *, experiment_id: str) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    validate_oof_frame(frame)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {
        **_scope_metadata(),
        "experiment_id": str(experiment_id),
        "label_order": "|".join(CANONICAL_LABELS),
    }
    existing = dict(table.schema.metadata or {})
    existing.update({key.encode("ascii"): value.encode("utf-8") for key, value in metadata.items()})
    table = table.replace_schema_metadata(existing)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    return buffer.getvalue()


def _validate_oof_parquet_metadata(payload: bytes, *, experiment_id: str) -> None:
    import pyarrow.parquet as pq

    metadata = pq.read_schema(io.BytesIO(payload)).metadata or {}
    expected = {
        **_scope_metadata(),
        "experiment_id": str(experiment_id),
        "label_order": "|".join(CANONICAL_LABELS),
    }
    for key, value in expected.items():
        if metadata.get(key.encode("ascii"), b"").decode("utf-8") != value:
            raise DataContractError(f"Arrow OOF metadata mismatch for {key}")


def metrics_adapter(truth: Any, oof_frame: Any) -> dict[str, Any]:
    """Call evaluate_predictions with ID plus bare canonical probability labels."""
    import pandas as pd
    from whatsllm.metrics import evaluate_predictions

    validate_oof_frame(oof_frame)
    pred = oof_frame[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    probs = oof_frame[["id", *probability_columns]].copy()
    probs.columns = ["id", *CANONICAL_LABELS]
    if list(probs.columns) != ["id", *CANONICAL_LABELS]:
        raise DataContractError("evaluate_predictions needs id + bare canonical label columns")
    result = evaluate_predictions(truth[["id", "model"]].copy(), pred, probs)
    return dict(result)


def _evaluate_probability_matrix(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    import pandas as pd
    from whatsllm.metrics import evaluate_predictions

    values = np.asarray(probabilities, dtype=np.float64)
    _validate_probability_matrix(values, expected_rows=len(truth))
    ids = truth["id"].astype(str).tolist()
    pred = pd.DataFrame({"id": ids, "model": [CANONICAL_LABELS[index] for index in values.argmax(axis=1)]})
    probs = pd.DataFrame(values, columns=list(CANONICAL_LABELS))
    probs.insert(0, "id", ids)
    if list(probs.columns) != ["id", *CANONICAL_LABELS]:
        raise DataContractError("evaluate_predictions requires id + bare canonical labels")
    return dict(evaluate_predictions(truth[["id", "model"]].copy(), pred, probs))


def _probability_metric_views(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    """Keep repository log-loss and explicit 1e-12-clipped log-loss auditable."""
    raw_metrics = _evaluate_probability_matrix(truth, probabilities)
    clipped_probabilities = _clip_probability_rows(probabilities)
    clipped_metrics = _evaluate_probability_matrix(truth, clipped_probabilities)
    return {
        "evaluate_predictions": raw_metrics,
        "clip_1e-12": clipped_metrics,
        "clip_1e-12_probability_sha256": _sha256_bytes(clipped_probabilities.astype("<f8").tobytes()),
    }


def _decode_wave1_metadata_scalar(value: bytes | str | None) -> Any:
    if value is None:
        return None
    text = value.decode("utf-8", errors="strict") if isinstance(value, bytes) else str(value)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _clip_probability_rows(probabilities: np.ndarray, *, epsilon: float = 1e-12) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    _validate_probability_matrix(values)
    clipped = np.clip(values, float(epsilon), 1.0)
    normalized = clipped / clipped.sum(axis=1, keepdims=True)
    _validate_probability_matrix(normalized, expected_rows=len(values))
    return normalized


def _read_volume_comparator(
    relative_path: str, expected_truth: Any, *, volume_root: Path = Path("/vol"),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a frozen comparator only through its path-, SHA-, and schema-pinned adapter."""
    import pyarrow.parquet as pq

    relative = Path(relative_path)
    normalized_relative = relative.as_posix()
    if relative.is_absolute() or ".." in relative.parts:
        raise DataContractError("Wave-1 comparator path must be a registered relative path")
    expected_sha256 = WAVE1_OOF_SHA256_BY_PATH.get(normalized_relative)
    adapter = WAVE1_OOF_SCHEMA_ADAPTERS.get(normalized_relative)
    if expected_sha256 is None or adapter is None:
        raise DataContractError(f"Wave-1 comparator path has no frozen SHA/schema adapter: {normalized_relative}")
    path = volume_root / normalized_relative
    if not path.is_file():
        raise FileNotFoundError(normalized_relative)
    actual_sha256 = _sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise DataContractError(f"Wave-1 comparator SHA-256 differs from frozen manifest: {normalized_relative}")

    metadata = pq.read_metadata(path).metadata or {}
    decoded_metadata = {
        key: _decode_wave1_metadata_scalar(metadata.get(key.encode("ascii")))
        for key in (*_scope_metadata(), "experiment_id", "label_order")
    }
    for key, value in _scope_metadata().items():
        if decoded_metadata[key] != value:
            raise DataContractError(f"Wave-1 comparator scope mismatch for {normalized_relative}: {key}")
    label_order = decoded_metadata["label_order"]
    if label_order is not None:
        if isinstance(label_order, str):
            label_order_values = label_order.split("|")
        elif isinstance(label_order, list):
            label_order_values = list(map(str, label_order))
        else:
            raise DataContractError(f"Wave-1 comparator label_order has an unsupported format: {normalized_relative}")
        if label_order_values != list(CANONICAL_LABELS):
            raise DataContractError(f"Wave-1 comparator label_order differs from canonical order: {normalized_relative}")

    frame = pq.read_table(path).to_pandas()
    expected_rows = len(expected_truth)
    required_identity = {"id", "prompt_id", "model", *adapter["fold_columns"]}
    if not required_identity.issubset(frame.columns):
        raise DataContractError(f"Wave-1 comparator lacks its registered identity columns: {normalized_relative}")
    if len(frame) != expected_rows or frame["id"].astype(str).duplicated().any():
        raise DataContractError(f"Wave-1 comparator must have {expected_rows} unique IDs: {normalized_relative}")
    if adapter["pred_model_required"] and "pred_model" not in frame.columns:
        raise DataContractError(f"Wave-1 comparator lacks its registered pred_model column: {normalized_relative}")
    if "pred_model" in frame.columns and not set(frame["pred_model"].astype(str)).issubset(CANONICAL_LABELS):
        raise DataContractError(f"Wave-1 comparator pred_model contains a non-canonical label: {normalized_relative}")

    indexed = frame.assign(id=frame["id"].astype(str)).set_index("id", drop=False)
    truth_ids = expected_truth["id"].astype(str).tolist()
    if len(set(truth_ids)) != expected_rows or set(indexed.index) != set(truth_ids):
        raise DataContractError(f"Wave-1 comparator ID set differs: {normalized_relative}")
    aligned = indexed.loc[truth_ids].reset_index(drop=True)
    for field in ("prompt_id", "model"):
        expected_values = expected_truth[field].astype(str).tolist()
        if aligned[field].astype(str).tolist() != expected_values:
            raise DataContractError(f"Wave-1 comparator {field} identity differs: {normalized_relative}")
    expected_folds = expected_truth["r06_dev_fold"].astype(int).tolist()
    for field in ("r06_dev_fold", "dev_fold", "fold"):
        if field in aligned.columns and aligned[field].astype(int).tolist() != expected_folds:
            raise DataContractError(f"Wave-1 comparator {field} identity differs: {normalized_relative}")

    if adapter["probability_columns"] == "canonical":
        columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    elif adapter["probability_columns"] == "indexed":
        columns = [f"prob_{index:02d}" for index in range(len(CANONICAL_LABELS))]
    else:
        raise AssertionError(f"unknown Wave-1 schema adapter for {normalized_relative}")
    if not set(columns).issubset(aligned.columns):
        raise DataContractError(f"Wave-1 comparator probability columns differ from its adapter: {normalized_relative}")
    raw = aligned[columns].to_numpy(dtype=np.float64)
    _validate_probability_matrix(raw, expected_rows=expected_rows)
    audit = {
        "relative_path": normalized_relative,
        "sha256": actual_sha256,
        "schema_adapter": {
            "fold_columns": list(adapter["fold_columns"]),
            "probability_columns": adapter["probability_columns"],
            "pred_model": "stored" if "pred_model" in aligned.columns else "derived_from_canonical_probability_argmax",
        },
        "arrow_metadata": {key: value for key, value in decoded_metadata.items() if value is not None},
    }
    return raw, audit


def replay_wave1_equal_pool(
    truth: Any, *, volume_root: Path = Path("/vol"),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rebuild the frozen seven-group equal log pool from registered Volume OOFs."""
    group_logs = []
    audit: dict[str, Any] = {"method": "equal mean of member log probabilities within each frozen group, then equal mean across seven groups", "groups": {}}
    for group_name, members in WAVE1_GROUP_MEMBERS.items():
        member_logs = []
        member_audits = []
        for member_name, relative_path in members:
            raw_probabilities, member_audit = _read_volume_comparator(relative_path, truth, volume_root=volume_root)
            probabilities = _clip_probability_rows(raw_probabilities)
            member_logs.append(np.log(probabilities))
            member_audits.append({"member": member_name, **member_audit})
        group_logp = np.mean(np.stack(member_logs, axis=0), axis=0, dtype=np.float64)
        group_logs.append(group_logp)
        audit["groups"][group_name] = {"members": member_audits, "member_count": len(member_logs)}
    logits = np.mean(np.stack(group_logs, axis=0), axis=0, dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    _validate_probability_matrix(probabilities, expected_rows=len(truth))
    audit["weights"] = {name: 1.0 / len(WAVE1_GROUP_MEMBERS) for name in WAVE1_GROUP_MEMBERS}
    audit["probability_normalization"] = "digest-pinned member rows clip to 1e-12 and renormalize; stable softmax after group log averaging"
    return probabilities, audit


def _evaluate_registered_comparisons(
    truth: Any, stage2: Any, wave1_oof_path: str | None = None, *, volume_root: Path = Path("/vol"),
) -> dict[str, Any]:
    """Compare E6 with SHA-pinned Wave-1 OOFs under both registered LL views."""
    if wave1_oof_path is not None:
        raise DataContractError(
            "a prebuilt Wave-1 pool is not digest-pinned; replay the equal pool from registered member OOFs"
        )
    candidate = stage2[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    try:
        e2a, e2a_audit = _read_volume_comparator(E2A_OOF_RELATIVE, truth, volume_root=volume_root)
    except FileNotFoundError:
        return {"status": "INCOMPLETE_E2A_OOF_MISSING", "expected_volume_path": E2A_OOF_RELATIVE}
    e2a_metrics = _evaluate_probability_matrix(truth, e2a)
    candidate_metrics = _evaluate_probability_matrix(truth, candidate)
    outcome: dict[str, Any] = {
        "e2a_comparator": e2a_audit,
        "e2a_metrics": e2a_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_e6_metric_views": _probability_metric_views(truth, candidate),
        "standalone_gate": {
            "delta_balanced_accuracy_vs_e2a": float(candidate_metrics["balanced_accuracy_18"] - e2a_metrics["balanced_accuracy_18"]),
            "delta_log_loss_vs_e2a": float(candidate_metrics["multi_class_log_loss"] - e2a_metrics["multi_class_log_loss"]),
        },
    }
    outcome["standalone_gate"]["passed"] = bool(
        outcome["standalone_gate"]["delta_balanced_accuracy_vs_e2a"] >= 0.010
        and outcome["standalone_gate"]["delta_log_loss_vs_e2a"] <= 0.0
    )
    try:
        wave1_equal, wave1_audit = replay_wave1_equal_pool(truth, volume_root=volume_root)
        b03_raw, b03_audit = _read_volume_comparator(
            "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet", truth, volume_root=volume_root,
        )
    except FileNotFoundError as exc:
        outcome["wave1_equal_diagnostics"] = {
            "status": "INCOMPLETE_WAVE1_EQUAL_OOF_MISSING",
            "missing_member_path": str(exc),
        }
        return outcome

    wave1_views = _probability_metric_views(truth, wave1_equal)
    b03_views = _probability_metric_views(truth, b03_raw)
    wave1_metrics = wave1_views["evaluate_predictions"]
    eps = 1e-12

    def log_blend(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        logits = 0.8 * np.log(np.clip(left, eps, 1.0)) + 0.2 * np.log(np.clip(right, eps, 1.0))
        logits -= logits.max(axis=1, keepdims=True)
        values = np.exp(logits)
        return values / values.sum(axis=1, keepdims=True)

    candidate_blend = log_blend(wave1_equal, candidate)
    e2a_blend = log_blend(wave1_equal, e2a)
    candidate_blend_metrics = _evaluate_probability_matrix(truth, candidate_blend)
    e2a_blend_metrics = _evaluate_probability_matrix(truth, e2a_blend)
    b03_evaluate_ll = float(b03_views["evaluate_predictions"]["multi_class_log_loss"])
    b03_clipped_ll = float(b03_views["clip_1e-12"]["multi_class_log_loss"])
    outcome["wave1_metric_reconciliation"] = {
        "b03_d2": {
            "comparator": b03_audit,
            "evaluate_predictions_log_loss": b03_evaluate_ll,
            "clip_1e-12_log_loss": b03_clipped_ll,
            "expected_evaluate_predictions_log_loss": EXPECTED_B03_D2_EVALUATE_PREDICTIONS_LOG_LOSS,
            "expected_clip_1e-12_log_loss": EXPECTED_B03_D2_CLIPPED_LOG_LOSS,
            "legacy_reported_log_loss": LEGACY_B03_D2_LOG_LOSS,
            "legacy_minus_digest_pinned_evaluate_predictions_delta": LEGACY_B03_D2_LOG_LOSS - b03_evaluate_ll,
            "note": "The legacy 2.1923 value is retained as a prior-report discrepancy; the digest-pinned B03_D2 OOF reproduces 2.1775 through evaluate_predictions and 2.1672 after 1e-12 clipping.",
        },
        "logpool_7group_equal": {
            "evaluate_predictions": wave1_views["evaluate_predictions"],
            "clip_1e-12": wave1_views["clip_1e-12"],
            "expected_balanced_accuracy_18": EXPECTED_WAVE1_EQUAL_METRICS["balanced_accuracy_18"],
            "expected_log_loss": EXPECTED_WAVE1_EQUAL_METRICS["multi_class_log_loss"],
            "expected_macro_f1": EXPECTED_WAVE1_EQUAL_METRICS["macro_f1"],
        },
    }
    outcome["wave1_equal_diagnostics"] = {
        "status": "COMPLETE",
        "wave1_equal_comparator": wave1_audit,
        "wave1_equal_metrics": wave1_metrics,
        "candidate_e6_metric_views": _probability_metric_views(truth, candidate),
        "wave1_equal_metric_views": wave1_views,
        "candidate_log_blend_weights": {"wave1_equal": 0.8, "candidate": 0.2},
        "candidate_log_blend_metrics": candidate_blend_metrics,
        "candidate_log_blend_metric_views": _probability_metric_views(truth, candidate_blend),
        "delta_balanced_accuracy_vs_wave1_equal": float(candidate_blend_metrics["balanced_accuracy_18"] - wave1_metrics["balanced_accuracy_18"]),
        "delta_log_loss_vs_wave1_equal": float(candidate_blend_metrics["multi_class_log_loss"] - wave1_metrics["multi_class_log_loss"]),
        "e2a_control_log_blend_metrics": e2a_blend_metrics,
        "delta_balanced_accuracy_vs_identical_e2a_addition": float(candidate_blend_metrics["balanced_accuracy_18"] - e2a_blend_metrics["balanced_accuracy_18"]),
        "delta_log_loss_vs_identical_e2a_addition": float(candidate_blend_metrics["multi_class_log_loss"] - e2a_blend_metrics["multi_class_log_loss"]),
    }
    return outcome


def _file_manifest(directory: Path, *, exclude: Iterable[str] = ()) -> dict[str, dict[str, Any]]:
    excluded = set(exclude)
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.iterdir()):
        if path.name in excluded:
            continue
        if path.is_file():
            result[path.name] = {"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    return result


def _fold_manifest_bytes(
    *, experiment_id: str, variant: str, fold: int, config_digest: str,
    files: Mapping[str, bytes], report: Mapping[str, Any],
) -> bytes:
    manifest = {
        "format": "ntl_r06a_wave2_e6_fold_manifest_v1",
        "experiment_id": experiment_id,
        "variant": variant,
        "fold": int(fold),
        "config_digest": config_digest,
        "files": {name: {"size_bytes": len(payload), "sha256": _sha256_bytes(payload)} for name, payload in sorted(files.items())},
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "label_order": list(CANONICAL_LABELS),
        "fit_id_digest": report["fit_id_digest"],
        "predict_id_digest": report["predict_id_digest"],
    }
    return (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_immutable_fold(
    fold_dir: Path,
    files: Mapping[str, bytes],
    *,
    experiment_id: str,
    variant: str,
    fold: int,
    config_digest: str,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Write payloads exclusively and publish the SHA-256 manifest last."""
    if fold_dir.exists() and any(fold_dir.iterdir()):
        raise DataContractError("immutable fold destination already contains data; start a fresh attempt")
    fold_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in sorted(files.items()):
        if Path(name).name != name or name == "artifact_manifest.json":
            raise DataContractError("fold artifacts must be flat safe filenames; manifest is written last")
        with (fold_dir / name).open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    manifest_bytes = _fold_manifest_bytes(
        experiment_id=experiment_id, variant=variant, fold=fold, config_digest=config_digest,
        files=files, report=report,
    )
    with (fold_dir / "artifact_manifest.json").open("xb") as stream:
        stream.write(manifest_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    return json.loads(manifest_bytes.decode("utf-8"))


def verify_immutable_fold(
    fold_dir: Path,
    *,
    experiment_id: str,
    variant: str,
    fold: int,
    config_digest: str,
) -> dict[str, bytes]:
    manifest_path = fold_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise DataContractError("fold has no final artifact manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError("fold artifact manifest is malformed") from exc
    expected_identity = {"experiment_id": experiment_id, "variant": variant, "fold": int(fold), "config_digest": config_digest}
    if any(manifest.get(key) != value for key, value in expected_identity.items()):
        raise DataContractError("fold artifact manifest identity differs from requested configuration")
    for key, value in _scope_metadata().items():
        if manifest.get(key) != value:
            raise DataContractError(f"fold artifact manifest scope differs for {key}")
    records = manifest.get("files")
    if not isinstance(records, dict) or not records:
        raise DataContractError("fold artifact manifest lacks file digests")
    payloads: dict[str, bytes] = {}
    for name, record in records.items():
        path = fold_dir / name
        if not path.is_file():
            raise DataContractError(f"manifest file is missing: {name}")
        payload = path.read_bytes()
        if record.get("size_bytes") != len(payload) or record.get("sha256") != _sha256_bytes(payload):
            raise DataContractError(f"SHA-256 verification failed for {name}")
        payloads[name] = payload
    if "adapter_head.safetensors" not in payloads or len(payloads["adapter_head.safetensors"]) > MAX_ADAPTER_ARTIFACT_BYTES:
        raise DataContractError("fold lacks an in-budget adapter/head safetensors artifact")
    if "fold_oof.parquet" not in payloads:
        raise DataContractError("fold lacks its Stage-2 OOF parquet")
    _validate_oof_parquet_metadata(payloads["fold_oof.parquet"], experiment_id=experiment_id)
    return payloads


def _canonical_json_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(encoded)


def _id_digest(values: Sequence[str]) -> str:
    canonical = "\n".join(sorted(map(str, values))).encode("utf-8")
    return _sha256_bytes(canonical)


def validate_dev_split_join(dev: Any, split_assignments: Any) -> None:
    """Require an exact one-to-one Dev ID/prompt/fold join to the frozen split."""
    fold_column = "fold" if "fold" in split_assignments.columns else "r06_dev_fold"
    if not {"id", "prompt_id", "r06_dev_fold"}.issubset(dev.columns):
        raise DataContractError("Dev projection lacks ID, prompt_id or r06_dev_fold")
    if not {"id", "prompt_id", fold_column}.issubset(split_assignments.columns):
        raise DataContractError("split assignments lack ID, prompt_id or fold")
    if dev[["id", "prompt_id", "r06_dev_fold"]].isna().any().any():
        raise DataContractError("Dev split-join fields cannot contain nulls")
    split = split_assignments[["id", "prompt_id", fold_column]].copy()
    if fold_column != "r06_dev_fold":
        split = split.rename(columns={fold_column: "r06_dev_fold"})
    if split[["id", "prompt_id", "r06_dev_fold"]].isna().any().any():
        raise DataContractError("frozen Dev split-join fields cannot contain nulls")
    split["id"] = split["id"].astype(str)
    split["prompt_id"] = split["prompt_id"].astype(str)
    split["r06_dev_fold"] = split["r06_dev_fold"].astype(int)
    dev_ids = dev["id"].astype(str).tolist()
    if len(set(dev_ids)) != len(dev_ids) or split["id"].duplicated().any():
        raise DataContractError("Dev/split join requires unique IDs on both sides")
    if set(dev_ids) != set(split["id"].tolist()):
        raise DataContractError("Dev projection and frozen assignment IDs differ")
    aligned = split.set_index("id", drop=False).loc[dev_ids].reset_index(drop=True)
    if aligned["prompt_id"].astype(str).tolist() != dev["prompt_id"].astype(str).tolist():
        raise DataContractError("Dev projection prompt IDs differ from frozen split assignments")
    if aligned["r06_dev_fold"].astype(int).tolist() != dev["r06_dev_fold"].astype(int).tolist():
        raise DataContractError("Dev projection folds differ from frozen split assignments")


def _load_remote_inputs() -> tuple[Any, Any, Any, dict[str, str]]:
    """Read only approved Dev-50, admission inputs and split metadata."""
    import pandas as pd
    import pyarrow.parquet as pq

    root = _resolve_project_root()
    dev_path, p1_path, p2_path, admission_path, split_path = [root / value for value in UPLOAD_RELATIVE_PATHS]
    if _sha256_file(dev_path) != EXPECTED_DEV_PROJECTION_SHA256:
        raise DataContractError("Dev-50 projection SHA-256 mismatch")
    if _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise DataContractError("frozen R06 split SHA-256 mismatch")
    projection_metadata = pq.read_metadata(dev_path).metadata or {}
    if projection_metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Dev-50 projection is not bound to the frozen split")
    dev = pq.read_table(dev_path, columns=["id", "prompt_id", "text", "model", "r06_dev_fold"]).to_pandas()
    if len(dev) != 900:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows")
    for column in ("id", "prompt_id", "text", "model"):
        dev[column] = dev[column].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype(int)
    split_assignments = pd.read_csv(split_path, dtype={"id": "string", "prompt_id": "string"})
    if "partition" not in split_assignments.columns:
        raise DataContractError("frozen split file lacks the partition discriminator")
    split_dev = split_assignments.loc[split_assignments["partition"] == "dev_50"]
    validate_dev_split_join(dev, split_dev)
    if dev["id"].duplicated().any() or dev[["prompt_id", "model"]].duplicated().any():
        raise DataContractError("Dev-50 IDs and prompt/label pairs must be unique")
    if set(dev["model"]).difference(CANONICAL_LABELS) or set(dev["model"]) != set(CANONICAL_LABELS):
        raise DataContractError("Dev-50 projection does not contain exactly the canonical labels")
    if dev["prompt_id"].nunique() != 50 or not (dev.groupby("prompt_id").size() == 18).all():
        raise DataContractError("Dev-50 projection must contain 50 prompts x 18 labels")
    prompt_fold_counts = dev.groupby("r06_dev_fold")["prompt_id"].nunique().to_dict()
    row_fold_counts = dev["r06_dev_fold"].value_counts().to_dict()
    if prompt_fold_counts != {fold: 10 for fold in range(5)} or row_fold_counts != {fold: 180 for fold in range(5)}:
        raise DataContractError("frozen outer folds must each hold out 10 prompts / 180 rows")
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    if (
        admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 admission manifest does not authorize this local research run")
    records = admission.get("artifacts")
    if not isinstance(records, list) or len(records) != 2:
        raise DataContractError("admission manifest must name exactly P1 and P2")
    external_frames = []
    input_digests = {"dev_projection": _sha256_file(dev_path), "split_assignments": _sha256_file(split_path), "admission_manifest": _sha256_file(admission_path)}
    for source, path, relative, expected_count in (
        ("P1", p1_path, UPLOAD_RELATIVE_PATHS[1], 2466),
        ("P2", p2_path, UPLOAD_RELATIVE_PATHS[2], 767),
    ):
        matches = [record for record in records if isinstance(record, dict) and record.get("name") == source]
        if len(matches) != 1:
            raise DataContractError(f"admission manifest lacks unique {source} input")
        record = matches[0]
        if record.get("path") != relative or int(record.get("admitted_rows", -1)) != expected_count:
            raise DataContractError(f"admission manifest {source} identity or row count changed")
        digest = _sha256_file(path)
        if digest != record.get("sha256"):
            raise DataContractError(f"admitted {source} SHA-256 mismatch")
        frame = pq.read_table(path, columns=["id", "text", "model", "r03_linked_component_match"]).to_pandas()
        frame = frame.loc[~frame["r03_linked_component_match"].fillna(False).astype(bool)].copy()
        if len(frame) != expected_count:
            raise DataContractError(f"admitted {source} post-exclusion rows differ from the manifest")
        frame["id"] = frame["id"].astype(str)
        frame["text"] = frame["text"].astype(str)
        frame["model"] = frame["model"].astype(str)
        frame["prompt_id"] = ""
        frame["r06_dev_fold"] = -1
        external_frames.append(frame[["id", "prompt_id", "text", "model", "r06_dev_fold"]])
        input_digests[source.lower() + "_parquet"] = digest
    external = pd.concat(external_frames, ignore_index=True)
    if len(external) != 3233 or external["id"].duplicated().any() or set(external["id"]) & set(dev["id"]):
        raise DataContractError("admitted external rows must be 3,233 unique IDs disjoint from Dev-50")
    if set(external["model"]).difference(CANONICAL_LABELS):
        raise DataContractError("admitted external inputs contain a non-canonical label")
    if len(set(external["text"])) != len(external):
        raise DataContractError("duplicate admitted text found in the authorized external pool")
    for fold in range(5):
        validation = dev.loc[dev["r06_dev_fold"] == fold]
        train = dev.loc[dev["r06_dev_fold"] != fold]
        val_text = set(validation["text"])
        if set(train["text"]) & val_text or set(external["text"]) & val_text:
            raise DataContractError(f"duplicate text crosses outer assessment boundary in fold {fold}")
    return dev.reset_index(drop=True), external.reset_index(drop=True), root, input_digests


def _current_file_entries(model_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(model_dir.rglob("*")):
        if path.is_symlink():
            raise DataContractError("HF snapshot cache cannot contain symlinks")
        if path.is_file():
            if path.suffix.casefold() in {".bin", ".pt", ".pth", ".pkl", ".pickle", ".joblib"}:
                raise DataContractError(f"HF cache contains a forbidden pickle-capable weight file: {path.name}")
            entries.append({"path": path.relative_to(model_dir).as_posix(), "size_bytes": int(path.stat().st_size), "sha256": _sha256_file(path)})
    return entries


def _verified_cache_entry(entry: Mapping[str, Any], *, repo_id: str) -> tuple[dict[str, Any], Path] | None:
    if entry.get("repo_id") != repo_id:
        return None
    revision = str(entry.get("resolved_commit_sha", ""))
    recorded = entry.get("files")
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision) or not isinstance(recorded, list) or not recorded:
        return None
    local_path = Path(str(entry.get("local_path", "")))
    try:
        local_path.resolve(strict=True).relative_to(Path("/vol/models").resolve(strict=True))
    except (OSError, ValueError):
        return None
    if not local_path.is_dir():
        return None
    actual = _current_file_entries(local_path)
    actual_map = {item["path"]: item for item in actual}
    expected = {str(item.get("path")): item for item in recorded if isinstance(item, dict)}
    if not expected or set(actual_map) != set(expected):
        return None
    for name, item in expected.items():
        if actual_map[name]["size_bytes"] != item.get("size_bytes") or actual_map[name]["sha256"] != item.get("sha256"):
            return None
    if not any(Path(name).suffix.casefold() == ".safetensors" for name in expected):
        return None
    return dict(entry), local_path


def _find_verified_model(repo_id: str) -> tuple[dict[str, Any], Path] | None:
    """Find an exact verified repo entry in an existing Volume manifest."""
    root = Path("/vol/models")
    if not root.is_dir():
        return None
    for manifest_path in sorted(root.glob("*manifest*.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        models = manifest.get("models", {}) if isinstance(manifest, dict) else {}
        if not isinstance(models, dict):
            continue
        candidates = [value for value in models.values() if isinstance(value, dict) and value.get("repo_id") == repo_id]
        for entry in candidates:
            verified = _verified_cache_entry(entry, repo_id=repo_id)
            if verified is not None:
                return verified
    return None


def _find_existing_unverified_model(spec: Mapping[str, str]) -> bool:
    canonical = Path(spec["canonical_local_path"])
    if canonical.exists():
        return True
    root = Path("/vol/models")
    if not root.is_dir():
        return False
    aliases = {
        "Qwen/Qwen3-8B-Base": {"qwen3-8b-base", "qwen3-8b-base-model"},
        "allenai/OLMo-2-1124-7B": {"olmo2-1124-7b", "olmo-2-1124-7b"},
    }.get(spec["repo_id"], set())
    for path in root.iterdir():
        if path.is_dir() and path.name.casefold() in aliases:
            return True
    return False


def _cache_models_remote() -> dict[str, Any]:
    """Reuse manifest-verified snapshots, otherwise resolve and cache in CPU Modal."""
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download

    root = Path("/vol/models")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(DOWNLOAD_MANIFEST_PATH)
    if manifest_path.is_file():
        try:
            prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing E6 model manifest is malformed; refusing replacement") from exc
        if not isinstance(prior_manifest, dict) or not isinstance(prior_manifest.get("models", {}), dict):
            raise DataContractError("existing E6 model manifest has an invalid shape")
    else:
        prior_manifest = {"format": "ntl_r06a_wave2_e6_download_manifest_v1", "models": {}}
    merged = dict(prior_manifest.get("models", {}))
    verified: dict[str, dict[str, Any]] = {}
    for key, spec in MODEL_SPECS.items():
        found = _find_verified_model(spec["repo_id"])
        if found is None:
            if _find_existing_unverified_model(spec):
                raise DataContractError(f"{spec['repo_id']} files exist in Volume without a valid manifest; refusing overwrite/redownload")
            continue
        entry, local_path = found
        entry["local_path"] = str(local_path)
        verified[key] = entry
    missing = [key for key in MODEL_SPECS if key not in verified]
    if missing:
        os.environ["HF_HOME"] = "/vol/huggingface"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/vol/huggingface/hub"
        api = HfApi()
        for key in missing:
            spec = MODEL_SPECS[key]
            revision = str(api.model_info(spec["repo_id"], revision="main").sha)
            if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
                raise DataContractError(f"Hugging Face did not resolve an immutable commit for {spec['repo_id']}")
            model_dir = Path(spec["canonical_local_path"])
            model_dir.mkdir(parents=True, exist_ok=False)
            snapshot_download(
                repo_id=spec["repo_id"], revision=revision, local_dir=str(model_dir), local_files_only=False,
                allow_patterns=("*.json", "*.safetensors", "*.model", "*.spm", "*.tiktoken", "*.txt", "*.merges", "*.vocab", "*.jinja"),
            )
            files = _current_file_entries(model_dir)
            if not files or not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in files):
                raise DataContractError(f"snapshot for {spec['repo_id']} lacks safetensors weights")
            verified[key] = {
                "repo_id": spec["repo_id"], "resolved_commit_sha": revision,
                "local_path": str(model_dir), "files": files,
            }
    for key, entry in verified.items():
        merged[key] = entry
    manifest = {
        "format": "ntl_r06a_wave2_e6_download_manifest_v1",
        **_scope_metadata(),
        "models": merged,
        "verification": "full SHA-256 and byte size for every cached model file; only safetensors weights",
        "huggingface_hub_version": huggingface_hub.__version__,
    }
    payload = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(payload)
    reread = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_summary = {}
    for key, spec in MODEL_SPECS.items():
        entry = reread["models"].get(key)
        if entry is None:
            # A reused shared entry may be keyed differently in another manifest.
            entry = verified[key]
            reread["models"][key] = entry
        checked = _verified_cache_entry(entry, repo_id=spec["repo_id"])
        if checked is None:
            # Preserve verified shared paths when the E6 manifest key was added above.
            entry["local_path"] = verified[key]["local_path"]
            checked = _verified_cache_entry(entry, repo_id=spec["repo_id"])
        if checked is None:
            raise DataContractError(f"Volume cache verification failed for {spec['repo_id']}")
        model_summary[key] = {
            "repo_id": spec["repo_id"],
            "resolved_commit_sha": checked[0]["resolved_commit_sha"],
            "local_path": str(checked[1]),
            "files_manifest_sha256": _sha256_bytes(json.dumps(checked[0]["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")),
            "file_count": len(checked[0]["files"]),
            "reused_existing_verified_snapshot": key not in missing,
        }
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True) if modal is not None else None
    if volume is not None:
        volume.commit()
    return {"status": "VERIFIED_OR_DOWNLOADED", "models": model_summary, "manifest_sha256": _sha256_file(manifest_path)}


def _verified_e6_manifest() -> dict[str, Any]:
    path = Path(DOWNLOAD_MANIFEST_PATH)
    if not path.is_file():
        raise DataContractError("verified E6 model cache manifest is missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    models = manifest.get("models", {})
    if not isinstance(models, dict):
        raise DataContractError("verified E6 model manifest lacks model records")
    result = {}
    for key, spec in MODEL_SPECS.items():
        entry = models.get(key)
        if not isinstance(entry, dict):
            raise DataContractError(f"E6 manifest lacks {key}")
        verified = _verified_cache_entry(entry, repo_id=spec["repo_id"])
        if verified is None:
            raise DataContractError(f"E6 model files failed manifest SHA verification for {key}")
        result[key] = verified[0]
    return {"manifest": manifest, "models": result, "manifest_sha256": _sha256_file(path)}


def _tokenizer_for(key: str, model_entry: Mapping[str, Any]):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_entry["local_path"]), local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    tokenizer.padding_side = "right"
    return tokenizer


def _length_audit_remote() -> dict[str, Any]:
    """Count untruncated lengths with both actual tokenizers without labels."""
    from transformers import AutoTokenizer

    verified = _verified_e6_manifest()
    dev, external, _, input_digests = _load_remote_inputs()
    dev_text = dev["text"].astype(str).tolist()
    external_texts = external["text"].astype(str).tolist()
    audit: dict[str, Any] = {
        "dev_rows": len(dev_text), "admitted_external_rows": len(external_texts),
        "authenticated_input_digests": input_digests, "models": {},
    }
    for key, spec in MODEL_SPECS.items():
        entry = verified["models"][key]
        tokenizer = AutoTokenizer.from_pretrained(
            entry["local_path"], local_files_only=True, trust_remote_code=False, use_fast=True,
        )
        dev_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in dev_text]
        external_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in external_texts]
        tokenizer_files = [
            item for item in entry["files"]
            if any(marker in str(item["path"]).casefold() for marker in (
                "tokenizer", "vocab", "merges", "sentencepiece", "spiece", "special_tokens",
            ))
        ]
        if not tokenizer_files:
            raise DataContractError(f"verified {spec['repo_id']} snapshot has no identifiable tokenizer files")
        audit["models"][key] = {
            "repo_id": spec["repo_id"],
            "tokenizer_file_manifest": tokenizer_files,
            "tokenizer_file_manifest_sha256": _sha256_bytes(json.dumps(tokenizer_files, sort_keys=True, separators=(",", ":")).encode("utf-8")),
            "dev": {
                "p50": float(np.percentile(dev_lengths, 50)), "p95": float(np.percentile(dev_lengths, 95)),
                "max": int(max(dev_lengths, default=0)), "count_over_320": int(sum(value > 320 for value in dev_lengths)),
                "count_over_512": int(sum(value > 512 for value in dev_lengths)),
            },
            "admitted_external": {
                "p50": float(np.percentile(external_lengths, 50)), "p95": float(np.percentile(external_lengths, 95)),
                "max": int(max(external_lengths, default=0)), "count_over_320": int(sum(value > 320 for value in external_lengths)),
                "count_over_512": int(sum(value > 512 for value in external_lengths)),
            },
            "dev_rows_covered_by_320": bool(all(value <= 320 for value in dev_lengths)),
        }
        del tokenizer
    audit_payload = (json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    audit_sha256 = _sha256_bytes(audit_payload)
    audit_path = Path(f"/vol/runs/NTL-R06A/W2/audits/e6_token_length_audit_{audit_sha256}.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.exists():
        if audit_path.read_bytes() != audit_payload:
            raise DataContractError("immutable E6 tokenizer length audit already exists with different content")
    else:
        with audit_path.open("xb") as stream:
            stream.write(audit_payload)
            stream.flush()
            os.fsync(stream.fileno())
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True) if modal is not None else None
    if volume is not None:
        volume.commit()
    audit["audit_sha256"] = audit_sha256
    audit["audit_path"] = str(audit_path)
    return audit


def _model_and_tokenizer(key: str, entry: Mapping[str, Any], device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(entry["local_path"]), local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(
        str(entry["local_path"]), local_files_only=True, use_safetensors=True,
        weights_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    ).to(device)
    if getattr(model.config, "use_cache", False):
        model.config.use_cache = False
    model.config.output_hidden_states = False
    model.eval()
    names = install_top12_lora(model)
    if len(names) != 84 or any(parameter.dtype != torch.bfloat16 for name, parameter in model.named_parameters() if not parameter.requires_grad):
        raise DataContractError("frozen backbone must stay BF16 and exactly 84 LoRA projections must be installed")
    hidden_size = int(getattr(model.config, "hidden_size", getattr(model.config, "d_model", 0)))
    if hidden_size <= 0:
        raise DataContractError("base model config lacks hidden size")
    head = CausalFusionHead(hidden_size).to(device=device, dtype=torch.float32)
    if exact_adapter_head_bytes(model, head) > MAX_ADAPTER_ARTIFACT_BYTES:
        raise DataContractError("actual adapter/head size exceeds 90 MB after construction")
    return model, head, tokenizer


def _device_l40s() -> tuple[torch.device, str]:
    if not torch.cuda.is_available():
        raise DataContractError("E6 fitting is permitted only inside a CUDA Modal container")
    name = torch.cuda.get_device_name(0)
    if "L40S" not in name.upper():
        raise DataContractError(f"E6 requires the registered Nvidia L40S; found {name}")
    return torch.device("cuda"), name


def _configure_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _build_fold_training_arrays(
    official: Any,
    external: Any,
    tokenizer: Any,
    *,
    max_length: int,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, list[list[int]], np.ndarray, int]:
    official_text = official["text"].astype(str).tolist()
    external_text = external["text"].astype(str).tolist()
    official_labels = official["model"].astype(str).tolist()
    external_labels = external["model"].astype(str).tolist()
    if len(official_text) != 720 or len(external_text) != 3233:
        raise DataContractError("E6 fold requires exactly 720 official and 3,233 admitted external rows")
    official_counts = {label: official_labels.count(label) for label in CANONICAL_LABELS}
    if official_counts != {label: 40 for label in CANONICAL_LABELS}:
        raise DataContractError("each outer-train canonical label must have exactly 40 official rows")
    d2_sequences, pad_id = _encode_rows(tokenizer, [*official_text, *external_text], max_length=max_length)
    official_sequences, _ = _encode_rows(tokenizer, official_text, max_length=max_length)
    d2_labels = np.asarray([CANONICAL_LABELS.index(label) for label in [*official_labels, *external_labels]], dtype=np.int64)
    official_only_labels = np.asarray([CANONICAL_LABELS.index(label) for label in official_labels], dtype=np.int64)
    d2_weights = compute_d2_weights(official_labels, external_labels)
    stage2_weights = np.ones(len(official_labels), dtype=np.float64)
    if len(d2_sequences) != 3953 or len(d2_weights) != len(d2_labels) or len(official_sequences) != 720:
        raise DataContractError("E6 tokenized Stage-1/Stage-2 row counts do not match their contracts")
    return d2_sequences, d2_labels, d2_weights, official_sequences, official_only_labels, pad_id


def _training_frame(official: Any, external: Any) -> Any:
    import pandas as pd

    return pd.concat([official, external], ignore_index=True)


def _fold_config_digest(
    *, variant: str, max_length: int, model_entry: Mapping[str, Any], input_digests: Mapping[str, str], code_digests: Mapping[str, str],
) -> tuple[str, dict[str, Any]]:
    config = {
        "experiment_id": MODEL_SPECS[variant]["experiment_id"],
        "variant": variant,
        "repo_id": MODEL_SPECS[variant]["repo_id"],
        "resolved_commit_sha": model_entry["resolved_commit_sha"],
        "model_files_manifest_sha256": _sha256_bytes(json.dumps(model_entry["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")),
        "max_content_tokens": int(max_length),
        "seed_rule": "20261207+fold; Stage-2 seed=fld_seed+1000; epoch permutation seed+zero-based epoch",
        "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "blocks": 12, "targets": list(TARGET_NAMES)},
        "head": {"last_block_outputs": 4, "attention_hidden": 64, "pooling": ["mean", "attention", "last"], "dropout": 0.10},
        "training": {"stage1_epochs": STAGE1_EPOCHS, "stage2_epochs": STAGE2_EPOCHS, "effective_batch": EFFECTIVE_BATCH_SIZE, "microbatch": MICROBATCH_SIZE, "accumulation": GRAD_ACCUMULATION, "stage1_updates": STAGE1_UPDATES, "stage2_updates": STAGE2_UPDATES, "stage1_lrs": [1e-4, 3e-4], "stage2_lrs": [2e-5, 5e-5], "l2sp": L2SP_COEFFICIENT},
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "input_digests": dict(input_digests),
        "code_digests": dict(code_digests),
        "label_order": list(CANONICAL_LABELS),
        **_scope_metadata(),
    }
    return _canonical_json_digest(config), config


def _resolved_variant_config(*, variant: str, base_revision: str, max_length: int) -> dict[str, Any]:
    """Build the identity fields needed by aggregate verification from sealed fold reports."""
    if variant not in MODEL_SPECS or not isinstance(base_revision, str) or not base_revision.strip():
        raise DataContractError("sealed E6 attempt has an invalid variant or base model revision")
    try:
        safe_max_length = int(max_length)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataContractError("sealed E6 attempt has an invalid content-token limit") from exc
    if isinstance(max_length, bool) or safe_max_length not in {320, 512}:
        raise DataContractError("sealed E6 attempt has an invalid content-token limit")
    return {
        "experiment_id": MODEL_SPECS[variant]["experiment_id"],
        "variant": variant,
        "repo_id": MODEL_SPECS[variant]["repo_id"],
        "resolved_commit_sha": base_revision,
        "base_model_revision": base_revision,
        "max_content_tokens": safe_max_length,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "label_order": list(CANONICAL_LABELS),
        **_scope_metadata(),
    }


def _code_digests(root: Path) -> dict[str, str]:
    result = {}
    for relative in CODE_RELATIVE_PATHS:
        local_candidate = root / relative
        if local_candidate.is_file():
            source = local_candidate
        elif relative.startswith("src/whatsllm/") and (root / "whatsllm").is_dir():
            source = root / "whatsllm" / relative[len("src/whatsllm/"):]
        else:
            raise DataContractError(f"approved code digest source is missing: {relative}")
        result[relative] = _sha256_file(source)
    return result


def _probe_e6_remote(variant: str, max_length: int, audit_path: str) -> dict[str, Any]:
    """Time the registered update prefixes, scoring, safetensors reload and commit."""
    invocation_started = time.monotonic()
    if variant not in MODEL_SPECS or max_length not in {320, 512}:
        raise DataContractError("invalid E6 preflight variant or length cap")
    import gc
    import pyarrow.parquet as pq
    from safetensors.torch import load

    MODEL_VOLUME.reload()
    verified = _verified_e6_manifest()
    model_entry = verified["models"][variant]
    dev, external, root, input_digests = _load_remote_inputs()
    device, device_name = _device_l40s()
    if max_length == 320:
        audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
        if not audit["models"][variant]["dev_rows_covered_by_320"]:
            raise DataContractError("320-token recipe does not cover every Dev row for this tokenizer")
    fold = 0
    mask = dev["r06_dev_fold"].to_numpy(dtype=int) == fold
    official_train = dev.loc[~mask].reset_index(drop=True)
    validation = dev.loc[mask].reset_index(drop=True)
    if len(official_train) != 720 or len(validation) != 180:
        raise DataContractError("fold-0 preflight split is not 720/180")
    torch.cuda.synchronize(device)
    model_load_started = time.monotonic()
    model, head, tokenizer = _model_and_tokenizer(variant, model_entry, device)
    torch.cuda.synchronize(device)
    model_load_seconds = time.monotonic() - model_load_started
    prepare_started = time.monotonic()
    d2_sequences, d2_labels, d2_weights, official_sequences, official_labels, pad_id = _build_fold_training_arrays(
        official_train, external, tokenizer, max_length=max_length,
    )
    validation_sequences, validation_pad_id = _encode_rows(tokenizer, validation["text"].astype(str).tolist(), max_length=max_length)
    if validation_pad_id != pad_id:
        raise DataContractError("tokenizer padding ID changed between fit and validation tokenization")
    token_prepare_seconds = time.monotonic() - prepare_started
    seed = GLOBAL_SEED + fold
    _configure_seeds(seed)
    _reset_adapters_and_head(model, head, seed)
    torch.cuda.reset_peak_memory_stats(device)
    stage1_probe = _run_stage(
        model, head, d2_sequences, d2_labels, d2_weights, stage=1, seed=seed, device=device, pad_id=pad_id,
        max_updates=8, invocation_started=invocation_started, fold_started=invocation_started,
    )
    stage1_score_started = time.monotonic()
    _predict_probabilities(
        model, head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=invocation_started,
    )
    stage1_score_seconds = time.monotonic() - stage1_score_started
    stage1_anchor = _detached_anchor(model, head)
    torch.manual_seed(seed + 1000)
    torch.cuda.manual_seed_all(seed + 1000)
    stage2_probe = _run_stage(
        model, head, official_sequences, official_labels, np.ones(len(official_labels), dtype=np.float64),
        stage=2, seed=seed + 1000, device=device, pad_id=pad_id, anchor=stage1_anchor, max_updates=6,
        invocation_started=invocation_started, fold_started=invocation_started,
    )
    tail_started = time.monotonic()
    pre_reload = _predict_probabilities(
        model, head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=invocation_started,
    )
    payload = export_adapter_head(model, head)
    safe_tensor_count = len(load(payload))
    del model, head
    gc.collect()
    torch.cuda.empty_cache()
    reloaded_model, reloaded_head, _ = _model_and_tokenizer(variant, model_entry, device)
    load_adapter_head_payload(payload, reloaded_model, reloaded_head)
    post_reload = _predict_probabilities(
        reloaded_model, reloaded_head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=invocation_started,
    )
    parity_diff = float(np.max(np.abs(pre_reload - post_reload)))
    parity_argmax_changes = int(np.sum(pre_reload.argmax(axis=1) != post_reload.argmax(axis=1)))
    if parity_diff >= 2e-3 or parity_argmax_changes != 0:
        raise DataContractError("fold-0 preflight adapter/head cold-reload parity failed")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    commit_started = time.monotonic()
    volume.commit()
    commit_seconds = time.monotonic() - commit_started
    tail_seconds = time.monotonic() - tail_started
    peak_reserved_gib = float(torch.cuda.max_memory_reserved(device) / (1024**3))
    stage1_s_per_update = stage1_probe["seconds"] / 8.0
    stage2_s_per_update = stage2_probe["seconds"] / 6.0
    projected_fold = 1.15 * (
        model_load_seconds
        + token_prepare_seconds
        + stage1_s_per_update * STAGE1_UPDATES
        + stage2_s_per_update * STAGE2_UPDATES
        + stage1_score_seconds
        + tail_seconds
    )
    projected_five_plus_probe = float(time.monotonic() - invocation_started) + 5.0 * projected_fold + 240.0
    admitted = bool(
        projected_fold <= FOLD_SECONDS_CAP
        and projected_five_plus_probe <= FIVE_FOLD_SECONDS_CAP
        and peak_reserved_gib <= MAX_RESERVED_GIB
        and time.monotonic() - invocation_started < FOLD_SECONDS_CAP
    )
    report = {
        "variant": variant, "max_content_tokens": max_length, "fold": 0,
        "device": device_name, "probe_stage1": stage1_probe, "probe_stage2": stage2_probe,
        "token_prepare_seconds": token_prepare_seconds, "model_load_seconds": model_load_seconds,
        "stage1_scoring_seconds": stage1_score_seconds,
        "prediction_serialization_cold_reload_commit_seconds": tail_seconds,
        "volume_commit_seconds": commit_seconds, "probe_invocation_wall_seconds": float(time.monotonic() - invocation_started),
        "stage1_seconds_per_update": stage1_s_per_update, "stage2_seconds_per_update": stage2_s_per_update,
        "projected_fold_seconds_padded_1_15": projected_fold,
        "projected_five_folds_plus_probes_seconds": projected_five_plus_probe,
        "peak_reserved_gib": peak_reserved_gib,
        "adapter_head_formula_bytes": exact_adapter_head_bytes(reloaded_model, reloaded_head),
        "adapter_head_file_bytes": len(payload), "safetensors_tensor_count": safe_tensor_count,
        "cold_reload_max_abs_probability_delta": parity_diff,
        "cold_reload_argmax_changes": parity_argmax_changes,
        "admitted": admitted,
        "input_digests": input_digests,
        "model_entry": {"repo_id": model_entry["repo_id"], "resolved_commit_sha": model_entry["resolved_commit_sha"], "files": model_entry["files"]},
        "code_digests": _code_digests(root),
        **_scope_metadata(),
    }
    del reloaded_model, reloaded_head, tokenizer
    return report


def _fit_one_fold(
    *,
    variant: str,
    fold: int,
    attempt_id: str,
    config_digest: str,
    config: Mapping[str, Any],
    model_entry: Mapping[str, Any],
    dev: Any,
    external: Any,
    input_digests: Mapping[str, str],
    tokenizer: Any,
    model: nn.Module,
    invocation_started: float,
    fold_started: float,
    max_length: int,
    device: torch.device,
) -> tuple[nn.Module, CausalFusionHead, dict[str, Any]]:
    import gc
    import pyarrow.parquet as pq

    validation_mask = dev["r06_dev_fold"].to_numpy(dtype=int) == int(fold)
    official_train = dev.loc[~validation_mask].reset_index(drop=True)
    validation = dev.loc[validation_mask].reset_index(drop=True)
    if len(official_train) != 720 or len(validation) != 180:
        raise DataContractError(f"outer fold {fold} must have exactly 720 training and 180 validation rows")
    train_text = set(official_train["text"].astype(str))
    val_text = set(validation["text"].astype(str))
    ext_text = set(external["text"].astype(str))
    if train_text & val_text or ext_text & val_text:
        raise DataContractError(f"fold {fold} has duplicate text across its assessment boundary")
    if invocation_started is not None:
        _check_runtime_budgets(invocation_started, fold_started)
    train_prepare_started = time.monotonic()
    d2_sequences, d2_labels, d2_weights, official_sequences, official_labels, pad_id = _build_fold_training_arrays(
        official_train, external, tokenizer, max_length=max_length,
    )
    validation_sequences, val_pad_id = _encode_rows(tokenizer, validation["text"].astype(str).tolist(), max_length=max_length)
    if val_pad_id != pad_id:
        raise DataContractError("tokenizer padding ID changed between fit and validation tokenization")
    token_prepare_seconds = time.monotonic() - train_prepare_started
    seed = GLOBAL_SEED + int(fold)
    _configure_seeds(seed)
    head = CausalFusionHead(int(getattr(model.config, "hidden_size", getattr(model.config, "d_model", 0)))).to(device=device, dtype=torch.float32)
    _reset_adapters_and_head(model, head, seed)
    stage1 = _run_stage(
        model, head, d2_sequences, d2_labels, d2_weights, stage=1, seed=seed, device=device, pad_id=pad_id,
        invocation_started=invocation_started, fold_started=fold_started,
    )
    stage1_probabilities = _predict_probabilities(
        model, head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=fold_started,
    )
    anchor = _detached_anchor(model, head)
    if any(value.requires_grad for value in anchor.values()):
        raise DataContractError("Stage-1 L2-SP anchor must remain detached")
    stage2_seed = seed + 1000
    _configure_seeds(stage2_seed)
    stage2 = _run_stage(
        model, head, official_sequences, official_labels, np.ones(len(official_labels), dtype=np.float64),
        stage=2, seed=stage2_seed, device=device, pad_id=pad_id, anchor=anchor,
        invocation_started=invocation_started, fold_started=fold_started,
    )
    live_probabilities = _predict_probabilities(
        model, head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=fold_started,
    )
    stage1_oof = _make_oof_frame(validation, stage1_probabilities, experiment_id=config["experiment_id"] + "_stage1")
    stage2_oof = _make_oof_frame(validation, live_probabilities, experiment_id=config["experiment_id"])
    serialization_started = time.monotonic()
    adapter_payload = export_adapter_head(model, head)
    if len(adapter_payload) > MAX_ADAPTER_ARTIFACT_BYTES:
        raise DataContractError("final adapter/head export exceeds 90,000,000 bytes")
    stage1_payload = _serialize_oof_parquet(stage1_oof, experiment_id=config["experiment_id"] + "_stage1")
    fold_payload = _serialize_oof_parquet(stage2_oof, experiment_id=config["experiment_id"])
    _validate_oof_parquet_metadata(fold_payload, experiment_id=config["experiment_id"])
    pre_reload = live_probabilities.copy()
    fit_ids = [*official_train["id"].astype(str).tolist(), *external["id"].astype(str).tolist()]
    report: dict[str, Any] = {
        "format": "ntl_r06a_wave2_e6_fold_report_v1",
        "experiment_id": config["experiment_id"], "variant": variant, "fold": int(fold),
        "config_digest": config_digest, "config": dict(config),
        "seed": int(seed), "stage2_seed": int(stage2_seed),
        "stage1": stage1, "stage2": stage2,
        "official_fit_rows": len(official_train), "external_fit_rows": len(external),
        "stage2_official_only": True,
        "token_prepare_seconds": token_prepare_seconds,
        "adapter_head_formula_bytes": exact_adapter_head_bytes(model, head),
        "adapter_head_file_bytes": len(adapter_payload),
        "stage1_probability_sha256": _sha256_bytes(stage1_probabilities.astype("<f8").tobytes()),
        "stage2_live_probability_sha256": _sha256_bytes(live_probabilities.astype("<f8").tobytes()),
        "fit_id_digest": _id_digest(fit_ids), "predict_id_digest": _id_digest(validation["id"].astype(str).tolist()),
        "fit_prompt_digest": _id_digest(official_train["prompt_id"].astype(str).unique().tolist()),
        "predict_prompt_digest": _id_digest(validation["prompt_id"].astype(str).unique().tolist()),
        "input_digests": dict(input_digests),
        "code_sha256": _code_digests(_resolve_project_root()),
        "model_repo_id": MODEL_SPECS[variant]["repo_id"],
        "model_revision": model_entry["resolved_commit_sha"],
        "model_files_manifest_sha256": _sha256_bytes(json.dumps(model_entry["files"], sort_keys=True, separators=(",", ":")).encode("utf-8")),
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "device": torch.cuda.get_device_name(device)},
        "modal_image_digest": os.environ.get("MODAL_IMAGE_ID", "not-exposed-by-runtime"),
        "tokenizer_max_content_tokens": int(max_length),
        **_scope_metadata(),
    }
    stage1_payload = stage1_payload
    del model, head
    gc.collect()
    torch.cuda.empty_cache()
    reload_started = time.monotonic()
    reloaded_model, reloaded_head, _ = _model_and_tokenizer(variant, model_entry, device)
    load_adapter_head_payload(adapter_payload, reloaded_model, reloaded_head)
    reloaded_probabilities = _predict_probabilities(
        reloaded_model, reloaded_head, validation_sequences, pad_id=pad_id, device=device,
        invocation_started=invocation_started, fold_started=fold_started,
    )
    reload_seconds = time.monotonic() - reload_started
    parity_diff = float(np.max(np.abs(pre_reload - reloaded_probabilities)))
    argmax_changes = int(np.sum(pre_reload.argmax(axis=1) != reloaded_probabilities.argmax(axis=1)))
    if parity_diff >= 2e-3 or argmax_changes != 0:
        raise DataContractError(f"outer fold {fold} adapter/head cold reload parity failed")
    report["cold_reload"] = {"max_abs_probability_delta": parity_diff, "argmax_changes": argmax_changes, "passed": True}
    report["serialization_reload_seconds"] = float(time.monotonic() - serialization_started)
    report["cold_reload_seconds"] = float(reload_seconds)
    report["stage2_reload_probability_sha256"] = _sha256_bytes(reloaded_probabilities.astype("<f8").tobytes())
    final_oof = _make_oof_frame(validation, reloaded_probabilities, experiment_id=config["experiment_id"])
    fold_payload = _serialize_oof_parquet(final_oof, experiment_id=config["experiment_id"])
    report["fold_pre_commit_seconds"] = float(time.monotonic() - fold_started)
    payloads = {
        "adapter_head.safetensors": adapter_payload,
        "stage1_fold_oof.parquet": stage1_payload,
        "fold_oof.parquet": fold_payload,
        "fold_report.json": (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    }
    attempt_root = Path(f"/vol/runs/NTL-R06A/W2/{config_digest}/{variant}/attempt_{attempt_id}")
    fold_dir = attempt_root / f"outer_{fold}"
    write_immutable_fold(
        fold_dir, payloads, experiment_id=config["experiment_id"], variant=variant, fold=fold,
        config_digest=config_digest, report=report,
    )
    verify_immutable_fold(
        fold_dir, experiment_id=config["experiment_id"], variant=variant, fold=fold, config_digest=config_digest,
    )
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    volume.commit()
    volume.reload()
    verify_immutable_fold(
        fold_dir, experiment_id=config["experiment_id"], variant=variant, fold=fold, config_digest=config_digest,
    )
    report["fold_artifact_path"] = str(fold_dir)
    report["fold_inclusive_seconds"] = float(time.monotonic() - fold_started)
    if report["fold_inclusive_seconds"] >= FOLD_SECONDS_CAP:
        raise TimingBudgetExceeded(f"fold {fold} exceeded its inclusive 780-second cap after commit")
    if invocation_started is not None:
        _check_runtime_budgets(invocation_started, fold_started)
    return reloaded_model, reloaded_head, report


def _aggregate_completed_oof(
    *, variant: str, attempt_id: str, config_digest: str, config: Mapping[str, Any],
    folds: Sequence[int], preflight_timing: Mapping[str, Any],
    fold_inclusive_seconds: Mapping[str, float],
    attempt_root: Path | None = None, comparator_root: Path = Path("/vol"), commit_volume: bool = True,
) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    if list(folds) != [0, 1, 2, 3, 4]:
        raise DataContractError("aggregate OOF can be written only after all five folds are sealed")
    normalized_fold_seconds = {str(key): float(value) for key, value in fold_inclusive_seconds.items()}
    if set(normalized_fold_seconds) != {str(fold) for fold in range(5)}:
        raise DataContractError("aggregate timing requires one inclusive duration for each sealed fold")
    if any(not math.isfinite(value) or value <= 0 or value >= FOLD_SECONDS_CAP for value in normalized_fold_seconds.values()):
        raise DataContractError("aggregate timing contains an invalid or over-cap fold duration")
    experiment_id = str(config["experiment_id"])
    attempt_root = attempt_root or Path(f"/vol/runs/NTL-R06A/W2/{config_digest}/{variant}/attempt_{attempt_id}")
    stage2_frames = []
    stage1_frames = []
    fold_reports = []
    for fold in range(5):
        fold_dir = attempt_root / f"outer_{fold}"
        payloads = verify_immutable_fold(
            fold_dir, experiment_id=experiment_id, variant=variant, fold=fold, config_digest=config_digest,
        )
        stage2_frames.append(pq.read_table(io.BytesIO(payloads["fold_oof.parquet"])).to_pandas())
        stage1_frames.append(pq.read_table(io.BytesIO(payloads["stage1_fold_oof.parquet"])).to_pandas())
        fold_reports.append(json.loads(payloads["fold_report.json"].decode("utf-8")))
    stage2 = pd.concat(stage2_frames, ignore_index=True).sort_values("id", kind="mergesort").reset_index(drop=True)
    stage1 = pd.concat(stage1_frames, ignore_index=True).sort_values("id", kind="mergesort").reset_index(drop=True)
    validate_oof_frame(stage2, expected_rows=900)
    validate_oof_frame(stage1, expected_rows=900)
    dev, _, _, _ = _load_remote_inputs()
    dev_ids = dev["id"].astype(str).tolist()
    if set(stage2["id"].astype(str)) != set(dev_ids) or set(stage1["id"].astype(str)) != set(dev_ids):
        raise DataContractError("aggregated OOF ID sets differ from the approved Dev projection")
    stage2 = stage2.assign(id=stage2["id"].astype(str)).set_index("id", drop=False).loc[dev_ids].reset_index(drop=True)
    stage1 = stage1.assign(id=stage1["id"].astype(str)).set_index("id", drop=False).loc[dev_ids].reset_index(drop=True)
    for candidate in (stage2, stage1):
        for field in ("prompt_id", "model"):
            if candidate[field].astype(str).tolist() != dev[field].astype(str).tolist():
                raise DataContractError(f"aggregated OOF {field} identity differs from approved Dev rows")
        if candidate["r06_dev_fold"].astype(int).tolist() != dev["r06_dev_fold"].astype(int).tolist():
            raise DataContractError("aggregated OOF fold identity differs from approved Dev rows")
    counts = stage2["r06_dev_fold"].value_counts().to_dict()
    if counts != {fold: 180 for fold in range(5)}:
        raise DataContractError("aggregated E6 OOF must contain exactly 180 rows for each outer fold")
    stage2_payload = _serialize_oof_parquet(stage2, experiment_id=experiment_id)
    stage1_payload = _serialize_oof_parquet(stage1, experiment_id=experiment_id + "_stage1")
    metrics = {
        "stage1": metrics_adapter(dev, stage1),
        "stage2": metrics_adapter(dev, stage2),
        "registered_comparisons": _evaluate_registered_comparisons(dev, stage2, volume_root=comparator_root),
        "stage1_to_stage2_delta": {},
        **_scope_metadata(),
    }
    metrics["stage1_to_stage2_delta"] = {
        "balanced_accuracy_18": float(metrics["stage2"]["balanced_accuracy_18"] - metrics["stage1"]["balanced_accuracy_18"]),
        "multi_class_log_loss": float(metrics["stage2"]["multi_class_log_loss"] - metrics["stage1"]["multi_class_log_loss"]),
    }
    metrics_payload = (json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    timing = {
        "format": "ntl_r06a_wave2_e6_timing_v1", "variant": variant, "attempt_id": attempt_id,
        "preflight": dict(preflight_timing), "folds": fold_reports,
        "fold_inclusive_seconds": normalized_fold_seconds,
        "stage1_and_stage2_update_seconds": {str(record["fold"]): {"stage1": record["stage1"]["seconds"], "stage2": record["stage2"]["seconds"]} for record in fold_reports},
        **_scope_metadata(),
    }
    timing_payload = (json.dumps(timing, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    output_files = {
        "oof.parquet": stage2_payload,
        "stage1_oof.parquet": stage1_payload,
        "metrics.json": metrics_payload,
        "timing.json": timing_payload,
    }
    for name, payload in output_files.items():
        with (attempt_root / name).open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    aggregate_manifest = {
        "format": "ntl_r06a_wave2_e6_oof_manifest_v1",
        "experiment_id": experiment_id, "variant": variant, "attempt_id": attempt_id,
        "config_digest": config_digest,
        "files": {name: {"size_bytes": len(value), "sha256": _sha256_bytes(value)} for name, value in output_files.items()},
        "fold_manifest_sha256": {str(fold): _sha256_file(attempt_root / f"outer_{fold}" / "artifact_manifest.json") for fold in range(5)},
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "label_order": list(CANONICAL_LABELS),
    }
    manifest_payload = (json.dumps(aggregate_manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with (attempt_root / "oof_manifest.json").open("xb") as stream:
        stream.write(manifest_payload)
        stream.flush()
        os.fsync(stream.fileno())
    if commit_volume:
        if modal is None:
            raise DataContractError("cannot commit aggregate artifacts without the Modal Volume client")
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
        volume.commit()
        volume.reload()
    for name, payload in output_files.items():
        if _sha256_file(attempt_root / name) != _sha256_bytes(payload):
            raise DataContractError(f"aggregate OOF verification failed after Volume reload: {name}")
    return {
        "status": "ALL_FIVE_FOLDS_SEALED", "oof_path": str(attempt_root / "oof.parquet"),
        "stage1_oof_path": str(attempt_root / "stage1_oof.parquet"),
        "metrics_path": str(attempt_root / "metrics.json"), "timing_path": str(attempt_root / "timing.json"),
        "metrics": metrics, "manifest_sha256": _sha256_bytes(manifest_payload),
    }


def _run_chunk_remote(
    variant: str,
    folds: Sequence[int],
    max_length: int,
    attempt_id: str,
    config_digest: str,
    config: Mapping[str, Any],
    remaining_variant_gpu_seconds: float,
    projected_next_fold_seconds: float,
) -> dict[str, Any]:
    invocation_started = time.monotonic()
    if variant not in MODEL_SPECS or max_length not in {320, 512} or not folds:
        raise DataContractError("invalid E6 chunk arguments")
    if list(folds) not in ([0], [1, 2], [3, 4]):
        raise DataContractError("E6 jobs must use chunks fold 0, [1,2], or [3,4]")
    if not math.isfinite(float(remaining_variant_gpu_seconds)) or not math.isfinite(float(projected_next_fold_seconds)):
        raise DataContractError("E6 remote chunk needs finite remaining variant budget and next-fold forecast")
    if not 0.0 < float(remaining_variant_gpu_seconds) <= FIVE_FOLD_SECONDS_CAP or float(projected_next_fold_seconds) <= 0.0:
        raise DataContractError("E6 remote chunk budget or next-fold forecast is outside its registered range")
    import gc

    MODEL_VOLUME.reload()
    verified = _verified_e6_manifest()
    model_entry = verified["models"][variant]
    dev, external, root, input_digests = _load_remote_inputs()
    device, device_name = _device_l40s()
    model, head, tokenizer = _model_and_tokenizer(variant, model_entry, device)
    del head
    chunk_results = []
    fold_forecast = float(projected_next_fold_seconds)
    fold_start = invocation_started
    for index, fold in enumerate(folds):
        if index:
            fold_forecast = max(fold_forecast, 1.15 * float(chunk_results[-1]["fold_inclusive_seconds"]) + 120.0)
        enforce_next_fold_variant_budget(
            invocation_started, remaining_variant_gpu_seconds, fold_forecast,
        )
        fold_start = time.monotonic() if index else invocation_started
        model, _, report = _fit_one_fold(
            variant=variant, fold=int(fold), attempt_id=attempt_id, config_digest=config_digest, config=config,
            model_entry=model_entry, dev=dev, external=external, input_digests=input_digests,
            tokenizer=tokenizer, model=model, invocation_started=invocation_started, fold_started=fold_start,
            max_length=max_length, device=device,
        )
        chunk_results.append(report)
        del report
        gc.collect()
        torch.cuda.empty_cache()
    _check_runtime_budgets(invocation_started, None)
    wall_seconds = float(time.monotonic() - invocation_started)
    if wall_seconds >= float(remaining_variant_gpu_seconds):
        raise TimingBudgetExceeded("actual chunk GPU wall time exhausted the remaining variant budget")
    if wall_seconds >= CHUNK_FORECAST_SECONDS_CAP:
        raise TimingBudgetExceeded(f"chunk reached {wall_seconds:.3f}s; cap is 2,550s")
    result = {
        "variant": variant, "folds": list(map(int, folds)), "max_content_tokens": int(max_length),
        "chunk_wall_seconds": wall_seconds, "fold_reports": chunk_results,
        "remaining_variant_gpu_seconds_at_dispatch": float(remaining_variant_gpu_seconds),
        "variant_gpu_seconds_used_this_chunk": wall_seconds,
        "variant_gpu_seconds_remaining_after_chunk": max(0.0, float(remaining_variant_gpu_seconds) - wall_seconds),
        "device": device_name, "attempt_id": attempt_id,
        **_scope_metadata(),
    }
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _credit_dispatch_guard(
    *,
    credit_balance_usd: float,
    cumulative_real_spend_usd: float,
    observed_at_utc: str,
    planned_gpu_seconds: float = FIVE_FOLD_SECONDS_CAP,
    planned_cpu_cost_usd: float = CPU_VARIANT_COST_RESERVE_USD,
    now: datetime | None = None,
) -> dict[str, float]:
    """Require a fresh explicit balance and both the soft and hard spend gates."""
    try:
        budget_values = (
            float(credit_balance_usd), float(cumulative_real_spend_usd),
            float(planned_gpu_seconds), float(planned_cpu_cost_usd),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataContractError("Modal credit and dispatch budget values must be finite numbers") from exc
    if not all(math.isfinite(value) for value in budget_values):
        raise DataContractError("Modal credit and dispatch budget values must be finite numbers")
    credit_balance_usd, cumulative_real_spend_usd, planned_gpu_seconds, planned_cpu_cost_usd = budget_values
    try:
        observed = datetime.fromisoformat(observed_at_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataContractError("Modal dispatch requires an ISO-8601 UTC balance observation") from exc
    if observed.tzinfo is None:
        raise DataContractError("Modal balance observation must include a timezone")
    current = now or datetime.now(timezone.utc)
    age_seconds = (current.astimezone(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds()
    if age_seconds < -300 or age_seconds > BALANCE_MAX_AGE_SECONDS:
        raise DataContractError("Modal balance observation is stale or from the future")
    if credit_balance_usd < 0 or cumulative_real_spend_usd < 0:
        raise DataContractError("explicit current balance and cumulative real spend are required")
    if planned_gpu_seconds < 0 or planned_cpu_cost_usd < 0:
        raise DataContractError("remaining dispatch budget cannot be negative")
    one_variant_raw = FIVE_FOLD_SECONDS_CAP / 3600.0 * L40S_USD_PER_HOUR
    projected_raw = float(planned_gpu_seconds) / 3600.0 * L40S_USD_PER_HOUR
    one_variant_projected_real = projected_raw * BILLING_RESERVE_MULTIPLIER * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + float(planned_cpu_cost_usd)
    if 2 * one_variant_raw > WAVE2_GPU_RAW_CEILING_USD:
        raise DataContractError("E6 Wave-2 raw GPU allocation exceeds its hard budget")
    if cumulative_real_spend_usd + one_variant_projected_real > REAL_SOFT_STOP_USD:
        raise DataContractError("projected E6 spend would cross the real-credit soft stop")
    if credit_balance_usd - one_variant_projected_real < MIN_CREDIT_BUFFER_USD:
        raise DataContractError("projected E6 spend would consume the required credit buffer")
    if cumulative_real_spend_usd + one_variant_projected_real > REAL_HARD_STOP_USD:
        raise DataContractError("projected E6 spend would cross the hard stop")
    return {"balance_observation_age_seconds": float(age_seconds), "projected_real_cost_usd": float(one_variant_projected_real), "remaining_credit_after_plan_usd": float(credit_balance_usd - one_variant_projected_real)}


def _ledger_number(record: Mapping[str, Any], keys: Sequence[str], *, default: float | None = None) -> tuple[float, bool]:
    """Read the first present ledger amount and reject unsafe numeric values."""
    for key in keys:
        if key in record:
            value = record[key]
            if isinstance(value, bool):
                raise DataContractError(f"existing Modal cost ledger field {key} is not a monetary number")
            try:
                amount = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise DataContractError(f"existing Modal cost ledger field {key} is not a monetary number") from exc
            if not math.isfinite(amount) or amount < 0.0:
                raise DataContractError(f"existing Modal cost ledger field {key} must be finite and non-negative")
            return amount, True
    if default is None:
        return 0.0, False
    return float(default), False


def _ledger_real_cost(record: Mapping[str, Any]) -> float:
    """Estimate real spend using the shared cross-track ledger contract."""
    raw, _ = _ledger_number(
        record,
        ("raw_gpu_formula_usd", "formula_cost_usd", "estimated_gpu_cost_usd", "estimated_cost_usd", "gpu_formula_usd"),
        default=0.0,
    )
    reserve, has_reserve = _ledger_number(
        record,
        (
            "gpu_formula_with_15pct_reserve_usd",
            "estimated_cost_with_15_percent_reserve_usd",
            "estimated_cost_with_15pct_reserve_usd",
            "estimated_cost_with_reserve_usd",
        ),
        default=raw * BILLING_RESERVE_MULTIPLIER,
    )
    cpu_cost, has_cpu_cost = _ledger_number(
        record,
        ("cpu_cost_estimate_usd", "cpu_cost_usd", "estimated_cpu_cost_usd"),
        default=0.0,
    )
    if not has_cpu_cost and not has_reserve:
        cpu_wall_seconds, _ = _ledger_number(record, ("cpu_wall_seconds",), default=0.0)
        cpu_cost = CPU_VARIANT_COST_RESERVE_USD if cpu_wall_seconds > 0.0 else 0.0
    explicit_real, _ = _ledger_number(
        record, ("real_cost_estimate_usd", "real_cost_usd"), default=0.0,
    )
    amount = max(explicit_real, reserve * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + cpu_cost)
    if not math.isfinite(amount) or amount < 0.0:
        raise DataContractError("existing Modal cost ledger contains an invalid real-spend estimate")
    return amount


def _load_ledger_jobs(ledger_path: Path) -> list[dict[str, Any]]:
    """Read jobs and runs across all tracks, removing exact cross-list duplicates."""
    if not ledger_path.is_file():
        return []
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("existing Modal cost ledger is malformed; refusing dispatch") from exc
    if not isinstance(ledger, dict):
        raise DataContractError("existing Modal cost ledger must be a JSON object; refusing dispatch")
    records: list[dict[str, Any]] = []
    exact_shared_keys: set[tuple[str, str]] = set()
    for collection_name in ("jobs", "runs"):
        if collection_name not in ledger:
            continue
        collection = ledger[collection_name]
        if not isinstance(collection, list):
            raise DataContractError(f"existing Modal cost ledger {collection_name} field must be a list")
        if not all(isinstance(record, dict) for record in collection):
            raise DataContractError(f"existing Modal cost ledger {collection_name} contains an invalid record")
        for record in collection:
            identity = next((record.get(key) for key in ("job_id", "task_id") if record.get(key) is not None), None)
            timestamp = next(
                (
                    record.get(key)
                    for key in ("end_time_utc", "completed_at_utc", "end_time_iso", "started_at_utc", "start_time_iso")
                    if record.get(key) is not None
                ),
                None,
            )
            shared_key = (str(identity), str(timestamp)) if identity is not None and timestamp is not None else None
            if shared_key is not None and shared_key in exact_shared_keys:
                continue
            records.append(record)
            if shared_key is not None:
                exact_shared_keys.add(shared_key)
    return records


def _ledger_cumulative_real_spend_usd(ledger_path: Path) -> float:
    return sum(_ledger_real_cost(record) for record in _load_ledger_jobs(ledger_path))


def _ledger_spend_after_observation_usd(ledger_path: Path, observed_at_utc: str) -> float:
    """Debit ledger costs completed after the balance timestamp; unknown dates fail conservatively."""
    try:
        observed = datetime.fromisoformat(observed_at_utc.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise DataContractError("Modal ledger debit requires an ISO-8601 UTC balance observation") from exc
    if observed.tzinfo is None:
        raise DataContractError("Modal balance observation must include a timezone")
    observed = observed.astimezone(timezone.utc)
    total = 0.0
    for record in _load_ledger_jobs(ledger_path):
        amount = _ledger_real_cost(record)
        timestamp_values = [
            record[key]
            for key in ("end_time_utc", "completed_at_utc", "end_time_iso", "started_at_utc", "start_time_iso")
            if record.get(key) is not None
        ]
        if not timestamp_values:
            total += amount
            continue
        after_observation = False
        for timestamp_value in timestamp_values:
            try:
                timestamp = datetime.fromisoformat(str(timestamp_value).replace("Z", "+00:00"))
            except (TypeError, ValueError) as exc:
                raise DataContractError("existing Modal cost ledger has an invalid completion timestamp") from exc
            if timestamp.tzinfo is None:
                raise DataContractError("existing Modal cost ledger timestamps must include a timezone")
            if timestamp.astimezone(timezone.utc) > observed:
                after_observation = True
        if after_observation:
            total += amount
    return total


def _recheck_dispatch_financial_headroom(
    *, credit_balance_usd: float, cumulative_real_spend_usd: float, observed_at_utc: str,
    ledger_path: Path, local_gpu_seconds: float, local_cpu_seconds: float,
    planned_gpu_seconds: float | None = None,
) -> dict[str, float]:
    """Refresh remaining credit from the current ledger and this attempt's debits."""
    ledger_debit_since_observation = _ledger_spend_after_observation_usd(ledger_path, observed_at_utc)
    local_gpu_real = float(local_gpu_seconds) / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER * OBSERVED_FORMULA_TO_REAL_MULTIPLIER
    local_cpu_real = CPU_VARIANT_COST_RESERVE_USD if local_cpu_seconds > 0 else 0.0
    already_spent = ledger_debit_since_observation + local_gpu_real + local_cpu_real
    remaining_gpu_seconds = (
        max(0.0, FIVE_FOLD_SECONDS_CAP - float(local_gpu_seconds))
        if planned_gpu_seconds is None else float(planned_gpu_seconds)
    )
    remaining_cpu_cost = max(0.0, CPU_VARIANT_COST_RESERVE_USD - local_cpu_real)
    return _credit_dispatch_guard(
        credit_balance_usd=float(credit_balance_usd) - already_spent,
        cumulative_real_spend_usd=float(cumulative_real_spend_usd) + ledger_debit_since_observation + local_gpu_real + local_cpu_real,
        observed_at_utc=observed_at_utc,
        planned_gpu_seconds=remaining_gpu_seconds,
        planned_cpu_cost_usd=remaining_cpu_cost,
    )


def append_cost_ledger(
    *,
    started_at_utc: str,
    completed_at_utc: str,
    variant: str,
    max_length: int | None,
    gpu_wall_seconds: float,
    cpu_wall_seconds: float,
    status: str,
    balance_observed_at_utc: str,
    balance_observation_age_seconds: float,
    remaining_credit_usd: float,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Append an auditable per-variant record while preserving existing ledger data."""
    path = ledger_path or (PROJECT_ROOT / "research/NTL-R06A/artifacts/modal_cost_ledger.json")
    if path.is_file():
        try:
            ledger = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing Modal cost ledger is malformed; refusing replacement") from exc
        if not isinstance(ledger, dict):
            raise DataContractError("existing Modal cost ledger must be a JSON object")
    else:
        ledger = {"format_version": "modal_cost_ledger_v1", "jobs": []}
    jobs = ledger.setdefault("jobs", [])
    if not isinstance(jobs, list):
        raise DataContractError("existing Modal cost ledger jobs field must be a list")
    raw_cost = float(gpu_wall_seconds) / 3600.0 * L40S_USD_PER_HOUR
    job = {
        "job_id": f"ntl_r06a_wave2_e6_{variant}_{uuid.uuid4().hex[:12]}",
        "app_name": "whatsllm-r06a-wave2-e6-causal-fusion",
        "variant": variant, "max_content_tokens": max_length,
        "start_time_utc": started_at_utc, "end_time_utc": completed_at_utc,
        "gpu_type": "Nvidia L40S", "gpu_wall_seconds": float(gpu_wall_seconds),
        "gpu_rate_usd_per_hour": L40S_USD_PER_HOUR, "raw_gpu_formula_usd": raw_cost,
        "gpu_formula_with_15pct_reserve_usd": raw_cost * BILLING_RESERVE_MULTIPLIER,
        "cpu_cost_estimate_usd": CPU_VARIANT_COST_RESERVE_USD if cpu_wall_seconds > 0 else 0.0,
        "real_cost_estimate_usd": raw_cost * BILLING_RESERVE_MULTIPLIER * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + (CPU_VARIANT_COST_RESERVE_USD if cpu_wall_seconds > 0 else 0.0),
        "cpu_wall_seconds": float(cpu_wall_seconds), "cpu_rate_cost_basis": "record actual wall; platform rate not assumed",
        "balance_observed_at_utc": balance_observed_at_utc,
        "balance_observation_age_seconds": float(balance_observation_age_seconds),
        "remaining_credit_after_plan_usd": float(remaining_credit_usd), "status": status,
        **_scope_metadata(),
    }
    jobs.append(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return job


def _verify_e6a_completed_remote() -> dict[str, Any]:
    """Permit the secondary OLMo campaign only after a sealed E6a OOF exists."""
    root = Path("/vol/runs/NTL-R06A/W2")
    candidates = sorted(root.glob("*/e6a/attempt_*/oof_manifest.json")) if root.is_dir() else []
    for manifest_path in candidates:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("variant") != "e6a" or manifest.get("experiment_id") != MODEL_SPECS["e6a"]["experiment_id"]:
            continue
        if any(manifest.get(key) != value for key, value in _scope_metadata().items()):
            continue
        config_digest = str(manifest.get("config_digest", ""))
        attempt_root = manifest_path.parent
        fold_digests = manifest.get("fold_manifest_sha256", {})
        if set(fold_digests) != {str(index) for index in range(5)}:
            continue
        try:
            for fold in range(5):
                fold_manifest = attempt_root / f"outer_{fold}" / "artifact_manifest.json"
                if _sha256_file(fold_manifest) != fold_digests[str(fold)]:
                    raise DataContractError("E6a fold manifest digest mismatch")
                verify_immutable_fold(
                    fold_manifest.parent, experiment_id=MODEL_SPECS["e6a"]["experiment_id"],
                    variant="e6a", fold=fold, config_digest=config_digest,
                )
            file_records = manifest.get("files", {})
            for name, record in file_records.items():
                path = attempt_root / name
                if not path.is_file() or _sha256_file(path) != record.get("sha256") or path.stat().st_size != record.get("size_bytes"):
                    raise DataContractError(f"E6a aggregate artifact failed verification: {name}")
        except (OSError, DataContractError):
            continue
        return {"status": "E6A_ALL_FIVE_FOLDS_VERIFIED", "attempt_path": str(attempt_root)}
    raise DataContractError("E6b is deferred until a complete SHA-verified E6a run is present in the Volume")


def _chunk_forecast_seconds(*, folds: int, fold_seconds: float, startup_seconds: float) -> float:
    if folds <= 0:
        raise ValueError("chunk must contain at least one fold")
    return 1.15 * (float(startup_seconds) + folds * float(fold_seconds)) + 120.0


def _admit_chunk(
    *,
    folds: Sequence[int],
    fold_seconds: float,
    startup_seconds: float,
    already_charged_gpu_seconds: float,
) -> dict[str, Any]:
    forecast = _chunk_forecast_seconds(folds=len(folds), fold_seconds=fold_seconds, startup_seconds=startup_seconds)
    future_chunk_forecast = (
        _chunk_forecast_seconds(folds=2, fold_seconds=fold_seconds, startup_seconds=startup_seconds)
        if list(folds) == [1, 2] else 0.0
    )
    total_forecast = float(already_charged_gpu_seconds) + forecast + future_chunk_forecast
    if forecast >= CHUNK_FORECAST_SECONDS_CAP:
        return {"admitted": False, "reason": "chunk forecast exceeds 2,550 seconds", "forecast_seconds": forecast, "five_fold_forecast_seconds": total_forecast}
    if total_forecast >= FIVE_FOLD_SECONDS_CAP:
        return {"admitted": False, "reason": "probes plus remaining folds exceed 3,975 seconds", "forecast_seconds": forecast, "five_fold_forecast_seconds": total_forecast}
    return {"admitted": True, "reason": "within fixed timing gates", "forecast_seconds": forecast, "five_fold_forecast_seconds": total_forecast}


def _wait_for_zero_active_containers(
    function: Any,
    *,
    timeout_seconds: float = 30.0,
    poll_seconds: float = 0.5,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Poll Modal's live runner stats until this serialized job has scaled to zero."""
    if timeout_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("container drain timeout and poll interval must be positive")
    get_stats = getattr(function, "get_current_stats", None)
    if not callable(get_stats):
        raise DataContractError("Modal SDK cannot verify active-container state for this function")
    started = clock()
    deadline = started + float(timeout_seconds)
    while True:
        stats = get_stats()
        runners = getattr(stats, "num_total_runners", None)
        active_inputs = getattr(stats, "num_running_inputs", None)
        if runners is None or active_inputs is None:
            raise DataContractError("Modal live stats lack runner/input counts; zero-billing verification is unavailable")
        if int(runners) == 0 and int(active_inputs) == 0:
            return float(clock() - started)
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimingBudgetExceeded("Modal job returned but active billing containers did not scale to zero")
        sleep(min(float(poll_seconds), remaining))


def _timed_remote_call(function: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    start = time.monotonic()
    result = None
    remote_error: Exception | None = None
    try:
        result = function.remote(*args, **kwargs)
    except Exception as exc:
        remote_error = exc
    try:
        _wait_for_zero_active_containers(function)
    except Exception as drain_exc:
        elapsed = float(time.monotonic() - start)
        error_type = type(drain_exc).__name__ if remote_error is None else f"{type(remote_error).__name__};zero_active_check_{type(drain_exc).__name__}"
        raise RemoteCallFailure(error_type, elapsed) from (remote_error or drain_exc)
    elapsed = float(time.monotonic() - start)
    if remote_error is not None:
        raise RemoteCallFailure(type(remote_error).__name__, elapsed) from remote_error
    remote_seconds = float(result.get("invocation_wall_seconds", result.get("chunk_wall_seconds", result.get("probe_invocation_wall_seconds", 0.0)))) if isinstance(result, Mapping) else 0.0
    return result, max(elapsed, remote_seconds)


class RemoteCallFailure(RuntimeError):
    """Preserve failed Modal call wall time for the spending ledger."""

    def __init__(self, remote_error_type: str, elapsed_seconds: float):
        super().__init__(f"Modal call failed ({remote_error_type}) after {elapsed_seconds:.3f}s")
        self.remote_error_type = remote_error_type
        self.elapsed_seconds = float(elapsed_seconds)


def _pull_sealed_volume_attempt(
    *, remote_relative_path: str, local_attempt_path: Path, modal_cli: str | None = None,
    run: Callable[..., Any] = subprocess.run,
) -> Path:
    """Download a sealed attempt file by file without overwriting local data."""
    relative = Path(remote_relative_path)
    if (
        relative.is_absolute() or ".." in relative.parts
        or relative.parts[:3] != ("runs", "NTL-R06A", "W2") or len(relative.parts) <= 3
    ):
        raise DataContractError("artifact pull path must remain under the registered Wave-2 runs directory")
    root = PROJECT_ROOT.resolve(strict=True)
    runs_root = root / "runs"
    experiment_root = runs_root / "NTL-R06A"
    w2_candidate = experiment_root / "W2"
    if any(path.is_symlink() for path in (runs_root, experiment_root, w2_candidate)):
        raise DataContractError("local artifact destination contains a symlinked component")
    w2_root = w2_candidate.resolve(strict=False)

    candidate = Path(local_attempt_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    if ".." in candidate.parts:
        raise DataContractError("local artifact destination escapes runs/NTL-R06A/W2")
    candidate = Path(os.path.abspath(candidate))
    ancestor = candidate
    while True:
        if ancestor.is_symlink():
            raise DataContractError("local artifact destination contains a symlinked component")
        if ancestor == w2_root or ancestor == root or ancestor.parent == ancestor:
            break
        ancestor = ancestor.parent

    target = candidate.resolve(strict=False)
    try:
        rel_to_w2 = target.relative_to(w2_root)
    except ValueError as exc:
        raise DataContractError("local artifact destination escapes runs/NTL-R06A/W2") from exc
    if len(rel_to_w2.parts) < 1:
        raise DataContractError("local artifact destination must be a strict descendant of runs/NTL-R06A/W2")
    if target.exists():
        if not target.is_dir() or any(path.is_file() for path in target.rglob("*")):
            raise DataContractError("local immutable attempt destination already exists and is non-empty; refusing overwrite")
        if any(path.is_symlink() for path in target.rglob("*")):
            raise DataContractError("local artifact destination contains a symlinked component")
    executable = modal_cli or shutil.which("modal")
    if not executable:
        raise DataContractError("Modal CLI is required to pull sealed Volume artifacts before final scoring")
    target.mkdir(parents=True, exist_ok=True)

    remote_root = relative.as_posix()
    pending_directories = [remote_root]
    visited_directories: set[str] = set()
    remote_files: list[str] = []
    remote_prefix = remote_root + "/"
    while pending_directories:
        current_remote = pending_directories.pop(0)
        if current_remote in visited_directories:
            continue
        visited_directories.add(current_remote)
        completed = run(
            [executable, "volume", "ls", "--json", VOLUME_NAME, current_remote],
            check=False, capture_output=True, text=True,
        )
        if int(getattr(completed, "returncode", 1)) != 0:
            detail = str(getattr(completed, "stderr", ""))[-1000:]
            raise DataContractError(f"Modal Volume artifact listing failed: {detail}")
        try:
            entries = json.loads(str(getattr(completed, "stdout", "")))
        except json.JSONDecodeError as exc:
            raise DataContractError("Modal Volume artifact listing did not return valid JSON") from exc
        if not isinstance(entries, list):
            raise DataContractError("Modal Volume artifact listing must be a JSON array")
        for entry in entries:
            if not isinstance(entry, dict):
                raise DataContractError("Modal Volume artifact listing contains an invalid entry")
            filename = entry.get("filename")
            kind = entry.get("type")
            if not isinstance(filename, str) or not filename.startswith(remote_prefix):
                raise DataContractError("Modal Volume artifact listing returned a path outside the sealed attempt")
            if filename.startswith("/") or "\\" in filename or any(part in {"", ".", ".."} for part in filename.split("/")):
                raise DataContractError("Modal Volume artifact listing contains an unsafe path")
            remote_path = PurePosixPath(filename)
            if remote_path.is_absolute() or not remote_path.parts or remote_path.parts[:len(relative.parts)] != relative.parts:
                raise DataContractError("Modal Volume artifact listing contains an unsafe path")
            parent_remote = PurePosixPath(current_remote)
            if remote_path.parent != parent_remote:
                raise DataContractError("Modal Volume artifact listing contains a non-child path")
            if kind == "dir":
                pending_directories.append(filename)
            elif kind == "file":
                remote_files.append(filename)
            else:
                raise DataContractError("Modal Volume artifact listing contains a non-file, non-directory entry")

    if not remote_files:
        raise DataContractError("sealed Volume attempt contains no files")
    for remote_file in remote_files:
        rel_subpath = PurePosixPath(remote_file[len(remote_prefix):])
        if rel_subpath.is_absolute() or not rel_subpath.parts or any(part in {"", ".", ".."} for part in rel_subpath.parts):
            raise DataContractError("Modal Volume artifact listing contains an unsafe file path")
        dest = target.joinpath(*rel_subpath.parts)
        try:
            dest.resolve(strict=False).relative_to(target)
        except ValueError as exc:
            raise DataContractError("local artifact destination escapes the sealed attempt") from exc
        if dest.exists():
            raise DataContractError(f"local immutable attempt destination already contains a file; refusing overwrite: {rel_subpath}")
        parent = dest.parent
        while parent != target:
            if parent.exists() and parent.is_symlink():
                raise DataContractError("local artifact destination contains a symlinked component")
            parent = parent.parent
        if target.is_symlink():
            raise DataContractError("local artifact destination contains a symlinked component")
        dest.parent.mkdir(parents=True, exist_ok=True)
        parent = dest.parent
        while parent != target:
            if parent.is_symlink():
                raise DataContractError("local artifact destination contains a symlinked component")
            parent = parent.parent
        try:
            dest.parent.resolve(strict=True).relative_to(target)
        except ValueError as exc:
            raise DataContractError("local artifact destination escapes the sealed attempt") from exc
        pulled = run(
            [executable, "volume", "get", VOLUME_NAME, remote_file, str(dest)],
            check=False, capture_output=True, text=True,
        )
        if int(getattr(pulled, "returncode", 1)) != 0 or not dest.is_file():
            detail = str(getattr(pulled, "stderr", ""))[-1000:]
            raise DataContractError(f"Modal Volume artifact pull failed for {remote_file}: {detail}")
    return target


def _pull_aggregate_volume_outputs(
    *, remote_relative_path: str, local_attempt_path: Path, modal_cli: str | None = None,
    run: Callable[..., Any] = subprocess.run,
) -> list[Path]:
    """Download final aggregate files after the five sealed fold directories are local."""
    relative = Path(remote_relative_path)
    if (
        relative.is_absolute() or ".." in relative.parts
        or relative.parts[:3] != ("runs", "NTL-R06A", "W2") or len(relative.parts) <= 3
    ):
        raise DataContractError("aggregate pull path must remain under the registered Wave-2 runs directory")
    root = PROJECT_ROOT.resolve(strict=True)
    target = local_attempt_path.resolve(strict=True)
    try:
        target.relative_to(root / "runs" / "NTL-R06A" / "W2")
    except ValueError as exc:
        raise DataContractError("local aggregate destination escapes runs/NTL-R06A/W2") from exc
    executable = modal_cli or shutil.which("modal")
    if not executable:
        raise DataContractError("Modal CLI is required to pull final aggregate artifacts")
    files = ("oof.parquet", "stage1_oof.parquet", "metrics.json", "timing.json", "oof_manifest.json")
    pulled: list[Path] = []
    for name in files:
        local_file = target / name
        if local_file.exists():
            raise DataContractError(f"local aggregate destination already exists; refusing overwrite: {name}")
        completed = run(
            [executable, "volume", "get", VOLUME_NAME, f"{relative.as_posix()}/{name}", str(local_file)],
            check=False, capture_output=True, text=True,
        )
        if int(getattr(completed, "returncode", 1)) != 0 or not local_file.is_file():
            detail = str(getattr(completed, "stderr", ""))[-1000:]
            raise DataContractError(f"Modal aggregate artifact pull failed for {name}: {detail}")
        pulled.append(local_file)
    return pulled


def _verify_local_aggregate_outputs(
    attempt_root: Path, *, variant: str, attempt_id: str, config_digest: str, config: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify downloaded sealed artifacts, then independently score the aggregate OOF locally."""
    import pandas as pd
    import pyarrow.parquet as pq

    experiment_id = str(config["experiment_id"])
    manifest_path = attempt_root / "oof_manifest.json"
    if not manifest_path.is_file():
        raise DataContractError("pulled attempt lacks its aggregate OOF manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_identity = {"experiment_id": experiment_id, "variant": variant, "attempt_id": attempt_id, "config_digest": config_digest}
    if any(manifest.get(key) != value for key, value in expected_identity.items()):
        raise DataContractError("pulled aggregate manifest identity differs from this attempt")
    for key, value in _scope_metadata().items():
        if manifest.get(key) != value:
            raise DataContractError(f"pulled aggregate manifest scope differs for {key}")
    if manifest.get("label_order") != list(CANONICAL_LABELS):
        raise DataContractError("pulled aggregate manifest label order differs from canonical order")
    required_files = {"oof.parquet", "stage1_oof.parquet", "metrics.json", "timing.json"}
    records = manifest.get("files")
    if not isinstance(records, dict) or set(records) != required_files:
        raise DataContractError("pulled aggregate manifest file roster is incomplete or unexpected")
    for name, record in records.items():
        path = attempt_root / name
        if not path.is_file() or path.stat().st_size != record.get("size_bytes") or _sha256_file(path) != record.get("sha256"):
            raise DataContractError(f"pulled aggregate artifact failed SHA-256 verification: {name}")
    expected_folds = {str(index) for index in range(5)}
    fold_manifests = manifest.get("fold_manifest_sha256")
    if not isinstance(fold_manifests, dict) or set(fold_manifests) != expected_folds:
        raise DataContractError("pulled aggregate manifest lacks all five fold manifest digests")
    for fold in range(5):
        fold_dir = attempt_root / f"outer_{fold}"
        fold_manifest = fold_dir / "artifact_manifest.json"
        if _sha256_file(fold_manifest) != fold_manifests[str(fold)]:
            raise DataContractError(f"pulled fold {fold} manifest digest mismatch")
        verify_immutable_fold(
            fold_dir, experiment_id=experiment_id, variant=variant, fold=fold, config_digest=config_digest,
        )
    oof_payload = (attempt_root / "oof.parquet").read_bytes()
    _validate_oof_parquet_metadata(oof_payload, experiment_id=experiment_id)
    oof = pq.read_table(io.BytesIO(oof_payload)).to_pandas()
    validate_oof_frame(oof, expected_rows=900)
    stage1_payload = (attempt_root / "stage1_oof.parquet").read_bytes()
    _validate_oof_parquet_metadata(stage1_payload, experiment_id=experiment_id + "_stage1")
    stage1_oof = pq.read_table(io.BytesIO(stage1_payload)).to_pandas()
    validate_oof_frame(stage1_oof, expected_rows=900)
    dev, _, _, _ = _load_remote_inputs()
    dev_ids = dev["id"].astype(str).tolist()
    if oof["id"].astype(str).tolist() != dev_ids or stage1_oof["id"].astype(str).tolist() != dev_ids:
        raise DataContractError("pulled aggregate OOF rows do not match the approved Dev ID order")
    for field in ("prompt_id", "model", "r06_dev_fold"):
        expected_values = dev[field].astype(int).tolist() if field == "r06_dev_fold" else dev[field].astype(str).tolist()
        for candidate in (oof, stage1_oof):
            actual_values = candidate[field].astype(int).tolist() if field == "r06_dev_fold" else candidate[field].astype(str).tolist()
            if actual_values != expected_values:
                raise DataContractError(f"pulled aggregate OOF {field} identity differs from Dev projection")
    metrics = json.loads((attempt_root / "metrics.json").read_text(encoding="utf-8"))
    timing = json.loads((attempt_root / "timing.json").read_text(encoding="utf-8"))
    for key, value in _scope_metadata().items():
        if metrics.get(key) != value or timing.get(key) != value:
            raise DataContractError(f"pulled aggregate report scope differs for {key}")
    rescored = metrics_adapter(dev, oof)
    recorded_stage2 = metrics.get("stage2", {})
    for metric_name in ("balanced_accuracy_18", "multi_class_log_loss"):
        if not math.isclose(float(rescored[metric_name]), float(recorded_stage2[metric_name]), rel_tol=0.0, abs_tol=1e-12):
            raise DataContractError(f"downloaded Stage-2 aggregate score differs on local verification: {metric_name}")
    return {
        "status": "LOCAL_ARTIFACTS_VERIFIED_AND_RESCORED",
        "local_attempt_path": str(attempt_root),
        "oof_path": str(attempt_root / "oof.parquet"),
        "metrics_path": str(attempt_root / "metrics.json"),
        "timing_path": str(attempt_root / "timing.json"),
        "metrics": rescored,
    }


def _check_modal_cli_container_drain(
    *, modal_cli: str | None = None, run: Callable[..., Any] = subprocess.run,
    verify_drained: bool = False,
) -> dict[str, Any]:
    """Inspect both CLI views; modal run's caller app may persist until CLI exit.

    Each independent listing is capped at 45 seconds (90 seconds combined).
    During an in-process ``modal run``, one active ephemeral E6 app can be the
    current caller and is expected to close when that CLI process exits. The
    explicit post-exit verifier permits only terminal E6 rows with zero tasks.
    """
    executable = modal_cli or shutil.which("modal")
    if not executable:
        if verify_drained:
            raise DataContractError("post-exit Modal drain verification requires the Modal CLI")
        return {"status": "CLI_UNAVAILABLE_SDK_DRAIN_VERIFIED", "checked": False}
    errors: list[tuple[str, Exception]] = []
    container_payload: Any = None
    app_payload: Any = None

    def read_json_listing(args: list[str], label: str) -> Any:
        try:
            completed = run(
                args, check=False, capture_output=True, text=True,
                timeout=MODAL_DRAIN_CLI_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimingBudgetExceeded(
                f"Modal {label} did not return within {MODAL_DRAIN_CLI_TIMEOUT_SECONDS} seconds"
            ) from exc
        if int(getattr(completed, "returncode", 1)) != 0:
            raise DataContractError(f"Modal {label} failed after the last remote call")
        try:
            return json.loads(str(getattr(completed, "stdout", "")))
        except json.JSONDecodeError as exc:
            raise DataContractError(f"Modal {label} did not return valid JSON") from exc

    # Always attempt both read-only views, even if one command fails or times out.
    try:
        try:
            container_payload = read_json_listing([executable, "container", "list", "--json"], "container list")
        except Exception as exc:
            errors.append(("container list", exc))
    finally:
        try:
            app_payload = read_json_listing([executable, "app", "list", "--json"], "app list")
        except Exception as exc:
            errors.append(("app list", exc))
    if errors:
        detail = "; ".join(f"{name}: {type(exc).__name__}: {exc}" for name, exc in errors)
        if any(isinstance(exc, TimingBudgetExceeded) for _, exc in errors):
            raise TimingBudgetExceeded(f"Modal drain listings could not complete: {detail}") from errors[0][1]
        raise DataContractError(f"Modal drain listings could not be verified: {detail}") from errors[0][1]

    def collect_records(value: Any, collection_keys: tuple[str, ...]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []

        def collect(item: Any) -> None:
            if isinstance(item, list):
                for child in item:
                    collect(child)
            elif isinstance(item, dict):
                nested = [item[key] for key in collection_keys if isinstance(item.get(key), list)]
                if nested:
                    for child in nested:
                        collect(child)
                else:
                    records.append(item)

        collect(value)
        return records

    container_records = collect_records(container_payload, ("containers", "items", "results"))
    app_records = collect_records(app_payload, ("apps", "items", "results"))
    active_containers = []
    for record in container_records:
        state_value = next((record.get(key) for key in ("state", "status", "container_state", "lifecycle_state") if record.get(key) is not None), None)
        state = str(state_value).casefold() if state_value is not None else ""
        # Modal's container list is the live runner inventory; missing status is
        # treated as active so an unfamiliar CLI schema cannot hide a runner.
        if state not in {"stopped", "completed", "terminated", "done", "failed"}:
            active_containers.append(record)
    if active_containers:
        raise TimingBudgetExceeded("Modal CLI still lists active containers after the final call")

    named_apps: list[dict[str, Any]] = []
    active_apps: list[dict[str, Any]] = []
    ephemeral_active_apps: list[dict[str, Any]] = []
    deployed_apps: list[dict[str, Any]] = []
    terminal_states = {"stopped", "completed", "terminated", "done", "failed"}
    active_states = {"running", "deployed", "starting", "initializing", "serving", "stopping", "active", "ephemeral"}
    for record in app_records:
        encoded = json.dumps(record, sort_keys=True, default=str)
        named_app = APP_NAME in encoded
        if not named_app:
            continue
        named_apps.append(record)
        state_value = next((record.get(key) for key in ("state", "status", "app_state", "lifecycle_state") if record.get(key) is not None), None)
        state = str(state_value).casefold() if state_value is not None else ""
        if "deployed" in state or bool(record.get("deployed", False)) or bool(record.get("is_deployed", False)):
            deployed_apps.append(record)
        is_active = state in active_states or any(token in state for token in active_states if token != "ephemeral")
        if is_active:
            active_apps.append(record)
            ephemeral_marker = state == "ephemeral" or any(
                record.get(key) is True
                or (isinstance(record.get(key), (int, float)) and not isinstance(record.get(key), bool) and record[key] > 0)
                or str(record.get(key, "")).casefold() in {"ephemeral", "caller", "current"}
                for key in (
                    "ephemeral", "is_ephemeral", "ephemeral_app", "app_type", "lifecycle",
                    "ephemeral_caller_apps_pending_cli_exit",
                )
            )
            if ephemeral_marker:
                ephemeral_active_apps.append(record)
        elif not any(token in state for token in terminal_states):
            raise DataContractError("Modal app list names this E6 app but omits a verifiable lifecycle state")
    if verify_drained:
        for record in named_apps:
            state_value = next(
                (record.get(key) for key in ("state", "status", "app_state", "lifecycle_state") if record.get(key) is not None),
                None,
            )
            state = str(state_value).casefold() if state_value is not None else ""
            try:
                task_count = int(record.get("tasks", 0) or 0)
            except (TypeError, ValueError, OverflowError) as exc:
                raise DataContractError("post-exit Modal app task count is invalid") from exc
            is_deployed = (
                "deployed" in state
                or bool(record.get("deployed", False))
                or bool(record.get("is_deployed", False))
            )
            if state not in terminal_states or task_count != 0 or is_deployed:
                raise TimingBudgetExceeded("post-exit Modal verification lists an active or non-drained E6 app")
    if deployed_apps:
        raise TimingBudgetExceeded("Modal CLI still lists a deployed E6 app")
    non_ephemeral_active = [record for record in active_apps if record not in ephemeral_active_apps]
    if non_ephemeral_active:
        raise TimingBudgetExceeded("Modal CLI still lists a non-caller active E6 app")
    if len(ephemeral_active_apps) > 1:
        raise TimingBudgetExceeded("Modal CLI lists more than one active ephemeral E6 app")
    return {
        "status": "EPHEMERAL_CALLER_PENDING_CLI_EXIT" if ephemeral_active_apps else "NO_ACTIVE_E6_APP_OR_CONTAINER",
        "checked": True,
        "listed_containers": len(container_records), "listed_apps": len(app_records),
        "active_e6_containers": 0, "active_e6_apps": len(active_apps),
        "ephemeral_caller_apps_pending_cli_exit": len(ephemeral_active_apps),
        "verify_drained": bool(verify_drained),
    }


def _reconstruct_sealed_attempt_metadata(
    *, attempt_root: Path, variant: str, attempt_id: str, config_digest: str,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Verify sealed folds and recover the identity and timing needed for CPU aggregation."""
    reports: dict[str, Mapping[str, Any]] = {}
    for fold in range(5):
        fold_dir = attempt_root / f"outer_{fold}"
        payloads = verify_immutable_fold(
            fold_dir, experiment_id=MODEL_SPECS[variant]["experiment_id"],
            variant=variant, fold=fold, config_digest=config_digest,
        )
        try:
            report = json.loads(payloads["fold_report.json"].decode("utf-8"))
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataContractError(f"sealed fold {fold} report is missing or malformed") from exc
        if not isinstance(report, dict):
            raise DataContractError(f"sealed fold {fold} report must be a JSON object")
        if (
            report.get("variant") != variant
            or report.get("config_digest") != config_digest
            or report.get("experiment_id") != MODEL_SPECS[variant]["experiment_id"]
            or report.get("fold") != fold
        ):
            raise DataContractError(f"sealed fold {fold} report identity is inconsistent")
        reports[str(fold)] = report

    base_revision: str | None = None
    max_length: int | None = None
    completed_fold_seconds: dict[str, float] = {}
    recovered_fold_timings: dict[str, dict[str, float]] = {}
    for fold in range(5):
        key = str(fold)
        report = reports[key]
        embedded_config = report.get("config", {})
        if not isinstance(embedded_config, Mapping):
            raise DataContractError(f"sealed fold {fold} report config is malformed")
        if embedded_config.get("variant", variant) != variant or embedded_config.get("experiment_id", MODEL_SPECS[variant]["experiment_id"]) != MODEL_SPECS[variant]["experiment_id"]:
            raise DataContractError(f"sealed fold {fold} config identity is inconsistent")
        revision_values = [
            report.get("base_model_revision"), report.get("model_revision"),
            embedded_config.get("resolved_commit_sha"),
        ]
        revision_values = [value for value in revision_values if value is not None]
        if not revision_values or any(not isinstance(value, str) or not value.strip() for value in revision_values):
            raise DataContractError(f"sealed fold {fold} report lacks its base model revision")
        if len(set(revision_values)) != 1:
            raise DataContractError(f"sealed fold {fold} config has a different base model revision")
        revision = revision_values[0]
        if base_revision is None:
            base_revision = revision
        elif revision != base_revision:
            raise DataContractError("sealed folds use inconsistent base model revisions")

        raw_lengths = [
            report.get("max_content_tokens"), report.get("tokenizer_max_content_tokens"),
            embedded_config.get("max_content_tokens"),
        ]
        raw_lengths = [value for value in raw_lengths if value is not None]
        if not raw_lengths or any(isinstance(value, bool) for value in raw_lengths):
            raise DataContractError(f"sealed fold {fold} report has an invalid content-token limit")
        try:
            parsed_lengths = [int(value) for value in raw_lengths]
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataContractError(f"sealed fold {fold} report has an invalid content-token limit") from exc
        if any(isinstance(value, float) and not value.is_integer() for value in raw_lengths) or len(set(parsed_lengths)) != 1:
            raise DataContractError(f"sealed fold {fold} report content-token limits are inconsistent")
        fold_max_length = parsed_lengths[0]
        if max_length is None:
            max_length = fold_max_length
        elif fold_max_length != max_length:
            raise DataContractError("sealed folds use inconsistent content-token limits")

        def duration(value: Any, name: str) -> float:
            if isinstance(value, bool):
                raise DataContractError(f"sealed fold {fold} report has an invalid {name}")
            try:
                seconds = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise DataContractError(f"sealed fold {fold} report has an invalid {name}") from exc
            if not math.isfinite(seconds) or seconds <= 0.0 or seconds >= FOLD_SECONDS_CAP:
                raise DataContractError(f"sealed fold {fold} report has an invalid or over-cap {name}")
            return seconds

        try:
            stage1_seconds = duration(report["stage1"]["seconds"], "Stage-1 duration")
            stage2_seconds = duration(report["stage2"]["seconds"], "Stage-2 duration")
            token_prepare_seconds = duration(report["token_prepare_seconds"], "token preparation duration")
            serialization_reload_seconds = duration(report["serialization_reload_seconds"], "serialization and reload duration")
        except (KeyError, TypeError) as exc:
            raise DataContractError(f"sealed fold {fold} report lacks timing needed for CPU recovery") from exc
        phase_sum = duration(
            token_prepare_seconds + stage1_seconds + stage2_seconds + serialization_reload_seconds,
            "sum of sealed phase durations",
        )
        direct_duration_fields = (
            (name, duration(report[name], name))
            for name in ("fold_inclusive_seconds", "fold_wall_seconds", "fold_pre_commit_seconds")
            if name in report
        )
        direct_durations = list(direct_duration_fields)
        for name, direct_seconds in direct_durations:
            if direct_seconds < phase_sum:
                raise DataContractError(f"sealed fold {fold} {name} is shorter than its recorded phase durations")
        if direct_durations:
            fold_seconds = direct_durations[0][1]
            timing_basis = direct_durations[0][0]
        else:
            fold_seconds = phase_sum
            timing_basis = "sealed_phase_lower_bound"
        completed_fold_seconds[key] = fold_seconds
        recovered_fold_timings[key] = {
            "token_prepare_seconds": token_prepare_seconds,
            "stage1_seconds": stage1_seconds,
            "stage2_seconds": stage2_seconds,
            "serialization_reload_seconds": serialization_reload_seconds,
            "timing_basis": timing_basis,
            "fold_inclusive_seconds": fold_seconds,
        }

    assert base_revision is not None and max_length is not None
    config = _resolved_variant_config(variant=variant, base_revision=base_revision, max_length=max_length)
    preflight_timing = {
        "recovered_existing_attempt": True,
        "source": "sealed_outer_fold_reports",
        "variant": variant,
        "base_model_revision": base_revision,
        "max_content_tokens": max_length,
        "fold_timings": recovered_fold_timings,
    }
    return config, completed_fold_seconds, preflight_timing


def _orchestrate_e6_campaign(
    *, variant: str, credit_balance_usd: float, cumulative_real_spend_usd: float,
    balance_observed_at_utc: str, remote_functions: Mapping[str, Any],
    finalize_existing_attempt: str | None = None, config_digest: str | None = None,
    cost_ledger_path: Path | None = None,
    artifact_puller: Callable[..., Path] | None = None,
    aggregate_artifact_puller: Callable[..., Sequence[Path]] | None = None,
    local_artifact_verifier: Callable[..., Mapping[str, Any]] | None = None,
    container_drain_checker: Callable[[], Mapping[str, Any]] | None = None,
    cost_ledger_appender: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run the local Modal orchestration with injectable boundaries for offline tests."""
    ledger_path = cost_ledger_path or (PROJECT_ROOT / "research/NTL-R06A/artifacts/modal_cost_ledger.json")
    puller = artifact_puller or _pull_sealed_volume_attempt
    aggregate_puller = aggregate_artifact_puller or _pull_aggregate_volume_outputs
    verifier = local_artifact_verifier or _verify_local_aggregate_outputs
    check_containers = container_drain_checker or _check_modal_cli_container_drain
    ledger_appender = cost_ledger_appender or append_cost_ledger
    started = datetime.now(timezone.utc)
    local_gpu_seconds = 0.0
    local_cpu_seconds = 0.0
    try:
        safe_initial_credit = float(credit_balance_usd)
        if not math.isfinite(safe_initial_credit) or safe_initial_credit < 0.0:
            safe_initial_credit = 0.0
    except (TypeError, ValueError, OverflowError):
        safe_initial_credit = 0.0
    financial_gate = {
        "balance_observation_age_seconds": 0.0,
        "remaining_credit_after_plan_usd": safe_initial_credit,
    }
    status = "FAILED"
    chosen_length: int | None = None
    attempt_id = uuid.uuid4().hex
    outcome: dict[str, Any] | None = None
    recovery_started: float | None = None
    try:
        finalize_only = finalize_existing_attempt is not None or config_digest is not None
        if finalize_only and (
            not isinstance(finalize_existing_attempt, str) or not finalize_existing_attempt
            or not isinstance(config_digest, str) or not config_digest
            or re.fullmatch(r"[0-9a-zA-Z_-]{8,128}", finalize_existing_attempt) is None
            or re.fullmatch(r"[0-9a-zA-Z_-]{8,128}", config_digest) is None
        ):
            raise DataContractError("finalize-existing-attempt and config-digest must each match [0-9a-zA-Z_-]{8,128}")
        if variant not in MODEL_SPECS:
            raise DataContractError("choose exactly one variant: e6a or e6b")
        if finalize_only:
            if "finalize" not in remote_functions:
                raise DataContractError("finalize-only recovery is missing the aggregate remote function handle")
            attempt_id = finalize_existing_attempt
            financial_gate = _recheck_dispatch_financial_headroom(
                credit_balance_usd=credit_balance_usd, cumulative_real_spend_usd=cumulative_real_spend_usd,
                observed_at_utc=balance_observed_at_utc, ledger_path=ledger_path,
                local_gpu_seconds=0.0, local_cpu_seconds=0.0, planned_gpu_seconds=0.0,
            )
            recovery_started = time.monotonic()
            remote_relative = f"runs/NTL-R06A/W2/{config_digest}/{variant}/attempt_{attempt_id}"
            local_attempt = PROJECT_ROOT / remote_relative
            pulled = puller(remote_relative_path=remote_relative, local_attempt_path=local_attempt)
            config, completed_fold_seconds, preflight_timing = _reconstruct_sealed_attempt_metadata(
                attempt_root=pulled, variant=variant, attempt_id=attempt_id, config_digest=config_digest,
            )
            chosen_length = int(config["max_content_tokens"])
            aggregate, seconds = _timed_remote_call(
                remote_functions["finalize"], variant, attempt_id, config_digest,
                config, preflight_timing, completed_fold_seconds,
            )
            local_cpu_seconds += seconds
            aggregate_puller(remote_relative_path=remote_relative, local_attempt_path=pulled)
            local_artifacts = verifier(
                pulled, variant=variant, attempt_id=attempt_id, config_digest=config_digest, config=config,
            )
            local_cpu_seconds = max(local_cpu_seconds, float(time.monotonic() - recovery_started))
            status = "COMPLETED_ALL_FIVE_FOLDS"
            outcome = {
                "status": status, "variant": variant, "max_content_tokens": chosen_length,
                "attempt_id": attempt_id, "config_digest": config_digest,
                "preflight_timing": preflight_timing, "completed_fold_seconds": completed_fold_seconds,
                "aggregate": aggregate, "local_artifacts": local_artifacts,
                "financial_gate": financial_gate,
                "gpu_wall_seconds": 0.0, "cpu_wall_seconds": local_cpu_seconds,
            }
            return outcome
        required_functions = {"verify", "cache", "audit", "preflight", "chunk", "finalize"}
        if not required_functions.issubset(remote_functions):
            raise DataContractError("orchestrator is missing a required remote function handle")
        financial_gate = _recheck_dispatch_financial_headroom(
            credit_balance_usd=credit_balance_usd, cumulative_real_spend_usd=cumulative_real_spend_usd,
            observed_at_utc=balance_observed_at_utc, ledger_path=ledger_path,
            local_gpu_seconds=0.0, local_cpu_seconds=0.0,
        )
        if variant == "e6b":
            try:
                _, seconds = _timed_remote_call(remote_functions["verify"])
                local_cpu_seconds += seconds
            except RemoteCallFailure as exc:
                local_cpu_seconds += exc.elapsed_seconds
                raise
        try:
            cache, seconds = _timed_remote_call(remote_functions["cache"])
            local_cpu_seconds += seconds
        except RemoteCallFailure as exc:
            local_cpu_seconds += exc.elapsed_seconds
            raise
        try:
            audit, seconds = _timed_remote_call(remote_functions["audit"])
            local_cpu_seconds += seconds
        except RemoteCallFailure as exc:
            local_cpu_seconds += exc.elapsed_seconds
            raise
        probe_results = []
        selected_probe = None
        for cap in (512, 320):
            if cap == 320 and not audit["models"][variant]["dev_rows_covered_by_320"]:
                probe_results.append({"max_content_tokens": 320, "admitted": False, "reason": "320-token recipe truncates at least one Dev row"})
                break
            financial_gate = _recheck_dispatch_financial_headroom(
                credit_balance_usd=credit_balance_usd, cumulative_real_spend_usd=cumulative_real_spend_usd,
                observed_at_utc=balance_observed_at_utc, ledger_path=ledger_path,
                local_gpu_seconds=local_gpu_seconds, local_cpu_seconds=local_cpu_seconds,
            )
            try:
                probe, seconds = _timed_remote_call(remote_functions["preflight"], variant, cap, audit["audit_path"])
                local_gpu_seconds += seconds
                probe_results.append(probe)
                if probe.get("admitted"):
                    selected_probe = probe
                    chosen_length = cap
                    break
            except RemoteCallFailure as exc:
                local_gpu_seconds += exc.elapsed_seconds
                probe_results.append({"max_content_tokens": cap, "admitted": False, "reason": f"preflight invocation failed: {exc.remote_error_type}"})
                if cap == 320 or "zero_active_check" in exc.remote_error_type:
                    raise
        if selected_probe is None:
            status = "INCOMPLETE_PREFLIGHT_GATE"
            raise DataContractError("both registered E6 preflight paths failed or were inadmissible")
        prior_probe_seconds = max(0.0, local_gpu_seconds - float(selected_probe.get("probe_invocation_wall_seconds", 0.0)))
        full_variant_forecast = float(selected_probe["projected_five_folds_plus_probes_seconds"]) + prior_probe_seconds
        if full_variant_forecast > FIVE_FOLD_SECONDS_CAP:
            status = "INCOMPLETE_TIMING_BUDGET"
            raise TimingBudgetExceeded("cumulative probes plus projected five folds exceed 3,975 seconds")
        model_entry = selected_probe["model_entry"]
        input_digests = selected_probe["input_digests"]
        code_hashes = selected_probe["code_digests"]
        config_digest, config = _fold_config_digest(
            variant=variant, max_length=chosen_length, model_entry=model_entry,
            input_digests=input_digests, code_digests=code_hashes,
        )
        financial_gate = _recheck_dispatch_financial_headroom(
            credit_balance_usd=credit_balance_usd, cumulative_real_spend_usd=cumulative_real_spend_usd,
            observed_at_utc=balance_observed_at_utc, ledger_path=ledger_path,
            local_gpu_seconds=local_gpu_seconds, local_cpu_seconds=local_cpu_seconds,
        )
        fold_forecast = float(selected_probe.get("projected_fold_seconds_padded_1_15", FOLD_SECONDS_CAP - 1.0))
        try:
            fold0, seconds = _timed_remote_call(
                remote_functions["chunk"], variant, [0], chosen_length, attempt_id,
                config_digest, config, max(0.0, FIVE_FOLD_SECONDS_CAP - local_gpu_seconds), fold_forecast,
            )
            local_gpu_seconds += seconds
        except RemoteCallFailure as exc:
            local_gpu_seconds += exc.elapsed_seconds
            raise
        fold0_report = fold0["fold_reports"][0]
        actual_fold_seconds = float(fold0_report["fold_inclusive_seconds"])
        completed_fold_seconds = {"0": actual_fold_seconds}
        if actual_fold_seconds > FOLD_SECONDS_CAP:
            status = "INCOMPLETE_FOLD0_TIME_GATE"
            raise TimingBudgetExceeded("actual fold 0 inclusive time exceeded 780 seconds")
        startup = float(selected_probe.get("model_load_seconds", 0.0))
        fold_seconds = actual_fold_seconds
        already = local_gpu_seconds
        for chunk in ([1, 2], [3, 4]):
            admission = _admit_chunk(
                folds=chunk, fold_seconds=fold_seconds, startup_seconds=startup,
                already_charged_gpu_seconds=already,
            )
            if not admission["admitted"]:
                status = "INCOMPLETE_TIMING_BUDGET"
                raise TimingBudgetExceeded(admission["reason"])
            financial_gate = _recheck_dispatch_financial_headroom(
                credit_balance_usd=credit_balance_usd, cumulative_real_spend_usd=cumulative_real_spend_usd,
                observed_at_utc=balance_observed_at_utc, ledger_path=ledger_path,
                local_gpu_seconds=local_gpu_seconds, local_cpu_seconds=local_cpu_seconds,
            )
            remaining_variant_gpu_seconds = max(0.0, FIVE_FOLD_SECONDS_CAP - local_gpu_seconds)
            projected_next_fold_seconds = max(fold_forecast, 1.15 * fold_seconds + 120.0)
            try:
                result, seconds = _timed_remote_call(
                    remote_functions["chunk"], variant, chunk, chosen_length, attempt_id,
                    config_digest, config, remaining_variant_gpu_seconds, projected_next_fold_seconds,
                )
                local_gpu_seconds += seconds
            except RemoteCallFailure as exc:
                local_gpu_seconds += exc.elapsed_seconds
                raise
            already = local_gpu_seconds
            for report in result.get("fold_reports", []):
                completed_fold_seconds[str(int(report["fold"]))] = float(report["fold_inclusive_seconds"])
                fold_seconds = max(fold_seconds, float(report["fold_inclusive_seconds"]))
        remote_relative = f"runs/NTL-R06A/W2/{config_digest}/{variant}/attempt_{attempt_id}"
        local_attempt = PROJECT_ROOT / remote_relative
        pulled = puller(remote_relative_path=remote_relative, local_attempt_path=local_attempt)
        try:
            aggregate, seconds = _timed_remote_call(
                remote_functions["finalize"], variant, attempt_id, config_digest,
                config, selected_probe, completed_fold_seconds,
            )
            local_cpu_seconds += seconds
        except RemoteCallFailure as exc:
            local_cpu_seconds += exc.elapsed_seconds
            raise
        aggregate_puller(remote_relative_path=remote_relative, local_attempt_path=pulled)
        local_artifacts = verifier(
            pulled, variant=variant, attempt_id=attempt_id, config_digest=config_digest, config=config,
        )
        status = "COMPLETED_ALL_FIVE_FOLDS"
        outcome = {
            "status": status, "variant": variant, "max_content_tokens": chosen_length,
            "attempt_id": attempt_id, "config_digest": config_digest,
            "cache": cache, "length_audit": audit, "preflight": probe_results,
            "fold0": fold0, "final_chunk": result, "aggregate": aggregate,
            "local_artifacts": local_artifacts,
            "financial_gate": financial_gate,
            "gpu_wall_seconds": local_gpu_seconds, "cpu_wall_seconds": local_cpu_seconds,
        }
    except Exception:
        if status == "FAILED":
            status = "FAILED_OR_STOPPED"
        raise
    finally:
        primary_error = sys.exc_info()[1]
        cleanup_error: Exception | None = None
        container_status: Mapping[str, Any] | None = None
        try:
            try:
                container_status = check_containers()
            except Exception as exc:
                cleanup_error = exc
            if outcome is not None and container_status is not None:
                outcome["container_drain"] = dict(container_status)
            if cleanup_error is not None and primary_error is None:
                status = "FAILED_DRAIN_VERIFICATION"
        finally:
            try:
                if recovery_started is not None:
                    local_cpu_seconds = max(local_cpu_seconds, float(time.monotonic() - recovery_started))
                    if outcome is not None:
                        outcome["cpu_wall_seconds"] = local_cpu_seconds
                completed = datetime.now(timezone.utc)
                ledger_appender(
                    started_at_utc=started.isoformat(), completed_at_utc=completed.isoformat(), variant=variant,
                    max_length=chosen_length, gpu_wall_seconds=local_gpu_seconds, cpu_wall_seconds=local_cpu_seconds,
                    status=status, balance_observed_at_utc=balance_observed_at_utc,
                    balance_observation_age_seconds=financial_gate["balance_observation_age_seconds"],
                    remaining_credit_usd=financial_gate["remaining_credit_after_plan_usd"],
                    ledger_path=ledger_path,
                )
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if primary_error is None and cleanup_error is not None:
            raise cleanup_error
    assert outcome is not None
    return outcome


if modal is not None and not (__name__ == "__main__" and ({"--dry-run-manifest", "--verify-drained"} & set(sys.argv))):  # pragma: no cover - Modal host/cloud boundary
    _app = modal.App(APP_NAME, include_source=False)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    _model_volume = MODEL_VOLUME
    _python_path_env = {"PYTHONPATH": REMOTE_PYTHONPATH}
    _cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(*REMOTE_PYTHON_PACKAGES).env(_python_path_env)
    _gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(*REMOTE_PYTHON_PACKAGES).env(_python_path_env)

    def _attach_explicit_uploads(image: Any, *, image_mount: str) -> Any:
        manifest = build_upload_manifest(PROJECT_ROOT)
        explicit_paths = sorted({entry.relative_path for entry in manifest if entry.mount == image_mount})
        for relative in explicit_paths:
            source = _safe_regular_file(PROJECT_ROOT, relative)
            destination = "/root/" + relative
            image = image.add_local_file(str(source), destination, copy=False)
        return image

    # All image-mount calls are guarded by modal.is_local(); no project-wide
    # directory mount or implicit source mount is configured.
    if modal.is_local():
        _cpu_image = _attach_explicit_uploads(_cpu_image, image_mount="cpu_image_file")
        _gpu_image = _attach_explicit_uploads(_gpu_image, image_mount="gpu_image_file")

    @_app.function(
        image=_cpu_image, volumes={"/vol": _model_volume}, cpu=2.0, memory=16384, timeout=1800,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def cache_e6_models() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        import sklearn
        import sentencepiece
        import safetensors
        import transformers
        import torch as torch_runtime
        from whatsllm.metrics import evaluate_predictions

        if not callable(evaluate_predictions):
            raise DataContractError("whatsllm.metrics.evaluate_predictions is unavailable")
        import_smoke = {
            "torch": torch_runtime.__version__, "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__, "safetensors": safetensors.__version__,
            "sentencepiece": getattr(sentencepiece, "__version__", "imported"),
        }
        started = time.monotonic()
        result = _cache_models_remote()
        return {
            **result, "import_smoke": import_smoke,
            "invocation_wall_seconds": float(time.monotonic() - started),
        }

    @_app.function(
        image=_cpu_image, volumes={"/vol": _model_volume}, cpu=2.0, memory=16384, timeout=1800,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def audit_e6_token_lengths() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        started = time.monotonic()
        result = _length_audit_remote()
        result["invocation_wall_seconds"] = float(time.monotonic() - started)
        return result

    @_app.function(
        image=_cpu_image, volumes={"/vol": _model_volume}, cpu=1.0, memory=4096, timeout=300,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def verify_e6a_completion() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _verify_e6a_completed_remote()

    @_app.function(
        image=_cpu_image, volumes={"/vol": _model_volume}, cpu=2.0, memory=16384, timeout=900,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def finalize_e6_aggregate(
        variant: str, attempt_id: str, config_digest: str, config: Mapping[str, Any],
        preflight_timing: Mapping[str, Any], fold_inclusive_seconds: Mapping[str, float],
    ) -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        started = time.monotonic()
        MODEL_VOLUME.reload()
        result = _aggregate_completed_oof(
            variant=variant, attempt_id=attempt_id, config_digest=config_digest, config=config,
            folds=[0, 1, 2, 3, 4], preflight_timing=preflight_timing,
            fold_inclusive_seconds=fold_inclusive_seconds,
        )
        return {**result, "invocation_wall_seconds": float(time.monotonic() - started)}

    @_app.function(
        image=_gpu_image, volumes={"/vol": _model_volume}, gpu="L40S", cpu=8.0, memory=49152, timeout=MODAL_TIMEOUT_SECONDS,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def preflight_e6_variant(variant: str, max_length: int, audit_path: str) -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _probe_e6_remote(variant, max_length, audit_path)

    @_app.function(
        image=_gpu_image, volumes={"/vol": _model_volume}, gpu="L40S", cpu=8.0, memory=49152, timeout=MODAL_TIMEOUT_SECONDS,
        single_use_containers=True, min_containers=0, max_containers=1, scaledown_window=2,
    )
    def run_e6_fold_chunk(
        variant: str, folds: Sequence[int], max_length: int, attempt_id: str,
        config_digest: str, config: Mapping[str, Any], remaining_variant_gpu_seconds: float,
        projected_next_fold_seconds: float,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        started = time.monotonic()
        result = _run_chunk_remote(
            variant, folds, max_length, attempt_id, config_digest, config,
            remaining_variant_gpu_seconds, projected_next_fold_seconds,
        )
        _check_runtime_budgets(started, None)
        result["invocation_wall_seconds"] = float(time.monotonic() - started)
        return result

    @_app.local_entrypoint()
    def modal_entrypoint(
        variant: str = "e6a",
        credit_balance_usd: float = -1.0,
        cumulative_real_spend_usd: float = -1.0,
        balance_observed_at_utc: str = "",
        finalize_existing_attempt: str | None = None,
        config_digest: str | None = None,
    ) -> dict[str, Any]:
        return _orchestrate_e6_campaign(
            variant=variant,
            credit_balance_usd=credit_balance_usd,
            cumulative_real_spend_usd=cumulative_real_spend_usd,
            balance_observed_at_utc=balance_observed_at_utc,
            finalize_existing_attempt=finalize_existing_attempt,
            config_digest=config_digest,
            remote_functions={
                "verify": verify_e6a_completion,
                "cache": cache_e6_models,
                "audit": audit_e6_token_lengths,
                "preflight": preflight_e6_variant,
                "chunk": run_e6_fold_chunk,
                "finalize": finalize_e6_aggregate,
            },
        )


if __name__ == "__main__":
    raise SystemExit(_local_cli())
