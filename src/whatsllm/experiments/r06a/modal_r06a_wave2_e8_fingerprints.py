"""NTL-R06A Wave-2 E8 lexical and cross-scale experiments.

Import and --dry-run-manifest are offline. Fitted E8a/E8b models run only in
one-shot Modal CPU functions; Qwen teacher-forced scores run in separate A10
functions. Conservative interpretations: raw char features stay case-sensitive,
ties in rank count only strictly larger logits, overlapping windows assign each
target to its earliest window, and Qwen3-8B is an E6 Volume dependency. Offline
tests fit sklearn only on tiny synthetic fixtures. Dispatch requires an explicit
Modal CPU rate, a fresh UI balance snapshot (15-minute maximum age), and the
reserve-inclusive cumulative credit gate; the local Wave-1 postprocessor reads
only verified artifacts from the mounted Volume.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


class DataContractError(ValueError):
    """An E8 data, compute, or artifact contract failed."""


class TimingBudgetExceeded(RuntimeError):
    """An E8 measured or projected run exceeded its fixed budget."""


def _resolve_project_root(
    *,
    remote_split_path: Path | None = None,
    source_file: Path | None = None,
    container_root: Path = Path("/root"),
) -> Path:
    """Resolve the project root for local src/ and the include_source=False image."""
    remote_split = remote_split_path or Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv")
    if remote_split.is_file():
        root = remote_split.resolve().parents[3]
        expected_container_root = container_root.resolve()
        if root != expected_container_root:
            raise DataContractError(f"container split marker must resolve to {expected_container_root}")
        return root
    candidate = (source_file or Path(__file__)).resolve().parents[4]
    if candidate == Path("/"):
        raise DataContractError("project root is unresolved: remote /root split marker is missing")
    return candidate


PROJECT_ROOT = _resolve_project_root()
for _src in (PROJECT_ROOT / "src", Path("/root/whatsllm/src"), Path("/root/src")):
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

try:
    from whatsllm.schema import CANONICAL_LABELS
except ModuleNotFoundError:
    CANONICAL_LABELS = tuple(
        "claude-fable-5 claude-opus-4-6 claude-opus-4-8 claude-opus-5 "
        "claude-sonnet-5 gemini-3.1-pro-preview gemini-3.6-flash gemini-3.7-flash "
        "gemini-3.8-flash glm-5.3 glm-5.3-flash gpt-5.5 gpt-5.6-luna "
        "gpt-5.6-sol gpt-5.6-terra gpt-6-astra kimi-k3 qwen3.8-max"
    ).split()
CANONICAL_LABELS = tuple(CANONICAL_LABELS)

try:
    import modal  # type: ignore[import-not-found]
except ModuleNotFoundError:
    modal = None  # type: ignore[assignment]

CAP_BYTES = 10_000_000
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
EXPECTED_DEV_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
APP_NAME = "whatsllm-r06a-wave2-e8-fingerprints"
VOLUME_NAME = "whatsllm-r06-cache"
CPU_COST_CAP_USD = 0.30
A10_USD_PER_HOUR = 0.99
A10_SECONDS_CAP = 2_180
GPU_COMMIT_FLUSH_RESERVE_SECONDS = 120
CPU_AGGREGATE_RESERVE_CORE_SECONDS = 120.0
TOTAL_COST_CAP_USD = 0.90
WAVE2_FORMULA_BUDGET_CAP_USD = 10.50
REAL_SPEND_ANCHOR_USD = 13.85
REAL_SPEND_SOFT_STOP_USD = 27.50
OBSERVED_FORMULA_TO_REAL_MULTIPLIER = 1.25
BALANCE_RESERVE_MULTIPLIER = OBSERVED_FORMULA_TO_REAL_MULTIPLIER
BALANCE_SNAPSHOT_MAX_AGE_SECONDS = 86400
MAX_RESERVED_GIB = 21.0
MODAL_TIMEOUT_SECONDS = 2_700
CHUNK_EXIT_SECONDS = 2_550
MODAL_CPU_CORES = 2.0
A10_PREFLIGHT_MAX_SECONDS = 300.0
GLOBAL_SEED = 20261207
UPLOAD_DATA_PATHS = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
)
CODE_ROOT_RELATIVE = "src/whatsllm"
APPROVED_DATA_PATHS = frozenset(UPLOAD_DATA_PATHS)
MODAL_CODE_PATHS = (
    "src/whatsllm/__init__.py",
    "src/whatsllm/csv_utils.py",
    "src/whatsllm/lockbox.py",
    "src/whatsllm/metrics.py",
    "src/whatsllm/schema.py",
    "src/whatsllm/split.py",
    "src/whatsllm/experiments/__init__.py",
    "src/whatsllm/experiments/r06a/__init__.py",
    "src/whatsllm/experiments/r06a/modal_r06a_wave2_e8_fingerprints.py",
)
MODAL_SOURCE_REMOTE_ROOT = "/root/src"
MODAL_PYTHONPATH = "/root/src:/root/src/whatsllm/experiments/r06a"
MODAL_LEDGER_RELATIVE = Path("research/NTL-R06A/artifacts/modal_cost_ledger.json")
WAVE1_MANIFEST_RELATIVE = Path("research/NTL-R06A/artifacts/unified_blend_summary.json")
WAVE1_GROUPS = {
    "G1_lexical": ("R06_D2_b03_p1p2_2to1",),
    "G2_modernbert": (
        "R06_D2_modernbert_p1p2_2to1_l4",
        "E1a_modernbert_large_d2_512",
        "E1b_modernbert_large_h4_conf_512",
        "E4_hier_margin",
        "E5_span_uid_fusion",
    ),
    "G3_deberta": ("E1c_deberta_v3_large_d2_512",),
    "G4_causal_lora": ("E2a_qwen3_4b_lora_d2_512",),
    "G5_uid90": ("M7B_tri_90_lr", "M7B_tri_90_hgb"),
    "G6_byte_ngram": ("M7C0_byte_C0",),
    "G7_gen_shared_trunk": (
        "M7C1_qwen3_1p7b_C1n_l40s",
        "M7C2_qwen3_1p7b_discrim_l40s",
    ),
}
WAVE1_OOF_ADAPTERS = {
    "R06_D2_b03_p1p2_2to1": {"sha256": "10263a46379991eb8e1427fb8dcb26dc866d1f2b7c7c9f3bb2adba799814bd55", "fold": "dev_fold", "probabilities": "named", "prediction": "pred_model"},
    "R06_D2_modernbert_p1p2_2to1_l4": {"sha256": "0354988409e8b8ce77cf2c4480a2bd952f05dc017a986c33e96640b12257cbd6", "fold": "fold", "probabilities": "indexed", "prediction": "pred_model"},
    "E1a_modernbert_large_d2_512": {"sha256": "74f6c9d285aa861c434f0a5f31aee7aa8854ec5a3d97973d2f3d1210c6369dac", "fold": "r06_dev_fold", "secondary_fold": "fold", "probabilities": "named", "prediction": "pred_model"},
    "E1b_modernbert_large_h4_conf_512": {"sha256": "5dd2eac13d06461c259a5c87ab9a368f004b042992de4be3e9ca9991b6b9acbd", "fold": "r06_dev_fold", "secondary_fold": "fold", "probabilities": "named", "prediction": "pred_model"},
    "E4_hier_margin": {"sha256": "3f932740f5c929938cff67a38297b14a9b3d1eaa21f4e2a6ff2493e27766fedd", "fold": "r06_dev_fold", "secondary_fold": "fold", "probabilities": "named", "prediction": "pred_model"},
    "E5_span_uid_fusion": {"sha256": "3cbc2f133c3f6c38acfc26794d4fef5e6e8d4742ff0a2bc62c499e7ffc3b8cad", "fold": "r06_dev_fold", "secondary_fold": "fold", "probabilities": "named", "prediction": "pred_model"},
    "E1c_deberta_v3_large_d2_512": {"sha256": "1efd5c9a99d501915e649da69aaa9327bbd02974a91b7f4904aaa899c000a1a6", "fold": "r06_dev_fold", "secondary_fold": "fold", "probabilities": "named", "prediction": "pred_model"},
    "E2a_qwen3_4b_lora_d2_512": {"sha256": "4d4db34b1c3f30ef7d8557240198c7cd4c169c0b990a6fc66dddde6c183307cf", "fold": "r06_dev_fold", "probabilities": "named", "prediction": None},
    "M7B_tri_90_lr": {"sha256": "e33bd9b8bbe6288a4afac1adde711c599c8f492e51b33dc639887bca7aba636e", "fold": "dev_fold", "probabilities": "named", "prediction": None},
    "M7B_tri_90_hgb": {"sha256": "6450ad6236d6efaee27c078f4586676521dc40224cee07e0de1c32f77f21bead", "fold": "dev_fold", "probabilities": "named", "prediction": None},
    "M7C0_byte_C0": {"sha256": "e958e4546c0bce7bbbbb3097553884a305b08a500023ba523258dfabbc20b7a5", "fold": "dev_fold", "probabilities": "named", "prediction": "pred_model", "json_quoted_metadata": True},
    "M7C1_qwen3_1p7b_C1n_l40s": {"sha256": "b7d320b2553d575b53cf63677ae8476cea5cf7964123edf43454d10c474720a5", "fold": "r06_dev_fold", "probabilities": "named", "prediction": None},
    "M7C2_qwen3_1p7b_discrim_l40s": {"sha256": "9ee2e5a43ff2f8530f3ecdb242811e4bb1ac7ffc97bc7498ee2ad9d0f24b33d2", "fold": "r06_dev_fold", "probabilities": "named", "prediction": None},
}
WAVE1_HEADLINES = {
    "B03_D2": {"balanced_accuracy_18": 0.3311, "multi_class_log_loss": 2.1775},
    "logpool_7group_equal": {
        "balanced_accuracy_18": 0.4122,
        "multi_class_log_loss": 1.7618,
        "macro_f1": 0.3984,
    },
}
PAIRED_BOOTSTRAP_RESAMPLES = 2_000
PAIRED_BOOTSTRAP_SEED = 20261207
FORBIDDEN_PATH_MARKERS = (
    "train.csv", "holdout", "lockbox", "remote_gpu", "private_key",
    "credential", ".env", "secret", "prompt_bank",
)
RELEASE_CONFIG = {
    "single_use_containers": True,
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}
CPU_FUNCTION_OPTIONS = {
    "cpu": MODAL_CPU_CORES, "memory": 16384, "timeout": MODAL_TIMEOUT_SECONDS, **RELEASE_CONFIG,
}
GPU_FUNCTION_OPTIONS = {
    "gpu": "A10", "cpu": 4.0, "memory": 32768,
    "timeout": MODAL_TIMEOUT_SECONDS, **RELEASE_CONFIG,
}
GPU_PREFLIGHT_OPTIONS = {**GPU_FUNCTION_OPTIONS, "timeout": int(A10_PREFLIGHT_MAX_SECONDS)}
QWEN_8B = {
    "repo_id": "Qwen/Qwen3-8B-Base",
    "model_key": "qwen3_8b_base",
    "local_path": "/vol/models/qwen3-8b-base",
}
QWEN_17B = {
    "repo_id": "Qwen/Qwen3-1.7B-Base",
    "model_key": "qwen3_1p7b_base",
    "local_path": "/vol/models/qwen3-1p7b-base",
}
TOKENIZER_SPECS = {
    "modernbert_large": {
        "repo_id": "answerdotai/ModernBERT-large",
        "local_path": "/vol/models/e8-tokenizers/modernbert-large",
    },
    "bge_m3": {
        "repo_id": "BAAI/bge-m3",
        "local_path": "/vol/models/e8-tokenizers/bge-m3",
    },
}
WINDOW_POSITIONS = 320
WINDOW_STRIDE = 160
VOCAB_TILE_POSITIONS = 16
VOCAB_TILE_SIZE = 4096
FEATURE_CONFIG = {
    "word": {
        "analyzer": "word", "token_pattern": r"(?u)\b\w+\b",
        "ngram_range": [1, 2], "min_df": 2, "max_features": 60_000,
        "lowercase": False, "smooth_idf": True, "sublinear_tf": True, "norm": "l2",
    },
    "char": {
        "analyzer": "char", "ngram_range": [3, 5], "min_df": 3,
        "max_features": 100_000, "lowercase": False,
        "smooth_idf": True, "sublinear_tf": True, "norm": "l2",
    },
}
STYLE_FEATURE_NAMES = (
    "unicode_codepoints", "utf8_bytes", "whitespace_words", "nonempty_lines",
    "punctuation_sentences", "word_length_mean", "word_length_population_sd",
    "uppercase_fraction", "digit_fraction", "whitespace_fraction",
    "unicode_punctuation_fraction", "backticks_per_100_words",
    "colons_per_100_words", "question_marks_per_100_words",
    "newlines_per_100_words", "hyphens_per_100_words",
    "asterisks_per_100_words", "distinct_words_fraction",
)
TOKENIZER_ORDER = ("modernbert_large", "bge_m3", "qwen3_8b_base")
FERTILITY_FEATURE_NAMES = tuple(
    f"{name}_{metric}"
    for name in TOKENIZER_ORDER
    for metric in ("tokens", "tokens_per_word", "tokens_per_codepoint", "bytes_per_token")
) + (
    "log_tokens_modernbert_over_bge",
    "log_tokens_modernbert_over_qwen3_8b",
    "log_tokens_bge_over_qwen3_8b",
)
E8A_DENSE_FEATURE_NAMES = STYLE_FEATURE_NAMES + FERTILITY_FEATURE_NAMES
NHR_NAMES = ("n", "h", "r")
SCALE_NAMES = ("qwen3_8b", "qwen3_1p7b", "difference", "ratio")
SUMMARY_NAMES = ("mean", "sd", "q10", "q25", "q50", "q75", "q90")
E8B_PAIRED_FEATURE_NAMES = tuple(
    f"{measure}_{scale}_{summary}"
    for measure in NHR_NAMES
    for scale in SCALE_NAMES
    for summary in SUMMARY_NAMES
) + ("empty_content",)
E8B_SINGLE_FEATURE_NAMES = tuple(
    f"control_{measure}_qwen3_1p7b_{summary}"
    for measure in NHR_NAMES
    for summary in SUMMARY_NAMES
) + ("empty_content",)


@dataclass(frozen=True)
class UploadManifestEntry:
    relative_path: str
    size_bytes: int
    mount: str


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }


def _safe_regular_file(root: Path, relative_path: str) -> Path:
    root = root.resolve(strict=True)
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise DataContractError(f"upload path must be relative and contained: {relative_path}")
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        try:
            mode = cursor.lstat().st_mode
        except OSError as exc:
            raise DataContractError(f"approved upload is missing: {relative_path}") from exc
        if stat.S_ISLNK(mode):
            raise DataContractError(f"symlink in approved upload path: {relative_path}")
    resolved = (root / relative).resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DataContractError(f"upload path escapes project root: {relative_path}") from exc
    if not stat.S_ISREG(resolved.stat().st_mode):
        raise DataContractError(f"Modal upload must be a regular file: {relative_path}")
    if relative.parts[:2] == ("src", "whatsllm") and resolved.suffix.casefold() != ".py":
        raise DataContractError("only .py files under src/whatsllm may be uploaded")
    if _has_forbidden_upload_alias(relative.as_posix()):
        raise DataContractError(f"sealed or sensitive path alias: {relative_path}")
    return resolved


def _has_forbidden_upload_alias(relative_path: str) -> bool:
    normalized = relative_path.replace("\\", "/").casefold()
    # lockbox.py is an explicitly required import-only safety module. Any other
    # path alias containing "lockbox" remains rejected.
    markers = FORBIDDEN_PATH_MARKERS
    if normalized == "src/whatsllm/lockbox.py":
        markers = tuple(marker for marker in markers if marker != "lockbox")
    return any(marker in normalized for marker in markers)


def account_upload_bytes(file_sizes: Iterable[int], *, cap_bytes: int = CAP_BYTES) -> int:
    """Count every transmission occurrence, including CPU/A10 image copies."""
    if cap_bytes <= 0:
        raise ValueError("upload cap must be positive")
    sizes = [int(value) for value in file_sizes]
    if any(value < 0 for value in sizes):
        raise DataContractError("upload sizes cannot be negative")
    total = sum(sizes)
    if total >= cap_bytes:
        raise DataContractError(f"aggregate Modal upload is {total} bytes; must be < {cap_bytes}")
    return total


def build_upload_manifest(project_root: Path = PROJECT_ROOT) -> list[UploadManifestEntry]:
    """Count exact allowlisted copies for each explicit CPU/A10 image mount."""
    root = project_root.resolve(strict=True)
    entries: list[UploadManifestEntry] = []
    code_files = [(_safe_regular_file(root, relative), relative) for relative in MODAL_CODE_PATHS]
    for image_name in ("cpu", "a10"):
        explicit_mount = f"explicit_{image_name}_image_file"
        for relative in UPLOAD_DATA_PATHS:
            path = _safe_regular_file(root, relative)
            entries.append(UploadManifestEntry(relative, path.stat().st_size, explicit_mount))
        for path, relative in code_files:
            entries.append(UploadManifestEntry(relative, path.stat().st_size, explicit_mount))
    validate_upload_manifest(entries, project_root=root)
    account_upload_bytes(entry.size_bytes for entry in entries)
    return entries


def validate_upload_manifest(
    entries: Sequence[UploadManifestEntry | Mapping[str, Any]],
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    if isinstance(entries, (str, bytes)):
        raise DataContractError("upload manifest must be a sequence")
    observed = []
    for entry in entries:
        if isinstance(entry, UploadManifestEntry):
            relative, mount, size = entry.relative_path, entry.mount, entry.size_bytes
        elif isinstance(entry, Mapping):
            relative, mount = str(entry.get("relative_path", "")), str(entry.get("mount", ""))
            size = int(entry.get("size_bytes", -1))
        else:
            raise DataContractError("upload manifest entries must be file records")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or size < 0:
            raise DataContractError(f"invalid upload entry: {relative}")
        if mount not in {"explicit_cpu_image_file", "explicit_a10_image_file"}:
            raise DataContractError(f"unapproved Modal mount type: {mount}")
        if relative in APPROVED_DATA_PATHS:
            pass
        elif relative in MODAL_CODE_PATHS and path.parts[:2] == ("src", "whatsllm") and path.suffix.casefold() == ".py":
            if _has_forbidden_upload_alias(path.as_posix()):
                raise DataContractError(f"sealed or sensitive source alias: {relative}")
        else:
            raise DataContractError(f"unapproved Modal upload path: {relative}")
        observed.append((path.as_posix(), mount))
    expected = []
    for image_name in ("cpu", "a10"):
        mount = f"explicit_{image_name}_image_file"
        expected.extend((item, mount) for item in UPLOAD_DATA_PATHS)
        expected.extend((item, mount) for item in MODAL_CODE_PATHS)
    if sorted(observed) != sorted(expected):
        raise DataContractError("upload roster differs from the exact allowlist")
    account_upload_bytes(
        entry.size_bytes if isinstance(entry, UploadManifestEntry) else int(entry["size_bytes"])
        for entry in entries
    )


def planned_cost() -> dict[str, Any]:
    return {
        "a10_seconds_cap_total": A10_SECONDS_CAP,
        "a10_rate_usd_per_hour": A10_USD_PER_HOUR,
        "a10_raw_cost_cap_usd": A10_SECONDS_CAP / 3600.0 * A10_USD_PER_HOUR,
        "cpu_cost_cap_usd": CPU_COST_CAP_USD,
        "cpu_rate_source": "MODAL_CPU_USD_PER_CORE_HOUR is required before dispatch; pass 0.04716 USD/core-hour",
        "modal_cpu_usd_per_core_hour_launch_value": 0.04716,
        "balance_ledger_path": MODAL_LEDGER_RELATIVE.as_posix(),
        "balance_snapshot_max_age_seconds": BALANCE_SNAPSHOT_MAX_AGE_SECONDS,
        "balance_gate_formula": (
            "max(13.85, real_ui_spent + post_observation_real_spend_all_tracks) "
            "+ 1.25 * planned_usd < 27.50; "
            "UI remaining credit - post_observation_real_spend_all_tracks - 1.25 * planned_usd >= 0"
        ),
        "wave2_formula_budget_cap_usd": WAVE2_FORMULA_BUDGET_CAP_USD,
        "wave2_e8_formula_budget_cap_usd": TOTAL_COST_CAP_USD,
        "total_raw_cost_cap_usd": TOTAL_COST_CAP_USD,
        "gpu_reserved_memory_gib_cap": MAX_RESERVED_GIB,
        "gpu_commit_flush_reserve_seconds_per_pass": GPU_COMMIT_FLUSH_RESERVE_SECONDS,
        "cpu_aggregate_reserve_core_seconds": CPU_AGGREGATE_RESERVE_CORE_SECONDS,
        "invocation_timeout_seconds": MODAL_TIMEOUT_SECONDS,
        "required_exit_seconds": CHUNK_EXIT_SECONDS,
    }


def dry_run_manifest(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Build the offline upload plan using file metadata only."""
    entries = build_upload_manifest(project_root)
    return {
        "format": "ntl_r06a_wave2_e8_fingerprints_upload_manifest_v1",
        "volume": VOLUME_NAME,
        "approved_data_paths": list(UPLOAD_DATA_PATHS),
        "code_root": CODE_ROOT_RELATIVE,
        "uploads": [asdict(entry) for entry in entries],
        "aggregate_upload_bytes": account_upload_bytes(entry.size_bytes for entry in entries),
        "aggregate_upload_limit_exclusive": CAP_BYTES,
        "planned_cost": planned_cost(),
        "modal_functions": {"cpu": CPU_FUNCTION_OPTIONS, "a10": GPU_FUNCTION_OPTIONS},
        "no_modal_contact": True,
        "no_data_content_read": True,
        "no_local_training": True,
        "no_pickle_or_joblib": True,
        "implicit_modal_source_mounts_disabled": True,
    }


def cpu_cost_usd(cpu_core_seconds: float, *, cpu_rate_usd_per_core_hour: float) -> float:
    if not math.isfinite(cpu_core_seconds) or cpu_core_seconds < 0:
        raise DataContractError("CPU core-seconds must be finite and non-negative")
    if not math.isfinite(cpu_rate_usd_per_core_hour) or cpu_rate_usd_per_core_hour < 0:
        raise DataContractError("CPU price must be finite and non-negative")
    return cpu_core_seconds / 3600.0 * cpu_rate_usd_per_core_hour


def enforce_timing_cost_gate(
    *,
    projected_cpu_core_seconds: float,
    cpu_rate_usd_per_core_hour: float,
    projected_a10_seconds: float,
    peak_reserved_gib: float,
) -> dict[str, float]:
    cpu_cost = cpu_cost_usd(
        projected_cpu_core_seconds, cpu_rate_usd_per_core_hour=cpu_rate_usd_per_core_hour,
    )
    a10_seconds, peak = float(projected_a10_seconds), float(peak_reserved_gib)
    if not math.isfinite(a10_seconds) or a10_seconds < 0 or not math.isfinite(peak) or peak < 0:
        raise DataContractError("timing and memory projections must be finite and non-negative")
    gpu_cost = a10_seconds / 3600.0 * A10_USD_PER_HOUR
    total = cpu_cost + gpu_cost
    if cpu_cost > CPU_COST_CAP_USD:
        raise TimingBudgetExceeded(f"projected E8 CPU charge {cpu_cost:.6f} USD exceeds {CPU_COST_CAP_USD:.2f}")
    if a10_seconds > A10_SECONDS_CAP:
        raise TimingBudgetExceeded(f"projected E8 A10 time {a10_seconds:.1f}s exceeds {A10_SECONDS_CAP}s")
    if peak > MAX_RESERVED_GIB:
        raise TimingBudgetExceeded(f"reserved GPU memory {peak:.3f} GiB exceeds {MAX_RESERVED_GIB:.1f} GiB")
    if total > TOTAL_COST_CAP_USD:
        raise TimingBudgetExceeded(f"projected E8 charge {total:.6f} USD exceeds {TOTAL_COST_CAP_USD:.2f}")
    return {
        "projected_cpu_cost_usd": cpu_cost,
        "projected_a10_cost_usd": gpu_cost,
        "projected_total_cost_usd": total,
        "projected_a10_seconds": a10_seconds,
        "peak_reserved_gib": peak,
    }


def compute_style_features(text: str) -> np.ndarray:
    """Compute the fixed Unicode counts, ratios, moments, and punctuation rates."""
    text = str(text)
    chars = len(text)
    words = text.split()
    word_count = len(words)
    lengths = np.asarray([len(word) for word in words], dtype=np.float64)
    sentence_count = sum(bool(segment.strip()) for segment in re.split(r"[.!?。！？]+", text))
    denominator_chars, per_100_words = max(chars, 1), 100.0 / max(word_count, 1)
    punctuation_count = sum(unicodedata.category(char).startswith("P") for char in text)
    hyphen_count = sum(unicodedata.category(char) == "Pd" for char in text)
    result = np.asarray([
        chars,
        len(text.encode("utf-8")),
        word_count,
        sum(bool(line.strip()) for line in text.splitlines()),
        sentence_count,
        float(lengths.mean()) if word_count else 0.0,
        float(lengths.std(ddof=0)) if word_count else 0.0,
        sum(char.isupper() for char in text) / denominator_chars,
        sum(char.isdigit() for char in text) / denominator_chars,
        sum(char.isspace() for char in text) / denominator_chars,
        punctuation_count / denominator_chars,
        text.count(chr(96)) * per_100_words,
        text.count(":") * per_100_words,
        sum(char in {"?", "？"} for char in text) * per_100_words,
        text.count("\n") * per_100_words,
        hyphen_count * per_100_words,
        text.count("*") * per_100_words,
        len(set(words)) / max(word_count, 1),
    ], dtype=np.float64)
    if result.shape != (len(STYLE_FEATURE_NAMES),) or not np.isfinite(result).all():
        raise DataContractError("stylometry vector is malformed")
    return result


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(
        text, add_special_tokens=False, truncation=False, return_attention_mask=False,
    )
    values = encoded["input_ids"]
    if values and isinstance(values[0], (list, tuple, np.ndarray)):
        if len(values) != 1:
            raise DataContractError("single-text tokenizer returned a batch")
        values = values[0]
    return [int(value) for value in values]


def compute_fertility_features(text: str, tokenizers: Mapping[str, Any]) -> np.ndarray:
    if tuple(tokenizers.keys()) != TOKENIZER_ORDER:
        raise DataContractError("tokenizers must use ModernBERT/bge/Qwen registered order")
    text = str(text)
    codepoints, word_count, byte_count = len(text), len(text.split()), len(text.encode("utf-8"))
    counts, values = [], []
    for name in TOKENIZER_ORDER:
        count = len(_token_ids(tokenizers[name], text))
        counts.append(count)
        values.extend((
            float(count),
            count / max(word_count, 1),
            count / max(codepoints, 1),
            byte_count / max(count, 1),
        ))
    values.extend((
        math.log((counts[0] + 1.0) / (counts[1] + 1.0)),
        math.log((counts[0] + 1.0) / (counts[2] + 1.0)),
        math.log((counts[1] + 1.0) / (counts[2] + 1.0)),
    ))
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (len(FERTILITY_FEATURE_NAMES),) or not np.isfinite(result).all():
        raise DataContractError("tokenizer fertility vector is malformed")
    return result


def compute_e8a_dense_features(texts: Sequence[str], tokenizers: Mapping[str, Any]) -> np.ndarray:
    rows = [
        np.concatenate((compute_style_features(text), compute_fertility_features(text, tokenizers)))
        for text in texts
    ]
    if not rows:
        return np.empty((0, len(E8A_DENSE_FEATURE_NAMES)), dtype=np.float64)
    matrix = np.vstack(rows).astype(np.float64, copy=False)
    if matrix.shape != (len(texts), len(E8A_DENSE_FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise DataContractError("E8a dense matrix is malformed")
    return matrix


def fit_dense_scaler(matrix: Any, *, clip: float = 8.0) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise DataContractError("dense scaler needs finite, non-empty fit rows")
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be finite and positive")
    mean = values.mean(axis=0, dtype=np.float64)
    scale = values.std(axis=0, ddof=0, dtype=np.float64)
    scale[scale == 0.0] = 1.0
    return {"mean": mean, "scale": scale, "clip": float(clip)}


def transform_dense_scaler(state: Mapping[str, Any], matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    mean, scale = np.asarray(state["mean"], dtype=np.float64), np.asarray(state["scale"], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(mean) or scale.shape != mean.shape:
        raise DataContractError("dense scaler feature width differs from fitted state")
    result = np.clip((values - mean) / scale, -float(state["clip"]), float(state["clip"]))
    if not np.isfinite(result).all():
        raise DataContractError("dense scaler produced non-finite features")
    return result


def compute_d2_weights(labels: Sequence[str], is_official: Sequence[bool]) -> np.ndarray:
    """Implement memo D2 mass with exact 2:1 official/external class weights."""
    y = np.asarray(list(map(str, labels)), dtype=object)
    official = np.asarray(is_official, dtype=bool)
    if y.ndim != 1 or official.shape != y.shape or not len(y):
        raise DataContractError("D2 labels and source mask must align and be non-empty")
    if set(y).difference(CANONICAL_LABELS):
        raise DataContractError("D2 weights contain a non-canonical class")
    n, weights = len(y), np.zeros(len(y), dtype=np.float64)
    for label in CANONICAL_LABELS:
        off, ext = (y == label) & official, (y == label) & ~official
        if not off.any() or not ext.any():
            raise DataContractError(f"D2 partition lacks official or external rows for {label}")
        weights[off] = 2.0 * n / (54.0 * int(off.sum()))
        weights[ext] = n / (54.0 * int(ext.sum()))
        if not math.isclose(float(weights[off].sum()), 2.0 * n / 54.0, abs_tol=1e-10):
            raise DataContractError(f"D2 official mass mismatch for {label}")
        if not math.isclose(float(weights[ext].sum()), n / 54.0, abs_tol=1e-10):
            raise DataContractError(f"D2 external mass mismatch for {label}")
    if not math.isclose(float(weights.sum(dtype=np.float64)), n, abs_tol=1e-9):
        raise DataContractError("D2 FP64 weight total differs from fit-set size")
    return weights


def _softmax64(scores: Any) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise DataContractError("scores must be a finite 2-D matrix")
    shifted = values - values.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def _label_indices(labels: Sequence[str] | Sequence[int]) -> np.ndarray:
    values = np.asarray(labels)
    if values.dtype.kind in "iu":
        result = values.astype(np.int64, copy=False)
    else:
        lookup = {label: index for index, label in enumerate(CANONICAL_LABELS)}
        try:
            result = np.asarray([lookup[str(value)] for value in values], dtype=np.int64)
        except KeyError as exc:
            raise DataContractError(f"unknown truth label {exc.args[0]}") from exc
    if np.any(result < 0) or np.any(result >= len(CANONICAL_LABELS)):
        raise DataContractError("label index falls outside canonical class range")
    return result


def fit_temperature(scores: Any, labels: Sequence[str] | Sequence[int]) -> dict[str, Any]:
    """Bounded scalar calibration over official inner OOF rows."""
    from scipy.optimize import minimize_scalar

    matrix = np.asarray(scores, dtype=np.float64)
    target = _label_indices(labels)
    if matrix.shape != (len(target), len(CANONICAL_LABELS)) or not len(target) or not np.isfinite(matrix).all():
        raise DataContractError("temperature calibration needs finite canonical inner scores")

    def objective(t: float) -> float:
        scaled = matrix / t
        maximum = scaled.max(axis=1)
        log_z = maximum + np.log(np.exp(scaled - maximum[:, None]).sum(axis=1))
        return float(np.mean(log_z - scaled[np.arange(len(target)), target]))

    result = minimize_scalar(
        objective, method="bounded", bounds=(0.35, 4.0), options={"xatol": 1e-5},
    )
    if not result.success or not math.isfinite(float(result.x)):
        raise DataContractError("bounded temperature search did not converge")
    return {
        "temperature": float(result.x),
        "inner_official_log_loss": float(result.fun),
        "bounds": [0.35, 4.0],
        "optimizer": "bounded_scalar_xatol_1e-5",
    }


def temperature_probabilities(scores: Any, temperature: float) -> np.ndarray:
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise DataContractError("temperature must be finite and positive")
    return _softmax64(np.asarray(scores, dtype=np.float64) / float(temperature))


def validate_calibrator_provenance(
    records: Sequence[Mapping[str, Any]],
    expected_scored_prompts: Sequence[str],
    *,
    block_to_prompts: Mapping[int | str, Sequence[str]],
) -> None:
    """Prove exact leave-one-10-prompt-block-out calibration provenance."""
    expected = set(map(str, expected_scored_prompts))
    if len(expected) != 40:
        raise DataContractError("E8 outer-train calibration requires exactly 40 prompts")
    if not isinstance(block_to_prompts, Mapping) or len(block_to_prompts) != 4:
        raise DataContractError("E8 calibration requires the four frozen inner prompt blocks")
    normalized_blocks: dict[str, set[str]] = {}
    block_for_prompt: dict[str, str] = {}
    for raw_block, raw_prompts in block_to_prompts.items():
        block = str(raw_block)
        prompts = list(map(str, raw_prompts))
        prompt_set = set(prompts)
        if len(prompts) != 10 or len(prompt_set) != 10 or prompt_set.difference(expected):
            raise DataContractError("each E8 inner block must contain 10 unique outer-train prompts")
        normalized_blocks[block] = prompt_set
        for prompt in prompt_set:
            if prompt in block_for_prompt:
                raise DataContractError("E8 inner prompt blocks must be disjoint")
            block_for_prompt[prompt] = block
    if set(block_for_prompt) != expected:
        raise DataContractError("E8 inner blocks must partition the exact 40 outer-train prompts")
    seen = set()
    for record in records:
        prompt = str(record.get("predicted_prompt", ""))
        raw_fit_prompts = list(map(str, record.get("fit_prompt_ids", ())))
        fit_prompts = set(raw_fit_prompts)
        block = str(record.get("inner_fold", ""))
        scored_block = block_for_prompt.get(prompt)
        if (
            prompt not in expected or not prompt
            or scored_block is None
            or block != scored_block
            or len(raw_fit_prompts) != 30
            or len(fit_prompts) != 30
            or fit_prompts != expected.difference(normalized_blocks[scored_block])
        ):
            raise DataContractError(
                "calibration provenance must equal the exact 30-prompt complement of the scored block"
            )
        if prompt in seen:
            raise DataContractError(f"duplicate calibration provenance for {prompt}")
        seen.add(prompt)
    if seen != expected:
        raise DataContractError("calibration lineage does not cover each outer-train prompt once")


def _reorder_scores(scores: Any, classes: Sequence[Any]) -> np.ndarray:
    matrix = np.asarray(scores, dtype=np.float64)
    labels = [str(label) for label in classes]
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise DataContractError("score columns do not match estimator classes")
    if len(labels) != len(CANONICAL_LABELS) or set(labels) != set(CANONICAL_LABELS):
        raise DataContractError("classifier is missing or duplicating a canonical class")
    ordered = np.empty((len(matrix), len(CANONICAL_LABELS)), dtype=np.float64)
    for column, label in enumerate(labels):
        ordered[:, CANONICAL_LABELS.index(label)] = matrix[:, column]
    if not np.isfinite(ordered).all():
        raise DataContractError("canonical score matrix contains non-finite values")
    return ordered


class _EmptyVectorizer:
    """Zero-column lexical view for a blank-only fit partition."""

    def fit_transform(self, texts: Sequence[str]):
        from scipy.sparse import csr_matrix

        return csr_matrix((len(texts), 0), dtype=np.float64)

    def transform(self, texts: Sequence[str]):
        from scipy.sparse import csr_matrix

        return csr_matrix((len(texts), 0), dtype=np.float64)


@dataclass
class LearnerState:
    name: str
    estimator: Any
    dense_scaler: dict[str, Any]
    word_vectorizer: Any = None
    char_vectorizer: Any = None
    dense_only: bool = False


def _make_vectorizer(kind: str, *, min_df: int | float | None = None):
    from sklearn.feature_extraction.text import TfidfVectorizer

    settings = dict(FEATURE_CONFIG[kind])
    if min_df is not None:
        settings["min_df"] = min_df
    common = {
        "ngram_range": tuple(settings["ngram_range"]),
        "min_df": settings["min_df"],
        "max_features": settings["max_features"],
        "lowercase": settings["lowercase"],
        "use_idf": True,
        "smooth_idf": True,
        "sublinear_tf": True,
        "norm": "l2",
        "dtype": np.float64,
    }
    if kind == "word":
        return TfidfVectorizer(
            analyzer="word", token_pattern=settings["token_pattern"], **common,
        )
    if kind == "char":
        return TfidfVectorizer(analyzer="char", **common)
    raise ValueError(f"unknown vectorizer kind: {kind}")


def _fit_vectorizer(vectorizer: Any, texts: Sequence[str]) -> tuple[Any, Any]:
    try:
        return vectorizer.fit_transform(list(map(str, texts))), vectorizer
    except ValueError as exc:
        message = str(exc).casefold()
        if "empty vocabulary" not in message and "after pruning" not in message:
            raise
        empty = _EmptyVectorizer()
        return empty.fit_transform(texts), empty


def _transform_vectorizer(vectorizer: Any, texts: Sequence[str]):
    if isinstance(vectorizer, _EmptyVectorizer):
        return vectorizer.transform(texts)
    return vectorizer.transform(list(map(str, texts)))


def _classifier(name: str, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    if name == "lr":
        return LogisticRegression(
            C=1.0, penalty="l2", solver="lbfgs", tol=1e-5, max_iter=500,
            random_state=int(seed),
        )
    if name == "svc":
        return LinearSVC(
            C=0.5, loss="squared_hinge", multi_class="ovr", dual=True,
            tol=1e-4, max_iter=5000, random_state=int(seed),
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            loss="log_loss", max_iter=100, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=20, max_bins=63,
            l2_regularization=1.0, early_stopping=False, random_state=int(seed),
        )
    raise ValueError(f"unknown E8 learner: {name}")


def fit_e8a_learners(
    texts: Sequence[str],
    dense_features: Any,
    labels: Sequence[str],
    sample_weights: Any,
    *,
    seed: int,
    word_min_df: int | float | None = None,
    char_min_df: int | float | None = None,
) -> dict[str, LearnerState]:
    """Fit TF-IDF views, scaler, and LR/SVC/HGB within this training partition."""
    from scipy.sparse import csr_matrix, hstack

    text_values = list(map(str, texts))
    dense = np.asarray(dense_features, dtype=np.float64)
    y = np.asarray(list(map(str, labels)), dtype=object)
    weights = np.asarray(sample_weights, dtype=np.float64)
    if dense.ndim != 2 or len(text_values) != len(dense) or y.shape != (len(dense),) or weights.shape != y.shape:
        raise DataContractError("E8a learner fit arrays are not row-aligned")
    if not np.isfinite(dense).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise DataContractError("E8a fit features and weights must be finite")
    scaler = fit_dense_scaler(dense)
    dense_scaled = transform_dense_scaler(scaler, dense)
    word, char = _make_vectorizer("word", min_df=word_min_df), _make_vectorizer("char", min_df=char_min_df)
    word_matrix, word = _fit_vectorizer(word, text_values)
    char_matrix, char = _fit_vectorizer(char, text_values)
    joined = hstack(
        (word_matrix, char_matrix, csr_matrix(dense_scaled)), format="csr", dtype=np.float64,
    )
    result: dict[str, LearnerState] = {}
    for name in ("lr", "svc"):
        estimator = _classifier(name, seed)
        estimator.fit(joined, y, sample_weight=weights)
        result[name] = LearnerState(name, estimator, scaler, word, char, False)
    hgb = _classifier("hgb", seed)
    hgb.fit(dense_scaled, y, sample_weight=weights)
    result["hgb"] = LearnerState("hgb", hgb, scaler, dense_only=True)
    return result


def fit_dense_learners(
    dense_features: Any,
    labels: Sequence[str],
    sample_weights: Any,
    *,
    seed: int,
    learner_names: Sequence[str] = ("lr", "hgb"),
) -> dict[str, LearnerState]:
    """Fit E8b LR/HGB on dense-only standardized features."""
    dense = np.asarray(dense_features, dtype=np.float64)
    y = np.asarray(list(map(str, labels)), dtype=object)
    weights = np.asarray(sample_weights, dtype=np.float64)
    if dense.ndim != 2 or dense.shape[0] != len(y) or weights.shape != y.shape:
        raise DataContractError("dense learner inputs are not row-aligned")
    if not np.isfinite(dense).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise DataContractError("dense learner inputs or weights are non-finite")
    scaler = fit_dense_scaler(dense)
    transformed = transform_dense_scaler(scaler, dense)
    result: dict[str, LearnerState] = {}
    for name in learner_names:
        if name not in {"lr", "hgb"}:
            raise DataContractError("E8b permits only LR and HGB")
        estimator = _classifier(name, seed)
        estimator.fit(transformed, y, sample_weight=weights)
        result[name] = LearnerState(name, estimator, scaler, dense_only=True)
    return result


def _state_matrix(state: LearnerState, texts: Sequence[str] | None, dense_features: Any):
    from scipy.sparse import csr_matrix, hstack

    dense_scaled = transform_dense_scaler(state.dense_scaler, dense_features)
    if state.dense_only:
        return dense_scaled
    if texts is None or state.word_vectorizer is None or state.char_vectorizer is None:
        raise DataContractError("lexical LR/SVC prediction requires text and fitted vectorizers")
    word = _transform_vectorizer(state.word_vectorizer, texts)
    char = _transform_vectorizer(state.char_vectorizer, texts)
    return hstack((word, char, csr_matrix(dense_scaled)), format="csr", dtype=np.float64)


def learner_raw_scores(
    state: LearnerState,
    texts: Sequence[str] | None,
    dense_features: Any,
) -> np.ndarray:
    matrix = _state_matrix(state, texts, dense_features)
    if state.name == "lr":
        probabilities = np.asarray(state.estimator.predict_proba(matrix), dtype=np.float64)
        raw = np.log(np.maximum(probabilities, 1e-12))
    elif state.name == "svc":
        raw = state.estimator.decision_function(matrix)
    elif state.name == "hgb":
        probabilities = np.asarray(state.estimator.predict_proba(matrix), dtype=np.float64)
        raw = np.log(np.maximum(probabilities, 1e-12))
    else:
        raise DataContractError(f"unknown E8 learner {state.name}")
    return _reorder_scores(raw, state.estimator.classes_)


def _vectorizer_state(vectorizer: Any, kind: str) -> dict[str, Any]:
    settings = dict(FEATURE_CONFIG[kind])
    if isinstance(vectorizer, _EmptyVectorizer):
        return {"kind": kind, "settings": settings, "vocabulary": {}, "idf_by_column": []}
    vocabulary = {str(token): int(index) for token, index in vectorizer.vocabulary_.items()}
    idf = np.zeros(len(vocabulary), dtype=np.float64)
    for token, index in vocabulary.items():
        idf[index] = float(vectorizer.idf_[index])
    settings["vocabulary_size"] = len(vocabulary)
    return {
        "kind": kind, "settings": settings, "vocabulary": vocabulary,
        "idf_by_column": idf.tolist(),
    }


def _serialize_hgb(estimator: Any) -> dict[str, Any]:
    trees = []
    for iteration in estimator._predictors:
        iteration_trees = []
        for predictor in iteration:
            nodes = []
            for node in predictor.nodes:
                leaf = bool(node["is_leaf"])
                item: dict[str, Any] = {"leaf": leaf, "value": float(node["value"])}
                if not leaf:
                    if bool(node["is_categorical"]):
                        raise DataContractError("HGB JSON does not support categorical splits")
                    item.update({
                        "feature": int(node["feature_idx"]),
                        "threshold": float(node["num_threshold"]),
                        "left": int(node["left"]),
                        "right": int(node["right"]),
                        "missing_left": bool(node["missing_go_to_left"]),
                    })
                nodes.append(item)
            iteration_trees.append(nodes)
        trees.append(iteration_trees)
    baseline = np.asarray(estimator._baseline_prediction, dtype=np.float64).reshape(-1)
    return {
        "baseline": baseline.tolist(),
        "trees": trees,
        "learning_rate": float(estimator.learning_rate),
        "shrinkage_in_node_values": True,
    }


def _assert_finite_json(value: Any, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _assert_finite_json(child, path=f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _assert_finite_json(child, path=f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise DataContractError(f"non-finite number in numeric JSON state at {path}")


def serialize_learner_state(
    state: LearnerState,
    *,
    temperature: float,
    schema_digest: str,
    sklearn_version: str,
    feature_names: Sequence[str] = (),
) -> dict[str, Any]:
    estimator = state.estimator
    payload: dict[str, Any] = {
        "format": "ntl_r06a_wave2_e8_numeric_learner_v1",
        "learner": state.name,
        "classes": [str(value) for value in estimator.classes_],
        "canonical_labels": list(CANONICAL_LABELS),
        "temperature": float(temperature),
        "schema_digest": str(schema_digest),
        "sklearn_version": str(sklearn_version),
        "feature_names": list(feature_names),
        "dense_scaler": {
            "mean": np.asarray(state.dense_scaler["mean"], dtype=np.float64).tolist(),
            "scale": np.asarray(state.dense_scaler["scale"], dtype=np.float64).tolist(),
            "clip": float(state.dense_scaler["clip"]),
        },
        "dense_only": bool(state.dense_only),
    }
    if state.name in {"lr", "svc"}:
        payload.update({
            "coef": np.asarray(estimator.coef_, dtype=np.float64).tolist(),
            "intercept": np.asarray(estimator.intercept_, dtype=np.float64).tolist(),
        })
        if not state.dense_only:
            payload["word_vectorizer"] = _vectorizer_state(state.word_vectorizer, "word")
            payload["char_vectorizer"] = _vectorizer_state(state.char_vectorizer, "char")
    elif state.name == "hgb":
        payload.update(_serialize_hgb(estimator))
    else:
        raise DataContractError(f"cannot serialize E8 learner {state.name}")
    _assert_finite_json(payload)
    return payload


def _replay_hgb_scores(payload: Mapping[str, Any], matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    output = np.tile(np.asarray(payload["baseline"], dtype=np.float64), (len(values), 1))
    for iteration in payload["trees"]:
        for class_index, nodes in enumerate(iteration):
            for row_index, sample in enumerate(values):
                node_index = 0
                while not bool(nodes[node_index]["leaf"]):
                    node = nodes[node_index]
                    value = float(sample[int(node["feature"])])
                    if math.isnan(value):
                        node_index = int(node["left"] if node["missing_left"] else node["right"])
                    else:
                        node_index = int(node["left"] if value <= float(node["threshold"]) else node["right"])
                output[row_index, class_index] += float(nodes[node_index]["value"])
    return output


def replay_numeric_scores(payload: Mapping[str, Any], matrix: Any) -> np.ndarray:
    """Replay a numeric state on the exact transformed feature rows."""
    if payload["learner"] in {"lr", "svc"}:
        coef = np.asarray(payload["coef"], dtype=np.float64)
        intercept = np.asarray(payload["intercept"], dtype=np.float64)
        raw = np.asarray(matrix @ coef.T + intercept, dtype=np.float64)
    elif payload["learner"] == "hgb":
        raw = _replay_hgb_scores(payload, matrix)
    else:
        raise DataContractError("numeric state names an unsupported learner")
    return _reorder_scores(raw, payload["classes"])


def _vectorizer_transform_from_state(payload: Mapping[str, Any], texts: Sequence[str]):
    """Recreate case-sensitive sublinear-TF, smooth-IDF word or char matrices."""
    from scipy.sparse import csr_matrix

    kind = str(payload["kind"])
    vocabulary = {str(token): int(index) for token, index in payload["vocabulary"].items()}
    width = len(vocabulary)
    if width == 0:
        return csr_matrix((len(texts), 0), dtype=np.float64)
    settings = payload["settings"]
    n_min, n_max = map(int, settings["ngram_range"])
    if kind == "word":
        token_re = re.compile(str(settings["token_pattern"]))

        def terms_for(text: str) -> list[str]:
            tokens = token_re.findall(str(text))
            return [
                " ".join(tokens[start:start + n])
                for n in range(n_min, n_max + 1)
                for start in range(0, len(tokens) - n + 1)
            ]
    elif kind == "char":
        def terms_for(text: str) -> list[str]:
            value = str(text)
            return [
                value[start:start + n]
                for n in range(n_min, n_max + 1)
                for start in range(0, len(value) - n + 1)
            ]
    else:
        raise DataContractError(f"unknown TF-IDF kind {kind}")
    idf = np.asarray(payload["idf_by_column"], dtype=np.float64)
    indices: list[int] = []
    data: list[float] = []
    indptr = [0]
    for text in texts:
        counts: dict[int, int] = {}
        for term in terms_for(str(text)):
            index = vocabulary.get(term)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        row_indices = sorted(counts)
        row_values = [(1.0 + math.log(counts[index])) * idf[index] for index in row_indices]
        norm = math.sqrt(sum(value * value for value in row_values))
        if norm:
            row_values = [value / norm for value in row_values]
        indices.extend(row_indices)
        data.extend(row_values)
        indptr.append(len(indices))
    return csr_matrix(
        (np.asarray(data), np.asarray(indices), np.asarray(indptr)),
        shape=(len(texts), width),
        dtype=np.float64,
    )


def replay_json_from_raw(
    payload: Mapping[str, Any],
    *,
    texts: Sequence[str] | None,
    dense_features: Any,
) -> np.ndarray:
    dense = transform_dense_scaler(payload["dense_scaler"], dense_features)
    if payload["learner"] == "hgb" or payload["dense_only"]:
        matrix: Any = dense
    else:
        if texts is None:
            raise DataContractError("lexical JSON replay requires text rows")
        from scipy.sparse import csr_matrix, hstack

        word = _vectorizer_transform_from_state(payload["word_vectorizer"], texts)
        char = _vectorizer_transform_from_state(payload["char_vectorizer"], texts)
        matrix = hstack((word, char, csr_matrix(dense)), format="csr", dtype=np.float64)
    return temperature_probabilities(
        replay_numeric_scores(payload, matrix), float(payload["temperature"])
    )


def assert_json_replay(
    state: LearnerState,
    *,
    texts: Sequence[str] | None,
    dense_features: Any,
    temperature: float,
    schema_digest: str,
    feature_names: Sequence[str] = (),
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    import sklearn

    payload = serialize_learner_state(
        state,
        temperature=temperature,
        schema_digest=schema_digest,
        sklearn_version=sklearn.__version__,
        feature_names=feature_names,
    )
    reference_scores = learner_raw_scores(state, texts, dense_features)
    reference = temperature_probabilities(reference_scores, temperature)
    replay = replay_json_from_raw(payload, texts=texts, dense_features=dense_features)
    max_delta = float(np.max(np.abs(reference - replay))) if len(reference) else 0.0
    same_argmax = bool(np.array_equal(reference.argmax(axis=1), replay.argmax(axis=1)))
    if max_delta > tolerance or not same_argmax:
        raise DataContractError(
            f"{state.name} JSON replay failed: max probability delta {max_delta:.3g}"
        )
    return {
        "learner": state.name,
        "max_abs_probability_delta": max_delta,
        "identical_argmax": same_argmax,
        "numeric_state": payload,
    }


def check_oof_frame(frame: Any, *, expected_rows: int | None = None) -> None:
    required = [
        "id", "prompt_id", "r06_dev_fold", "model", "pred_model",
        *[f"prob_{label}" for label in CANONICAL_LABELS],
    ]
    if list(frame.columns) != required:
        raise DataContractError("OOF columns differ from the canonical contract")
    if expected_rows is not None and len(frame) != expected_rows:
        raise DataContractError(f"OOF has {len(frame)} rows; expected {expected_rows}")
    if frame["id"].astype(str).duplicated().any():
        raise DataContractError("OOF IDs must be unique")
    if frame[["prompt_id", "r06_dev_fold", "model", "pred_model"]].isna().any().any():
        raise DataContractError("OOF identity fields cannot be null")
    if set(frame["model"].astype(str)).difference(CANONICAL_LABELS):
        raise DataContractError("OOF truth contains a non-canonical class")
    if set(frame["pred_model"].astype(str)).difference(CANONICAL_LABELS):
        raise DataContractError("OOF prediction contains a non-canonical class")
    columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    probabilities = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise DataContractError("OOF probabilities must be finite and in [0,1]")
    if len(probabilities) and not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5, rtol=0):
        raise DataContractError("OOF probabilities must sum to one within 1e-5")
    expected = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    if not np.array_equal(expected.astype(str), frame["pred_model"].astype(str).to_numpy()):
        raise DataContractError("OOF pred_model must be canonical first-maximum argmax")
    if set(frame["r06_dev_fold"].to_numpy(dtype=np.int64)).difference(range(5)):
        raise DataContractError("OOF fold IDs must be in 0..4")


def make_oof_frame(identity: Any, probabilities: Any):
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (len(identity), len(CANONICAL_LABELS)) or not np.isfinite(values).all():
        raise DataContractError("OOF probability matrix has invalid shape or values")
    if np.any(values < 0):
        raise DataContractError("OOF probabilities cannot be negative")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise DataContractError("OOF probability row has no mass")
    values = values / totals
    frame = identity[["id", "prompt_id", "r06_dev_fold", "model"]].copy().reset_index(drop=True)
    frame["id"] = frame["id"].astype(str)
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    frame["r06_dev_fold"] = frame["r06_dev_fold"].astype(int)
    frame["model"] = frame["model"].astype(str)
    frame["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[values.argmax(axis=1)]
    for index, label in enumerate(CANONICAL_LABELS):
        frame[f"prob_{label}"] = values[:, index]
    frame = frame[
        ["id", "prompt_id", "r06_dev_fold", "model", "pred_model",
         *[f"prob_{label}" for label in CANONICAL_LABELS]]
    ]
    check_oof_frame(frame)
    return frame


def serialize_oof_parquet(frame: Any, *, experiment_id: str) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    check_oof_frame(frame)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {
        **_scope_metadata(),
        "experiment_id": str(experiment_id),
        "label_order": "|".join(CANONICAL_LABELS),
    }
    merged = dict(table.schema.metadata or {})
    merged.update({key.encode("ascii"): value.encode("utf-8") for key, value in metadata.items()})
    buffer = io.BytesIO()
    pq.write_table(table.replace_schema_metadata(merged), buffer, compression="zstd")
    payload = buffer.getvalue()
    stored = pq.read_schema(io.BytesIO(payload)).metadata or {}
    for key, value in metadata.items():
        if stored.get(key.encode("ascii"), b"").decode("utf-8") != value:
            raise DataContractError(f"Arrow OOF metadata did not round-trip: {key}")
    return payload


def metrics_adapter(truth: Any, oof_frame: Any) -> dict[str, Any]:
    """Call evaluate_predictions with id plus bare CANONICAL_LABELS columns."""
    from whatsllm.metrics import evaluate_predictions

    check_oof_frame(oof_frame)
    pred = oof_frame[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probs = oof_frame[["id", *[f"prob_{label}" for label in CANONICAL_LABELS]]].copy()
    probs.columns = ["id", *CANONICAL_LABELS]
    if list(probs.columns[1:]) != list(CANONICAL_LABELS):
        raise DataContractError("probability adapter must use bare canonical label columns")
    return dict(evaluate_predictions(truth[["id", "model"]].copy(), pred, probs))


def _aligned_probability_matrix(frame: Any, ids: Sequence[Any]) -> np.ndarray:
    check_oof_frame(frame)
    columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    frame_ids = frame["id"].astype(str).tolist()
    positions = {identifier: index for index, identifier in enumerate(frame_ids)}
    expected = list(map(str, ids))
    if len(positions) != len(frame_ids) or set(positions) != set(expected):
        raise DataContractError("comparison OOF IDs differ from frozen Dev truth")
    raw = frame[columns].to_numpy(dtype=np.float64)
    return raw[[positions[identifier] for identifier in expected]]


def _metric_pair(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    return metrics_adapter(truth, make_oof_frame(truth, probabilities))


def compute_paired_prompt_bootstrap(
    truth: Any,
    first_probabilities: Any,
    second_probabilities: Any,
    *,
    comparison: str,
    n_resamples: int = PAIRED_BOOTSTRAP_RESAMPLES,
    seed: int = PAIRED_BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Prompt-cluster paired intervals for BA and log loss (first minus second)."""
    first = np.asarray(first_probabilities, dtype=np.float64)
    second = np.asarray(second_probabilities, dtype=np.float64)
    if first.shape != second.shape or first.shape != (len(truth), len(CANONICAL_LABELS)):
        raise DataContractError("paired bootstrap probability arrays are not aligned rows x 18")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise DataContractError("paired bootstrap probabilities must be finite")
    if n_resamples <= 0:
        raise ValueError("paired bootstrap resample count must be positive")
    labels = truth["model"].astype(str).to_numpy()
    prompts = truth["prompt_id"].astype(str).to_numpy()
    ids = truth["id"].astype(str).to_numpy()
    if len(set(ids)) != len(ids) or set(labels) != set(CANONICAL_LABELS):
        raise DataContractError("paired bootstrap truth identity or classes are invalid")
    prompt_order = sorted(set(prompts.tolist()))
    if len(prompt_order) < 2:
        raise DataContractError("paired bootstrap requires multiple prompt clusters")
    prompt_index = {prompt: index for index, prompt in enumerate(prompt_order)}
    row_prompt = np.asarray([prompt_index[prompt] for prompt in prompts], dtype=np.int64)
    label_index = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    y = np.asarray([label_index[label] for label in labels], dtype=np.int64)
    rng = np.random.default_rng(seed)
    deltas = {"balanced_accuracy_18": np.empty(n_resamples), "multi_class_log_loss": np.empty(n_resamples)}
    class_ids = np.arange(len(CANONICAL_LABELS))
    for draw in range(n_resamples):
        sampled = rng.integers(0, len(prompt_order), size=len(prompt_order))
        prompt_counts = np.bincount(sampled, minlength=len(prompt_order))
        weights = prompt_counts[row_prompt].astype(np.float64)
        totals = np.bincount(y, weights=weights, minlength=len(CANONICAL_LABELS))
        if np.any(totals <= 0):
            raise DataContractError("prompt bootstrap omitted a class from an otherwise balanced Dev split")
        first_correct = (first.argmax(axis=1) == y).astype(np.float64)
        second_correct = (second.argmax(axis=1) == y).astype(np.float64)
        first_recall = np.bincount(y, weights=weights * first_correct, minlength=len(CANONICAL_LABELS)) / totals
        second_recall = np.bincount(y, weights=weights * second_correct, minlength=len(CANONICAL_LABELS)) / totals
        first_nll = -np.log(np.maximum(first[np.arange(len(y)), y], 1e-12))
        second_nll = -np.log(np.maximum(second[np.arange(len(y)), y], 1e-12))
        denominator = float(weights.sum())
        deltas["balanced_accuracy_18"][draw] = float(np.mean(first_recall[class_ids] - second_recall[class_ids]))
        deltas["multi_class_log_loss"][draw] = float(np.dot(weights, first_nll - second_nll) / denominator)
    rows = []
    for metric, values in deltas.items():
        rows.append({
            "comparison": comparison,
            "metric": metric,
            "delta_direction": "first_minus_second",
            "mean_delta": float(values.mean()),
            "ci_2_5": float(np.quantile(values, 0.025, method="linear")),
            "ci_97_5": float(np.quantile(values, 0.975, method="linear")),
            "probability_delta_gt_zero": float(np.mean(values > 0.0)),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
        })
    return rows


def write_immutable_artifacts(
    directory: Path,
    files: Mapping[str, bytes],
    *,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Write files with exclusive creation and write their SHA manifest last."""
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    for name, payload in sorted(files.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name == "artifact_manifest.json":
            raise DataContractError(f"invalid artifact filename: {name}")
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        records.append({
            "path": relative.as_posix(), "size_bytes": len(payload),
            "sha256": _sha256_file(target),
        })
    manifest = {
        "format": "ntl_r06a_wave2_e8_fold_artifact_manifest_v1",
        **_scope_metadata(),
        **dict(metadata),
        "files": records,
    }
    encoded = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with (directory / "artifact_manifest.json").open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return manifest


def _decode_json_object_bytes(payload: bytes, *, context: str) -> dict[str, Any]:
    try:
        parsed = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"{context} is malformed") from exc
    if not isinstance(parsed, Mapping):
        raise DataContractError(f"{context} root must be an object")
    return dict(parsed)


def verify_immutable_artifacts(
    directory: Path,
    *,
    required_files: Sequence[str] = (),
    required_inventory_label: str = "artifact",
) -> dict[str, Any]:
    try:
        manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError("artifact manifest is missing or malformed") from exc
    if not isinstance(manifest, Mapping):
        raise DataContractError("artifact manifest root must be an object")
    for key, value in _scope_metadata().items():
        if manifest.get(key) != value:
            raise DataContractError(f"artifact scope mismatch for {key}")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise DataContractError("artifact manifest has no file inventory")
    inventory: set[str] = set()
    for item in records:
        if not isinstance(item, Mapping):
            raise DataContractError("artifact manifest file inventory entry must be an object")
        path = Path(str(item.get("path", "")))
        if path.is_absolute() or ".." in path.parts:
            raise DataContractError("artifact manifest contains path traversal")
        relative_path = path.as_posix()
        if relative_path in inventory:
            raise DataContractError(f"artifact manifest repeats file inventory entry: {relative_path}")
        inventory.add(relative_path)
        file_path = directory / path
        try:
            expected_size = int(item.get("size_bytes", -1))
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataContractError(f"artifact manifest has invalid size for {path}") from exc
        if not file_path.is_file() or file_path.stat().st_size != expected_size:
            raise DataContractError(f"artifact size mismatch: {path}")
        if _sha256_file(file_path) != item.get("sha256"):
            raise DataContractError(f"artifact SHA mismatch: {path}")
    for filename in required_files:
        if filename not in inventory:
            raise DataContractError(
                f"{required_inventory_label} manifest lacks SHA-256 inventory entry for {filename}"
            )
    observed_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != directory / "artifact_manifest.json"
    }
    if observed_files != inventory:
        unlisted = sorted(observed_files - inventory)
        if unlisted:
            raise DataContractError(f"artifact manifest lacks SHA-256 inventory entry for {unlisted[0]}")
        missing = sorted(inventory - observed_files)
        raise DataContractError(f"artifact manifest inventory file is missing: {missing[0]}")
    return manifest


def _series_summary(values: Sequence[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return [0.0] * 7
    quantiles = np.quantile(array, [0.10, 0.25, 0.50, 0.75, 0.90], method="linear")
    result = [float(array.mean()), float(array.std(ddof=0)), *map(float, quantiles)]
    if not np.isfinite(result).all():
        raise DataContractError("surprisal summary contains a non-finite value")
    return result


def cross_scale_fingerprint_features(
    qwen8_nhr: Mapping[str, Sequence[float]],
    qwen17_nhr: Mapping[str, Sequence[float]],
    *,
    empty_content: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 84 paired n/h/r summaries + empty flag and 1.7B-only control."""
    paired, single = [], []
    for measure in NHR_NAMES:
        first = np.asarray(qwen8_nhr[measure], dtype=np.float64)
        second = np.asarray(qwen17_nhr[measure], dtype=np.float64)
        if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
            raise DataContractError("cross-scale token series are not aligned finite vectors")
        if empty_content and len(first):
            raise DataContractError("empty-content flag conflicts with non-empty score series")
        if not empty_content and not len(first):
            raise DataContractError("non-empty row has empty surprisal series")
        series = (
            first,
            second,
            first - second,
            (first + 1e-6) / (second + 1e-6),
        )
        for values in series:
            paired.extend(_series_summary(values))
        single.extend(_series_summary(second))
    paired.append(float(bool(empty_content)))
    single.append(float(bool(empty_content)))
    x_pair, x_single = np.asarray(paired, dtype=np.float64), np.asarray(single, dtype=np.float64)
    if x_pair.shape != (85,) or x_single.shape != (22,) or not np.isfinite(x_pair).all() or not np.isfinite(x_single).all():
        raise DataContractError("cross-scale summary feature dimensions are invalid")
    return x_pair, x_single


def nhr_from_logits(logits: Any, target_id: int) -> tuple[float, float, int]:
    """Compute n, entropy, and tie-shared rank for one full-vocabulary logit row."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise DataContractError("target scoring needs one finite vocabulary logit vector")
    target_id = int(target_id)
    if target_id < 0 or target_id >= len(values):
        raise DataContractError("target token ID is outside the vocabulary")
    maximum = float(values.max())
    exp_values = np.exp(values - maximum)
    total = float(exp_values.sum(dtype=np.float64))
    log_z = maximum + math.log(total)
    probabilities = exp_values / total
    entropy = log_z - float(np.dot(probabilities, values))
    target_logit = float(values[target_id])
    nll = log_z - target_logit
    rank = 1 + int(np.count_nonzero(values > target_logit))
    return float(nll), float(entropy), rank


def token_alignment_hash(token_ids: Sequence[int], byte_spans: Sequence[Sequence[int]]) -> str:
    ids = [int(value) for value in token_ids]
    spans = [[int(pair[0]), int(pair[1])] for pair in byte_spans]
    if len(ids) != len(spans):
        raise DataContractError("token IDs and target byte spans must have equal length")
    if any(start < 0 or end < start for start, end in spans):
        raise DataContractError("token byte span is negative or reversed")
    return _sha256_bytes(_canonical_json({"token_ids": ids, "target_byte_spans": spans}))


def _normalizer_vocab_signature(tokenizer: Any) -> tuple[str, str]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    normalizer = getattr(backend, "normalizer", None)
    state = None
    if normalizer is not None:
        getter = getattr(normalizer, "__getstate__", None)
        state = getter() if callable(getter) else str(normalizer)
        if isinstance(state, bytes):
            state = state.decode("utf-8", errors="strict")
    vocab_getter = getattr(tokenizer, "get_vocab", None)
    if not callable(vocab_getter):
        raise DataContractError("cross-scale tokenizer does not expose its vocabulary map")
    vocab = vocab_getter()
    encoded_vocab = _canonical_json(sorted((str(token), int(index)) for token, index in vocab.items()))
    return _sha256_bytes(_canonical_json(state)), _sha256_bytes(encoded_vocab)


def _encode_with_byte_spans(tokenizer: Any, text: str) -> tuple[list[int], list[list[int]]]:
    encoded = tokenizer(
        str(text),
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if ids and isinstance(ids[0], (list, tuple, np.ndarray)):
        if len(ids) != 1:
            raise DataContractError("one-text alignment call returned multiple rows")
        ids, offsets = ids[0], offsets[0]
    ids = [int(value) for value in ids]
    if len(ids) != len(offsets):
        raise DataContractError("tokenizer offsets do not match its token IDs")
    byte_prefix = [0]
    for char in str(text):
        byte_prefix.append(byte_prefix[-1] + len(char.encode("utf-8")))
    spans = []
    for start, end in offsets:
        start, end = int(start), int(end)
        if start < 0 or end < start or end > len(text):
            raise DataContractError("tokenizer produced an invalid character offset")
        spans.append([byte_prefix[start], byte_prefix[end]])
    return ids, spans


def verify_tokenizer_alignment(
    tokenizer_8b: Any,
    tokenizer_17b: Any,
    texts: Sequence[str],
) -> dict[str, Any]:
    """Verify normalizer, vocab/ID map, token IDs, and byte spans before delta."""
    normalizer_8, vocab_8 = _normalizer_vocab_signature(tokenizer_8b)
    normalizer_17, vocab_17 = _normalizer_vocab_signature(tokenizer_17b)
    if normalizer_8 != normalizer_17 or vocab_8 != vocab_17:
        raise DataContractError("Qwen3-8B and 1.7B tokenizer normalizer or vocabulary map differs")
    token_hashes = []
    for row, text in enumerate(texts):
        ids_8, spans_8 = _encode_with_byte_spans(tokenizer_8b, str(text))
        ids_17, spans_17 = _encode_with_byte_spans(tokenizer_17b, str(text))
        if ids_8 != ids_17 or spans_8 != spans_17:
            raise DataContractError(f"cross-scale tokenizer alignment failed at row {row}")
        token_hashes.append(token_alignment_hash(ids_8, spans_8))
    return {
        "status": "ALIGNED",
        "rows": len(texts),
        "normalizer_sha256": normalizer_8,
        "vocab_id_map_sha256": vocab_8,
        "token_hashes": token_hashes,
    }


@dataclass(frozen=True)
class ScoringWindow:
    input_start: int
    input_end: int
    target_indices: tuple[int, ...]
    logit_positions: tuple[int, ...]


def plan_teacher_forced_windows(
    content_token_count: int,
    *,
    max_positions: int = WINDOW_POSITIONS,
    stride: int = WINDOW_STRIDE,
) -> list[ScoringWindow]:
    """Plan targets over [left EOS]+content, with no repeated target scoring."""
    count = int(content_token_count)
    if count < 0 or max_positions < 2 or stride <= 0 or stride >= max_positions:
        raise ValueError("invalid token count or window policy")
    result = []
    next_target_position = 1  # Position 0 is the left EOS; content starts at 1.
    start = 0
    sequence_length = count + 1
    while next_target_position <= count:
        end = min(start + max_positions, sequence_length)
        target_end = min(count, end)
        if target_end < next_target_position:
            raise DataContractError("window policy left a target without a preceding logit")
        targets = tuple(range(next_target_position - 1, target_end))
        positions = tuple(index - start for index in targets)
        if any(position < 0 or position >= end - start for position in positions):
            raise DataContractError("window target is outside its input slice")
        result.append(ScoringWindow(start, end, targets, positions))
        next_target_position = target_end + 1
        start += stride
    flattened = [index for window in result for index in window.target_indices]
    if flattened != list(range(count)):
        raise DataContractError("teacher-forced windows must score every content target once")
    return result


def score_target_logits_tiled(
    hidden: Any,
    target_ids: Any,
    output_weight: Any,
    output_bias: Any = None,
    *,
    positions_per_tile: int = VOCAB_TILE_POSITIONS,
    vocab_tile_size: int = VOCAB_TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream FP32 logits in 16-position/vocabulary tiles; never save logits."""
    import torch

    hidden = hidden.to(dtype=torch.float32)
    target_ids = target_ids.to(dtype=torch.long)
    weight = output_weight
    bias = output_bias
    if hidden.ndim != 2 or target_ids.ndim != 1 or hidden.shape[0] != target_ids.shape[0]:
        raise DataContractError("hidden target rows and target IDs are not aligned")
    if positions_per_tile != VOCAB_TILE_POSITIONS:
        raise DataContractError("memo fixes output projection tiles at 16 positions")
    vocab_size = int(weight.shape[0])
    if vocab_size <= 0:
        raise DataContractError("LM output vocabulary is empty")
    all_n, all_h, all_r = [], [], []
    for start in range(0, len(target_ids), positions_per_tile):
        stop = min(start + positions_per_tile, len(target_ids))
        h = hidden[start:stop]
        targets = target_ids[start:stop]
        target_vectors = torch.index_select(weight, 0, targets).to(dtype=torch.float32)
        target_logits = (h * target_vectors).sum(dim=1)
        if bias is not None:
            target_logits = target_logits + torch.index_select(bias, 0, targets).to(dtype=torch.float32)
        maximum = torch.full((len(h),), -float("inf"), dtype=torch.float32, device=h.device)
        sum_exp = torch.zeros_like(maximum)
        sum_exp_logit = torch.zeros_like(maximum)
        greater = torch.zeros((len(h),), dtype=torch.int64, device=h.device)
        for vstart in range(0, vocab_size, vocab_tile_size):
            vend = min(vstart + vocab_tile_size, vocab_size)
            logits = h @ weight[vstart:vend].to(dtype=torch.float32).T
            if bias is not None:
                logits = logits + bias[vstart:vend].to(dtype=torch.float32)
            tile_max = logits.max(dim=1).values
            merged_max = torch.maximum(maximum, tile_max)
            old_scale = torch.exp(maximum - merged_max)
            tile_exp = torch.exp(logits - merged_max[:, None])
            sum_exp = sum_exp * old_scale + tile_exp.sum(dim=1)
            sum_exp_logit = sum_exp_logit * old_scale + (tile_exp * logits).sum(dim=1)
            maximum = merged_max
            greater += (logits > target_logits[:, None]).sum(dim=1)
            del logits, tile_exp
        log_z = maximum + torch.log(sum_exp)
        nll = log_z - target_logits
        entropy = log_z - sum_exp_logit / sum_exp
        all_n.extend(nll.detach().cpu().to(torch.float64).tolist())
        all_h.extend(entropy.detach().cpu().to(torch.float64).tolist())
        all_r.extend((1 + greater).detach().cpu().tolist())
    return (
        np.asarray(all_n, dtype=np.float64),
        np.asarray(all_h, dtype=np.float64),
        np.asarray(all_r, dtype=np.float64),
    )


def _sha256_manifest(files: Sequence[Mapping[str, Any]]) -> str:
    return _sha256_bytes(_canonical_json(list(files)))


def _snapshot_file_entries(directory: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise DataContractError("Volume model snapshots cannot contain symlinks")
        if path.is_file():
            entries.append({
                "path": path.relative_to(directory).as_posix(),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            })
    return entries


def _verify_snapshot_entry(entry: Mapping[str, Any], repo_id: str) -> dict[str, Any] | None:
    if entry.get("repo_id") != repo_id:
        return None
    revision = str(entry.get("resolved_commit_sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None
    model_path = Path(str(entry.get("local_path", "")))
    try:
        model_path.resolve(strict=True).relative_to(Path("/vol/models").resolve(strict=True))
    except (OSError, ValueError):
        return None
    if not model_path.is_dir():
        return None
    recorded = entry.get("files")
    if not isinstance(recorded, list) or not recorded:
        return None
    actual = _snapshot_file_entries(model_path)
    expected_map = {str(item.get("path")): item for item in recorded if isinstance(item, dict)}
    actual_map = {item["path"]: item for item in actual}
    if not expected_map or set(actual_map) != set(expected_map):
        return None
    for name, item in expected_map.items():
        if actual_map[name]["size_bytes"] != item.get("size_bytes") or actual_map[name]["sha256"] != item.get("sha256"):
            return None
    digest = _sha256_manifest(recorded)
    if entry.get("files_manifest_sha256") not in (None, digest):
        return None
    return {
        **dict(entry),
        "files": recorded,
        "files_manifest_sha256": digest,
        "local_path": str(model_path),
    }


def _find_verified_snapshot(repo_id: str) -> dict[str, Any] | None:
    models_root = Path("/vol/models")
    if not models_root.is_dir():
        return None
    for path in sorted(models_root.glob("*manifest*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        models = manifest.get("models", {}) if isinstance(manifest, dict) else {}
        if not isinstance(models, dict):
            continue
        for entry in models.values():
            if isinstance(entry, dict) and entry.get("repo_id") == repo_id:
                verified = _verify_snapshot_entry(entry, repo_id)
                if verified is not None:
                    verified["source_manifest"] = str(path)
                    return verified
    return None


def ensure_snapshot(
    repo_id: str,
    *,
    local_path: str,
    allow_download: bool,
) -> dict[str, Any]:
    """Verify and reuse a cached snapshot, or fetch it in a Modal CPU container."""
    allowed = {QWEN_8B["repo_id"], QWEN_17B["repo_id"]}
    if repo_id not in allowed:
        raise DataContractError("E8 snapshot request is outside the two approved Qwen base models")
    started = time.perf_counter()
    existing = _find_verified_snapshot(repo_id)
    if existing is not None:
        return {
            "status": "VERIFIED_CACHE_REUSED",
            "repo_id": repo_id,
            "revision": existing["resolved_commit_sha"],
            "local_path": existing["local_path"],
            "files_manifest_sha256": existing["files_manifest_sha256"],
            "wall_seconds": time.perf_counter() - started,
        }
    target = Path(local_path)
    if target.exists():
        raise DataContractError(f"unverified snapshot already occupies {target}; refusing overwrite")
    if not allow_download:
        raise DataContractError(f"verified E6 Volume snapshot is missing for {repo_id}")
    from huggingface_hub import HfApi, snapshot_download

    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_revision = str(HfApi().model_info(repo_id, revision="main").sha)
    if not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
        raise DataContractError(f"HF did not return an immutable revision for {repo_id}")
    snapshot_download(
        repo_id=repo_id,
        revision=resolved_revision,
        local_dir=str(target),
        local_files_only=False,
    )
    files = _snapshot_file_entries(target)
    if not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in files):
        raise DataContractError(f"{repo_id} snapshot contains no safetensors weights")
    entry = {
        "repo_id": repo_id,
        "resolved_commit_sha": resolved_revision,
        "local_path": str(target),
        "files": files,
        "files_manifest_sha256": _sha256_manifest(files),
    }
    if _verify_snapshot_entry(entry, repo_id) is None:
        raise DataContractError(f"fresh snapshot failed full SHA-256 verification for {repo_id}")
    manifest_path = Path("/vol/models/r06a_wave2_e8_model_manifest.json")
    previous = {}
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = dict(previous.get("models", {})) if isinstance(previous, dict) else {}
    key = QWEN_8B["model_key"] if repo_id == QWEN_8B["repo_id"] else QWEN_17B["model_key"]
    models[key] = entry
    manifest = {
        "format": "ntl_r06a_wave2_e8_model_manifest_v1",
        **_scope_metadata(),
        "models": models,
        "verification": "full SHA-256 and byte size for every snapshot file",
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if _verify_snapshot_entry(json.loads(manifest_path.read_text())["models"][key], repo_id) is None:
        raise DataContractError("E8 snapshot manifest failed read-after-write verification")
    return {
        "status": "DOWNLOADED_AND_VERIFIED",
        "repo_id": repo_id,
        "revision": resolved_revision,
        "local_path": str(target),
        "files_manifest_sha256": entry["files_manifest_sha256"],
        "wall_seconds": time.perf_counter() - started,
    }


def _verify_tokenizer_entry(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    repo_id = str(entry.get("repo_id", ""))
    revision = str(entry.get("resolved_commit_sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None
    local_path = Path(str(entry.get("local_path", "")))
    try:
        local_path.resolve(strict=True).relative_to(Path("/vol/models").resolve(strict=True))
    except (OSError, ValueError):
        return None
    if not local_path.is_dir():
        return None
    recorded = entry.get("files")
    if not isinstance(recorded, list) or not recorded:
        return None
    actual = _snapshot_file_entries(local_path)
    expected = {str(item.get("path")): item for item in recorded if isinstance(item, dict)}
    actual_map = {item["path"]: item for item in actual}
    if set(actual_map) != set(expected):
        return None
    if any(
        actual_map[name]["sha256"] != item.get("sha256")
        or actual_map[name]["size_bytes"] != item.get("size_bytes")
        for name, item in expected.items()
    ):
        return None
    if entry.get("files_manifest_sha256") != _sha256_manifest(recorded):
        return None
    return dict(entry)


def ensure_tokenizer_snapshot(name: str) -> dict[str, Any]:
    """Cache the two E8a tokenizer-only snapshots inside the Modal Volume."""
    if name not in TOKENIZER_SPECS:
        raise DataContractError(f"unknown E8a tokenizer {name}")
    spec = TOKENIZER_SPECS[name]
    path = Path("/vol/models/r06a_wave2_e8_tokenizer_manifest.json")
    manifest = json.loads(path.read_text()) if path.is_file() else {"models": {}}
    entries = dict(manifest.get("models", {}))
    current = entries.get(name)
    if isinstance(current, dict) and _verify_tokenizer_entry(current) is not None:
        return {**current, "status": "VERIFIED_CACHE_REUSED"}
    target = Path(spec["local_path"])
    if target.exists():
        raise DataContractError(f"unverified tokenizer snapshot occupies {target}; refusing replacement")
    from huggingface_hub import HfApi, snapshot_download

    revision = str(HfApi().model_info(spec["repo_id"], revision="main").sha)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise DataContractError(f"HF did not return an immutable tokenizer revision for {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec["repo_id"],
        revision=revision,
        local_dir=str(target),
        allow_patterns=(
            "config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.json",
            "vocab.txt", "merges.txt", "sentencepiece.bpe.model",
            "spiece.model", "tokenizer.model",
        ),
        local_files_only=False,
    )
    files = _snapshot_file_entries(target)
    if not files:
        raise DataContractError(f"tokenizer download returned no files for {name}")
    entry = {
        "repo_id": spec["repo_id"],
        "resolved_commit_sha": revision,
        "local_path": str(target),
        "files": files,
        "files_manifest_sha256": _sha256_manifest(files),
    }
    entries[name] = entry
    result = {
        "format": "ntl_r06a_wave2_e8_tokenizer_manifest_v1",
        **_scope_metadata(),
        "models": entries,
    }
    path.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if _verify_tokenizer_entry(json.loads(path.read_text())["models"][name]) is None:
        raise DataContractError(f"tokenizer {name} failed full SHA-256 verification")
    return {**entry, "status": "DOWNLOADED_AND_VERIFIED"}


def ensure_e8_snapshots_remote() -> dict[str, Any]:
    """CPU-container cache gate; 1.7B may download, 8B must be E6-verified."""
    started = time.perf_counter()
    import_smoke = cpu_container_import_smoke()
    qwen8 = ensure_snapshot(QWEN_8B["repo_id"], local_path=QWEN_8B["local_path"], allow_download=False)
    qwen17 = ensure_snapshot(QWEN_17B["repo_id"], local_path=QWEN_17B["local_path"], allow_download=True)
    tokenizers = {name: ensure_tokenizer_snapshot(name) for name in TOKENIZER_SPECS}
    return {
        "models": {"qwen3_8b": qwen8, "qwen3_1p7b": qwen17},
        "tokenizers": tokenizers,
        "container_import_smoke": import_smoke,
        "cpu_wall_seconds": time.perf_counter() - started,
        "tokenizer_manifest_sha256": _tokenizer_manifest_digest(),
        **_scope_metadata(),
    }


def cpu_container_import_smoke() -> dict[str, Any]:
    """Verify include_source=False mounts and their Python import roots in CPU."""
    root = _resolve_project_root()
    if root != Path("/root") or not (root / "research/NTL-R06/artifacts/r06_split_assignments.csv").is_file():
        raise DataContractError("Modal CPU source smoke did not resolve the mounted project at /root")
    src = MODAL_SOURCE_REMOTE_ROOT
    if src not in sys.path:
        sys.path.insert(0, src)
    modules = (
        "whatsllm",
        "whatsllm.csv_utils",
        "whatsllm.lockbox",
        "whatsllm.metrics",
        "whatsllm.schema",
        "whatsllm.split",
        "whatsllm.experiments",
        "whatsllm.experiments.r06a",
        "whatsllm.experiments.r06a.modal_r06a_wave2_e8_fingerprints",
    )
    loaded = [importlib.import_module(name).__name__ for name in modules]
    if len(loaded) != len(modules):
        raise DataContractError("Modal CPU source smoke omitted a required module")
    return {"status": "IMPORTS_OK", "project_root": str(root), "pythonpath": src, "modules": loaded}


def _resolve_input(relative: str, root: Path | None = None) -> Path:
    root = root or _resolve_project_root()
    candidate = root / relative
    if candidate.is_file():
        return candidate
    raise DataContractError(f"approved input is absent: {relative}")


def _validate_dev_rows(dev: Any) -> None:
    required = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if len(dev) != 900 or not required.issubset(dev.columns):
        raise DataContractError("Dev-50 projection must have 900 full-text indexed rows")
    if dev["id"].astype(str).duplicated().any():
        raise DataContractError("Dev-50 row IDs are duplicated")
    if dev[["prompt_id", "model"]].duplicated().any():
        raise DataContractError("Dev-50 prompt/label pairs are duplicated")
    if set(dev["model"].astype(str)) != set(CANONICAL_LABELS):
        raise DataContractError("Dev-50 projection does not cover the canonical labels")
    if dev["model"].astype(str).value_counts().reindex(CANONICAL_LABELS).tolist() != [50] * 18:
        raise DataContractError("Dev-50 must contain 50 examples per canonical label")
    prompt = dev.assign(_prompt=dev["prompt_id"].astype(str), _label=dev["model"].astype(str))
    counts = prompt.groupby("_prompt").agg(rows=("_label", "size"), classes=("_label", "nunique"), folds=("r06_dev_fold", "nunique"))
    if len(counts) != 50 or not (counts["rows"] == 18).all() or not (counts["classes"] == 18).all() or not (counts["folds"] == 1).all():
        raise DataContractError("Dev-50 prompts must each contain 18 labels in one fold")
    fold_counts = dev.groupby("r06_dev_fold").agg(rows=("id", "size"), prompts=("prompt_id", "nunique")).reindex(range(5))
    if fold_counts["rows"].tolist() != [180] * 5 or fold_counts["prompts"].tolist() != [10] * 5:
        raise DataContractError("frozen folds must each contain 10 prompts and 180 rows")


def validate_dev_split_join(dev: Any, assignments: Any) -> None:
    """Require an exact one-to-one Dev row join to frozen ID/prompt/fold routes."""
    import pandas as pd

    fold_column = "fold" if "fold" in assignments.columns else "r06_dev_fold"
    if not {"id", "prompt_id", "partition", fold_column}.issubset(assignments.columns):
        raise DataContractError("frozen split assignments need partition, id, prompt_id, and fold")
    split = assignments.loc[
        assignments["partition"].astype(str).eq("dev_50"),
        ["id", "prompt_id", fold_column],
    ].copy()
    if len(split) != len(dev):
        raise DataContractError(
            f"dev_50 frozen assignments have {len(split)} rows; expected {len(dev)}"
        )
    split["id"] = split["id"].astype(str)
    split["prompt_id"] = split["prompt_id"].astype(str)
    try:
        numeric_fold = pd.to_numeric(split[fold_column], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataContractError("split fold assignments are not numeric") from exc
    if not np.isfinite(numeric_fold.to_numpy(dtype=np.float64)).all():
        raise DataContractError("split fold assignments contain non-finite values")
    if not np.equal(numeric_fold, np.floor(numeric_fold)).all():
        raise DataContractError("split fold assignments must be integers")
    split["_assigned_fold"] = numeric_fold.astype(np.int64)
    dev_prompts = set(dev["prompt_id"].astype(str))
    selected = split.loc[split["prompt_id"].isin(dev_prompts)].copy()
    if selected["id"].duplicated().any():
        raise DataContractError("frozen split assignments duplicate a Dev row ID")
    if set(selected["id"]) != set(dev["id"].astype(str)):
        raise DataContractError("Dev IDs do not exactly match their frozen split assignment rows")
    if selected.groupby("prompt_id")["_assigned_fold"].nunique().ne(1).any():
        raise DataContractError("a Dev prompt has multiple frozen folds")
    if set(selected["_assigned_fold"]) != set(range(5)):
        raise DataContractError("Dev split assignments do not cover folds 0..4")
    left = dev[["id", "prompt_id", "r06_dev_fold"]].copy()
    left["id"] = left["id"].astype(str)
    left["prompt_id"] = left["prompt_id"].astype(str)
    left["r06_dev_fold"] = left["r06_dev_fold"].astype(int)
    joined = left.merge(
        selected[["id", "prompt_id", "_assigned_fold"]],
        on="id", how="left", validate="one_to_one", suffixes=("_dev", "_split"),
        indicator=True,
    )
    if len(joined) != len(dev) or not joined["_merge"].eq("both").all():
        raise DataContractError("Dev-to-split join is incomplete")
    if (
        not joined["prompt_id_dev"].equals(joined["prompt_id_split"])
        or not joined["r06_dev_fold"].equals(joined["_assigned_fold"])
    ):
        raise DataContractError("Dev prompt/fold fields differ from the frozen split assignment row")


def load_r06a_inputs(root: Path | None = None) -> tuple[Any, Any, dict[str, str]]:
    """Read only the approved projection, P1/P2 admission inputs, and split file."""
    import pandas as pd
    import pyarrow.parquet as pq

    root = root or _resolve_project_root()
    dev_path, p1_path, p2_path, admission_path, split_path = [
        _resolve_input(name, root) for name in UPLOAD_DATA_PATHS
    ]
    if _sha256_file(dev_path) != EXPECTED_DEV_PROJECTION_SHA256:
        raise DataContractError("frozen Dev-50 projection SHA-256 differs")
    if _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise DataContractError("frozen split assignment SHA-256 differs")
    metadata = pq.read_metadata(dev_path).metadata or {}
    if metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Dev projection is not bound to the frozen split digest")
    dev = pq.read_table(
        dev_path, columns=["id", "prompt_id", "text", "model", "r06_dev_fold"]
    ).to_pandas()
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev["text"] = dev["text"].astype(str)
    dev["model"] = dev["model"].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype(int)
    _validate_dev_rows(dev)
    split_assignments = pd.read_csv(
        split_path,
        usecols=["id", "prompt_id", "partition", "r06_dev_fold"],
        dtype={"id": str, "prompt_id": str, "partition": str, "r06_dev_fold": str},
        keep_default_na=False,
    )
    split_assignments = split_assignments.loc[
        split_assignments["partition"].eq("dev_50")
    ].reset_index(drop=True)
    if len(split_assignments) != 900:
        raise DataContractError("frozen split partition dev_50 must contain exactly 900 rows")
    validate_dev_split_join(dev, split_assignments)
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    if (
        admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 admission does not authorize this local-research run")
    records = admission.get("artifacts")
    if not isinstance(records, list) or len(records) != 2:
        raise DataContractError("admission manifest must identify P1 and P2 exactly")
    digests = {
        "dev_projection": _sha256_file(dev_path),
        "split_assignments": _sha256_file(split_path),
        "admission_manifest": _sha256_file(admission_path),
    }
    externals = []
    for source, path, relative, expected_count in (
        ("P1", p1_path, UPLOAD_DATA_PATHS[1], 2466),
        ("P2", p2_path, UPLOAD_DATA_PATHS[2], 767),
    ):
        matches = [item for item in records if isinstance(item, dict) and item.get("name") == source]
        if len(matches) != 1:
            raise DataContractError(f"admission manifest lacks unique {source} identity")
        record = matches[0]
        digest = _sha256_file(path)
        if record.get("path") != relative or int(record.get("admitted_rows", -1)) != expected_count:
            raise DataContractError(f"admission manifest {source} path or row count differs")
        if digest != record.get("sha256"):
            raise DataContractError(f"admitted {source} source SHA-256 differs")
        frame = pq.read_table(
            path, columns=["id", "text", "model", "r03_linked_component_match"]
        ).to_pandas()
        frame = frame.loc[~frame["r03_linked_component_match"].fillna(False).astype(bool)].copy()
        if len(frame) != expected_count:
            raise DataContractError(f"{source} row count changed after linked-component exclusion")
        frame["id"] = frame["id"].astype(str)
        frame["text"] = frame["text"].astype(str)
        frame["model"] = frame["model"].astype(str)
        frame["prompt_id"] = ""
        frame["r06_dev_fold"] = -1
        frame["source"] = source
        externals.append(frame[["id", "prompt_id", "text", "model", "r06_dev_fold", "source"]])
        digests[f"{source.lower()}_parquet"] = digest
    external = pd.concat(externals, ignore_index=True)
    if len(external) != 3233 or external["id"].duplicated().any():
        raise DataContractError("P1/P2 must supply 3,233 unique admitted rows")
    if set(external["id"]) & set(dev["id"]):
        raise DataContractError("external IDs overlap Dev-50 IDs")
    if set(external["model"].astype(str)).difference(CANONICAL_LABELS):
        raise DataContractError("external pool contains non-canonical labels")
    if external["text"].duplicated().any():
        raise DataContractError("admitted external pool contains duplicate text")
    for fold in range(5):
        test_text = set(dev.loc[dev["r06_dev_fold"] == fold, "text"])
        train_text = set(dev.loc[dev["r06_dev_fold"] != fold, "text"])
        if train_text & test_text or set(external["text"]) & test_text:
            raise DataContractError(f"duplicate text crosses outer boundary for fold {fold}")
    dev["source"] = "DEV50"
    return dev.reset_index(drop=True), external.reset_index(drop=True), digests


def _array_lookup(frame: Any, feature_columns: Sequence[str]) -> dict[str, np.ndarray]:
    return {
        str(row["id"]): np.asarray([row[column] for column in feature_columns], dtype=np.float64)
        for _, row in frame.iterrows()
    }


def _dense_for_ids(ids: Sequence[str], lookup: Mapping[str, np.ndarray]) -> np.ndarray:
    try:
        return np.vstack([lookup[str(identifier)] for identifier in ids]).astype(np.float64, copy=False)
    except KeyError as exc:
        raise DataContractError(f"feature cache is missing row ID {exc.args[0]}") from exc


def _fit_partition(
    rows: Any,
    dense_lookup: Mapping[str, np.ndarray],
    *,
    mode: str,
    seed: int,
) -> dict[str, LearnerState]:
    dense = _dense_for_ids(rows["id"].astype(str).tolist(), dense_lookup)
    weights = compute_d2_weights(
        rows["model"].astype(str).tolist(),
        rows["source"].astype(str).eq("DEV50").tolist(),
    )
    if mode == "e8a":
        return fit_e8a_learners(
            rows["text"].astype(str).tolist(), dense, rows["model"].astype(str).tolist(),
            weights, seed=seed,
        )
    if mode in {"paired", "single"}:
        return fit_dense_learners(
            dense, rows["model"].astype(str).tolist(), weights, seed=seed,
        )
    raise DataContractError(f"unknown E8 cross-fit mode {mode}")


def _score_partition(
    states: Mapping[str, LearnerState],
    rows: Any,
    dense_lookup: Mapping[str, np.ndarray],
    *,
    mode: str,
) -> dict[str, np.ndarray]:
    dense = _dense_for_ids(rows["id"].astype(str).tolist(), dense_lookup)
    texts = rows["text"].astype(str).tolist() if mode == "e8a" else None
    return {
        name: learner_raw_scores(state, texts, dense)
        for name, state in states.items()
    }


def fit_outer_fold(
    dev: Any,
    external: Any,
    dense_lookup: Mapping[str, np.ndarray],
    *,
    fold: int,
    mode: str,
    feature_names: Sequence[str],
    input_digests: Mapping[str, str],
    attempt_id: str,
) -> dict[str, Any]:
    """Four-fold inner calibration, outer refit, JSON replay, and immutable output."""
    import pandas as pd

    started = time.perf_counter()
    fold = int(fold)
    if fold not in range(5):
        raise DataContractError("outer fold must be 0..4")
    if mode not in {"e8a", "paired", "single"}:
        raise DataContractError("unknown E8 outer-fold mode")
    outer_train = dev.loc[dev["r06_dev_fold"] != fold].reset_index(drop=True)
    outer_test = dev.loc[dev["r06_dev_fold"] == fold].reset_index(drop=True)
    if len(outer_train) != 720 or len(outer_test) != 180:
        raise DataContractError("E8 outer fold must contain 720 fit and 180 test rows")
    names = ("lr", "svc", "hgb") if mode == "e8a" else ("lr", "hgb")
    inner_score = {name: np.full((len(outer_train), len(CANONICAL_LABELS)), np.nan) for name in names}
    provenance = []
    outer_prompts = outer_train["prompt_id"].astype(str).tolist()
    inner_folds = sorted(set(outer_train["r06_dev_fold"].astype(int).tolist()))
    if len(inner_folds) != 4 or fold in inner_folds:
        raise DataContractError("inner calibration must use the four other frozen prompt blocks")
    for inner in inner_folds:
        fit_official = dev.loc[(dev["r06_dev_fold"] != fold) & (dev["r06_dev_fold"] != inner)].copy()
        score_official = dev.loc[dev["r06_dev_fold"] == inner].copy()
        fit_rows = pd.concat([fit_official, external], ignore_index=True)
        states = _fit_partition(
            fit_rows, dense_lookup, mode=mode, seed=GLOBAL_SEED + fold,
        )
        scores = _score_partition(states, score_official, dense_lookup, mode=mode)
        score_indices = score_official.index.to_numpy(dtype=np.int64)
        # The reset-index outer-train order equals the original order after filtering.
        positions = outer_train.index[outer_train["r06_dev_fold"].to_numpy() == inner].to_numpy()
        if len(positions) != len(score_indices):
            raise DataContractError("inner prompt score rows lost their frozen row mapping")
        for name in names:
            inner_score[name][positions] = scores[name]
        fit_prompt_ids = sorted(fit_official["prompt_id"].astype(str).unique().tolist())
        for prompt in sorted(score_official["prompt_id"].astype(str).unique()):
            provenance.append({
                "predicted_prompt": prompt,
                "fit_prompt_ids": fit_prompt_ids,
                "inner_fold": int(inner),
            })
    expected_prompts = sorted(outer_train["prompt_id"].astype(str).unique().tolist())
    block_to_prompts = {
        int(inner): sorted(group["prompt_id"].astype(str).unique().tolist())
        for inner, group in outer_train.groupby("r06_dev_fold", sort=True)
    }
    validate_calibrator_provenance(
        provenance,
        expected_prompts,
        block_to_prompts=block_to_prompts,
    )
    if any(not np.isfinite(values).all() for values in inner_score.values()):
        raise DataContractError("inner OOF scores do not cover the complete outer-train partition")
    temperatures = {
        name: fit_temperature(inner_score[name], outer_train["model"].astype(str).tolist())
        for name in names
    }
    train_rows = pd.concat([outer_train, external], ignore_index=True)
    final_states = _fit_partition(
        train_rows, dense_lookup, mode=mode, seed=GLOBAL_SEED + fold,
    )
    test_scores = _score_partition(final_states, outer_test, dense_lookup, mode=mode)
    probabilities = {
        name: temperature_probabilities(test_scores[name], temperatures[name]["temperature"])
        for name in names
    }
    ensemble = np.mean(np.stack([probabilities[name] for name in names], axis=0), axis=0)
    if not np.isfinite(ensemble).all() or not np.allclose(ensemble.sum(axis=1), 1.0, atol=1e-12):
        raise DataContractError("fixed E8 arithmetic probability mean is not normalized")
    oof = make_oof_frame(outer_test, ensemble)
    experiment_id = {
        "e8a": "E8a_B04_lexical_stylometry_fertility",
        "paired": "E8b_qwen3_cross_scale_fingerprint",
        "single": "E8b_qwen3_1p7b_single_scale_control",
    }[mode]
    schema_digest = _sha256_bytes(_canonical_json({
        "experiment_id": experiment_id,
        "feature_names": list(feature_names),
        "labels": list(CANONICAL_LABELS),
        "mode": mode,
        "feature_config": FEATURE_CONFIG if mode == "e8a" else None,
    }))
    learner_states = {}
    replay_checks = {}
    for name, state in final_states.items():
        check = assert_json_replay(
            state,
            texts=outer_test["text"].astype(str).tolist() if mode == "e8a" else None,
            dense_features=_dense_for_ids(outer_test["id"].astype(str).tolist(), dense_lookup),
            temperature=temperatures[name]["temperature"],
            schema_digest=schema_digest,
            feature_names=feature_names,
        )
        learner_states[name] = check["numeric_state"]
        replay_checks[name] = {
            "max_abs_probability_delta": check["max_abs_probability_delta"],
            "identical_argmax": check["identical_argmax"],
        }
    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except ImportError:
        sklearn_version = "UNAVAILABLE"
    state_payload = {
        "format": "ntl_r06a_wave2_e8_outer_state_v1",
        "experiment_id": experiment_id,
        "outer_fold": fold,
        "seed": GLOBAL_SEED + fold,
        "feature_schema_digest": schema_digest,
        "sklearn_version": sklearn_version,
        "fit_id_sha256": _sha256_bytes(_canonical_json(sorted(train_rows["id"].astype(str).tolist()))),
        "fit_prompt_sha256": _sha256_bytes(_canonical_json(expected_prompts)),
        "predict_id_sha256": _sha256_bytes(_canonical_json(sorted(outer_test["id"].astype(str).tolist()))),
        "model_type": (
            "sklearn word+char TF-IDF LR/LinearSVC plus dense HistGradientBoosting"
            if mode == "e8a" else
            "sklearn dense-only LR plus HistGradientBoosting"
        ),
        "neural_feature_source_dtype": "bfloat16" if mode != "e8a" else "not_applicable",
        "feature_names": list(feature_names),
        "temperatures": temperatures,
        "calibrator_provenance": provenance,
        "learners": learner_states,
    }
    _assert_finite_json(state_payload)
    report = {
        "format": "ntl_r06a_wave2_e8_fold_report_v1",
        "experiment_id": experiment_id,
        "outer_fold": fold,
        "attempt_id": str(attempt_id),
        "seed": GLOBAL_SEED + fold,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "fit_official_rows": len(outer_train),
        "fit_external_rows": len(external),
        "test_rows": len(outer_test),
        "input_digests": dict(input_digests),
        "fit_id_sha256": _sha256_bytes(_canonical_json(sorted(train_rows["id"].astype(str).tolist()))),
        "fit_prompt_sha256": _sha256_bytes(_canonical_json(expected_prompts)),
        "predict_id_sha256": _sha256_bytes(_canonical_json(sorted(outer_test["id"].astype(str).tolist()))),
        "model_type": state_payload["model_type"],
        "neural_feature_source_dtype": state_payload["neural_feature_source_dtype"],
        "feature_schema_digest": schema_digest,
        "calibrator_provenance_rows": len(provenance),
        "json_replay_checks": replay_checks,
        "classifier_names": list(names),
        "pipeline_wall_seconds_before_serialization": time.perf_counter() - started,
        "quality_metrics_released": False,
    }
    files = {
        "fold_oof.parquet": serialize_oof_parquet(oof, experiment_id=experiment_id),
        "fold_report.json": (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        "numeric_state.json": (json.dumps(state_payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
    }
    config_digest = _sha256_bytes(_canonical_json({
        "experiment_id": experiment_id,
        "feature_schema_digest": schema_digest,
        "input_digests": dict(input_digests),
        "split_sha256": EXPECTED_SPLIT_SHA256,
    }))
    artifact_dir = (
        Path("/vol/runs/NTL-R06A/W2")
        / config_digest
        / experiment_id
        / str(attempt_id)
        / f"outer_{fold}"
    )
    manifest = write_immutable_artifacts(
        artifact_dir,
        files,
        metadata={
            "experiment_id": experiment_id,
            "outer_fold": fold,
            "attempt_id": str(attempt_id),
            "config_digest": config_digest,
            "feature_schema_digest": schema_digest,
            "label_order": list(CANONICAL_LABELS),
            "input_digests": dict(input_digests),
            "code_sha256": _sha256_file(Path(__file__)),
        },
    )
    return {
        "status": "FOLD_COMMITTED",
        "experiment_id": experiment_id,
        "outer_fold": fold,
        "attempt_id": str(attempt_id),
        "config_digest": config_digest,
        "artifact_manifest_sha256": _sha256_file(artifact_dir / "artifact_manifest.json"),
        "artifact_file_count": len(manifest["files"]),
        "artifact_path": str(artifact_dir),
    }


def aggregate_verified_oof(
    fold_directories: Sequence[Path],
    *,
    experiment_id: str,
    output_path: Path,
):
    """Aggregate exactly five verified, non-overlapping outer shards."""
    import pandas as pd
    import pyarrow.parquet as pq

    if len(fold_directories) != 5:
        raise DataContractError("OOF aggregation requires all five sealed outer folds")
    frames = []
    observed_folds = set()
    for directory in fold_directories:
        manifest = verify_immutable_artifacts(
            directory,
            required_files=("fold_oof.parquet",),
        )
        fold = int(manifest.get("outer_fold", -1))
        if fold in observed_folds or fold not in range(5):
            raise DataContractError("fold artifact coverage contains a duplicate or invalid fold")
        observed_folds.add(fold)
        fold_path = directory / "fold_oof.parquet"
        frame = pq.read_table(fold_path).to_pandas()
        check_oof_frame(frame, expected_rows=180)
        if set(frame["r06_dev_fold"].astype(int)) != {fold}:
            raise DataContractError("fold OOF identity does not match its artifact manifest")
        frames.append(frame)
    if observed_folds != set(range(5)):
        raise DataContractError("OOF aggregation is missing an outer fold")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("id", kind="mergesort").reset_index(drop=True)
    check_oof_frame(combined, expected_rows=900)
    payload = serialize_oof_parquet(combined, experiment_id=experiment_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return combined


def _all_input_rows(dev: Any, external: Any):
    import pandas as pd

    return pd.concat([dev, external], ignore_index=True)


def _tokenizer_manifest_digest() -> str:
    path = Path("/vol/models/r06a_wave2_e8_tokenizer_manifest.json")
    if not path.is_file():
        raise DataContractError("E8a tokenizer manifest is missing from the Volume")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise DataContractError("E8a tokenizer manifest is unreadable from the Volume") from exc
    manifest = _decode_json_object_bytes(payload, context="E8a tokenizer manifest")
    for key, value in _scope_metadata().items():
        if manifest.get(key) != value:
            raise DataContractError(f"E8 tokenizer manifest scope mismatch: {key}")
    return _sha256_file(path)


def _load_e8a_tokenizers() -> tuple[dict[str, Any], dict[str, str]]:
    from transformers import AutoTokenizer

    tokenizers: dict[str, Any] = {}
    revisions: dict[str, str] = {}
    for name in ("modernbert_large", "bge_m3"):
        result = ensure_tokenizer_snapshot(name)
        tokenizers[name] = AutoTokenizer.from_pretrained(
            str(result["local_path"]),
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        revisions[name] = str(result["resolved_commit_sha"])
    for name, spec in (("qwen3_8b_base", QWEN_8B),):
        entry = _find_verified_snapshot(spec["repo_id"])
        if entry is None:
            raise DataContractError("E6's verified Qwen3-8B snapshot is required for tokenizer fertility")
        tokenizers[name] = AutoTokenizer.from_pretrained(
            str(entry["local_path"]),
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        revisions[name] = str(entry["resolved_commit_sha"])
    ordered = {name: tokenizers[name] for name in TOKENIZER_ORDER}
    return ordered, revisions


def _feature_config_digest(
    experiment_id: str,
    input_digests: Mapping[str, str],
    revisions: Mapping[str, str],
) -> str:
    return _sha256_bytes(_canonical_json({
        "experiment_id": experiment_id,
        "input_digests": dict(input_digests),
        "revisions": dict(revisions),
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "feature_config": FEATURE_CONFIG,
        "feature_names": list(E8A_DENSE_FEATURE_NAMES),
        "training_scope": TRAINING_SCOPE,
    }))


def _verified_cache_frame(directory: Path, filename: str, *, expected_digest: str):
    import pandas as pd

    manifest = verify_immutable_artifacts(
        directory,
        required_files=(filename,),
        required_inventory_label="feature cache",
    )
    if manifest.get("feature_config_digest") != expected_digest:
        raise DataContractError("immutable feature cache belongs to a different configuration")
    target = directory / filename
    if not target.is_file():
        raise DataContractError(f"feature cache lacks {filename}")
    try:
        return pd.read_parquet(target)
    except Exception as exc:
        raise DataContractError(f"feature cache is unreadable: {filename}") from exc


def _build_e8a_feature_cache_remote(
    *,
    reuse_cached_a10_features: bool = False,
) -> dict[str, Any]:
    import pandas as pd

    started = time.perf_counter()
    dev, external, input_digests = load_r06a_inputs()
    tokenizers, revisions = _load_e8a_tokenizers()
    rows = _all_input_rows(dev, external)
    cache_digest = _feature_config_digest("E8a_B04_lexical_stylometry_fertility", input_digests, revisions)
    directory = Path("/vol/runs/NTL-R06A/W2/shared/E8a_dense") / cache_digest
    file_name = "dense_features.parquet"
    if directory.exists():
        cached = _verified_cache_frame(directory, file_name, expected_digest=cache_digest)
        if not {"id", "text_sha256"}.issubset(cached.columns):
            raise DataContractError("reused E8a cache lacks ID or text hash columns")
        expected_rows = rows[["id", "text"]].copy()
        expected_rows["id"] = expected_rows["id"].astype(str)
        expected_rows["text_sha256"] = expected_rows["text"].map(
            lambda value: _sha256_bytes(str(value).encode("utf-8"))
        )
        if (
            len(cached) != 4133
            or cached["id"].astype(str).duplicated().any()
            or set(cached["id"].astype(str)) != set(expected_rows["id"])
        ):
            raise DataContractError("reused E8a cache has different ID coverage")
        cached_text_hashes = cached.assign(id=cached["id"].astype(str)).set_index("id")["text_sha256"]
        expected_text_hashes = expected_rows.set_index("id")["text_sha256"]
        if (
            cached_text_hashes.sort_index().astype(str).tolist()
            != expected_text_hashes.sort_index().astype(str).tolist()
        ):
            raise DataContractError("reused E8a cache text hashes differ from approved inputs")
        return {
            "status": "VERIFIED_CACHE_REUSED",
            "feature_config_digest": cache_digest,
            "rows": len(cached),
            "cpu_wall_seconds": time.perf_counter() - started,
            "revisions": revisions,
        }
    if reuse_cached_a10_features:
        raise DataContractError("reuse mode requires the verified E8a dense feature cache")
    dense = compute_e8a_dense_features(rows["text"].astype(str).tolist(), tokenizers)
    feature_frame = pd.DataFrame(dense, columns=list(E8A_DENSE_FEATURE_NAMES))
    feature_frame.insert(0, "text_sha256", rows["text"].map(lambda value: _sha256_bytes(str(value).encode("utf-8"))))
    feature_frame.insert(0, "id", rows["id"].astype(str).to_numpy())
    if feature_frame["id"].duplicated().any() or len(feature_frame) != 4133:
        raise DataContractError("E8a feature cache must cover 4,133 unique approved rows")
    parquet_buffer = io.BytesIO()
    feature_frame.to_parquet(parquet_buffer, index=False, compression="zstd")
    report = {
        "feature_config_digest": cache_digest,
        "input_digests": input_digests,
        "tokenizer_revisions": revisions,
        "tokenizer_manifest_sha256": _tokenizer_manifest_digest(),
        "feature_names": list(E8A_DENSE_FEATURE_NAMES),
        "rows": len(feature_frame),
    }
    write_immutable_artifacts(
        directory,
        {
            file_name: parquet_buffer.getvalue(),
            "feature_report.json": (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        },
        metadata={
            "experiment_id": "E8a_B04_lexical_stylometry_fertility",
            "feature_config_digest": cache_digest,
            "feature_names": list(E8A_DENSE_FEATURE_NAMES),
            "input_digests": input_digests,
            "tokenizer_revisions": revisions,
        },
    )
    return {
        "status": "FEATURES_COMMITTED",
        "feature_config_digest": cache_digest,
        "rows": len(feature_frame),
        "cpu_wall_seconds": time.perf_counter() - started,
        "revisions": revisions,
    }


def _qwen_tokenizer(revision_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        revision_path,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )


def _alignment_cache_path(volume_root: Path | str = Path("/vol")) -> Path:
    return Path(volume_root) / "runs/NTL-R06A/W2/shared/E8b_alignment"


def _audit_e8b_alignment_remote(
    *,
    reuse_cached_a10_features: bool = False,
    volume_root: Path | str = Path("/vol"),
) -> dict[str, Any]:
    import pandas as pd

    started = time.perf_counter()
    dev, external, input_digests = load_r06a_inputs()
    rows = _all_input_rows(dev, external)
    path8 = _find_verified_snapshot(QWEN_8B["repo_id"])
    path17 = _find_verified_snapshot(QWEN_17B["repo_id"])
    if path8 is None or path17 is None:
        raise DataContractError("verified Qwen3 8B and 1.7B snapshots are required before alignment")
    tokenizer8, tokenizer17 = _qwen_tokenizer(path8["local_path"]), _qwen_tokenizer(path17["local_path"])
    audit = verify_tokenizer_alignment(
        tokenizer8, tokenizer17, rows["text"].astype(str).tolist(),
    )
    frame = pd.DataFrame({
        "id": rows["id"].astype(str).to_numpy(),
        "text_sha256": rows["text"].map(lambda value: _sha256_bytes(str(value).encode("utf-8"))),
        "token_sha256": audit["token_hashes"],
        "token_count": rows["text"].map(lambda value: len(_token_ids(tokenizer8, str(value)))).astype(np.int64),
    })
    if len(frame) != 4133 or frame["id"].duplicated().any():
        raise DataContractError("E8b tokenizer alignment must cover 4,133 unique rows")
    report = {
        "status": "ALIGNED",
        "rows": len(frame),
        "normalizer_sha256": audit["normalizer_sha256"],
        "vocab_id_map_sha256": audit["vocab_id_map_sha256"],
        "model_revisions": {
            "qwen3_8b": path8["resolved_commit_sha"],
            "qwen3_1p7b": path17["resolved_commit_sha"],
        },
        "input_digests": input_digests,
        "window_policy": {"max_positions": WINDOW_POSITIONS, "stride": WINDOW_STRIDE},
    }
    output = io.BytesIO()
    frame.to_parquet(output, index=False, compression="zstd")
    directory = _alignment_cache_path(volume_root)
    if reuse_cached_a10_features and not directory.exists():
        raise DataContractError("reuse mode requires the verified E8b tokenizer alignment cache")
    if directory.exists():
        cached = _verified_cache_frame(directory, "alignment.parquet", expected_digest=_sha256_bytes(_canonical_json(report)))
        expected = frame.sort_values("id").reset_index(drop=True)
        observed = cached.sort_values("id").reset_index(drop=True)
        if not observed.equals(expected):
            raise DataContractError("reused tokenizer alignment differs from the audited inputs")
        return {
            **report,
            "status": "VERIFIED_CACHE_REUSED",
            "feature_config_digest": _sha256_bytes(_canonical_json(report)),
            "cpu_wall_seconds": time.perf_counter() - started,
        }
    digest = _sha256_bytes(_canonical_json(report))
    write_immutable_artifacts(
        directory,
        {
            "alignment.parquet": output.getvalue(),
            "alignment_report.json": (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        },
        metadata={
            "experiment_id": "E8b_tokenizer_alignment",
            "feature_config_digest": digest,
            "input_digests": input_digests,
            "model_revisions": report["model_revisions"],
            "tokenizer_normalizer_sha256": report["normalizer_sha256"],
            "tokenizer_vocab_id_map_sha256": report["vocab_id_map_sha256"],
        },
    )
    return {**report, "feature_config_digest": digest, "cpu_wall_seconds": time.perf_counter() - started}


def _verified_e8_model(repo_id: str) -> dict[str, Any]:
    entry = _find_verified_snapshot(repo_id)
    if entry is None:
        raise DataContractError(f"verified Volume model manifest is missing for {repo_id}")
    return entry


def _score_content_tokens(
    model: Any,
    content_ids: Sequence[int],
    *,
    eos_token_id: int,
    pad_token_id: int | None,
) -> dict[str, list[float]]:
    """Teacher-force every raw content token once, using overlapping 320 windows."""
    import torch

    content_ids = [int(value) for value in content_ids]
    if not content_ids:
        return {"n": [], "h": [], "r": []}
    if eos_token_id is None:
        raise DataContractError("Qwen tokenizer must provide the registered left EOS context")
    base = getattr(model, "model", None)
    output_head = model.get_output_embeddings()
    if base is None or output_head is None:
        raise DataContractError("Qwen causal LM lacks its expected base model or vocabulary head")
    sequence = [int(eos_token_id), *content_ids]
    windows = plan_teacher_forced_windows(len(content_ids))
    device = next(model.parameters()).device
    pad = int(pad_token_id if pad_token_id is not None else eos_token_id)
    output = {
        name: np.full(len(content_ids), np.nan, dtype=np.float64)
        for name in NHR_NAMES
    }
    for start in range(0, len(windows), 2):
        chunk = windows[start:start + 2]
        max_len = max(item.input_end - item.input_start for item in chunk)
        ids_batch = torch.full((len(chunk), max_len), pad, dtype=torch.long, device=device)
        mask_batch = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for batch_index, window in enumerate(chunk):
            tokens = sequence[window.input_start:window.input_end]
            ids_batch[batch_index, :len(tokens)] = torch.as_tensor(tokens, dtype=torch.long, device=device)
            mask_batch[batch_index, :len(tokens)] = 1
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = base(
                input_ids=ids_batch,
                attention_mask=mask_batch,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
        for batch_index, window in enumerate(chunk):
            positions = torch.as_tensor(window.logit_positions, dtype=torch.long, device=device)
            h = hidden[batch_index].index_select(0, positions)
            targets = torch.as_tensor(
                [content_ids[index] for index in window.target_indices],
                dtype=torch.long,
                device=device,
            )
            n, entropy, rank = score_target_logits_tiled(
                h,
                targets,
                output_head.weight,
                output_head.bias,
                positions_per_tile=VOCAB_TILE_POSITIONS,
                vocab_tile_size=VOCAB_TILE_SIZE,
            )
            for local, target_index in enumerate(window.target_indices):
                output["n"][target_index] = n[local]
                output["h"][target_index] = entropy[local]
                output["r"][target_index] = rank[local]
        del hidden, ids_batch, mask_batch
    if any(not np.isfinite(values).all() for values in output.values()):
        raise DataContractError("teacher-forced windows failed to score every content token")
    return {key: value.tolist() for key, value in output.items()}


def _a10_runtime():
    import torch
    if not torch.cuda.is_available():
        raise DataContractError("E8b requires an A10 CUDA container")
    device_name = torch.cuda.get_device_name(0)
    if "a10" not in device_name.casefold():
        raise DataContractError(f"E8b requires A10; container reports {device_name}")
    torch.cuda.empty_cache()
    return torch, torch.device("cuda"), device_name


def _load_qwen_bf16(repo_id: str, local_path: str):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        local_path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    if any(parameter.dtype != torch.bfloat16 for parameter in model.parameters()):
        raise DataContractError(f"{repo_id} did not load all base parameters in bf16")
    model.eval().to("cuda")
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model


def _score_cache_config_digest(
    model_key: str,
    model_revision: str,
    alignment_manifest_sha256: str,
) -> str:
    return _sha256_bytes(_canonical_json({
        "format": "ntl_r06a_wave2_e8_token_score_cache_v1",
        "model_key": model_key,
        "model_revision": model_revision,
        "alignment_artifact_manifest_sha256": alignment_manifest_sha256,
        "window_policy": {"max_positions": WINDOW_POSITIONS, "stride": WINDOW_STRIDE},
    }))


def _score_cache_directory(
    model_key: str,
    cache_digest: str,
    *,
    volume_root: Path | str = Path("/vol"),
) -> Path:
    return Path(volume_root) / "runs/NTL-R06A/W2/shared/E8b_token_scores" / model_key / cache_digest


def _cross_scale_preflight_remote(model_key: str) -> dict[str, Any]:
    """Load once and time 64 length-stratified rows before the full A10 pass."""
    import pandas as pd

    started = time.perf_counter()
    if model_key not in {"qwen3_8b_base", "qwen3_1p7b_base"}:
        raise DataContractError("unregistered E8b model key")
    torch, device, device_name = _a10_runtime()
    spec = QWEN_8B if model_key == "qwen3_8b_base" else QWEN_17B
    entry = _verified_e8_model(spec["repo_id"])
    model_path = entry["local_path"]
    tokenizer = _qwen_tokenizer(model_path)
    dev, external, _ = load_r06a_inputs()
    rows = _all_input_rows(dev, external)
    lengths = np.asarray([len(_token_ids(tokenizer, text)) for text in rows["text"].astype(str)], dtype=np.int64)
    ordered = np.argsort(lengths, kind="mergesort")
    sample_positions = np.unique(np.linspace(0, len(ordered) - 1, 64, dtype=np.int64))
    sample_indices = ordered[sample_positions]
    model_load_start = time.perf_counter()
    model = _load_qwen_bf16(spec["repo_id"], model_path)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - model_load_start
    torch.cuda.reset_peak_memory_stats(device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    sample_window_count = 0
    sample_score_start = time.perf_counter()
    for index in sample_indices:
        ids = _token_ids(tokenizer, str(rows.iloc[int(index)]["text"]))
        sample_window_count += len(plan_teacher_forced_windows(len(ids)))
        _score_content_tokens(model, ids, eos_token_id=eos, pad_token_id=pad)
    torch.cuda.synchronize()
    sample_seconds = time.perf_counter() - sample_score_start
    total_windows = sum(len(plan_teacher_forced_windows(int(length))) for length in lengths)
    per_window = sample_seconds / max(sample_window_count, 1)
    projected_full_seconds = model_load_seconds + total_windows * per_window
    projected_full_seconds += GPU_COMMIT_FLUSH_RESERVE_SECONDS
    probe_wall = time.perf_counter() - started
    if probe_wall > A10_PREFLIGHT_MAX_SECONDS:
        raise TimingBudgetExceeded(
            f"{model_key} A10 preflight/load exceeded {A10_PREFLIGHT_MAX_SECONDS:.0f}s"
        )
    projected_total_with_probe = probe_wall + projected_full_seconds
    peak = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
    del model
    torch.cuda.empty_cache()
    if peak > MAX_RESERVED_GIB:
        raise TimingBudgetExceeded(f"{model_key} reserved {peak:.2f} GiB > {MAX_RESERVED_GIB:.1f} GiB")
    return {
        "model_key": model_key,
        "device": device_name,
        "model_revision": entry["resolved_commit_sha"],
        "rows_sampled": len(sample_indices),
        "sample_windows": sample_window_count,
        "all_windows": total_windows,
        "model_load_seconds": model_load_seconds,
        "sample_score_seconds": sample_seconds,
        "gpu_invocation_wall_seconds": probe_wall,
        "projected_full_pass_seconds": projected_full_seconds,
        "probe_plus_full_projection_seconds": projected_total_with_probe,
        "peak_reserved_gib": peak,
        "a10_rate_usd_per_hour": A10_USD_PER_HOUR,
        **_scope_metadata(),
    }


def enforce_a10_worker_budget(
    elapsed_seconds: float,
    remaining_a10_seconds: float,
    *,
    commit_reserve_seconds: float = 0.0,
) -> float:
    """Fail closed against both the total E8 A10 cap and this worker's allotment."""
    elapsed = float(elapsed_seconds)
    remaining = float(remaining_a10_seconds)
    reserve = float(commit_reserve_seconds)
    if not all(math.isfinite(value) and value >= 0 for value in (elapsed, remaining, reserve)):
        raise DataContractError("A10 worker timing budget values must be finite and non-negative")
    if remaining <= 0 or elapsed + reserve > remaining:
        raise TimingBudgetExceeded(
            f"A10 worker needs {elapsed + reserve:.1f}s but only {remaining:.1f}s remain"
        )
    if elapsed + reserve > A10_SECONDS_CAP:
        raise TimingBudgetExceeded(
            f"A10 worker would exceed the total {A10_SECONDS_CAP}s E8 cap"
        )
    return remaining


def _extract_cross_scale_remote(
    model_key: str,
    *,
    reuse_cache: bool = True,
    remaining_a10_seconds: float,
) -> dict[str, Any]:
    import pandas as pd

    enforce_a10_worker_budget(0.0, remaining_a10_seconds)
    worker_budget = float(remaining_a10_seconds)
    started = time.perf_counter()
    torch, device, device_name = _a10_runtime()
    if model_key == "qwen3_8b_base":
        spec = QWEN_8B
    elif model_key == "qwen3_1p7b_base":
        spec = QWEN_17B
    else:
        raise DataContractError("unregistered E8b model key")
    entry = _verified_e8_model(spec["repo_id"])
    alignment_dir = _alignment_cache_path()
    alignment_manifest = verify_immutable_artifacts(
        alignment_dir,
        required_files=("alignment.parquet",),
    )
    alignment_manifest_sha256 = _sha256_file(alignment_dir / "artifact_manifest.json")
    alignment_path = alignment_dir / "alignment.parquet"
    alignment = pd.read_parquet(alignment_path).set_index("id")
    if len(alignment) != 4133:
        raise DataContractError("E8b alignment cache must cover all 4,133 approved IDs")
    score_cache_digest = _score_cache_config_digest(
        model_key, entry["resolved_commit_sha"], alignment_manifest_sha256,
    )
    output_dir = _score_cache_directory(model_key, score_cache_digest)
    if output_dir.exists():
        if not reuse_cache:
            raise DataContractError("E8b token score cache is immutable and already exists")
        cached = _verified_cache_frame(
            output_dir,
            "token_scores.parquet",
            expected_digest=score_cache_digest,
        )
        if set(cached["id"].astype(str)) != set(alignment.index.astype(str)):
            raise DataContractError("reused E8b output does not cover alignment IDs")
        cached["id"] = cached["id"].astype(str)
        cached = cached.set_index("id")
        for identifier, expected in alignment.iterrows():
            actual = cached.loc[str(identifier)]
            if (
                str(actual["text_sha256"]) != str(expected["text_sha256"])
                or str(actual["token_sha256"]) != str(expected["token_sha256"])
                or int(actual["token_count"]) != int(expected["token_count"])
            ):
                raise DataContractError(f"reused E8b token scores do not match alignment for {identifier}")
        wall = time.perf_counter() - started
        enforce_a10_worker_budget(wall, worker_budget)
        return {
            "status": "VERIFIED_CACHE_REUSED",
            "model_key": model_key,
            "rows": len(cached),
            "cpu_wall_seconds": 0.0,
            "gpu_invocation_wall_seconds": time.perf_counter() - started,
            "model_revision": entry["resolved_commit_sha"],
            "score_cache_digest": score_cache_digest,
        }
    dev, external, input_digests = load_r06a_inputs()
    rows = _all_input_rows(dev, external)
    if set(rows["id"].astype(str)) != set(alignment.index.astype(str)):
        raise DataContractError("approved input IDs drifted from the tokenizer alignment audit")
    tokenizer = _qwen_tokenizer(entry["local_path"])
    model = _load_qwen_bf16(spec["repo_id"], entry["local_path"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    output_rows = []
    for _, row in rows.iterrows():
        identifier, text = str(row["id"]), str(row["text"])
        ids, spans = _encode_with_byte_spans(tokenizer, text)
        token_hash = token_alignment_hash(ids, spans)
        expected = alignment.loc[identifier]
        text_hash = _sha256_bytes(text.encode("utf-8"))
        if token_hash != str(expected["token_sha256"]) or text_hash != str(expected["text_sha256"]):
            raise DataContractError(f"E8b token or text hash mismatch for row {identifier}")
        values = _score_content_tokens(
            model,
            ids,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        output_rows.append({
            "id": identifier,
            "text_sha256": text_hash,
            "token_sha256": token_hash,
            "token_count": len(ids),
            "n": values["n"],
            "h": values["h"],
            "r": values["r"],
        })
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    reserved = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
    if wall > A10_SECONDS_CAP:
        raise TimingBudgetExceeded(f"{model_key} invocation exceeded the E8 2,180 second A10 cap")
    if reserved > MAX_RESERVED_GIB:
        raise TimingBudgetExceeded(f"{model_key} reserved {reserved:.2f} GiB > {MAX_RESERVED_GIB:.1f} GiB")
    result_frame = pd.DataFrame(output_rows)
    if len(result_frame) != 4133 or result_frame["id"].duplicated().any():
        raise DataContractError("E8b token score output must have 4,133 unique rows")
    for _, row in result_frame.iterrows():
        if not (len(row["n"]) == len(row["h"]) == len(row["r"]) == int(row["token_count"])):
            raise DataContractError("E8b stored n/h/r series are not token aligned")
    buffer = io.BytesIO()
    result_frame.to_parquet(buffer, index=False, compression="zstd")
    serialization_seconds = time.perf_counter() - started - wall
    enforce_a10_worker_budget(
        time.perf_counter() - started,
        worker_budget,
        commit_reserve_seconds=GPU_COMMIT_FLUSH_RESERVE_SECONDS,
    )
    config_digest = score_cache_digest
    write_immutable_artifacts(
        output_dir,
        {
            "token_scores.parquet": buffer.getvalue(),
            "timing.json": (json.dumps({
                "gpu": "A10",
                "device": device_name,
                "scoring_wall_seconds": wall,
                "serialization_seconds_before_commit": serialization_seconds,
                "volume_commit_included_in_returned_wall_seconds": True,
                "remaining_a10_seconds_at_worker_start": worker_budget,
                "reserved_gib": reserved,
                "a10_rate_usd_per_hour": A10_USD_PER_HOUR,
                "estimated_raw_cost_usd": wall / 3600.0 * A10_USD_PER_HOUR,
                "input_digests": input_digests,
            }, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        },
        metadata={
            "experiment_id": f"E8b_token_scores_{model_key}",
            "model_key": model_key,
            "model_repo_id": spec["repo_id"],
            "model_revision": entry["resolved_commit_sha"],
            "feature_config_digest": config_digest,
            "alignment_artifact_manifest_sha256": alignment_manifest_sha256,
            "window_policy": {"max_positions": WINDOW_POSITIONS, "stride": WINDOW_STRIDE},
            "vocab_tile_positions": VOCAB_TILE_POSITIONS,
            "input_digests": input_digests,
            "training_scope": TRAINING_SCOPE,
            "quality_metrics_released": False,
        },
    )
    try:
        import modal as modal_runtime
        volume = modal_runtime.Volume.from_name(VOLUME_NAME, create_if_missing=True)
        volume.commit()
    except (ImportError, AttributeError):
        pass
    del model
    torch.cuda.empty_cache()
    wall = time.perf_counter() - started
    enforce_a10_worker_budget(wall, worker_budget)
    if wall > CHUNK_EXIT_SECONDS:
        raise TimingBudgetExceeded("E8b A10 invocation did not exit before the 2,550 second stop")
    return {
        "status": "TOKEN_SCORES_COMMITTED",
        "model_key": model_key,
        "rows": len(result_frame),
        "gpu_invocation_wall_seconds": wall,
        "remaining_a10_seconds_at_worker_start": worker_budget,
        "peak_reserved_gib": reserved,
        "estimated_raw_cost_usd": wall / 3600.0 * A10_USD_PER_HOUR,
        "model_revision": entry["resolved_commit_sha"],
        "artifact_manifest_sha256": _sha256_file(output_dir / "artifact_manifest.json"),
    }


def _build_e8b_feature_cache_remote(
    *,
    reuse_cached_a10_features: bool = False,
    volume_root: Path | str = Path("/vol"),
) -> dict[str, Any]:
    import pandas as pd

    started = time.perf_counter()
    path8 = _verified_e8_model(QWEN_8B["repo_id"])
    path17 = _verified_e8_model(QWEN_17B["repo_id"])
    alignment_dir = _alignment_cache_path(volume_root)
    alignment_manifest = verify_immutable_artifacts(
        alignment_dir,
        required_files=("alignment.parquet",),
    )
    alignment_manifest_sha256 = _sha256_file(alignment_dir / "artifact_manifest.json")
    alignment_path = alignment_dir / "alignment.parquet"
    if not alignment_path.is_file():
        raise DataContractError("E8b alignment cache lacks alignment.parquet")
    try:
        alignment = pd.read_parquet(alignment_path)
    except Exception as exc:
        raise DataContractError("E8b alignment cache is unreadable") from exc
    if (
        len(alignment) != 4133
        or not {"id", "text_sha256", "token_sha256", "token_count"}.issubset(alignment.columns)
        or alignment["id"].astype(str).duplicated().any()
    ):
        raise DataContractError("E8b alignment cache must cover 4,133 unique approved rows")
    dir8 = _score_cache_directory(
        QWEN_8B["model_key"],
        _score_cache_config_digest(QWEN_8B["model_key"], path8["resolved_commit_sha"], alignment_manifest_sha256),
        volume_root=volume_root,
    )
    dir17 = _score_cache_directory(
        QWEN_17B["model_key"],
        _score_cache_config_digest(QWEN_17B["model_key"], path17["resolved_commit_sha"], alignment_manifest_sha256),
        volume_root=volume_root,
    )
    manifest8 = verify_immutable_artifacts(dir8, required_files=("token_scores.parquet",))
    manifest17 = verify_immutable_artifacts(dir17, required_files=("token_scores.parquet",))
    expected_score_digests = (
        _score_cache_config_digest(QWEN_8B["model_key"], path8["resolved_commit_sha"], alignment_manifest_sha256),
        _score_cache_config_digest(QWEN_17B["model_key"], path17["resolved_commit_sha"], alignment_manifest_sha256),
    )
    if (
        manifest8.get("feature_config_digest") != expected_score_digests[0]
        or manifest17.get("feature_config_digest") != expected_score_digests[1]
    ):
        raise DataContractError("E8b token score cache belongs to a different alignment or model revision")
    score_paths = (dir8 / "token_scores.parquet", dir17 / "token_scores.parquet")
    if not all(path.is_file() for path in score_paths):
        raise DataContractError("E8b token score cache manifest omits token_scores.parquet")
    try:
        frame8, frame17 = (pd.read_parquet(path) for path in score_paths)
    except Exception as exc:
        raise DataContractError("E8b token score cache is unreadable") from exc
    alignment_by_id = alignment.assign(id=alignment["id"].astype(str)).set_index("id")
    expected_ids = set(alignment_by_id.index)
    for model_key, frame in ((QWEN_8B["model_key"], frame8), (QWEN_17B["model_key"], frame17)):
        if (
            len(frame) != 4133
            or frame["id"].astype(str).duplicated().any()
            or set(frame["id"].astype(str)) != expected_ids
        ):
            raise DataContractError(f"{model_key} token score cache does not cover all aligned IDs")
        checked = frame.assign(id=frame["id"].astype(str)).set_index("id")
        for column in ("text_sha256", "token_sha256", "token_count"):
            if not np.array_equal(
                checked.loc[sorted(expected_ids), column].astype(str).to_numpy(),
                alignment_by_id.loc[sorted(expected_ids), column].astype(str).to_numpy(),
            ):
                raise DataContractError(f"{model_key} token scores differ from E8b alignment for {column}")
        if not {"n", "h", "r"}.issubset(frame.columns):
            raise DataContractError(f"{model_key} token score cache lacks n/h/r series")
        for _, row in frame.iterrows():
            if not (len(row["n"]) == len(row["h"]) == len(row["r"]) == int(row["token_count"])):
                raise DataContractError(f"{model_key} token score series do not match token counts")

    config_body = {
        "qwen3_8b_revision": path8["resolved_commit_sha"],
        "qwen3_1p7b_revision": path17["resolved_commit_sha"],
        "window_policy": {"max_positions": WINDOW_POSITIONS, "stride": WINDOW_STRIDE},
        "feature_names": [*E8B_PAIRED_FEATURE_NAMES, *E8B_SINGLE_FEATURE_NAMES],
        "token_score_manifests": [
            _sha256_file(dir8 / "artifact_manifest.json"),
            _sha256_file(dir17 / "artifact_manifest.json"),
        ],
    }
    config_digest = _sha256_bytes(_canonical_json(config_body))
    output_dir = Path(volume_root) / "runs/NTL-R06A/W2/shared/E8b_dense" / config_digest
    if output_dir.exists():
        cached = _verified_cache_frame(output_dir, "dense_features.parquet", expected_digest=config_digest)
        if (
            len(cached) != 4133
            or cached["id"].astype(str).duplicated().any()
            or set(cached["id"].astype(str)) != expected_ids
        ):
            raise DataContractError("reused E8b dense cache has mismatched IDs")
        return {
            "status": "VERIFIED_CACHE_REUSED",
            "feature_config_digest": config_digest,
            "rows": len(cached),
            "cpu_wall_seconds": time.perf_counter() - started,
        }
    if reuse_cached_a10_features:
        raise DataContractError("reuse mode requires the verified E8b dense feature cache")

    joined = frame8.merge(frame17, on="id", suffixes=("_8b", "_17b"), validate="one_to_one")
    for left, right in (
        ("text_sha256_8b", "text_sha256_17b"),
        ("token_sha256_8b", "token_sha256_17b"),
        ("token_count_8b", "token_count_17b"),
    ):
        if not np.array_equal(joined[left].astype(str).to_numpy(), joined[right].astype(str).to_numpy()):
            raise DataContractError(f"cross-scale cache alignment differs for {left}/{right}")
    paired_rows, single_rows = [], []
    for _, row in joined.iterrows():
        pair, single = cross_scale_fingerprint_features(
            {"n": row["n_8b"], "h": row["h_8b"], "r": row["r_8b"]},
            {"n": row["n_17b"], "h": row["h_17b"], "r": row["r_17b"]},
            empty_content=int(row["token_count_8b"]) == 0,
        )
        paired_rows.append(pair)
        single_rows.append(single)
    pair_matrix, single_matrix = np.vstack(paired_rows), np.vstack(single_rows)
    feature_frame = pd.DataFrame(pair_matrix, columns=list(E8B_PAIRED_FEATURE_NAMES))
    feature_frame.insert(0, "text_sha256", joined["text_sha256_8b"].astype(str).to_numpy())
    feature_frame.insert(0, "token_sha256", joined["token_sha256_8b"].astype(str).to_numpy())
    feature_frame.insert(0, "id", joined["id"].astype(str).to_numpy())
    for index, name in enumerate(E8B_SINGLE_FEATURE_NAMES):
        feature_frame[name] = single_matrix[:, index]
    buffer = io.BytesIO()
    feature_frame.to_parquet(buffer, index=False, compression="zstd")
    write_immutable_artifacts(
        output_dir,
        {
            "dense_features.parquet": buffer.getvalue(),
            "feature_config.json": (json.dumps(config_body, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        },
        metadata={
            "experiment_id": "E8b_cross_scale_and_single_scale_features",
            "feature_config_digest": config_digest,
            "feature_names": [*E8B_PAIRED_FEATURE_NAMES, *E8B_SINGLE_FEATURE_NAMES],
            "source_manifest_sha256": [
                _sha256_file(dir8 / "artifact_manifest.json"),
                _sha256_file(dir17 / "artifact_manifest.json"),
            ],
        },
    )
    return {
        "status": "FEATURES_COMMITTED",
        "feature_config_digest": config_digest,
        "rows": len(feature_frame),
        "cpu_wall_seconds": time.perf_counter() - started,
    }


def _cpu_feature_lookup(
    directory: Path,
    filename: str,
    feature_names: Sequence[str],
    *,
    expected_digest: str,
    rows: Any,
):
    frame = _verified_cache_frame(directory, filename, expected_digest=expected_digest)
    if frame["id"].astype(str).duplicated().any():
        raise DataContractError("feature cache has duplicate IDs")
    if set(frame["id"].astype(str)) != set(rows["id"].astype(str)):
        raise DataContractError("feature cache coverage differs from approved input IDs")
    text_hash_by_id = dict(zip(
        rows["id"].astype(str),
        rows["text"].map(lambda value: _sha256_bytes(str(value).encode("utf-8"))),
    ))
    for identifier, text_hash in zip(frame["id"].astype(str), frame["text_sha256"].astype(str)):
        if text_hash_by_id.get(identifier) != text_hash:
            raise DataContractError(f"feature text SHA differs for ID {identifier}")
    return _array_lookup(frame, feature_names)


def run_e8a_outer_fold_remote(fold: int, attempt_id: str, feature_digest: str) -> dict[str, Any]:
    started = time.perf_counter()
    dev, external, input_digests = load_r06a_inputs()
    rows = _all_input_rows(dev, external)
    cache_dir = Path("/vol/runs/NTL-R06A/W2/shared/E8a_dense") / feature_digest
    lookup = _cpu_feature_lookup(
        cache_dir,
        "dense_features.parquet",
        E8A_DENSE_FEATURE_NAMES,
        expected_digest=feature_digest,
        rows=rows,
    )
    feature_report = _decode_json_object_bytes(
        (cache_dir / "feature_report.json").read_bytes(),
        context="E8a feature report",
    )
    fold_input_digests = {
        **input_digests,
        "e8a_feature_cache_manifest": _sha256_file(cache_dir / "artifact_manifest.json"),
        "e8a_tokenizer_manifest_sha256": str(feature_report["tokenizer_manifest_sha256"]),
        **{
            f"tokenizer_revision_{name}": str(revision)
            for name, revision in feature_report["tokenizer_revisions"].items()
        },
    }
    result = fit_outer_fold(
        dev,
        external,
        lookup,
        fold=fold,
        mode="e8a",
        feature_names=E8A_DENSE_FEATURE_NAMES,
        input_digests=fold_input_digests,
        attempt_id=attempt_id,
    )
    elapsed = time.perf_counter() - started
    result.update({"cpu_wall_seconds": elapsed, "cpu_core_seconds": elapsed * 2.0})
    return result


def run_e8b_outer_fold_remote(
    fold: int,
    attempt_id: str,
    feature_digest: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    dev, external, input_digests = load_r06a_inputs()
    rows = _all_input_rows(dev, external)
    cache_dir = Path("/vol/runs/NTL-R06A/W2/shared/E8b_dense") / feature_digest
    frame = _verified_cache_frame(
        cache_dir,
        "dense_features.parquet",
        expected_digest=feature_digest,
    )
    if frame["id"].astype(str).duplicated().any() or set(frame["id"].astype(str)) != set(rows["id"].astype(str)):
        raise DataContractError("E8b feature cache IDs differ from the approved inputs")
    feature_config = _decode_json_object_bytes(
        (cache_dir / "feature_config.json").read_bytes(),
        context="E8b feature config",
    )
    e8b_input_digests = {
        **input_digests,
        "e8b_feature_cache_manifest": _sha256_file(cache_dir / "artifact_manifest.json"),
        "qwen3_8b_revision": str(feature_config["qwen3_8b_revision"]),
        "qwen3_1p7b_revision": str(feature_config["qwen3_1p7b_revision"]),
        "qwen_forward_dtype": "bfloat16",
    }
    text_hashes = dict(zip(
        rows["id"].astype(str),
        rows["text"].map(lambda value: _sha256_bytes(str(value).encode("utf-8"))),
    ))
    token_hashes = dict(zip(frame["id"].astype(str), frame["token_sha256"].astype(str)))
    cache_text_hashes = dict(zip(frame["id"].astype(str), frame["text_sha256"].astype(str)))
    if any(text_hashes.get(identifier) != value for identifier, value in cache_text_hashes.items()):
        raise DataContractError("E8b cached text SHA differs from approved input")
    pair_lookup = _array_lookup(frame, E8B_PAIRED_FEATURE_NAMES)
    single_lookup = _array_lookup(frame, E8B_SINGLE_FEATURE_NAMES)
    paired = fit_outer_fold(
        dev,
        external,
        pair_lookup,
        fold=fold,
        mode="paired",
        feature_names=E8B_PAIRED_FEATURE_NAMES,
        input_digests={
            **e8b_input_digests,
            "qwen8_token_hashes": _sha256_bytes(_canonical_json(sorted(token_hashes.items()))),
        },
        attempt_id=attempt_id,
    )
    paired_wall = time.perf_counter() - started
    single = fit_outer_fold(
        dev,
        external,
        single_lookup,
        fold=fold,
        mode="single",
        feature_names=E8B_SINGLE_FEATURE_NAMES,
        input_digests={
            **e8b_input_digests,
            "qwen8_token_hashes": _sha256_bytes(_canonical_json(sorted(token_hashes.items()))),
        },
        attempt_id=attempt_id,
    )
    total_wall = time.perf_counter() - started
    single["cpu_wall_seconds"] = total_wall - paired_wall
    single["cpu_core_seconds"] = single["cpu_wall_seconds"] * 2.0
    paired["cpu_wall_seconds"] = paired_wall
    paired["cpu_core_seconds"] = paired_wall * 2.0
    return {
        "status": "E8B_OUTER_FOLD_COMMITTED",
        "fold": int(fold),
        "attempt_id": str(attempt_id),
        "paired": paired,
        "single_scale_control": single,
        "cpu_wall_seconds": total_wall,
        "cpu_core_seconds": total_wall * 2.0,
    }


def _aggregate_outer_attempt_remote(
    experiment_id: str,
    config_digest: str,
    attempt_id: str,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    started = time.perf_counter()
    base = Path("/vol/runs/NTL-R06A/W2") / config_digest / experiment_id / attempt_id
    folders = [base / f"outer_{fold}" for fold in range(5)]
    combined = aggregate_verified_oof(
        folders,
        experiment_id=experiment_id,
        output_path=base / "oof.parquet",
    )
    file_path = base / "oof.parquet"
    metadata = pq.read_schema(file_path).metadata or {}
    for key, value in {
        **_scope_metadata(),
        "experiment_id": experiment_id,
        "label_order": "|".join(CANONICAL_LABELS),
    }.items():
        if metadata.get(key.encode("ascii"), b"").decode("utf-8") != value:
            raise DataContractError(f"aggregate OOF Arrow metadata differs for {key}")
    metric_values = metrics_adapter(combined[["id", "model"]].copy(), combined)
    metrics_path = base / "metrics.json"
    timing_path = base / "timing.json"
    support_payloads = {
        "metrics.json": _json_payload({
            "format": "ntl_r06a_wave2_e8_metrics_v1",
            **_scope_metadata(),
            "attempt_id": attempt_id,
            "experiment_id": experiment_id,
            "metrics": {experiment_id: metric_values},
        }),
        "timing.json": _json_payload({
            "format": "ntl_r06a_wave2_e8_timing_v1",
            **_scope_metadata(),
            "attempt_id": attempt_id,
            "experiment_id": experiment_id,
            "aggregate_wall_seconds_before_commit": time.perf_counter() - started,
            "volume_commit_included_in_worker_return": True,
        }),
    }
    for name, payload in support_payloads.items():
        with (base / name).open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    aggregate_files = [
        {
            "path": name,
            "size_bytes": (base / name).stat().st_size,
            "sha256": _sha256_file(base / name),
        }
        for name in ("oof.parquet", "metrics.json", "timing.json")
    ]
    artifact = {
        "format": "ntl_r06a_wave2_e8_aggregate_manifest_v1",
        **_scope_metadata(),
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "config_digest": config_digest,
        "label_order": list(CANONICAL_LABELS),
        "rows": len(combined),
        "folds": [0, 1, 2, 3, 4],
        "files": aggregate_files,
    }
    manifest_path = base / "aggregate_manifest.json"
    with manifest_path.open("xb") as handle:
        handle.write((json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "status": "AGGREGATE_OOF_COMMITTED",
        "experiment_id": experiment_id,
        "rows": len(combined),
        "config_digest": config_digest,
        "oof_sha256": artifact["files"][0]["sha256"],
        "manifest_sha256": _sha256_file(manifest_path),
        "base_path": str(base),
        "oof_path": str(file_path),
        "aggregate_manifest_path": str(manifest_path),
    }


def _validate_registered_oof_identity(frame: Any) -> None:
    if len(frame) != 900 or frame["id"].astype(str).duplicated().any():
        raise DataContractError("registered E8 comparisons require 900 unique Dev-50 OOF IDs")
    work = frame.assign(
        _prompt=frame["prompt_id"].astype(str),
        _label=frame["model"].astype(str),
        _fold=frame["r06_dev_fold"].astype(int),
    )
    counts = work.groupby(["_prompt", "_label"], sort=False).size()
    if len(counts) != 50 * len(CANONICAL_LABELS) or not counts.eq(1).all():
        raise DataContractError("registered OOF identity must have one row per prompt and canonical label")
    if work.groupby("_prompt")["_fold"].nunique().ne(1).any():
        raise DataContractError("registered OOF identity changes fold within a prompt")
    if work.groupby("_fold")["_prompt"].nunique().reindex(range(5), fill_value=0).tolist() != [10] * 5:
        raise DataContractError("registered OOF identity does not match the five frozen folds")


def _read_verified_oof(path: Path, *, experiment_id: str, expected_sha256: str | None = None):
    import pyarrow.parquet as pq

    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise DataContractError(f"registered comparison OOF is missing or symlinked: {path}")
    digest = _sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise DataContractError(f"registered OOF SHA-256 differs for {experiment_id}")
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    for key, value in {
        **_scope_metadata(),
        "experiment_id": experiment_id,
        "label_order": "|".join(CANONICAL_LABELS),
    }.items():
        if metadata.get(key.encode("ascii"), b"").decode("utf-8", errors="strict") != value:
            raise DataContractError(f"registered OOF metadata mismatch for {experiment_id}/{key}")
    frame = table.to_pandas()
    check_oof_frame(frame, expected_rows=900)
    _validate_registered_oof_identity(frame)
    return frame, digest, metadata


def _wave1_metadata_value(metadata: Mapping[bytes, bytes], key: str, *, json_quoted: bool) -> str | None:
    raw = metadata.get(key.encode("ascii"))
    if raw is None:
        return None
    try:
        value = raw.decode("utf-8", errors="strict")
        if json_quoted:
            value = json.loads(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"Wave-1 OOF metadata is malformed for {key}") from exc
    if not isinstance(value, str):
        raise DataContractError(f"Wave-1 OOF metadata is not a string for {key}")
    return value


def _read_wave1_comparison_oof(path: Path, *, run_id: str, expected_sha256: str):
    """Adapt a frozen Wave-1 schema only after matching its pinned file digest."""
    import pandas as pd
    import pyarrow.parquet as pq

    adapter = WAVE1_OOF_ADAPTERS.get(run_id)
    path = Path(path)
    if adapter is None:
        raise DataContractError(f"no pinned Wave-1 OOF adapter is registered for {run_id}")
    if not path.is_file() or path.is_symlink():
        raise DataContractError(f"registered Wave-1 OOF is absent or symlinked: {run_id}")
    if expected_sha256 != adapter["sha256"]:
        raise DataContractError(f"Wave-1 manifest digest differs from pinned digest for {run_id}")
    digest = _sha256_file(path)
    if digest != adapter["sha256"]:
        raise DataContractError(f"Wave-1 OOF SHA-256 differs from pinned digest for {run_id}")

    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    quote_metadata = bool(adapter.get("json_quoted_metadata", False))
    for key, expected in _scope_metadata().items():
        observed = _wave1_metadata_value(metadata, key, json_quoted=quote_metadata)
        if observed != expected:
            raise DataContractError(f"Wave-1 OOF scope metadata differs for {run_id}/{key}")
    experiment_meta = _wave1_metadata_value(metadata, "experiment_id", json_quoted=quote_metadata)
    if experiment_meta is not None and experiment_meta != run_id:
        raise DataContractError(f"Wave-1 OOF experiment metadata differs for {run_id}")
    label_meta = _wave1_metadata_value(metadata, "label_order", json_quoted=quote_metadata)
    if label_meta is not None and label_meta != "|".join(CANONICAL_LABELS):
        raise DataContractError(f"Wave-1 OOF label-order metadata differs for {run_id}")

    source = table.to_pandas()
    fold_column = str(adapter["fold"])
    required = {"id", "prompt_id", "model", fold_column}
    if not required.issubset(source.columns):
        raise DataContractError(f"Wave-1 OOF identity schema differs for {run_id}")
    if adapter["probabilities"] == "named":
        probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    elif adapter["probabilities"] == "indexed":
        probability_columns = [f"prob_{index:02d}" for index in range(len(CANONICAL_LABELS))]
    else:
        raise DataContractError(f"Wave-1 probability adapter is unknown for {run_id}")
    if not set(probability_columns).issubset(source.columns):
        raise DataContractError(f"Wave-1 OOF probability schema differs for {run_id}")

    try:
        fold_values = pd.to_numeric(source[fold_column], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"Wave-1 OOF folds are not numeric for {run_id}") from exc
    if not np.isfinite(fold_values).all() or not np.equal(fold_values, np.floor(fold_values)).all():
        raise DataContractError(f"Wave-1 OOF folds are not finite integers for {run_id}")
    if adapter.get("secondary_fold"):
        secondary_column = str(adapter["secondary_fold"])
        if secondary_column not in source:
            raise DataContractError(f"Wave-1 secondary fold column is missing for {run_id}")
        try:
            secondary = pd.to_numeric(source[secondary_column], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DataContractError(f"Wave-1 secondary folds are not numeric for {run_id}") from exc
        if not np.isfinite(secondary).all() or not np.array_equal(fold_values, secondary):
            raise DataContractError(f"Wave-1 fold columns disagree for {run_id}")

    try:
        probabilities = source[probability_columns].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"Wave-1 probabilities are not numeric for {run_id}") from exc
    canonical = pd.DataFrame({
        "id": source["id"].astype(str),
        "prompt_id": source["prompt_id"].astype(str),
        "r06_dev_fold": fold_values.astype(np.int64),
        "model": source["model"].astype(str),
    })
    argmax_labels = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    prediction_column = adapter.get("prediction")
    if prediction_column is None:
        canonical["pred_model"] = argmax_labels
    else:
        if prediction_column not in source:
            raise DataContractError(f"Wave-1 prediction column is missing for {run_id}")
        predicted = source[prediction_column].astype(str).to_numpy()
        if not np.array_equal(predicted, argmax_labels.astype(str)):
            raise DataContractError(f"Wave-1 pred_model is not canonical argmax for {run_id}")
        canonical["pred_model"] = predicted
    for index, label in enumerate(CANONICAL_LABELS):
        canonical[f"prob_{label}"] = probabilities[:, index]
    canonical = canonical[
        ["id", "prompt_id", "r06_dev_fold", "model", "pred_model",
         *[f"prob_{label}" for label in CANONICAL_LABELS]]
    ]
    check_oof_frame(canonical, expected_rows=900)
    _validate_registered_oof_identity(canonical)
    return canonical, digest, metadata


def _load_wave1_comparison_baselines(volume_root: Path = Path("/vol")):
    """Replay the exact Wave-1 equal family pool using only verified Volume OOFs."""
    root = Path(volume_root).resolve(strict=True)
    manifest_path = root / WAVE1_MANIFEST_RELATIVE
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise DataContractError("registered Wave-1 manifest is absent or symlinked on the Volume")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("format") != "r06a_e3_unified_7group_logpool_v1"
        or manifest.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256
        or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("Wave-1 manifest format, split, or research scope differs")
    groups = manifest.get("groups")
    if not isinstance(groups, Mapping) or {key: tuple(value) for key, value in groups.items()} != WAVE1_GROUPS:
        raise DataContractError("Wave-1 registered group roster differs from E8 comparison contract")
    sources = manifest.get("oof_sources")
    if not isinstance(sources, Mapping):
        raise DataContractError("Wave-1 manifest has no OOF SHA inventory")
    expected_runs = {run for members in WAVE1_GROUPS.values() for run in members}
    if set(WAVE1_OOF_ADAPTERS) != expected_runs:
        raise DataContractError("pinned Wave-1 adapter roster differs from registered groups")
    if set(sources) != expected_runs:
        raise DataContractError("Wave-1 OOF inventory is not the exact registered group roster")
    frames: dict[str, Any] = {}
    matrices: dict[str, np.ndarray] = {}
    for run_id in sorted(expected_runs):
        source = sources[run_id]
        if not isinstance(source, Mapping):
            raise DataContractError(f"Wave-1 OOF source record is invalid: {run_id}")
        relative = Path(str(source.get("relative_path", "")))
        expected_sha = str(source.get("file_sha256", ""))
        pinned_sha = WAVE1_OOF_ADAPTERS[run_id]["sha256"]
        if (
            relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("runs",)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_sha)
            or expected_sha != pinned_sha
        ):
            raise DataContractError(f"Wave-1 OOF path or digest is unsafe for {run_id}")
        path = root / relative
        cursor = root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise DataContractError(f"Wave-1 OOF path has a symlink component: {run_id}")
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to((root / "runs").resolve(strict=True))
        except (ValueError, OSError) as exc:
            raise DataContractError(f"Wave-1 OOF path escapes Volume runs: {run_id}") from exc
        frame, _, _ = _read_wave1_comparison_oof(
            resolved,
            run_id=run_id,
            expected_sha256=expected_sha,
        )
        frames[run_id] = frame
    anchor = frames["R06_D2_b03_p1p2_2to1"]
    truth = anchor[["id", "prompt_id", "r06_dev_fold", "model"]].copy().reset_index(drop=True)
    ordered_ids = truth["id"].astype(str).tolist()
    for run_id, frame in frames.items():
        indexed = frame.set_index("id").loc[ordered_ids]
        for column in ("prompt_id", "r06_dev_fold", "model"):
            if not indexed[column].astype(str).reset_index(drop=True).equals(truth[column].astype(str)):
                raise DataContractError(f"Wave-1 member identity differs from B03_D2: {run_id}")
        matrices[run_id] = _aligned_probability_matrix(frame, ordered_ids)
    group_logs = []
    for members in WAVE1_GROUPS.values():
        group_logs.append(np.mean(np.stack([
            np.log(np.clip(matrices[run_id], 1e-12, 1.0)) for run_id in members
        ]), axis=0))
    wave1_equal = _softmax64(np.mean(np.stack(group_logs), axis=0))
    baseline_metrics = {
        "B03_D2": _metric_pair(truth, matrices["R06_D2_b03_p1p2_2to1"]),
        "logpool_7group_equal": _metric_pair(truth, wave1_equal),
    }
    replay_checks = {}
    for name, expected in WAVE1_HEADLINES.items():
        observed = baseline_metrics[name]
        rounded = {key: round(float(observed[key]), 4) for key in expected}
        replay_checks[name] = {
            "expected_four_decimals": expected,
            "observed_four_decimals": rounded,
            "status": "PASS" if rounded == expected else "FAIL",
        }
        if rounded != expected:
            raise DataContractError(f"registered Wave-1 baseline headline does not replay: {name}")
    return {
        "truth": truth,
        "b03_probabilities": matrices["R06_D2_b03_p1p2_2to1"],
        "wave1_equal_probabilities": wave1_equal,
        "baseline_metrics": baseline_metrics,
        "baseline_replay": replay_checks,
        "wave1_manifest_sha256": _sha256_file(manifest_path),
        "wave1_member_oof_sha256": {run_id: str(sources[run_id]["file_sha256"]) for run_id in sorted(expected_runs)},
    }


def _json_payload(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _csv_payload(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _write_new_artifact_files(directory: Path, files: Mapping[str, bytes], *, manifest_name: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, payload in sorted(files.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name == manifest_name:
            raise DataContractError(f"invalid comparison artifact name: {name}")
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        records[name] = {"size_bytes": len(payload), "sha256": _sha256_file(target)}
    manifest = {
        "format": "ntl_r06a_wave2_e8_comparison_artifact_manifest_v1",
        **_scope_metadata(),
        **dict(metadata),
        "files": records,
    }
    manifest_path = directory / manifest_name
    with manifest_path.open("xb") as handle:
        handle.write(_json_payload(manifest))
        handle.flush()
        os.fsync(handle.fileno())
    return manifest


def finalize_e8_registered_comparisons_remote(
    attempt_id: str,
    aggregates: Sequence[Mapping[str, Any]],
    timing: Mapping[str, Any],
) -> dict[str, Any]:
    """Write the registered E8 comparisons and sealed metric/timing artifacts."""
    started = time.perf_counter()
    expected_experiments = {
        "E8a_B04_lexical_stylometry_fertility": "e8a",
        "E8b_qwen3_cross_scale_fingerprint": "e8b",
        "E8b_qwen3_1p7b_single_scale_control": "single_scale_control",
    }
    by_experiment = {str(item.get("experiment_id")): dict(item) for item in aggregates}
    if set(by_experiment) != set(expected_experiments):
        raise DataContractError("E8 aggregate set differs from the registered three outputs")
    baselines = _load_wave1_comparison_baselines()
    truth = baselines["truth"]
    ids = truth["id"].astype(str).tolist()
    current_probabilities = {}
    for experiment_id in expected_experiments:
        report = by_experiment[experiment_id]
        base = Path(str(report["base_path"]))
        if base.resolve(strict=True).is_relative_to(Path("/vol/runs/NTL-R06A/W2").resolve(strict=True)) is False:
            raise DataContractError("E8 aggregate path is outside the Wave-2 Volume runs tree")
        manifest_path = Path(str(report["aggregate_manifest_path"]))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _sha256_file(manifest_path) != report.get("manifest_sha256"):
            raise DataContractError("E8 aggregate manifest SHA changed before comparison")
        if (
            manifest.get("experiment_id") != experiment_id
            or manifest.get("attempt_id") != attempt_id
            or manifest.get("config_digest") != report.get("config_digest")
            or manifest.get("rows") != 900
            or manifest.get("label_order") != list(CANONICAL_LABELS)
            or manifest.get("training_scope") != TRAINING_SCOPE
            or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
        ):
            raise DataContractError(f"E8 aggregate manifest identity/scope mismatch: {experiment_id}")
        entries = manifest.get("files")
        if (
            not isinstance(entries, list)
            or {str(item.get("path")) for item in entries if isinstance(item, Mapping)}
            != {"oof.parquet", "metrics.json", "timing.json"}
        ):
            raise DataContractError(f"E8 aggregate manifest must seal OOF, metrics, and timing: {experiment_id}")
        entry_by_path = {str(item["path"]): item for item in entries}
        for relative in ("metrics.json", "timing.json"):
            artifact_path = base / relative
            expected_file = entry_by_path[relative]
            if (
                not artifact_path.is_file()
                or artifact_path.stat().st_size != int(expected_file.get("size_bytes", -1))
                or _sha256_file(artifact_path) != expected_file.get("sha256")
            ):
                raise DataContractError(f"E8 aggregate {relative} differs from its manifest: {experiment_id}")
        oof_path = base / "oof.parquet"
        oof_entry = entry_by_path["oof.parquet"]
        if oof_path.stat().st_size != int(oof_entry.get("size_bytes", -1)):
            raise DataContractError(f"E8 aggregate OOF size differs from its manifest: {experiment_id}")
        frame, digest, _ = _read_verified_oof(
            oof_path,
            experiment_id=experiment_id,
            expected_sha256=str(oof_entry.get("sha256", "")),
        )
        if frame.set_index("id").loc[ids, ["prompt_id", "r06_dev_fold", "model"]].astype(str).reset_index(drop=True).to_dict("records") != truth[["prompt_id", "r06_dev_fold", "model"]].astype(str).to_dict("records"):
            raise DataContractError(f"E8 aggregate identity differs from registered B03 truth: {experiment_id}")
        current_probabilities[expected_experiments[experiment_id]] = _aligned_probability_matrix(frame, ids)
        if report.get("oof_sha256") != digest:
            raise DataContractError(f"E8 aggregate report OOF SHA differs: {experiment_id}")
    p_b03 = baselines["b03_probabilities"]
    p_wave1 = baselines["wave1_equal_probabilities"]
    p_e8a = current_probabilities["e8a"]
    p_e8b = current_probabilities["e8b"]
    p_control = current_probabilities["single_scale_control"]
    p_e8b_blend = _softmax64(0.8 * np.log(p_wave1) + 0.2 * np.log(p_e8b))
    p_control_blend = _softmax64(0.8 * np.log(p_wave1) + 0.2 * np.log(p_control))
    all_probabilities = {
        "B03_D2": p_b03,
        "logpool_7group_equal": p_wave1,
        "E8a_B04_lexical_stylometry_fertility": p_e8a,
        "E8b_qwen3_cross_scale_fingerprint": p_e8b,
        "E8b_qwen3_1p7b_single_scale_control": p_control,
        "E8b_wave1_0p8_plus_fingerprint_0p2": p_e8b_blend,
        "E8b_wave1_0p8_plus_1p7b_control_0p2": p_control_blend,
    }
    metric_values = {name: _metric_pair(truth, probabilities) for name, probabilities in all_probabilities.items()}
    e8a_delta = {
        metric: float(metric_values["E8a_B04_lexical_stylometry_fertility"][metric] - metric_values["B03_D2"][metric])
        for metric in ("balanced_accuracy_18", "multi_class_log_loss")
    }
    e8b_wave1_delta = {
        metric: float(metric_values["E8b_wave1_0p8_plus_fingerprint_0p2"][metric] - metric_values["logpool_7group_equal"][metric])
        for metric in ("balanced_accuracy_18", "multi_class_log_loss")
    }
    e8b_control_delta = {
        metric: float(metric_values["E8b_wave1_0p8_plus_fingerprint_0p2"][metric] - metric_values["E8b_wave1_0p8_plus_1p7b_control_0p2"][metric])
        for metric in ("balanced_accuracy_18", "multi_class_log_loss")
    }
    comparisons = {
        "format": "ntl_r06a_wave2_e8_registered_comparisons_v1",
        **_scope_metadata(),
        "attempt_id": attempt_id,
        "baseline_replay": baselines["baseline_replay"],
        "wave1_manifest_sha256": baselines["wave1_manifest_sha256"],
        "wave1_member_oof_sha256": baselines["wave1_member_oof_sha256"],
        "registered_comparisons": {
            "E8a_vs_B03_D2": {
                "deltas": e8a_delta,
                "gate": {
                    "delta_balanced_accuracy_at_least_0_005": e8a_delta["balanced_accuracy_18"] >= 0.005,
                    "delta_log_loss_at_most_zero": e8a_delta["multi_class_log_loss"] <= 0.0,
                },
            },
            "E8b_blend_vs_Wave1_equal": {
                "deltas": e8b_wave1_delta,
                "gate": {
                    "delta_balanced_accuracy_at_least_0_005": e8b_wave1_delta["balanced_accuracy_18"] >= 0.005,
                    "delta_log_loss_at_most_zero": e8b_wave1_delta["multi_class_log_loss"] <= 0.0,
                },
            },
            "E8b_blend_vs_1p7B_only_control_blend": {
                "deltas": e8b_control_delta,
                "gate": {"delta_balanced_accuracy_at_least_0_005": e8b_control_delta["balanced_accuracy_18"] >= 0.005},
            },
        },
        "formula": "softmax(0.8*log(Wave1 equal) + 0.2*log(candidate))",
    }
    bootstrap_start = time.perf_counter()
    paired_rows = []
    paired_rows.extend(compute_paired_prompt_bootstrap(
        truth, p_e8a, p_b03, comparison="E8a_vs_B03_D2",
    ))
    paired_rows.extend(compute_paired_prompt_bootstrap(
        truth, p_e8b_blend, p_wave1, comparison="E8b_blend_vs_Wave1_equal",
    ))
    paired_rows.extend(compute_paired_prompt_bootstrap(
        truth, p_e8b_blend, p_control_blend, comparison="E8b_blend_vs_1p7B_only_control_blend",
    ))
    bootstrap_seconds = time.perf_counter() - bootstrap_start
    metric_rows = []
    for name, values in metric_values.items():
        metric_rows.append({
            "method": name,
            "balanced_accuracy_18": values["balanced_accuracy_18"],
            "multi_class_log_loss": values["multi_class_log_loss"],
            "macro_f1": values.get("macro_f1"),
            "n_rows": values.get("n_rows", len(truth)),
        })
    metrics_payload = {
        "format": "ntl_r06a_wave2_e8_metrics_v1",
        **_scope_metadata(),
        "attempt_id": attempt_id,
        "metrics": metric_values,
        "registered_comparisons": comparisons["registered_comparisons"],
    }
    timing_payload = {
        "format": "ntl_r06a_wave2_e8_timing_v1",
        **_scope_metadata(),
        "attempt_id": attempt_id,
        "run_timing": dict(timing),
        "registered_comparison_bootstrap_seconds": bootstrap_seconds,
        "registered_comparison_resamples": PAIRED_BOOTSTRAP_RESAMPLES,
        "registered_comparison_seed": PAIRED_BOOTSTRAP_SEED,
        "finalizer_wall_seconds_before_commit": time.perf_counter() - started,
    }
    metric_csv = _csv_payload(
        metric_rows,
        ("method", "balanced_accuracy_18", "multi_class_log_loss", "macro_f1", "n_rows"),
    )
    paired_csv = _csv_payload(
        paired_rows,
        ("comparison", "metric", "delta_direction", "mean_delta", "ci_2_5", "ci_97_5", "probability_delta_gt_zero", "n_resamples", "seed"),
    )
    registered_root = Path("/vol/runs/NTL-R06A/W2/registered_e8_comparisons") / attempt_id
    registered_files = {
        "e8b_wave1_equal_0p8_plus_fingerprint_0p2_oof.parquet": serialize_oof_parquet(
            make_oof_frame(truth, p_e8b_blend),
            experiment_id="E8b_wave1_equal_0p8_plus_fingerprint_0p2",
        ),
        "e8b_wave1_equal_0p8_plus_1p7b_control_0p2_oof.parquet": serialize_oof_parquet(
            make_oof_frame(truth, p_control_blend),
            experiment_id="E8b_wave1_equal_0p8_plus_1p7b_control_0p2",
        ),
        "metrics.json": _json_payload(metrics_payload),
        "timing.json": _json_payload(timing_payload),
        "comparisons.json": _json_payload(comparisons),
        "metrics.csv": metric_csv,
        "paired_bootstrap.csv": paired_csv,
    }
    _write_new_artifact_files(
        registered_root,
        registered_files,
        manifest_name="artifact_manifest.json",
        metadata={"experiment_id": "E8_registered_comparisons", "attempt_id": attempt_id},
    )
    for experiment_id, kind in expected_experiments.items():
        report = by_experiment[experiment_id]
        base = Path(str(report["base_path"]))
        method_comparisons = {
            **comparisons,
            "aggregate_experiment_id": experiment_id,
            "aggregate_oof_sha256": report["oof_sha256"],
        }
        # Aggregate-stage metrics/timing were sealed and pulled before this
        # comparison finalizer; only this comparison record is new here.
        support_files = {"comparisons.json": _json_payload(method_comparisons)}
        for name, payload in support_files.items():
            target = base / name
            with target.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        files_manifest = {
            name: {"size_bytes": len(payload), "sha256": _sha256_file(base / name)}
            for name, payload in support_files.items()
        }
        seal = {
            "format": "ntl_r06a_wave2_e8_comparison_artifact_manifest_v1",
            **_scope_metadata(),
            "experiment_id": experiment_id,
            "attempt_id": attempt_id,
            "aggregate_manifest_sha256": report["manifest_sha256"],
            "aggregate_oof_sha256": report["oof_sha256"],
            "files": files_manifest,
        }
        seal_path = base / "registered_comparison_manifest.json"
        with seal_path.open("xb") as handle:
            handle.write(_json_payload(seal))
            handle.flush()
            os.fsync(handle.fileno())
    artifact_files = []
    for report in by_experiment.values():
        base = Path(str(report["base_path"]))
        for relative in (
            "oof.parquet", "aggregate_manifest.json", "metrics.json", "timing.json",
            "comparisons.json", "registered_comparison_manifest.json",
        ):
            path = base / relative
            artifact_files.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    for relative in (*registered_files.keys(), "artifact_manifest.json"):
        path = registered_root / relative
        artifact_files.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    return {
        "status": "E8_REGISTERED_COMPARISONS_COMMITTED",
        "attempt_id": attempt_id,
        "registered_root": str(registered_root),
        "artifact_files": artifact_files,
        "aggregate_manifests": {key: item["manifest_sha256"] for key, item in by_experiment.items()},
        "metrics": metric_values,
        "comparisons": comparisons,
        "timing": timing_payload,
        "summary_metrics_csv_path": str(registered_root / "metrics.csv"),
        "paired_bootstrap_csv_path": str(registered_root / "paired_bootstrap.csv"),
        "registered_manifest_sha256": _sha256_file(registered_root / "artifact_manifest.json"),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }


def _write_exclusive_local_artifact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.stat().st_size != len(payload):
            raise FileExistsError(f"local E8 artifact already exists with different content: {path}")
        if _sha256_file(path) != _sha256_bytes(payload):
            raise FileExistsError(f"local E8 artifact already exists with different content: {path}")
        return
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _pull_verified_volume_records(
    records: Sequence[Mapping[str, Any]],
    *,
    attempt_id: str,
    volume: Any,
    project_root: Path,
) -> dict[str, Path]:
    local_root = project_root / "runs/NTL-R06A/W2/E8" / attempt_id
    pulled: dict[str, Path] = {}
    for item in records:
        remote = Path(str(item.get("path", "")))
        if (
            not remote.is_absolute()
            or remote.parts[:5] != ("/", "vol", "runs", "NTL-R06A", "W2")
            or ".." in remote.parts
        ):
            raise DataContractError("E8 artifact retrieval path contains traversal")
        payload = b"".join(volume.read_file(remote.relative_to("/vol").as_posix()))
        if len(payload) != int(item.get("size_bytes", -1)) or _sha256_bytes(payload) != item.get("sha256"):
            raise DataContractError(f"Volume artifact failed byte/SHA verification: {remote}")
        relative = remote.relative_to("/vol/runs/NTL-R06A/W2")
        destination = local_root / relative
        _write_exclusive_local_artifact(destination, payload)
        pulled[remote.as_posix()] = destination
    return pulled


def pull_e8_precomparison_artifacts(
    fold_results: Mapping[str, Sequence[Mapping[str, Any]]],
    aggregate_reports: Sequence[Mapping[str, Any]],
    *,
    attempt_id: str,
    volume: Any | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Pull and verify every fold and aggregate seal before comparison finalization."""
    volume = volume or globals().get("MODEL_VOLUME")
    if volume is None:
        raise DataContractError("Modal Volume handle is unavailable for pre-comparison retrieval")
    reload_volume = getattr(volume, "reload", None)
    if callable(reload_volume):
        reload_volume()
    records_by_path: dict[str, dict[str, Any]] = {}

    def add_manifest_tree(remote_root: Path, expected_manifest_sha: str, *, kind: str, experiment_id: str) -> None:
        manifest_remote = remote_root / "artifact_manifest.json" if kind == "fold" else remote_root / "aggregate_manifest.json"
        manifest_payload = b"".join(volume.read_file(manifest_remote.relative_to("/vol").as_posix()))
        if _sha256_bytes(manifest_payload) != expected_manifest_sha:
            raise DataContractError(f"pre-comparison {kind} manifest digest changed: {remote_root}")
        manifest = _decode_json_object_bytes(manifest_payload, context=f"pre-comparison {kind} manifest")
        if manifest.get("training_scope") != TRAINING_SCOPE or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE:
            raise DataContractError(f"pre-comparison {kind} manifest scope differs: {remote_root}")
        if manifest.get("attempt_id") != attempt_id or manifest.get("experiment_id") != experiment_id:
            raise DataContractError(f"pre-comparison {kind} manifest identity differs: {remote_root}")
        file_records = manifest.get("files")
        if not isinstance(file_records, list) or not file_records:
            raise DataContractError(f"pre-comparison {kind} manifest has no sealed files: {remote_root}")
        for entry in file_records:
            if not isinstance(entry, Mapping):
                raise DataContractError(f"pre-comparison {kind} manifest entry is malformed")
            relative = Path(str(entry.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts:
                raise DataContractError(f"pre-comparison {kind} manifest path is unsafe")
            try:
                size_bytes = int(entry.get("size_bytes", -1))
            except (TypeError, ValueError, OverflowError) as exc:
                raise DataContractError(f"pre-comparison {kind} manifest has invalid size for {relative}") from exc
            remote = remote_root / relative
            records_by_path[remote.as_posix()] = {
                "path": remote.as_posix(),
                "size_bytes": size_bytes,
                "sha256": str(entry.get("sha256", "")),
            }
        records_by_path[manifest_remote.as_posix()] = {
            "path": manifest_remote.as_posix(),
            "size_bytes": len(manifest_payload),
            "sha256": expected_manifest_sha,
        }

    fold_reports: list[Mapping[str, Any]] = []
    for values in fold_results.values():
        fold_reports.extend(item for item in values if isinstance(item, Mapping))
    for report in fold_reports:
        root = Path(str(report.get("artifact_path", "")))
        if not root.is_absolute() or root.parts[:5] != ("/", "vol", "runs", "NTL-R06A", "W2"):
            raise DataContractError("fold artifact path is outside the sealed E8 Volume tree")
        add_manifest_tree(
            root,
            str(report.get("artifact_manifest_sha256", "")),
            kind="fold",
            experiment_id=str(report.get("experiment_id", "")),
        )
    for report in aggregate_reports:
        root = Path(str(report.get("base_path", "")))
        if not root.is_absolute() or root.parts[:5] != ("/", "vol", "runs", "NTL-R06A", "W2"):
            raise DataContractError("aggregate artifact path is outside the sealed E8 Volume tree")
        add_manifest_tree(
            root,
            str(report.get("manifest_sha256", "")),
            kind="aggregate",
            experiment_id=str(report.get("experiment_id", "")),
        )
    pulled = _pull_verified_volume_records(
        list(records_by_path.values()),
        attempt_id=attempt_id,
        volume=volume,
        project_root=project_root,
    )
    return {
        "status": "PRECOMPARISON_ARTIFACTS_PULLED_AND_VERIFIED",
        "pulled_artifact_count": len(pulled),
        "local_run_root": str(project_root / "runs/NTL-R06A/W2/E8" / attempt_id),
        "remote_artifact_paths": sorted(pulled),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }


def pull_e8_artifacts_to_local(
    finalizer_report: Mapping[str, Any],
    *,
    attempt_id: str,
    volume: Any | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Pull sealed Volume outputs, verify hashes, then publish local summary files."""
    volume = volume or globals().get("MODEL_VOLUME")
    if volume is None:
        raise DataContractError("Modal Volume handle is unavailable for post-run artifact retrieval")
    reload_volume = getattr(volume, "reload", None)
    if callable(reload_volume):
        reload_volume()
    local_root = project_root / "runs/NTL-R06A/W2/E8" / attempt_id
    pulled_bytes: dict[str, bytes] = {}
    records = finalizer_report.get("artifact_files")
    if not isinstance(records, list) or not records:
        raise DataContractError("registered E8 report has no sealed artifact inventory")
    for item in records:
        if not isinstance(item, Mapping):
            raise DataContractError("registered E8 artifact inventory entry is malformed")
        remote = Path(str(item.get("path", "")))
        if not remote.is_absolute() or remote.parts[:5] != ("/", "vol", "runs", "NTL-R06A", "W2") or ".." in remote.parts:
            raise DataContractError("E8 artifact retrieval path contains traversal")
    pulled = _pull_verified_volume_records(
        records,
        attempt_id=attempt_id,
        volume=volume,
        project_root=project_root,
    )
    pulled_bytes = {
        remote_name: path.read_bytes()
        for remote_name, path in pulled.items()
    }
    for remote_name, payload in pulled_bytes.items():
        remote_path = Path(remote_name)
        if remote_path.name == "aggregate_manifest.json":
            manifest = _decode_json_object_bytes(payload, context="pulled aggregate manifest")
            if (
                manifest.get("training_scope") != TRAINING_SCOPE
                or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
            ):
                raise DataContractError("pulled aggregate manifest scope differs")
            files = manifest.get("files")
            if (
                not isinstance(files, list)
                or {str(entry.get("path")) for entry in files if isinstance(entry, Mapping)}
                != {"oof.parquet", "metrics.json", "timing.json"}
            ):
                raise DataContractError("pulled aggregate manifest file set differs")
            for entry in files:
                if not isinstance(entry, Mapping):
                    raise DataContractError("pulled aggregate manifest entry is malformed")
                try:
                    size_bytes = int(entry.get("size_bytes", -1))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataContractError("pulled aggregate manifest entry has invalid size") from exc
                source = (remote_path.parent / str(entry["path"])).as_posix()
                source_bytes = pulled_bytes.get(source)
                if source_bytes is None or len(source_bytes) != size_bytes or _sha256_bytes(source_bytes) != entry.get("sha256"):
                    raise DataContractError(f"pulled aggregate file differs from manifest: {entry['path']}")
        elif remote_path.name == "registered_comparison_manifest.json":
            manifest = _decode_json_object_bytes(payload, context="pulled comparison manifest")
            if (
                manifest.get("training_scope") != TRAINING_SCOPE
                or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
            ):
                raise DataContractError("pulled comparison manifest scope differs")
            files = manifest.get("files")
            if not isinstance(files, Mapping):
                raise DataContractError("pulled comparison manifest has no file map")
            for relative, record in files.items():
                if not isinstance(record, Mapping):
                    raise DataContractError(f"pulled comparison manifest record is malformed: {relative}")
                try:
                    size_bytes = int(record.get("size_bytes", -1))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataContractError(f"pulled comparison manifest record has invalid size: {relative}") from exc
                source = (remote_path.parent / relative).as_posix()
                source_bytes = pulled_bytes.get(source)
                if source_bytes is None or len(source_bytes) != size_bytes or _sha256_bytes(source_bytes) != record.get("sha256"):
                    raise DataContractError(f"pulled comparison file differs from manifest: {relative}")
        elif remote_path.name == "artifact_manifest.json":
            manifest = _decode_json_object_bytes(payload, context="pulled registered-comparison manifest")
            if manifest.get("format") != "ntl_r06a_wave2_e8_comparison_artifact_manifest_v1":
                raise DataContractError("pulled registered-comparison manifest format differs")
            files = manifest.get("files")
            if not isinstance(files, list):
                raise DataContractError("pulled registered-comparison manifest has no file list")
            for record in files:
                if not isinstance(record, Mapping):
                    raise DataContractError("pulled registered-comparison manifest record is malformed")
                try:
                    size_bytes = int(record.get("size_bytes", -1))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataContractError("pulled registered-comparison manifest record has invalid size") from exc
                source = (remote_path.parent / str(record.get("path", ""))).as_posix()
                source_bytes = pulled_bytes.get(source)
                if source_bytes is None or len(source_bytes) != size_bytes or _sha256_bytes(source_bytes) != record.get("sha256"):
                    raise DataContractError("pulled registered-comparison file differs from manifest")
    summary_path_remote = str(finalizer_report.get("summary_metrics_csv_path", ""))
    paired_path_remote = str(finalizer_report.get("paired_bootstrap_csv_path", ""))
    try:
        metrics_local = pulled[summary_path_remote]
        paired_local = pulled[paired_path_remote]
    except KeyError as exc:
        raise DataContractError("pulled E8 inventory omitted metrics or paired bootstrap CSV") from exc
    summary = {
        "format": "ntl_r06a_wave2_e8_local_summary_v1",
        **_scope_metadata(),
        "attempt_id": attempt_id,
        "status": finalizer_report.get("status"),
        "metrics": finalizer_report.get("metrics"),
        "comparisons": finalizer_report.get("comparisons"),
        "timing": finalizer_report.get("timing"),
        "registered_manifest_sha256": finalizer_report.get("registered_manifest_sha256"),
        "pulled_artifacts": [
            {"path": path.relative_to(project_root).as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
            for path in pulled.values()
        ],
    }
    artifact_root = project_root / "research/NTL-R06A/artifacts"
    _write_exclusive_local_artifact(artifact_root / "wave2_e8_summary.json", _json_payload(summary))
    _write_exclusive_local_artifact(artifact_root / "wave2_e8_metrics.csv", metrics_local.read_bytes())
    _write_exclusive_local_artifact(artifact_root / "wave2_e8_paired_bootstrap.csv", paired_local.read_bytes())
    return {
        "local_run_root": str(local_root),
        "local_summary_path": str(artifact_root / "wave2_e8_summary.json"),
        "local_metrics_csv_path": str(artifact_root / "wave2_e8_metrics.csv"),
        "local_paired_bootstrap_csv_path": str(artifact_root / "wave2_e8_paired_bootstrap.csv"),
        "pulled_artifact_count": len(pulled),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }


def _cli_json_rows(value: Any, *, key: str) -> list[Mapping[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        rows = value.get(key, value.get("items", value.get("data", [])))
        if isinstance(rows, list):
            return [item for item in rows if isinstance(item, Mapping)]
    raise DataContractError(f"Modal CLI {key} response is not a JSON row list")


def _read_modal_drain_snapshot(
    executable: str,
    *,
    command_timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run both read-only list commands independently so one failure cannot skip the other."""
    if not math.isfinite(command_timeout_seconds) or command_timeout_seconds < 30.0:
        raise DataContractError("each Modal drain CLI attempt must have a timeout of at least 30 seconds")
    snapshot: dict[str, Any] = {"containers": None, "apps": None, "errors": {}}
    for key, command in (
        ("containers", [executable, "container", "list", "--json"]),
        ("apps", [executable, "app", "list", "--json"]),
    ):
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=command_timeout_seconds,
            )
            snapshot[key] = _cli_json_rows(json.loads(result.stdout), key=key)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, DataContractError) as exc:
            snapshot["errors"][key] = f"{type(exc).__name__}: {exc}"
    return snapshot


def wait_for_modal_container_drain(
    *,
    timeout_seconds: float = 120.0,
    poll_seconds: float = 2.0,
    cli_path: str | None = None,
    verify_post_exit: bool = False,
) -> dict[str, Any]:
    """Verify the E8 containers drained, allowing only this caller's ephemeral app before CLI exit."""
    timeout_seconds = float(timeout_seconds)
    poll_seconds = float(poll_seconds)
    if (
        not math.isfinite(timeout_seconds) or timeout_seconds < 90.0
        or not math.isfinite(poll_seconds) or poll_seconds <= 0
    ):
        raise DataContractError("Modal drain timeout must be at least 90 seconds and polling must be positive")
    executable = cli_path or os.environ.get("MODAL_CLI") or shutil.which("modal")
    if not executable:
        raise DataContractError("Modal CLI is required to verify the post-job container drain")
    deadline = time.monotonic() + timeout_seconds
    terminal_states = {"completed", "stopped", "terminated", "deleted", "inactive", "done"}
    last: dict[str, Any] = {"containers": [], "apps": [], "errors": {}}
    while time.monotonic() <= deadline:
        # Each command gets a full >=30s bound. Start a pair only if the total deadline
        # can still accommodate both attempts; this keeps the overall wait bounded.
        if deadline - time.monotonic() < 60.0:
            break
        snapshot = _read_modal_drain_snapshot(executable, command_timeout_seconds=30.0)
        last = snapshot
        if not snapshot["errors"]:
            containers = snapshot["containers"] or []
            apps = snapshot["apps"] or []
            matching_containers = [
                row for row in containers
                if any(str(row.get(key, "")) == APP_NAME for key in ("app_name", "app", "name", "description"))
            ]
            active_containers = [
                row for row in containers
                if str(row.get("state", row.get("status", "active"))).casefold() not in terminal_states
            ]
            app_rows = [
                row for row in apps
                if any(str(row.get(key, "")) == APP_NAME for key in ("app_name", "app", "name", "description"))
            ]
            app_states = {
                id(row): str(row.get("state", row.get("status", ""))).strip().casefold()
                for row in app_rows
            }
            deployed_apps = [
                row for row in app_rows
                if app_states[id(row)] in {"deployed", "published"}
                or bool(row.get("is_deployed", False))
                or bool(row.get("deployed", False))
            ]
            active_apps = [
                row for row in app_rows
                if int(row.get("tasks", 0) or 0) != 0
                or app_states[id(row)] not in terminal_states
                or app_states[id(row)] == "ephemeral"
                or bool(row.get("ephemeral", False))
                or bool(row.get("is_ephemeral", False))
            ]
            ephemeral_callers = [row for row in active_apps if app_states[id(row)] == "ephemeral"]
            stale_active_apps = [row for row in active_apps if row not in ephemeral_callers]
            caller_pending = (
                not verify_post_exit
                and len(ephemeral_callers) == 1
                and not stale_active_apps
                and not deployed_apps
            )
            last = {
                "containers": matching_containers,
                "active_containers": active_containers,
                "apps": app_rows,
                "active_apps": active_apps,
                "deployed_apps": deployed_apps,
                "stale_active_apps": stale_active_apps,
                "ephemeral_caller_apps_pending_cli_exit": len(ephemeral_callers),
                "errors": {},
            }
            if verify_post_exit and (active_apps or deployed_apps or active_containers):
                raise DataContractError(
                    "post-exit Modal drain verification found active app/container state "
                    f"for {APP_NAME}: {last}"
                )
            if not active_containers and not deployed_apps and not stale_active_apps:
                if not active_apps:
                    return {
                        "status": "DRAINED",
                        "app_name": APP_NAME,
                        "container_count": 0,
                        "active_container_count": 0,
                        "deployed_app_count": 0,
                        "active_app_count": 0,
                        "ephemeral_caller_apps_pending_cli_exit": 0,
                        "verification_mode": "post_exit" if verify_post_exit else "in_process",
                    }
                if caller_pending:
                    return {
                        "status": "EPHEMERAL_CALLER_PENDING_CLI_EXIT",
                        "app_name": APP_NAME,
                        "container_count": len(matching_containers),
                        "active_container_count": 0,
                        "deployed_app_count": 0,
                        "active_app_count": 1,
                        "ephemeral_caller_apps_pending_cli_exit": 1,
                        "verification_mode": "in_process",
                    }
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(poll_seconds, remaining))
    raise TimingBudgetExceeded(
        f"Modal drain verification did not pass for {APP_NAME}; state={last}"
    )


def _checked_cpu_rate() -> float:
    raw = os.environ.get("MODAL_CPU_USD_PER_CORE_HOUR")
    if raw is None:
        raise DataContractError(
            "set MODAL_CPU_USD_PER_CORE_HOUR from the active account before dispatch"
        )
    try:
        value = float(raw)
    except ValueError as exc:
        raise DataContractError("MODAL_CPU_USD_PER_CORE_HOUR is not numeric") from exc
    if not math.isfinite(value) or value <= 0:
        raise DataContractError("MODAL_CPU_USD_PER_CORE_HOUR must be positive and finite")
    return value


def _parse_utc(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise DataContractError("Modal balance ledger lacks a timestamped UI observation")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataContractError("Modal UI balance timestamp is invalid") from exc
    if result.tzinfo is None:
        raise DataContractError("Modal UI balance timestamp must include a timezone")
    return result.astimezone(timezone.utc)


def _is_wave2_cost_record(record: Mapping[str, Any]) -> bool:
    track = str(record.get("wave2_track", "")).casefold()
    app_name = str(record.get("app_name", record.get("app", ""))).casefold()
    experiment = str(record.get("experiment", "")).casefold()
    diagnostic = str(record.get("diagnostic_tag", "")).casefold()
    job_id = str(record.get("job_id", "")).casefold()
    return (
        track.startswith("e")
        or "wave2" in app_name
        or "wave2" in experiment
        or "wave2" in job_id
        or diagnostic.startswith("wave2")
    )


_LEDGER_TIME_KEYS = (
    "end_time_utc", "completed_at_utc", "end_time_iso", "started_at_utc", "start_time_iso",
)
_RAW_FORMULA_COST_KEYS = (
    "raw_gpu_formula_usd", "formula_cost_usd", "estimated_gpu_cost_usd",
    "estimated_cost_usd", "gpu_formula_usd",
)
_RESERVED_FORMULA_COST_KEYS = (
    "gpu_formula_with_15pct_reserve_usd", "estimated_cost_with_15_percent_reserve_usd",
    "estimated_cost_with_15pct_reserve_usd", "estimated_cost_with_reserve_usd",
)
_CPU_COST_KEYS = ("cpu_cost_estimate_usd", "cpu_cost_usd", "estimated_cpu_cost_usd")
_EXPLICIT_REAL_COST_KEYS = ("real_cost_estimate_usd", "real_cost_usd")


def _ledger_record_timestamp(record: Mapping[str, Any]) -> datetime | None:
    """Return the first recognized ledger timestamp, or None when absent/invalid."""
    for key in _LEDGER_TIME_KEYS:
        raw = record.get(key)
        if raw is None or raw == "":
            continue
        try:
            return _parse_utc(raw)
        except DataContractError:
            # An invalid timestamp is conservatively treated as post-observation below.
            return None
    return None


def _ledger_identity_pair(record: Mapping[str, Any]) -> tuple[str, str] | None:
    identifier = record.get("job_id") or record.get("task_id")
    if identifier is None or identifier == "":
        return None
    for key in _LEDGER_TIME_KEYS:
        raw = record.get(key)
        if raw is None or raw == "":
            continue
        try:
            timestamp = _parse_utc(raw).isoformat()
        except DataContractError:
            timestamp = f"unparsed:{raw}"
        return str(identifier), timestamp
    return None


def _all_ledger_cost_rows(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read every track from jobs and runs, deduping only exact ID/timestamp pairs."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for collection_name in ("jobs", "runs"):
        collection = ledger.get(collection_name, [])
        if not isinstance(collection, list):
            raise DataContractError(f"Modal ledger {collection_name} must be a list")
        for record in collection:
            if not isinstance(record, Mapping):
                continue
            pair = _ledger_identity_pair(record)
            if pair is not None and pair in seen:
                continue
            if pair is not None:
                seen.add(pair)
            rows.append(dict(record))
    return rows


def _ledger_cost_rows(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return deduplicated Wave-2 rows for this track's cumulative formula budgets."""
    return [row for row in _all_ledger_cost_rows(ledger) if _is_wave2_cost_record(row)]


def _ledger_nonnegative_value(record: Mapping[str, Any], *keys: str) -> float:
    raw = 0.0
    for key in keys:
        if record.get(key) is not None:
            raw = record[key]
            break
    try:
        result = float(raw or 0.0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataContractError(f"Modal ledger cost field is not numeric: {keys[0]}") from exc
    if not math.isfinite(result) or result < 0:
        raise DataContractError(f"Modal ledger cost field must be finite and non-negative: {keys[0]}")
    return result


def _ledger_formula_cost(record: Mapping[str, Any]) -> float:
    """Extract raw formula cost, with historical generic aliases as fallbacks."""
    raw_keys = (*_RAW_FORMULA_COST_KEYS, *_RESERVED_FORMULA_COST_KEYS,
                "estimated_cost_with_25_percent_reserve_usd")
    return _ledger_nonnegative_value(record, *raw_keys)


def _record_is_after_observation(record: Mapping[str, Any], observed: datetime) -> bool:
    timestamp = _ledger_record_timestamp(record)
    # Missing or unparseable times are conservatively charged to the observed balance.
    return timestamp is None or timestamp > observed


def _post_observation_real_cost(record: Mapping[str, Any]) -> float:
    raw_formula = _ledger_nonnegative_value(record, *_RAW_FORMULA_COST_KEYS)
    has_reserve_formula = any(record.get(key) is not None for key in _RESERVED_FORMULA_COST_KEYS)
    if has_reserve_formula:
        reserve_formula = _ledger_nonnegative_value(record, *_RESERVED_FORMULA_COST_KEYS)
    else:
        reserve_formula = raw_formula * 1.15
    # CPU fields represent their supplied estimate directly. When no CPU or reserve
    # field exists they default to zero; no unrecorded CPU spend is inferred.
    cpu_cost = _ledger_nonnegative_value(record, *_CPU_COST_KEYS)
    explicit_real = _ledger_nonnegative_value(record, *_EXPLICIT_REAL_COST_KEYS)
    estimate = max(
        explicit_real,
        reserve_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + cpu_cost,
    )
    if not math.isfinite(estimate) or estimate < 0:
        raise DataContractError("Modal post-observation real cost must be finite and non-negative")
    return estimate


def modal_ledger_state(
    ledger: Mapping[str, Any],
    *,
    now: datetime | None = None,
    max_age_seconds: int = BALANCE_SNAPSHOT_MAX_AGE_SECONDS,
) -> dict[str, Any]:
    """Validate the fresh real UI balance and derive cumulative Wave-2 costs."""
    profiles = ledger.get("profiles")
    profile = profiles.get("modal_new_01") if isinstance(profiles, Mapping) else None
    if not isinstance(profile, Mapping) or profile.get("status") != "ACTIVE":
        raise DataContractError("Modal cost ledger has no ACTIVE modal_new_01 balance record")
    observed = _parse_utc(profile.get("real_ui_observed_at_iso"))
    clock = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    age = (clock - observed).total_seconds()
    if age < 0 or age > max_age_seconds:
        raise DataContractError(
            f"Modal UI balance snapshot is stale or future-dated ({age:.0f}s; max {max_age_seconds}s)"
        )
    try:
        real_spent = float(profile["real_ui_spent_usd"])
        remaining = float(profile["real_ui_remaining_credit_usd"])
        wave2_cap = float(profile.get("wave2_formula_budget_cap_usd", WAVE2_FORMULA_BUDGET_CAP_USD))
        soft_stop = float(profile.get("wave2_real_spend_soft_stop_usd", REAL_SPEND_SOFT_STOP_USD))
    except (KeyError, TypeError, ValueError) as exc:
        raise DataContractError("Modal cost ledger UI balance values are incomplete") from exc
    if not all(math.isfinite(value) and value >= 0 for value in (real_spent, remaining, wave2_cap, soft_stop)):
        raise DataContractError("Modal cost ledger UI balance values must be finite and non-negative")
    rows = _ledger_cost_rows(ledger)
    all_rows = _all_ledger_cost_rows(ledger)
    row_costs = [_ledger_formula_cost(row) for row in rows]
    wave2_spent = sum(row_costs)
    post_observation_wave2_formula_spend = sum(
        _ledger_formula_cost(row)
        for row in rows
        if _record_is_after_observation(row, observed)
    )
    post_observation_real_spend = sum(
        _post_observation_real_cost(row)
        for row in all_rows
        if _record_is_after_observation(row, observed)
    )
    e8_rows = [
        row for row in rows
        if str(row.get("wave2_track", "")).casefold() == "e8"
        or str(row.get("app_name", row.get("app", ""))) == APP_NAME
        or str(row.get("experiment", "")).casefold().startswith("r06a_wave2_e8")
    ]
    e8_spent = sum(_ledger_formula_cost(row) for row in e8_rows)
    cpu_core_seconds = sum(_ledger_nonnegative_value(row, "cpu_core_seconds") for row in e8_rows)
    a10_seconds = sum(_ledger_nonnegative_value(row, "a10_seconds", "gpu_wall_seconds") for row in e8_rows)
    explicit_so_far = ledger.get("wave2_formula_so_far_usd", 0.0)
    try:
        explicit_spent = float(explicit_so_far or 0.0)
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal ledger cumulative Wave-2 formula spend is invalid") from exc
    if not math.isfinite(explicit_spent) or explicit_spent < 0:
        raise DataContractError("Modal ledger cumulative Wave-2 formula spend must be finite and non-negative")
    wave2_spent = max(wave2_spent, explicit_spent)
    return {
        "balance_observed_at_utc": observed.isoformat(),
        "balance_age_seconds": age,
        "real_ui_spent_usd": real_spent,
        "real_ui_remaining_credit_usd": remaining,
        "post_observation_wave2_formula_spend_usd": post_observation_wave2_formula_spend,
        "post_observation_real_spend_usd": post_observation_real_spend,
        "estimated_remaining_credit_after_ledger_usd": remaining - post_observation_real_spend,
        "estimated_real_spent_after_ledger_usd": real_spent + post_observation_real_spend,
        "wave2_formula_so_far_usd": wave2_spent,
        "wave2_formula_cap_usd": min(wave2_cap, WAVE2_FORMULA_BUDGET_CAP_USD),
        "soft_stop_usd": min(soft_stop, REAL_SPEND_SOFT_STOP_USD),
        "e8_formula_spent_usd": e8_spent,
        "e8_cpu_core_seconds": cpu_core_seconds,
        "e8_a10_seconds": a10_seconds,
        "e8_rows": len(e8_rows),
    }


def enforce_modal_dispatch_gate(
    *,
    planned_usd: float,
    cpu_rate_usd_per_core_hour: float,
    projected_cpu_core_seconds: float,
    projected_a10_seconds: float,
    peak_reserved_gib: float,
    project_root: Path = PROJECT_ROOT,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fail closed on fresh balance, cumulative credits, CPU, A10, and memory."""
    try:
        ledger = json.loads((project_root / MODAL_LEDGER_RELATIVE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read required Modal cost ledger {MODAL_LEDGER_RELATIVE}") from exc
    if not isinstance(ledger, Mapping):
        raise DataContractError("Modal cost ledger root must be an object")
    state = modal_ledger_state(ledger, now=now)
    planned = float(planned_usd)
    if not math.isfinite(planned) or planned < 0:
        raise DataContractError("planned Wave-2 charge must be finite and non-negative")
    cpu_rate = float(cpu_rate_usd_per_core_hour)
    if not math.isfinite(cpu_rate) or cpu_rate <= 0:
        raise DataContractError("CPU rate must be finite and positive")
    if state["e8_formula_spent_usd"] + planned > TOTAL_COST_CAP_USD:
        raise TimingBudgetExceeded(
            f"cumulative E8 formula spend exceeds ${TOTAL_COST_CAP_USD:.2f}"
        )
    if state["wave2_formula_so_far_usd"] + planned > state["wave2_formula_cap_usd"]:
        raise TimingBudgetExceeded("planned E8 charge exceeds the cumulative Wave-2 formula cap")
    reserve_balance = max(
        REAL_SPEND_ANCHOR_USD,
        state["estimated_real_spent_after_ledger_usd"],
    )
    projected_real_spend = reserve_balance + BALANCE_RESERVE_MULTIPLIER * planned
    projected_remaining_credit = (
        state["estimated_remaining_credit_after_ledger_usd"]
        - BALANCE_RESERVE_MULTIPLIER * planned
    )
    if projected_real_spend >= state["soft_stop_usd"] or projected_remaining_credit < 0:
        raise TimingBudgetExceeded("reserve-inclusive Modal balance gate reaches the $27.50 soft stop")
    cpu_projection = float(projected_cpu_core_seconds)
    a10_projection = float(projected_a10_seconds)
    peak = float(peak_reserved_gib)
    if not all(math.isfinite(value) and value >= 0 for value in (cpu_projection, a10_projection, peak)):
        raise DataContractError("E8 timing and memory projections must be finite and non-negative")
    cpu_total = state["e8_cpu_core_seconds"] + cpu_projection
    a10_total = state["e8_a10_seconds"] + a10_projection
    if cpu_cost_usd(cpu_total, cpu_rate_usd_per_core_hour=cpu_rate) > CPU_COST_CAP_USD:
        raise TimingBudgetExceeded(
            f"cumulative E8 CPU projection exceeds ${CPU_COST_CAP_USD:.2f}"
        )
    if a10_total > A10_SECONDS_CAP:
        raise TimingBudgetExceeded("cumulative E8 A10 projection exceeds 2,180 seconds")
    if peak > MAX_RESERVED_GIB:
        raise TimingBudgetExceeded("E8 peak reserved memory exceeds 21 GiB")
    return state | {
        "planned_usd": planned,
        "projected_cpu_core_seconds_with_history": cpu_total,
        "projected_a10_seconds_with_history": a10_total,
        "reserve_adjusted_real_spend_usd": reserve_balance,
        "projected_real_spend_usd": projected_real_spend,
        "projected_remaining_credit_usd": projected_remaining_credit,
    }


def _append_modal_call_cost(
    *,
    job_name: str,
    started_at: datetime,
    ended_at: datetime,
    status: str,
    resource: str,
    cpu_rate_usd_per_core_hour: float,
    wall_seconds: float,
    cpu_core_seconds: float = 0.0,
    a10_seconds: float = 0.0,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Append a completed or failed remote call, atomically, to the shared ledger."""
    ledger_path = project_root / MODAL_LEDGER_RELATIVE
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("cannot append E8 call because the Modal ledger is unavailable") from exc
    measured = (float(wall_seconds), float(cpu_core_seconds), float(a10_seconds))
    cpu_rate = float(cpu_rate_usd_per_core_hour)
    if (
        not all(math.isfinite(value) and value >= 0 for value in measured)
        or not math.isfinite(cpu_rate) or cpu_rate <= 0
        or resource not in {"cpu", "a10"}
        or ended_at < started_at
    ):
        raise DataContractError("cannot append non-finite or invalid E8 cost measurements")
    formula_cost = (
        cpu_cost_usd(cpu_core_seconds, cpu_rate_usd_per_core_hour=cpu_rate_usd_per_core_hour)
        if resource == "cpu"
        else a10_seconds / 3600.0 * A10_USD_PER_HOUR
    )
    record = {
        "job_id": f"{APP_NAME}:{uuid.uuid4().hex}",
        "app_name": APP_NAME,
        "experiment": "R06A_WAVE2_E8_fingerprints",
        "wave2_track": "E8",
        "diagnostic_tag": job_name,
        "profile": "modal_new_01",
        "resource": resource,
        "gpu_type": "A10" if resource == "a10" else None,
        "hourly_rate_usd": A10_USD_PER_HOUR if resource == "a10" else cpu_rate_usd_per_core_hour,
        "formula_cost_usd": formula_cost,
        "estimated_cost_with_25_percent_reserve_usd": formula_cost * BALANCE_RESERVE_MULTIPLIER,
        "wall_seconds": max(0.0, float(wall_seconds)),
        "cpu_wall_seconds": max(0.0, float(wall_seconds)) if resource == "cpu" else 0.0,
        "cpu_core_seconds": max(0.0, float(cpu_core_seconds)),
        "gpu_wall_seconds": max(0.0, float(a10_seconds)),
        "a10_seconds": max(0.0, float(a10_seconds)),
        "start_time_iso": started_at.astimezone(timezone.utc).isoformat(),
        "end_time_iso": ended_at.astimezone(timezone.utc).isoformat(),
        "status": status,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }
    ledger.setdefault("jobs", []).append(record)
    try:
        previous_wave2_total = float(ledger.get("wave2_formula_so_far_usd", 0.0) or 0.0)
    except (TypeError, ValueError) as exc:
        raise DataContractError("cannot append E8 cost to an invalid Wave-2 formula total") from exc
    if not math.isfinite(previous_wave2_total) or previous_wave2_total < 0:
        raise DataContractError("cannot append E8 cost to a non-finite Wave-2 formula total")
    observed_wave2_total = sum(
        _ledger_formula_cost(row)
        for row in _ledger_cost_rows(ledger)
    )
    ledger["wave2_formula_so_far_usd"] = max(previous_wave2_total + formula_cost, observed_wave2_total)
    ledger["updated_at_iso"] = ended_at.astimezone(timezone.utc).isoformat()
    payload = (json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=ledger_path.parent, prefix=".modal_cost_ledger_e8.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, ledger_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return record


def _invoke_modal_checked(
    remote_function: Any,
    *args: Any,
    job_name: str,
    resource: str,
    cpu_rate_usd_per_core_hour: float,
    planned_usd: float,
    projected_cpu_core_seconds: float,
    projected_a10_seconds: float,
    peak_reserved_gib: float = 0.0,
    project_root: Path = PROJECT_ROOT,
    **kwargs: Any,
) -> Any:
    """Gate, invoke, and ledger-record every Modal call, including exceptions."""
    enforce_modal_dispatch_gate(
        planned_usd=planned_usd,
        cpu_rate_usd_per_core_hour=cpu_rate_usd_per_core_hour,
        projected_cpu_core_seconds=projected_cpu_core_seconds,
        projected_a10_seconds=projected_a10_seconds,
        peak_reserved_gib=peak_reserved_gib,
        project_root=project_root,
    )
    started_at = datetime.now(timezone.utc)
    clock = time.perf_counter()
    status = "FAILED"
    wall_seconds = 0.0
    cpu_core_seconds = 0.0
    a10_seconds = 0.0
    result = None
    try:
        result = remote_function.remote(*args, **kwargs)
        client_wall = time.perf_counter() - clock
        if resource == "cpu":
            wall_seconds = float(result.get("cpu_wall_seconds", client_wall))
            cpu_core_seconds = float(result.get("cpu_core_seconds", wall_seconds * MODAL_CPU_CORES))
        else:
            wall_seconds = float(result.get("gpu_invocation_wall_seconds", client_wall))
            a10_seconds = wall_seconds
        if not all(
            math.isfinite(value) and value >= 0
            for value in (wall_seconds, cpu_core_seconds, a10_seconds)
        ):
            raise DataContractError("Modal returned non-finite or negative E8 timing measurements")
        status = "COMPLETED"
        return result
    except BaseException:
        client_wall = time.perf_counter() - clock
        wall_seconds = client_wall
        if resource == "cpu":
            cpu_core_seconds = client_wall * MODAL_CPU_CORES
        else:
            a10_seconds = client_wall
        raise
    finally:
        _append_modal_call_cost(
            job_name=job_name,
            started_at=started_at,
            ended_at=datetime.now(timezone.utc),
            status=status,
            resource=resource,
            cpu_rate_usd_per_core_hour=cpu_rate_usd_per_core_hour,
            wall_seconds=wall_seconds,
            cpu_core_seconds=cpu_core_seconds,
            a10_seconds=a10_seconds,
            project_root=project_root,
        )


def _commit_cpu_job_result(result: Mapping[str, Any], started: float) -> dict[str, Any]:
    """Include the durable Volume flush in CPU wall and core-second accounting."""
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    elapsed = time.perf_counter() - started
    if elapsed > CHUNK_EXIT_SECONDS:
        raise TimingBudgetExceeded(
            f"E8 CPU invocation exceeded the {CHUNK_EXIT_SECONDS}s hard exit"
        )
    timed = dict(result)
    timed["cpu_wall_seconds"] = elapsed
    timed["cpu_core_seconds"] = elapsed * MODAL_CPU_CORES
    return timed


def _read_current_e8_ledger_state(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    try:
        ledger = json.loads((project_root / MODAL_LEDGER_RELATIVE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("cannot read the required Modal cost ledger") from exc
    if not isinstance(ledger, Mapping):
        raise DataContractError("Modal cost ledger root must be an object")
    return modal_ledger_state(ledger)


def _run_modal_wave2_e8_body(
    reuse_cached_a10_features: bool = False,
) -> dict[str, Any]:
    """Execute E8 serially behind fresh balance and cumulative timing gates."""
    cpu_rate = _checked_cpu_rate()
    attempt_id = uuid.uuid4().hex
    max_cpu_core_seconds = CPU_COST_CAP_USD / cpu_rate * 3600.0

    def state() -> dict[str, Any]:
        return _read_current_e8_ledger_state()

    def dispatch(
        remote_function: Any,
        *args: Any,
        job_name: str,
        resource: str = "cpu",
        cpu_projection: float | None = None,
        a10_projection: float | None = None,
        peak: float = 0.0,
        **remote_kwargs: Any,
    ) -> Any:
        current = state()
        return _invoke_modal_checked(
            remote_function,
            *args,
            job_name=job_name,
            resource=resource,
            cpu_rate_usd_per_core_hour=cpu_rate,
            planned_usd=max(0.0, TOTAL_COST_CAP_USD - current["e8_formula_spent_usd"]),
            projected_cpu_core_seconds=(
                max(0.0, max_cpu_core_seconds - current["e8_cpu_core_seconds"])
                if cpu_projection is None else cpu_projection
            ),
            projected_a10_seconds=(
                (
                    0.0
                    if reuse_cached_a10_features
                    else max(0.0, A10_SECONDS_CAP - current["e8_a10_seconds"])
                )
                if a10_projection is None else a10_projection
            ),
            peak_reserved_gib=peak,
            **remote_kwargs,
        )

    # Reserve only the unused portions of the cumulative CPU and A10 ceilings.
    cache_result = dispatch(
        ensure_e8_snapshots,
        job_name="ensure_e8_snapshots",
    )
    tokenizer_manifest_sha = str(cache_result["tokenizer_manifest_sha256"])
    e8a_feature_result = dispatch(
        build_e8a_feature_cache,
        job_name="build_e8a_feature_cache",
        reuse_cached_a10_features=reuse_cached_a10_features,
    )
    e8a_feature_digest = str(e8a_feature_result["feature_config_digest"])
    e8a_fold0 = dispatch(
        run_e8a_outer_fold, 0, attempt_id, e8a_feature_digest,
        job_name="e8a_outer_fold_0",
    )
    alignment_result = dispatch(
        audit_e8b_alignment,
        job_name="audit_e8b_alignment",
        reuse_cached_a10_features=reuse_cached_a10_features,
    )

    full_pass_results: list[dict[str, Any]] = []
    preflight_results: list[dict[str, Any]] = []
    full_projection = 0.0
    peak = 0.0
    if not reuse_cached_a10_features:
        # Each A10 probe includes model load and scoring, must finish within 300s,
        # and reserves the full remaining A10 budget until the two projections exist.
        preflight8 = dispatch(
            cross_scale_preflight_qwen8_a10,
            job_name="preflight_qwen8_a10",
            resource="a10",
            a10_projection=max(0.0, A10_SECONDS_CAP - state()["e8_a10_seconds"]),
            peak=MAX_RESERVED_GIB,
        )
        preflight17 = dispatch(
            cross_scale_preflight_qwen17_a10,
            job_name="preflight_qwen17_a10",
            resource="a10",
            a10_projection=max(0.0, A10_SECONDS_CAP - state()["e8_a10_seconds"]),
            peak=MAX_RESERVED_GIB,
        )
        preflight_results = [preflight8, preflight17]
        full_projection = (
            float(preflight8["projected_full_pass_seconds"])
            + float(preflight17["projected_full_pass_seconds"])
        )
        current = state()
        if current["e8_a10_seconds"] + full_projection > A10_SECONDS_CAP:
            raise TimingBudgetExceeded(
                f"E8 measured A10 probes plus both full-pass projections "
                f"{current['e8_a10_seconds'] + full_projection:.1f}s exceed {A10_SECONDS_CAP}s"
            )
        peak = max(float(preflight8["peak_reserved_gib"]), float(preflight17["peak_reserved_gib"]))
        enforce_modal_dispatch_gate(
            planned_usd=max(0.0, TOTAL_COST_CAP_USD - current["e8_formula_spent_usd"]),
            cpu_rate_usd_per_core_hour=cpu_rate,
            projected_cpu_core_seconds=max(0.0, max_cpu_core_seconds - current["e8_cpu_core_seconds"]),
            projected_a10_seconds=full_projection,
            peak_reserved_gib=peak,
        )
        for model_key, estimate, remote_function in (
            ("qwen3_8b_base", preflight8, extract_qwen8_a10),
            ("qwen3_1p7b_base", preflight17, extract_qwen17_a10),
        ):
            remaining_full = float(estimate["projected_full_pass_seconds"])
            if model_key == "qwen3_8b_base":
                remaining_full += float(preflight17["projected_full_pass_seconds"])
            result = dispatch(
                remote_function, attempt_id,
                job_name=f"extract_{model_key}",
                resource="a10",
                a10_projection=remaining_full,
                peak=peak,
                remaining_a10_seconds=(
                    A10_SECONDS_CAP - state()["e8_a10_seconds"]
                ),
            )
            full_pass_results.append(result)
            peak = max(peak, float(result.get("peak_reserved_gib", peak)))
            if peak > MAX_RESERVED_GIB:
                raise TimingBudgetExceeded(f"measured E8b peak reservation {peak:.3f} GiB exceeds the cap")
            remaining_projection = float(preflight17["projected_full_pass_seconds"]) if model_key == "qwen3_8b_base" else 0.0
            if state()["e8_a10_seconds"] + remaining_projection > A10_SECONDS_CAP:
                raise TimingBudgetExceeded("measured E8b A10 work leaves no admitted time for the next pass")

    e8b_feature_result = dispatch(
        build_e8b_feature_cache,
        job_name="build_e8b_feature_cache",
        peak=peak,
        reuse_cached_a10_features=reuse_cached_a10_features,
    )
    e8b_feature_digest = str(e8b_feature_result["feature_config_digest"])
    e8b_fold0 = dispatch(
        run_e8b_outer_fold, 0, attempt_id, e8b_feature_digest,
        job_name="e8b_outer_fold_0",
        peak=peak,
    )
    e8a_per_fold = float(e8a_fold0["cpu_core_seconds"])
    e8b_per_fold = float(e8b_fold0["cpu_core_seconds"])
    cpu_state_after_fold0 = state()
    future_cpu = 4.0 * (e8a_per_fold + e8b_per_fold) + CPU_AGGREGATE_RESERVE_CORE_SECONDS
    enforce_modal_dispatch_gate(
        planned_usd=max(0.0, TOTAL_COST_CAP_USD - cpu_state_after_fold0["e8_formula_spent_usd"]),
        cpu_rate_usd_per_core_hour=cpu_rate,
        projected_cpu_core_seconds=future_cpu,
        projected_a10_seconds=0.0,
        peak_reserved_gib=peak,
    )
    fold_results = {
        "e8a": [e8a_fold0],
        "e8b": [e8b_fold0["paired"]],
        "single_scale_control": [e8b_fold0["single_scale_control"]],
    }
    for fold in range(1, 5):
        remaining_folds = 5 - fold
        remaining_cpu = remaining_folds * (e8a_per_fold + e8b_per_fold) + CPU_AGGREGATE_RESERVE_CORE_SECONDS
        current = state()
        enforce_modal_dispatch_gate(
            planned_usd=max(0.0, TOTAL_COST_CAP_USD - current["e8_formula_spent_usd"]),
            cpu_rate_usd_per_core_hour=cpu_rate,
            projected_cpu_core_seconds=remaining_cpu,
            projected_a10_seconds=0.0,
            peak_reserved_gib=peak,
        )
        e8a = dispatch(
            run_e8a_outer_fold, fold, attempt_id, e8a_feature_digest,
            job_name=f"e8a_outer_fold_{fold}",
            cpu_projection=remaining_cpu,
            peak=peak,
        )
        fold_results["e8a"].append(e8a)
        remaining_after_e8a = max(0.0, remaining_cpu - e8a_per_fold)
        e8b = dispatch(
            run_e8b_outer_fold, fold, attempt_id, e8b_feature_digest,
            job_name=f"e8b_outer_fold_{fold}",
            cpu_projection=remaining_after_e8a,
            peak=peak,
        )
        fold_results["e8b"].append(e8b["paired"])
        fold_results["single_scale_control"].append(e8b["single_scale_control"])

    aggregate_reports = []
    aggregate_reserve = CPU_AGGREGATE_RESERVE_CORE_SECONDS
    aggregate_spent = 0.0
    for key, experiment_id in (
        ("e8a", "E8a_B04_lexical_stylometry_fertility"),
        ("e8b", "E8b_qwen3_cross_scale_fingerprint"),
        ("single_scale_control", "E8b_qwen3_1p7b_single_scale_control"),
    ):
        digests = {str(item["config_digest"]) for item in fold_results[key]}
        if len(digests) != 1:
            raise DataContractError(f"{key} fold configuration digests differ")
        remaining = max(0.0, aggregate_reserve - aggregate_spent)
        report = dispatch(
            aggregate_oof, experiment_id, digests.pop(), attempt_id,
            job_name=f"aggregate_{key}",
            cpu_projection=remaining,
            peak=peak,
        )
        aggregate_reports.append(report)
        aggregate_spent += float(report["cpu_core_seconds"])

    current = state()
    precomparison_pull = pull_e8_precomparison_artifacts(
        fold_results,
        aggregate_reports,
        attempt_id=attempt_id,
        volume=MODEL_VOLUME,
    )
    timing_report = {
        "cpu_rate_usd_per_core_hour": cpu_rate,
        "cpu_cost_cap_usd": CPU_COST_CAP_USD,
        "a10_seconds_cap": A10_SECONDS_CAP,
        "a10_cost_cap_usd": A10_SECONDS_CAP / 3600.0 * A10_USD_PER_HOUR,
        "a10_rate_usd_per_hour": A10_USD_PER_HOUR,
        "max_reserved_gib": MAX_RESERVED_GIB,
        "snapshot_cpu": cache_result,
        "e8a_feature_cpu": e8a_feature_result,
        "e8b_alignment_cpu": alignment_result,
        "e8b_feature_cpu": e8b_feature_result,
        "e8b_preflight": preflight_results,
        "e8b_a10_passes": full_pass_results,
        "reused_cached_a10_features": reuse_cached_a10_features,
        "a10_summary": {
            "reused_cached_a10_features": reuse_cached_a10_features,
            "preflight_results": preflight_results,
            "full_pass_results": full_pass_results,
            "projected_a10_seconds": full_projection,
            "peak_reserved_gib": peak,
        },
        "measured_cpu_core_seconds_before_finalizer": current["e8_cpu_core_seconds"],
        "measured_a10_seconds_including_probe_load_pass_and_commit": current["e8_a10_seconds"],
        "cumulative_e8_formula_spend_before_finalizer_usd": current["e8_formula_spent_usd"],
        "reserved_cpu_core_seconds_for_aggregate_and_finalizer": CPU_AGGREGATE_RESERVE_CORE_SECONDS,
        "precomparison_artifact_pull": precomparison_pull,
    }
    finalizer_report = dispatch(
        finalize_e8_registered_comparisons,
        attempt_id,
        aggregate_reports,
        timing_report,
        job_name="finalize_e8_registered_comparisons",
        cpu_projection=max(0.0, aggregate_reserve - aggregate_spent),
        peak=peak,
    )
    local_artifact_report = pull_e8_artifacts_to_local(
        finalizer_report,
        attempt_id=attempt_id,
        volume=MODEL_VOLUME,
    )
    final_state = state()
    final_gate = enforce_timing_cost_gate(
        projected_cpu_core_seconds=final_state["e8_cpu_core_seconds"],
        cpu_rate_usd_per_core_hour=cpu_rate,
        projected_a10_seconds=final_state["e8_a10_seconds"],
        peak_reserved_gib=peak,
    )
    return {
        "status": "COMPLETED_LOCAL_RESEARCH_ONLY",
        "attempt_id": attempt_id,
        "reused_cached_a10_features": reuse_cached_a10_features,
        "cache": cache_result,
        "e8a_feature_cache": e8a_feature_result,
        "e8b_tokenizer_alignment": alignment_result,
        "e8b_preflight": preflight_results,
        "e8b_gpu_passes": full_pass_results,
        "a10_summary": {
            "reused_cached_a10_features": reuse_cached_a10_features,
            "preflight_results": preflight_results,
            "full_pass_results": full_pass_results,
            "projected_a10_seconds": full_projection,
            "measured_a10_seconds": final_state["e8_a10_seconds"],
            "peak_reserved_gib": peak,
        },
        "e8b_feature_cache": e8b_feature_result,
        "outer_folds": fold_results,
        "aggregates": aggregate_reports,
        "registered_comparisons": finalizer_report,
        "local_artifact_retrieval": local_artifact_report,
        "precomparison_artifact_retrieval": precomparison_pull,
        "timing_cost_gate": final_gate,
        "actual_cpu_cost_usd": cpu_cost_usd(
            final_state["e8_cpu_core_seconds"], cpu_rate_usd_per_core_hour=cpu_rate,
        ),
        "a10_seconds_including_probes_load_pass_and_commit": final_state["e8_a10_seconds"],
        "tokenizer_manifest_sha256": tokenizer_manifest_sha,
        **_scope_metadata(),
    }


def _run_modal_wave2_e8(reuse_cached_a10_features: bool = False) -> dict[str, Any]:
    """Run E8 and always perform bounded read-only Modal drain checks."""
    operation_error: BaseException | None = None
    result: dict[str, Any] | None = None
    drain_report: dict[str, Any] | None = None
    try:
        result = _run_modal_wave2_e8_body(
            reuse_cached_a10_features=reuse_cached_a10_features,
        )
    except BaseException as exc:
        operation_error = exc
        raise
    finally:
        try:
            drain_report = wait_for_modal_container_drain()
        except BaseException as drain_error:
            if operation_error is None:
                raise
            if hasattr(operation_error, "add_note"):
                operation_error.add_note(f"Modal drain check also failed: {drain_error}")
    if result is None:
        raise DataContractError("E8 execution returned no result")
    result["container_drain"] = drain_report
    return result

def _attach_local_files(image: Any, *, image_kind: str) -> Any:
    """Mount only the exact whitelisted data and .py files under src/whatsllm."""
    if image_kind not in {"cpu", "a10"}:
        raise DataContractError("local image mount kind must be cpu or a10")
    manifest = build_upload_manifest(PROJECT_ROOT)
    local_paths = []
    seen = set()
    for item in manifest:
        if item.mount != f"explicit_{image_kind}_image_file" or item.relative_path in seen:
            continue
        seen.add(item.relative_path)
        local_paths.append((PROJECT_ROOT / item.relative_path, item.relative_path))
    for path, relative in local_paths:
        image = image.add_local_file(
            str(path),
            remote_path=f"/root/{relative}",
            copy=False,
        )
    return image


if modal is not None and not ({"--dry-run-manifest", "--verify-drained"} & set(sys.argv[1:])):  # pragma: no cover - Modal decorators execute in Modal CLI.
    app = modal.App(APP_NAME, include_source=False)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    _CPU_BASE = modal.Image.debian_slim(python_version="3.11").pip_install(
        "numpy==2.2.2",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "scipy==1.15.1",
        "scikit-learn==1.6.1",
        "huggingface_hub==0.30.2",
        "transformers==4.51.3",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25",
    ).env({"PYTHONPATH": MODAL_PYTHONPATH})
    _GPU_BASE = modal.Image.debian_slim(python_version="3.11").pip_install(
        "numpy==2.2.2",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "scipy==1.15.1",
        "scikit-learn==1.6.1",
        "huggingface_hub==0.30.2",
        "transformers==4.51.3",
        "torch==2.6.0",
        "accelerate==1.6.0",
        "safetensors==0.5.3",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25",
    ).env({"PYTHONPATH": MODAL_PYTHONPATH})
    if modal.is_local():
        _CPU_BASE = _attach_local_files(_CPU_BASE, image_kind="cpu")
        _GPU_BASE = _attach_local_files(_GPU_BASE, image_kind="a10")

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def ensure_e8_snapshots() -> dict[str, Any]:
        started = time.perf_counter()
        result = ensure_e8_snapshots_remote()
        return _commit_cpu_job_result(result, started)

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def build_e8a_feature_cache(reuse_cached_a10_features: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        result = _build_e8a_feature_cache_remote(
            reuse_cached_a10_features=reuse_cached_a10_features,
        )
        return _commit_cpu_job_result(result, started)

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def audit_e8b_alignment(reuse_cached_a10_features: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        result = _audit_e8b_alignment_remote(
            reuse_cached_a10_features=reuse_cached_a10_features,
        )
        return _commit_cpu_job_result(result, started)

    @app.function(image=_GPU_BASE, volumes={"/vol": MODEL_VOLUME}, **GPU_PREFLIGHT_OPTIONS)
    def cross_scale_preflight_qwen8_a10() -> dict[str, Any]:
        return _cross_scale_preflight_remote("qwen3_8b_base")

    @app.function(image=_GPU_BASE, volumes={"/vol": MODEL_VOLUME}, **GPU_PREFLIGHT_OPTIONS)
    def cross_scale_preflight_qwen17_a10() -> dict[str, Any]:
        return _cross_scale_preflight_remote("qwen3_1p7b_base")

    @app.function(image=_GPU_BASE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def extract_qwen8_a10(attempt_id: str, remaining_a10_seconds: float) -> dict[str, Any]:
        return _extract_cross_scale_remote(
            "qwen3_8b_base",
            remaining_a10_seconds=remaining_a10_seconds,
        )

    @app.function(image=_GPU_BASE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def extract_qwen17_a10(attempt_id: str, remaining_a10_seconds: float) -> dict[str, Any]:
        return _extract_cross_scale_remote(
            "qwen3_1p7b_base",
            remaining_a10_seconds=remaining_a10_seconds,
        )

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def build_e8b_feature_cache(reuse_cached_a10_features: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        result = _build_e8b_feature_cache_remote(
            reuse_cached_a10_features=reuse_cached_a10_features,
        )
        return _commit_cpu_job_result(result, started)

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def run_e8a_outer_fold(fold: int, attempt_id: str, feature_digest: str) -> dict[str, Any]:
        started = time.perf_counter()
        result = run_e8a_outer_fold_remote(fold, attempt_id, feature_digest)
        return _commit_cpu_job_result(result, started)

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def run_e8b_outer_fold(fold: int, attempt_id: str, feature_digest: str) -> dict[str, Any]:
        started = time.perf_counter()
        result = run_e8b_outer_fold_remote(fold, attempt_id, feature_digest)
        timed = _commit_cpu_job_result(result, started)
        paired_wall = float(result["paired"]["cpu_wall_seconds"])
        timed["paired"]["cpu_wall_seconds"] = paired_wall
        timed["paired"]["cpu_core_seconds"] = paired_wall * MODAL_CPU_CORES
        single_wall = max(0.0, float(timed["cpu_wall_seconds"]) - paired_wall)
        timed["single_scale_control"]["cpu_wall_seconds"] = single_wall
        timed["single_scale_control"]["cpu_core_seconds"] = single_wall * MODAL_CPU_CORES
        return timed

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def aggregate_oof(experiment_id: str, config_digest: str, attempt_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        result = _aggregate_outer_attempt_remote(experiment_id, config_digest, attempt_id)
        return _commit_cpu_job_result(result, started)

    @app.function(image=_CPU_BASE, volumes={"/vol": MODEL_VOLUME}, **CPU_FUNCTION_OPTIONS)
    def finalize_e8_registered_comparisons(
        attempt_id: str,
        aggregates: Sequence[Mapping[str, Any]],
        timing: Mapping[str, Any],
    ) -> dict[str, Any]:
        started = time.perf_counter()
        result = finalize_e8_registered_comparisons_remote(attempt_id, aggregates, timing)
        return _commit_cpu_job_result(result, started)

    @app.local_entrypoint()
    def modal_r06a_wave2_e8(reuse_cached_a10_features: bool = False) -> dict[str, Any]:
        return _run_modal_wave2_e8(reuse_cached_a10_features=reuse_cached_a10_features)
else:
    app = None
    MODEL_VOLUME = None
    ensure_e8_snapshots = None
    build_e8a_feature_cache = None
    audit_e8b_alignment = None
    cross_scale_preflight_qwen8_a10 = None
    cross_scale_preflight_qwen17_a10 = None
    extract_qwen8_a10 = None
    extract_qwen17_a10 = None
    build_e8b_feature_cache = None
    run_e8a_outer_fold = None
    run_e8b_outer_fold = None
    aggregate_oof = None
    finalize_e8_registered_comparisons = None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    parser.add_argument("--verify-drained", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run_manifest and args.verify_drained:
        parser.error("choose either --dry-run-manifest or --verify-drained")
    if args.dry_run_manifest:
        print(json.dumps(dry_run_manifest(), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.verify_drained:
        report = wait_for_modal_container_drain(verify_post_exit=True)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0
    parser.error("only --dry-run-manifest and --verify-drained are available locally; the Modal entrypoint owns remote work")
    return 2


if __name__ == "__main__" and ({"--dry-run-manifest", "--verify-drained"} & set(sys.argv[1:])):
    raise SystemExit(main())
