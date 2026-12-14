"""R06A Wave-2 E9 nested ensemble, with fail-closed Volume-only predictions.

The frozen B03 replay has two reported log-loss values: the project evaluator
returns 2.177502499414, while the Wave-1 clipped-NLL summary returns 2.1672.
The memo's 2.1923 quote conflicts with both and is recorded as a discrepancy;
the replay gate checks the independently specified evaluator and clipped-NLL
values rather than treating that quote as an observed result.

Two conservative interpretations are frozen here. First, the five weak
classes are the five named beside the Wave-1 equal-pool counts in Section 1.
Second, an available-subset M0 pool includes only complete families; a family
with any missing planned member is excluded rather than receiving an
unregistered partial vote. New Wave-2 run IDs are the exact semantic IDs in
``EXPECTED_ROSTER``. A path is accepted only after its Arrow experiment ID,
artifact manifest, config digest, and SHA-256 agree. No local ``runs/`` path,
fallback, or Mac data-file mount is consulted.

This module builds an offline manifest for explicit Python sources only.
Authenticated Dev truth and splits are read from their pre-staged Volume paths.
Prediction loading, fitting, output
writes, and Volume commits run only inside the Modal CPU function. The
historical Wave-1 schema adapters are digest-pinned; they never apply to new
Wave-2 predictions. No pickle/joblib state is read or written.
"""
from __future__ import annotations

import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

_MODULE_PATH = Path(__file__).resolve()


def _resolve_project_root(module_path: Path = _MODULE_PATH) -> Path:
    """Find the root that owns ``src/whatsllm`` in local and mounted layouts."""
    for parent in (module_path.parent, *module_path.parents):
        if (parent / "src" / "whatsllm" / "schema.py").is_file():
            return parent
        if parent.name == "src" and (parent / "whatsllm" / "schema.py").is_file():
            return parent.parent
    raise RuntimeError(f"cannot locate src/whatsllm from mounted module path {module_path}")


_MODULE_PROJECT_ROOT = _resolve_project_root()
_SOURCE_ROOT = _MODULE_PROJECT_ROOT / "src"
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from whatsllm.schema import CANONICAL_LABELS


class DataContractError(ValueError):
    """Raised when a Volume, lineage, metric, or upload contract fails."""


class UploadBudgetError(DataContractError):
    """Raised if aggregate transmitted source bytes reach the strict cap."""


TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
EXPECTED_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
LABEL_ORDER = tuple(CANONICAL_LABELS)
EPSILON = 1e-12
MAX_UPLOAD_BYTES = 10_000_000
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 20261207
CPU_CORES = 2.0
MEMORY_GIB = 8.0
MODAL_CPU_USD_PER_CORE_SECOND = 0.0000131
MODAL_MEMORY_USD_PER_GIB_SECOND = 0.00000222
MAX_E9_COST_USD = 0.15
MAX_INVOCATION_SECONDS = 2_550.0
TIMEOUT_SECONDS = 2_700
BILLING_RESERVE_MULTIPLIER = 1.15
VOLUME_NAME = "whatsllm-r06-cache"
APP_NAME = "whatsllm-r06a-wave2-e9"
WAVE1_MANIFEST_RELATIVE = Path("research/NTL-R06A/artifacts/unified_blend_summary.json")
SPLIT_ASSIGNMENTS_RELATIVE = Path("research/NTL-R06/artifacts/r06_split_assignments.csv")
DEV_PROJECTION_RELATIVE = Path("data/curated/NTL-R06/r06_dev50_projection.parquet")
MODAL_DATA_FILES: tuple[str, ...] = ()
UPLOAD_FILE_WHITELIST = frozenset()
MODAL_COST_LEDGER_RELATIVE = Path("research/NTL-R06A/artifacts/modal_cost_ledger.json")
MODAL_PROFILE_NAME = "modal_new_01"
MODAL_REAL_SPEND_SOFT_STOP_USD = 27.50
MODAL_REAL_CREDIT_RESERVE_USD = 1.50
OBSERVED_FORMULA_TO_REAL_MULTIPLIER = 1.25
MODAL_COST_LEDGER_MAX_AGE_SECONDS = 86400
MODAL_DRAIN_TIMEOUT_SECONDS = 90.0
MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS = 30.0
MODAL_REQUIRED_PULLBACK_FILES = (
    "per_class.parquet",
    "bootstrap.parquet",
    "leave_one_family_out.parquet",
    "roster.json",
    "lineage.json",
    "metrics.json",
    "summary.json",
    "metrics_summary.json",
    "metrics_summary.csv",
    "baseline_replay.json",
)
VOLUME_ROOT = Path("/vol")
VOLUME_RUNS_ROOT = VOLUME_ROOT / "runs"
W2_ROOT = VOLUME_RUNS_ROOT / "NTL-R06A" / "W2"
W2_OUTPUT_ROOT = VOLUME_RUNS_ROOT / "NTL-R06A" / "W2" / "E9"
MODAL_CODE_FILES = (
    "src/whatsllm/__init__.py",
    "src/whatsllm/schema.py",
    "src/whatsllm/csv_utils.py",
    "src/whatsllm/split.py",
    "src/whatsllm/lockbox.py",
    "src/whatsllm/metrics.py",
    "src/whatsllm/experiments/__init__.py",
    "src/whatsllm/experiments/r06a/__init__.py",
    "src/whatsllm/experiments/r06a/modal_r06a_wave2_e9_nested_ensemble.py",
)

HISTORICAL_GROUPS: dict[str, tuple[str, ...]] = {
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

# Run IDs are declared here and are never inferred from filenames or scores.
EXPECTED_ROSTER: dict[str, tuple[str, ...]] = {
    "G1_lexical": ("R06_D2_b03_p1p2_2to1", "E8a_B04_lexical_stylometry_fertility"),
    "G2_modernbert": (
        *HISTORICAL_GROUPS["G2_modernbert"],
        "E7a",
    ),
    "G3_deberta": ("E1c_deberta_v3_large_d2_512", "E7c"),
    "G4_causal_lora": ("E2a_qwen3_4b_lora_d2_512", "E6a_qwen3_8b_causal_fusion", "E6b_olmo2_1124_7b_causal_fusion"),
    "G5_uid90": HISTORICAL_GROUPS["G5_uid90"],
    "G6_byte_ngram": ("M7C0_byte_C0",),
    "G7_gen_shared_trunk": HISTORICAL_GROUPS["G7_gen_shared_trunk"],
    "G8_multilingual_encoder": ("E7b",),
    "G9_cross_scale_fingerprint": ("E8b_qwen3_cross_scale_fingerprint",),
}
HISTORICAL_RUN_IDS = frozenset(name for members in HISTORICAL_GROUPS.values() for name in members)
WAVE2_RUN_IDS = frozenset(name for members in EXPECTED_ROSTER.values() for name in members) - HISTORICAL_RUN_IDS
WAVE2_PRODUCER_DIRS = {
    "E6a_qwen3_8b_causal_fusion": "e6a",
    "E6b_olmo2_1124_7b_causal_fusion": "e6b",
}
WEAK_LABELS = (
    "glm-5.3-flash",
    "glm-5.3",
    "gpt-5.6-terra",
    "kimi-k3",
    "gpt-5.6-sol",
)

RELEASE_OPTIONS = {
    "single_use_containers": True,
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}
MODAL_FUNCTION_OPTIONS = {
    "cpu": CPU_CORES,
    "memory": int(MEMORY_GIB * 1024),
    "timeout": TIMEOUT_SECONDS,
    "include_source": False,
    **RELEASE_OPTIONS,
}


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def account_upload_bytes(files: Sequence[tuple[str, int]]) -> int:
    """Count every explicit file occurrence and reject totals >= 10 MB.

    Modal's implicit entrypoint copy is disabled with ``include_source=False``;
    only the explicit file mounts listed in the manifest are transmitted.
    Duplicate explicit mounts still count repeatedly.
    """
    if isinstance(files, (str, bytes)):
        raise DataContractError("upload accounting requires file occurrences, not a path string")
    total = 0
    for entry in files:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise DataContractError("each upload item must be (path, size_bytes)")
        name, size = entry
        path = Path(str(name).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise DataContractError(f"unsafe upload path: {name}")
        normalized = path.as_posix()
        approved_code = path.parts[:2] == ("src", "whatsllm") and path.suffix == ".py"
        if not approved_code and normalized not in UPLOAD_FILE_WHITELIST:
            raise DataContractError(f"unapproved E9 transmitted path: {name}")
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or int(size) < 0:
            raise DataContractError("upload file size must be a non-negative integer")
        total += int(size)
    if total >= MAX_UPLOAD_BYTES:
        raise UploadBudgetError(f"aggregate Modal upload is {total} bytes; limit is strictly below {MAX_UPLOAD_BYTES}")
    return total


PROJECT_ROOT = _MODULE_PROJECT_ROOT


def build_upload_manifest(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate and list the exact explicit code-only E9 upload."""
    root = Path(root).absolute()
    records: list[dict[str, Any]] = []
    explicit_paths = MODAL_CODE_FILES
    for relative_source in explicit_paths:
        child = root / relative_source
        if not child.is_file():
            raise DataContractError(f"required explicit Modal input is missing: {relative_source}")
        cursor = child
        while cursor != root:
            if cursor.is_symlink():
                raise DataContractError(f"explicit Modal input cannot traverse a symlink: {relative_source}")
            cursor = cursor.parent
        resolved = child.resolve(strict=True)
        try:
            rel = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise DataContractError(f"explicit Modal input escapes project root: {relative_source}") from exc
        is_code = relative_source in MODAL_CODE_FILES
        if not is_code or not (Path(rel).parts[:2] == ("src", "whatsllm") and Path(rel).suffix == ".py"):
            raise DataContractError(f"source path is outside the src/whatsllm Python whitelist: {relative_source}")
        records.append({"path": rel, "size_bytes": resolved.stat().st_size, "transmission": "explicit_local_file"})
    total = account_upload_bytes([(item["path"], item["size_bytes"]) for item in records])
    expected = set(explicit_paths)
    if len(records) != len(explicit_paths) or {item["path"] for item in records} != expected:
        raise DataContractError("explicit upload manifest differs from the frozen path set")
    cost = _cost_for_wall_seconds(MAX_INVOCATION_SECONDS)
    return {
        "format": "r06a_wave2_e9_upload_manifest_v1",
        "mode": "code_only",
        "files": records,
        "total_transmitted_bytes": total,
        "strict_limit_bytes_exclusive": MAX_UPLOAD_BYTES,
        "planned_cost": {
            "cpu_cores": CPU_CORES,
            "memory_gib": MEMORY_GIB,
            "maximum_wall_seconds": MAX_INVOCATION_SECONDS,
            "base_usd_at_registered_modal_rates": cost["base_usd"],
            "with_15_percent_reserve_usd": cost["reserved_usd"],
            "budget_usd": MAX_E9_COST_USD,
        },
        "planned_volume_input": "/vol/runs/ OOFs, /vol/data/curated/NTL-R06/r06_dev50_projection.parquet, and /vol/research/NTL-R06/artifacts/r06_split_assignments.csv",
        "modal_contacted": False,
        **_scope_metadata(),
    }


def _scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }


def _cost_for_wall_seconds(seconds: float) -> dict[str, float]:
    raw = max(0.0, float(seconds)) * (
        CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND
        + MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND
    )
    return {"base_usd": raw, "reserved_usd": raw * BILLING_RESERVE_MULTIPLIER}


def _stable_softmax(logits: Any) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise DataContractError("softmax logits must be a finite rows x classes matrix")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exps = np.exp(shifted)
    totals = exps.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise DataContractError("softmax normalization failed")
    result = exps / totals
    if not np.allclose(result.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise DataContractError("softmax output is not row-normalized")
    return result


def normalize_member_probabilities(probabilities: Any) -> np.ndarray:
    """Apply E9's registered clip, row renormalization, and log-safe bounds."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(LABEL_ORDER) or not np.isfinite(p).all():
        raise DataContractError("member probabilities must be finite rows x 18")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise DataContractError("member probabilities must lie in [0,1]")
    clipped = np.clip(p, EPSILON, 1.0)
    denom = clipped.sum(axis=1, keepdims=True)
    if np.any(denom <= 0.0) or not np.isfinite(denom).all():
        raise DataContractError("member probability normalization failed")
    return clipped / denom


def group_log_probabilities(member_probabilities: Sequence[Any]) -> np.ndarray:
    """Mean normalized member log-probabilities within one family."""
    if not member_probabilities:
        raise DataContractError("a family needs at least one declared member")
    normalized = [normalize_member_probabilities(item) for item in member_probabilities]
    if len({item.shape for item in normalized}) != 1:
        raise DataContractError("family members are not row-aligned")
    return np.mean(np.stack([np.log(item) for item in normalized], axis=0), axis=0, dtype=np.float64)


def m0_equal_family_pool(group_logs: Any) -> np.ndarray:
    """Registered M0: softmax of the equal-family mean log probabilities."""
    logs = np.asarray(group_logs, dtype=np.float64)
    if logs.ndim != 3 or logs.shape[2] != len(LABEL_ORDER) or logs.shape[0] < 1:
        raise DataContractError("M0 input must be families x rows x 18")
    if not np.isfinite(logs).all():
        raise DataContractError("M0 family logs contain NaN or infinity")
    return _stable_softmax(np.mean(logs, axis=0, dtype=np.float64))


def evaluation_probability_frame(ids: Sequence[Any], probabilities: Any, *, normalize: bool = True):
    """Build the required ``id`` + bare canonical-label evaluator adapter."""
    import pandas as pd

    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.shape != (len(ids), len(LABEL_ORDER)):
        raise DataContractError("probability adapter needs one 18-vector per ID")
    if len(set(map(str, ids))) != len(ids):
        raise DataContractError("probability adapter IDs must be unique")
    if normalize:
        matrix = normalize_member_probabilities(matrix)
    elif (
        not np.isfinite(matrix).all()
        or np.any(matrix < 0.0)
        or np.any(matrix > 1.0)
        or not np.allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-5)
    ):
        raise DataContractError("raw evaluator probabilities violate finite [0,1] or row-sum contract")
    frame = pd.DataFrame(matrix, columns=list(LABEL_ORDER))
    frame.insert(0, "id", list(ids))
    if list(frame.columns) != ["id", *LABEL_ORDER]:
        raise DataContractError("evaluate_predictions adapter must use bare canonical labels in order")
    return frame


def evaluate_probability_matrix(truth: Any, probabilities: Any, *, normalize: bool = True) -> dict[str, Any]:
    """Evaluate via the project's strict evaluate_predictions API."""
    import pandas as pd
    from whatsllm.metrics import evaluate_predictions

    if not isinstance(truth, pd.DataFrame) or not {"id", "model"}.issubset(truth.columns):
        raise DataContractError("truth must contain id and model")
    ids = truth["id"].tolist()
    matrix = np.asarray(probabilities, dtype=np.float64)
    if normalize:
        matrix = normalize_member_probabilities(matrix)
    elif (
        matrix.ndim != 2
        or matrix.shape[1] != len(LABEL_ORDER)
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0.0)
        or np.any(matrix > 1.0)
        or not np.allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-5)
    ):
        raise DataContractError("raw evaluator probabilities violate finite [0,1] or row-sum contract")
    if len(ids) != len(matrix):
        raise DataContractError("truth and prediction row counts differ")
    predictions = pd.DataFrame({"id": ids, "model": np.asarray(LABEL_ORDER, dtype=object)[matrix.argmax(axis=1)]})
    adapter = evaluation_probability_frame(ids, matrix, normalize=normalize)
    return evaluate_predictions(truth[["id", "model"]].copy(), predictions, adapter)


def _check_baseline_headline(
    name: str,
    metrics: Mapping[str, Any],
    *,
    clipped_nll: float,
) -> dict[str, Any]:
    if name == "B03_D2":
        expected = {
            "balanced_accuracy_18": 0.3311,
            "evaluate_predictions_multi_class_log_loss_exact": 2.177502499414,
            "clipped_nll": 2.1672,
        }
        observed = {
            "balanced_accuracy_18": float(metrics["balanced_accuracy_18"]),
            "evaluate_predictions_multi_class_log_loss": float(metrics["multi_class_log_loss"]),
            "clipped_nll": float(clipped_nll),
        }
        passed = (
            round(observed["balanced_accuracy_18"], 4) == expected["balanced_accuracy_18"]
            and math.isclose(observed["evaluate_predictions_multi_class_log_loss"], expected["evaluate_predictions_multi_class_log_loss_exact"], rel_tol=0.0, abs_tol=5e-10)
            and round(observed["clipped_nll"], 4) == expected["clipped_nll"]
        )
    elif name == "logpool_7group_equal":
        expected = {"balanced_accuracy_18": 0.4122, "clipped_nll": 1.7618, "macro_f1": 0.3984}
        observed = {
            "balanced_accuracy_18": float(metrics["balanced_accuracy_18"]),
            "evaluate_predictions_multi_class_log_loss": float(metrics["multi_class_log_loss"]),
            "clipped_nll": float(clipped_nll),
            "macro_f1": float(metrics["macro_f1"]),
        }
        passed = (
            round(observed["balanced_accuracy_18"], 4) == expected["balanced_accuracy_18"]
            and round(observed["clipped_nll"], 4) == expected["clipped_nll"]
            and round(observed["macro_f1"], 4) == expected["macro_f1"]
        )
    else:
        raise DataContractError(f"no registered headline for comparator {name}")
    rounded = {key: round(observed[key], 4) for key in expected if key in observed}
    return {
        "expected": expected,
        "observed": observed,
        "observed_four_decimals": rounded,
        "evaluate_predictions_metrics": {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float, np.number))},
        "status": "PASS" if passed else "FAIL",
    }


def _parse_label_order(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="strict")
    if isinstance(value, (list, tuple)):
        return tuple(map(str, value))
    text = str(value)
    for _ in range(3):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            break
        if isinstance(decoded, list):
            return tuple(map(str, decoded))
        if isinstance(decoded, str) and decoded != text:
            text = decoded
            continue
        break
    if "|" in text:
        return tuple(text.split("|"))
    if "," in text:
        return tuple(text.split(","))
    return None


def _assert_volume_path(path: Path, *, under_runs: bool = False) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        raise DataContractError("Volume inputs must use absolute /vol paths")
    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(VOLUME_ROOT.resolve())
    except (OSError, ValueError) as exc:
        raise DataContractError("Volume path escapes /vol") from exc
    if under_runs:
        try:
            resolved.relative_to(VOLUME_RUNS_ROOT.resolve())
        except ValueError as exc:
            raise DataContractError("OOF input must be read from /vol/runs") from exc
    # Reject links as well as resolved escapes so aliases cannot route around
    # the no-local-runs rule.
    probe = candidate
    for parent in (candidate, *candidate.parents):
        if parent == VOLUME_ROOT:
            break
        if parent.is_symlink():
            raise DataContractError("symlink aliases are prohibited for Volume prediction inputs")
    return resolved


def _metadata_text(value: bytes | str, *, allow_json_quoted: bool = False) -> str:
    text = value.decode("utf-8", errors="strict") if isinstance(value, bytes) else str(value)
    if not allow_json_quoted:
        return text
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return text
    return decoded if isinstance(decoded, str) else text


def _scope_from_arrow(
    metadata: Mapping[bytes, bytes],
    *,
    experiment_id: str,
    pinned_spec: Mapping[str, Any] | None = None,
) -> None:
    allow_quoted = bool(pinned_spec and pinned_spec.get("json_quoted_metadata"))
    for key, value in _scope_metadata().items():
        raw = metadata.get(key.encode("ascii"))
        observed = None if raw is None else _metadata_text(raw, allow_json_quoted=allow_quoted)
        if observed != value:
            raise DataContractError(f"OOF Arrow scope metadata mismatch: {key}")
    raw_experiment_id = metadata.get(b"experiment_id")
    if raw_experiment_id is None and pinned_spec and pinned_spec.get("allow_missing_experiment_id"):
        pass
    elif raw_experiment_id is None or _metadata_text(raw_experiment_id, allow_json_quoted=allow_quoted) != experiment_id:
        raise DataContractError(f"OOF Arrow experiment_id mismatch for {experiment_id}")
    raw_order = metadata.get(b"label_order")
    if raw_order is None and pinned_spec and pinned_spec.get("allow_missing_label_order"):
        return
    if raw_order is None:
        raise DataContractError(f"OOF Arrow label order metadata is absent for {experiment_id}")
    normalized_order = _metadata_text(raw_order, allow_json_quoted=allow_quoted)
    parsed_order = _parse_label_order(normalized_order)
    if parsed_order != LABEL_ORDER:
        raise DataContractError(f"OOF Arrow label order mismatch for {experiment_id}")


# Adapters are keyed by both roster ID and the exact frozen Wave-1 OOF digest.
# Their schema exceptions cannot be activated by filenames, declared hashes,
# or any Wave-2 artifact. A missing digest entry is a hard contract failure.
PINNED_WAVE1_OOF_SPECS: dict[tuple[str, str], dict[str, Any]] = {
    ("R06_D2_b03_p1p2_2to1", "10263a46379991eb8e1427fb8dcb26dc866d1f2b7c7c9f3bb2adba799814bd55"): {
        "fold_alias": "dev_fold", "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("R06_D2_modernbert_p1p2_2to1_l4", "0354988409e8b8ce77cf2c4480a2bd952f05dc017a986c33e96640b12257cbd6"): {
        "fold_alias": "fold", "indexed_probability_columns": True,
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E1a_modernbert_large_d2_512", "74f6c9d285aa861c434f0a5f31aee7aa8854ec5a3d97973d2f3d1210c6369dac"): {
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E1b_modernbert_large_h4_conf_512", "5dd2eac13d06461c259a5c87ab9a368f004b042992de4be3e9ca9991b6b9acbd"): {
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E4_hier_margin", "3f932740f5c929938cff67a38297b14a9b3d1eaa21f4e2a6ff2493e27766fedd"): {
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E5_span_uid_fusion", "3cbc2f133c3f6c38acfc26794d4fef5e6e8d4742ff0a2bc62c499e7ffc3b8cad"): {
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E1c_deberta_v3_large_d2_512", "1efd5c9a99d501915e649da69aaa9327bbd02974a91b7f4904aaa899c000a1a6"): {
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("E2a_qwen3_4b_lora_d2_512", "4d4db34b1c3f30ef7d8557240198c7cd4c169c0b990a6fc66dddde6c183307cf"): {
        "allow_missing_pred_model": True,
    },
    ("M7B_tri_90_lr", "e33bd9b8bbe6288a4afac1adde711c599c8f492e51b33dc639887bca7aba636e"): {
        "fold_alias": "dev_fold", "allow_missing_label_order": True,
    },
    ("M7B_tri_90_hgb", "6450ad6236d6efaee27c078f4586676521dc40224cee07e0de1c32f77f21bead"): {
        "fold_alias": "dev_fold", "allow_missing_label_order": True,
    },
    ("M7C0_byte_C0", "e958e4546c0bce7bbbbb3097553884a305b08a500023ba523258dfabbc20b7a5"): {
        "fold_alias": "dev_fold", "json_quoted_metadata": True,
        "allow_missing_experiment_id": True, "allow_missing_label_order": True,
    },
    ("M7C1_qwen3_1p7b_C1n_l40s", "b7d320b2553d575b53cf63677ae8476cea5cf7964123edf43454d10c474720a5"): {
        "allow_missing_pred_model": True,
    },
    ("M7C2_qwen3_1p7b_discrim_l40s", "9ee2e5a43ff2f8530f3ecdb242811e4bb1ac7ffc97bc7498ee2ad9d0f24b33d2"): {
        "allow_missing_pred_model": True, "allow_missing_experiment_id": True,
        "allow_missing_label_order": True,
    },
}
PINNED_WAVE1_OOF_SHA256 = {run_id: digest for run_id, digest in PINNED_WAVE1_OOF_SPECS}


def _validate_dev_identity(frame: Any, *, require_900: bool = True) -> None:
    required = {"id", "prompt_id", "r06_dev_fold", "model"}
    if not required.issubset(frame.columns):
        raise DataContractError(f"OOF identity columns missing: {sorted(required - set(frame.columns))}")
    ids = frame["id"].astype(str)
    prompts = frame["prompt_id"].astype(str)
    folds = frame["r06_dev_fold"].astype(int)
    labels = frame["model"].astype(str)
    if ids.duplicated().any() or ids.isna().any() or prompts.isna().any() or labels.isna().any():
        raise DataContractError("OOF identity contains duplicate IDs or null values")
    if set(labels) != set(LABEL_ORDER):
        raise DataContractError("OOF truth labels do not equal CANONICAL_LABELS")
    if len(set(prompts)) != 50 or not set(folds).issubset(set(range(5))):
        raise DataContractError("Dev OOF identity must cover 50 prompts and folds 0..4")
    counts = frame.assign(_prompt=prompts, _label=labels).groupby(["_prompt", "_label"], sort=False).size()
    if len(counts) != 50 * len(LABEL_ORDER) or not (counts == 1).all():
        raise DataContractError("OOF must contain exactly one row per prompt and canonical label")
    prompt_fold_counts = frame.assign(_prompt=prompts, _fold=folds).groupby("_prompt", sort=False)["_fold"].nunique()
    if not (prompt_fold_counts == 1).all():
        raise DataContractError("a prompt is assigned to more than one frozen outer fold")
    fold_prompt_counts = frame.assign(_prompt=prompts, _fold=folds).groupby("_fold", sort=False)["_prompt"].nunique()
    fold_row_counts = folds.value_counts().reindex(range(5), fill_value=0)
    if fold_prompt_counts.reindex(range(5), fill_value=0).tolist() != [10] * 5 or fold_row_counts.tolist() != [180] * 5:
        raise DataContractError("each frozen outer fold must contain 10 prompts and 180 rows")
    if require_900 and len(frame) != 900:
        raise DataContractError("Dev-50 OOF must contain exactly 900 rows")


def _load_oof(path: Path, *, experiment_id: str, expected_sha256: str | None = None):
    import pyarrow.parquet as pq

    path = _assert_volume_path(path, under_runs=True)
    if not path.is_file():
        raise FileNotFoundError(path.as_posix())
    actual_digest = _sha256_file(path)
    if expected_sha256 is not None and actual_digest != expected_sha256:
        raise DataContractError(f"OOF file SHA-256 differs from registered digest: {experiment_id}")
    pinned_spec = PINNED_WAVE1_OOF_SPECS.get((experiment_id, actual_digest))
    if experiment_id in HISTORICAL_RUN_IDS and (
        not _valid_sha256(expected_sha256)
        or expected_sha256 != actual_digest
        or pinned_spec is None
        or PINNED_WAVE1_OOF_SHA256.get(experiment_id) != actual_digest
    ):
        raise DataContractError(f"legacy Wave-1 schema adapter requires a matching pinned SHA-256: {experiment_id}")
    table = pq.read_table(path)
    _scope_from_arrow(table.schema.metadata or {}, experiment_id=experiment_id, pinned_spec=pinned_spec)
    frame = table.to_pandas()
    if pinned_spec and "r06_dev_fold" not in frame.columns:
        fold_alias = pinned_spec.get("fold_alias")
        if isinstance(fold_alias, str) and fold_alias in frame.columns:
            frame = frame.rename(columns={fold_alias: "r06_dev_fold"})
    if pinned_spec and pinned_spec.get("indexed_probability_columns"):
        legacy_columns = [f"prob_{index:02d}" for index in range(len(LABEL_ORDER))]
        canonical_columns = [f"prob_{label}" for label in LABEL_ORDER]
        if not set(legacy_columns).issubset(frame.columns):
            raise DataContractError(f"pinned ModernBERT legacy probability columns are incomplete: {experiment_id}")
        if set(canonical_columns).intersection(frame.columns):
            raise DataContractError(f"pinned ModernBERT legacy columns unexpectedly mix indexed and canonical probabilities: {experiment_id}")
        frame = frame.rename(columns=dict(zip(legacy_columns, canonical_columns)))
    prob_columns = [f"prob_{label}" for label in LABEL_ORDER]
    allow_missing_pred = bool(pinned_spec and pinned_spec.get("allow_missing_pred_model"))
    required = {"id", "prompt_id", "r06_dev_fold", "model", *prob_columns}
    if not allow_missing_pred:
        required.add("pred_model")
    if not required.issubset(frame.columns):
        raise DataContractError(f"OOF schema incomplete for {experiment_id}")
    frame = frame.copy()
    identity_columns = ["id", "prompt_id", "r06_dev_fold", "model"]
    if frame[identity_columns].isna().any().any():
        raise DataContractError(f"OOF identity has nulls for {experiment_id}")
    raw_folds = frame["r06_dev_fold"].to_numpy(dtype=np.float64)
    if not np.isfinite(raw_folds).all() or not np.equal(raw_folds, np.floor(raw_folds)).all():
        raise DataContractError(f"OOF fold values are not finite integers for {experiment_id}")
    frame["id"] = frame["id"].astype(str)
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    frame["r06_dev_fold"] = frame["r06_dev_fold"].astype(int)
    frame["model"] = frame["model"].astype(str)
    _validate_dev_identity(frame)
    raw_probabilities = frame[prob_columns].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(raw_probabilities).all()
        or np.any(raw_probabilities < 0.0)
        or np.any(raw_probabilities > 1.0)
        or not np.allclose(raw_probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-5)
    ):
        raise DataContractError(f"OOF probabilities violate finite [0,1] or row-sum contract for {experiment_id}")
    expected_pred = np.asarray(LABEL_ORDER, dtype=object)[raw_probabilities.argmax(axis=1)]
    if "pred_model" not in frame.columns and allow_missing_pred:
        # np.argmax returns the first index, so ties use canonical label order.
        frame["pred_model"] = expected_pred
    if frame["pred_model"].isna().any():
        raise DataContractError(f"OOF pred_model contains nulls for {experiment_id}")
    if frame["pred_model"].astype(str).tolist() != expected_pred.tolist():
        raise DataContractError(f"OOF pred_model is not the first-canonical-label argmax for {experiment_id}")
    probabilities = normalize_member_probabilities(raw_probabilities)
    return frame, probabilities, actual_digest, table.schema.metadata or {}


def _manifest_path_for_attempt(attempt_root: Path) -> Path:
    candidates = [attempt_root / name for name in ("artifact_manifest.json", "aggregate_manifest.json", "oof_manifest.json") if (attempt_root / name).is_file()]
    if len(candidates) != 1:
        raise DataContractError(f"Wave-2 attempt needs exactly one recognized aggregate manifest: {attempt_root}")
    manifest_path = _assert_volume_path(candidates[0], under_runs=True)
    if manifest_path.is_symlink():
        raise DataContractError("Wave-2 aggregate manifest cannot be a symlink")
    return manifest_path


def _check_oof_artifact_manifest(attempt_root: Path, *, run_id: str, config_digest: str, attempt_id: str) -> dict[str, Any]:
    manifest_path = _manifest_path_for_attempt(attempt_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise DataContractError(f"Wave-2 artifact manifest must be a JSON object: {run_id}")
    # E6 manifests use a short `variant` alias (e.g. e6a) alongside the
    # registered experiment_id. The latter is the authoritative roster key.
    identity = manifest.get("experiment_id")
    producer_alias = WAVE2_PRODUCER_DIRS.get(run_id)
    alias_identity = manifest.get("variant")
    if identity != run_id and not (identity is None and producer_alias is not None and alias_identity == producer_alias):
        raise DataContractError(f"Wave-2 manifest run ID mismatch: {run_id}")
    if not isinstance(manifest.get("attempt_id"), str) or not isinstance(manifest.get("config_digest"), str):
        raise DataContractError(f"Wave-2 manifest attempt/config fields have wrong types: {run_id}")
    if manifest.get("attempt_id") != attempt_id or manifest.get("config_digest") != config_digest:
        raise DataContractError(f"Wave-2 manifest attempt/config digest mismatch: {run_id}")
    for key, value in _scope_metadata().items():
        if manifest.get(key) != value:
            raise DataContractError(f"Wave-2 artifact manifest scope mismatch: {run_id}/{key}")
    files = manifest.get("files")
    if isinstance(files, Mapping):
        entry = files.get("oof.parquet")
    elif isinstance(files, list):
        matches = [item for item in files if isinstance(item, Mapping) and item.get("path") == "oof.parquet"]
        entry = matches[0] if len(matches) == 1 else None
    else:
        entry = None
    if not isinstance(entry, Mapping):
        raise DataContractError(f"Wave-2 artifact manifest has no unique oof.parquet entry: {run_id}")
    oof_path = _assert_volume_path(attempt_root / "oof.parquet", under_runs=True)
    size = entry.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or not _valid_sha256(entry.get("sha256")):
        raise DataContractError(f"Wave-2 aggregate OOF manifest fields have wrong types: {run_id}")
    if not oof_path.is_file() or size != oof_path.stat().st_size or entry.get("sha256") != _sha256_file(oof_path):
        raise DataContractError(f"Wave-2 aggregate OOF digest/size mismatch: {run_id}")
    manifest["_manifest_filename"] = manifest_path.name
    return manifest


def _discover_wave2_attempt(run_id: str, *, volume_runs_root: Path = VOLUME_RUNS_ROOT) -> tuple[Path | None, dict[str, Any]]:
    """Find at most one verified attempt by declared run ID, never by score."""
    base = Path(volume_runs_root) / "NTL-R06A" / "W2"
    if not base.is_dir():
        return None, {"status": "MISSING", "reason": "W2 Volume directory missing"}
    candidates: list[tuple[Path, dict[str, Any]]] = []
    for config_dir in sorted(base.iterdir()):
        if config_dir.is_symlink() or not config_dir.is_dir() or not _valid_sha256(config_dir.name):
            continue
        producer_dir = WAVE2_PRODUCER_DIRS.get(run_id, run_id)
        member_root = config_dir / producer_dir
        if not member_root.is_dir() or member_root.is_symlink():
            continue
        attempt_roots = [
            item for item in sorted(member_root.iterdir())
            if item.is_dir() and not item.is_symlink()
            and any((item / manifest_name).is_file() for manifest_name in ("artifact_manifest.json", "aggregate_manifest.json", "oof_manifest.json"))
        ]
        if (member_root / "oof.parquet").is_file():
            attempt_roots.append(member_root)
        for attempt_root in attempt_roots:
            oof_path = attempt_root / "oof.parquet"
            if not oof_path.is_file():
                continue
            attempt_id = attempt_root.name.removeprefix("attempt_") if attempt_root != member_root else "direct"
            try:
                manifest = _check_oof_artifact_manifest(attempt_root, run_id=run_id, config_digest=config_dir.name, attempt_id=attempt_id)
            except (OSError, ValueError, TypeError, OverflowError, DataContractError, json.JSONDecodeError) as exc:
                continue
            candidates.append((attempt_root, manifest))
    if not candidates:
        return None, {"status": "MISSING", "reason": "no verified immutable Volume attempt"}
    if len(candidates) != 1:
        return None, {"status": "AMBIGUOUS", "reason": "multiple verified immutable attempts; no latest/score guess allowed", "candidate_attempts": [item[0].as_posix() for item in candidates]}
    manifest_path = candidates[0][0] / candidates[0][1]["_manifest_filename"]
    return candidates[0][0], {
        "status": "AVAILABLE",
        "attempt_root": candidates[0][0].as_posix(),
        "aggregate_manifest_path": manifest_path.as_posix(),
        "aggregate_manifest_sha256": _sha256_file(manifest_path),
        "artifact_manifest_sha256": _sha256_file(manifest_path),
        "config_digest": candidates[0][1].get("config_digest", candidates[0][0].parents[1].name),
        "attempt_id": candidates[0][1].get("attempt_id", candidates[0][0].name.removeprefix("attempt_")),
    }


def _load_wave1_manifest(volume_root: Path = VOLUME_ROOT) -> dict[str, Any]:
    path = _assert_volume_path(Path(volume_root) / WAVE1_MANIFEST_RELATIVE)
    if not path.is_file():
        raise FileNotFoundError("Wave-1 ensemble manifest is absent from the Modal Volume")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("format") != "r06a_e3_unified_7group_logpool_v1":
        raise DataContractError("Volume Wave-1 manifest format is not the frozen 7-group replay")
    if record.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Volume Wave-1 manifest has a different frozen split digest")
    if record.get("competition_submission_scope_status") != SUBMISSION_SCOPE:
        raise DataContractError("Volume Wave-1 manifest scope is not local research only")
    groups = record.get("groups")
    if not isinstance(groups, Mapping) or {key: tuple(value) for key, value in groups.items()} != HISTORICAL_GROUPS:
        raise DataContractError("historical Wave-1 groups or member run IDs differ from the frozen roster")
    sources = record.get("oof_sources")
    if not isinstance(sources, Mapping):
        raise DataContractError("Wave-1 manifest has no exact member digest inventory")
    for run_id in HISTORICAL_RUN_IDS:
        entry = sources.get(run_id)
        pinned_digest = PINNED_WAVE1_OOF_SHA256.get(run_id)
        if (
            not isinstance(entry, Mapping)
            or not _valid_sha256(entry.get("file_sha256"))
            or pinned_digest is None
            or entry.get("file_sha256") != pinned_digest
        ):
            raise DataContractError(f"Wave-1 manifest lacks a valid SHA-256 for {run_id}")
        relative = Path(str(entry.get("relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("runs",):
            raise DataContractError(f"Wave-1 manifest OOF path is unsafe for {run_id}")
    return record


def _historical_member_path(manifest: Mapping[str, Any], run_id: str, volume_root: Path = VOLUME_ROOT) -> Path:
    entry = manifest["oof_sources"][run_id]
    relative = Path(str(entry["relative_path"]))
    return _assert_volume_path(Path(volume_root) / relative, under_runs=True)


def _load_roster(
    volume_root: Path = VOLUME_ROOT,
    *,
    requested_run_ids: Iterable[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, list[str]]:
    """Inventory the exact declared roster from Volume paths only."""
    roster: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    requested = None if requested_run_ids is None else set(map(str, requested_run_ids))
    try:
        wave1_manifest = _load_wave1_manifest(volume_root)
    except (OSError, ValueError, DataContractError, json.JSONDecodeError) as exc:
        wave1_manifest = None
        errors.append(f"Wave-1 manifest: {exc}")

    for family, members in EXPECTED_ROSTER.items():
        for run_id in members:
            if requested is not None and run_id not in requested:
                continue
            entry: dict[str, Any] = {"run_id": run_id, "family": family, "historical": run_id in HISTORICAL_RUN_IDS, "status": "MISSING"}
            try:
                if run_id in HISTORICAL_RUN_IDS:
                    if wave1_manifest is None:
                        entry["reason"] = "historical manifest unavailable"
                    else:
                        path = _historical_member_path(wave1_manifest, run_id, volume_root)
                        expected_sha = wave1_manifest["oof_sources"][run_id]["file_sha256"]
                        frame, matrix, digest, metadata = _load_oof(path, experiment_id=run_id, expected_sha256=expected_sha)
                        entry.update({"status": "AVAILABLE", "path": path.as_posix(), "sha256": digest, "rows": len(frame), "metadata": {key.decode("ascii", "ignore"): value.decode("utf-8", "ignore") for key, value in metadata.items() if key in (b"experiment_id", b"label_order")}})
                        entry["_frame"] = frame
                        entry["_probabilities"] = matrix
                        entry["_attempt_root"] = path.parent
                else:
                    attempt_root, found = _discover_wave2_attempt(run_id, volume_runs_root=Path(volume_root) / "runs")
                    entry.update(found)
                    if attempt_root is not None:
                        path = _assert_volume_path(attempt_root / "oof.parquet", under_runs=True)
                        frame, matrix, digest, metadata = _load_oof(path, experiment_id=run_id)
                        manifest = _check_oof_artifact_manifest(
                            attempt_root,
                            run_id=run_id,
                            config_digest=str(found["config_digest"]),
                            attempt_id=str(found["attempt_id"]),
                        )
                        aggregate_manifest_path = Path(str(found["aggregate_manifest_path"]))
                        aggregate_manifest_sha = _sha256_file(aggregate_manifest_path)
                        entry.update({"status": "AVAILABLE", "path": path.as_posix(), "sha256": digest, "rows": len(frame), "config_digest": manifest.get("config_digest"), "attempt_id": manifest.get("attempt_id"), "aggregate_manifest_sha256": aggregate_manifest_sha, "artifact_manifest_sha256": aggregate_manifest_sha, "metadata": {key.decode("ascii", "ignore"): value.decode("utf-8", "ignore") for key, value in metadata.items() if key in (b"experiment_id", b"label_order")}})
                        entry["_frame"] = frame
                        entry["_probabilities"] = matrix
                        entry["_attempt_root"] = attempt_root
            except (OSError, ValueError, TypeError, OverflowError, DataContractError, json.JSONDecodeError) as exc:
                entry.update({"status": "INVALID", "reason": str(exc)})
                errors.append(f"{run_id}: {exc}")
            roster[run_id] = entry

    if wave1_manifest is not None:
        for run_id, entry in roster.items():
            if entry["status"] == "AVAILABLE" and run_id in HISTORICAL_RUN_IDS:
                expected = wave1_manifest["oof_sources"][run_id]["file_sha256"]
                if entry["sha256"] != expected:
                    entry.update({"status": "INVALID", "reason": "historical OOF digest differs from Wave-1 manifest"})
    return roster, wave1_manifest, errors


def _authenticated_dev_truth(
    volume_root: Path = VOLUME_ROOT,
    *,
    expected_split_sha256: str | None = None,
    expected_projection_sha256: str | None = None,
):
    """Read pre-staged Volume truth and join it to the digest-pinned Dev split."""
    import pandas as pd
    import pyarrow.parquet as pq

    volume_root = Path(volume_root)
    projection_path = volume_root / DEV_PROJECTION_RELATIVE
    assignments_path = volume_root / SPLIT_ASSIGNMENTS_RELATIVE
    trusted_volume_root = volume_root.resolve(strict=True)
    for path in (projection_path, assignments_path):
        if path.is_symlink() or not path.is_file():
            raise DataContractError(f"pre-staged Volume Dev truth input is missing or symlinked: {path}")
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(trusted_volume_root)
        except ValueError as exc:
            raise DataContractError(f"pre-staged Dev truth path escapes its Volume root: {path}") from exc
        for parent in (path, *path.parents):
            if parent == volume_root:
                break
            if parent.is_symlink():
                raise DataContractError(f"pre-staged Volume Dev truth path traverses a symlink: {path}")
    projection_digest = _sha256_file(projection_path)
    split_sha = _sha256_file(assignments_path)
    expected_digest = EXPECTED_SPLIT_SHA256 if expected_split_sha256 is None else expected_split_sha256
    expected_projection = EXPECTED_PROJECTION_SHA256 if expected_projection_sha256 is None else expected_projection_sha256
    if not _valid_sha256(expected_projection) or projection_digest != expected_projection:
        raise DataContractError("frozen Dev projection SHA-256 mismatch")
    if not _valid_sha256(expected_digest) or split_sha != expected_digest:
        raise DataContractError("frozen split assignments SHA-256 mismatch")
    table = pq.read_table(projection_path, columns=["id", "prompt_id", "model", "r06_dev_fold"])
    metadata = table.schema.metadata or {}
    projection_split = metadata.get(b"r06_split_sha256")
    if projection_split is None or _metadata_text(projection_split) != expected_digest:
        raise DataContractError("Dev projection is not authenticated to the frozen split SHA-256")
    projection = table.to_pandas()
    required = {"id", "prompt_id", "model", "r06_dev_fold"}
    if not required.issubset(projection.columns):
        raise DataContractError("approved Dev projection has an incomplete identity schema")
    projection = projection.copy()
    if projection[list(required)].isna().any().any():
        raise DataContractError("approved Dev projection identity contains null fields")
    projection["id"] = projection["id"].astype(str)
    projection["prompt_id"] = projection["prompt_id"].astype(str)
    projection["model"] = projection["model"].astype(str)
    raw_fold = pd.to_numeric(projection["r06_dev_fold"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(raw_fold).all() or not np.equal(raw_fold, np.floor(raw_fold)).all():
        raise DataContractError("approved Dev projection fold values are not finite integers")
    projection["r06_dev_fold"] = raw_fold.astype(np.int64)
    if projection["id"].duplicated().any():
        raise DataContractError("approved Dev projection has duplicate IDs")

    assignments = pd.read_csv(assignments_path, dtype={"id": str, "prompt_id": str, "partition": str})
    if not {"id", "prompt_id", "partition", "r06_dev_fold"}.issubset(assignments.columns):
        raise DataContractError("frozen split assignment schema is incomplete")
    dev_assignments = assignments.loc[assignments["partition"].eq("dev_50"), ["id", "prompt_id", "r06_dev_fold"]].copy()
    if dev_assignments.empty or dev_assignments["id"].isna().any() or dev_assignments["prompt_id"].isna().any():
        raise DataContractError("frozen split has no valid dev_50 assignment rows")
    dev_assignments["id"] = dev_assignments["id"].astype(str)
    dev_assignments["prompt_id"] = dev_assignments["prompt_id"].astype(str)
    assignment_fold = pd.to_numeric(dev_assignments["r06_dev_fold"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(assignment_fold).all() or not np.equal(assignment_fold, np.floor(assignment_fold)).all():
        raise DataContractError("frozen dev_50 assignment folds are not finite integers")
    dev_assignments["r06_dev_fold"] = assignment_fold.astype(np.int64)
    if dev_assignments["id"].duplicated().any():
        raise DataContractError("frozen dev_50 assignments contain duplicate IDs")
    if len(dev_assignments) != 900:
        raise DataContractError("frozen dev_50 assignments must contain exactly 900 IDs")

    projection_dev = projection.loc[projection["id"].isin(set(dev_assignments["id"]))].copy()
    if set(projection_dev["id"]) != set(dev_assignments["id"]) or len(projection_dev) != len(dev_assignments):
        raise DataContractError("Dev projection ID set differs from frozen dev_50 assignments")
    joined = dev_assignments.merge(
        projection_dev,
        on="id",
        how="outer",
        suffixes=("_split", "_projection"),
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise DataContractError("Dev ID join is incomplete between projection and frozen split")
    if (
        not joined["prompt_id_split"].astype(str).equals(joined["prompt_id_projection"].astype(str))
        or not joined["r06_dev_fold_split"].astype(int).equals(joined["r06_dev_fold_projection"].astype(int))
    ):
        raise DataContractError("Dev prompt/fold mapping differs between projection and frozen split")
    truth = joined[["id", "prompt_id_projection", "r06_dev_fold_projection", "model"]].rename(
        columns={"prompt_id_projection": "prompt_id", "r06_dev_fold_projection": "r06_dev_fold"}
    )
    truth["r06_dev_fold"] = truth["r06_dev_fold"].astype(int)
    _validate_dev_identity(truth)
    return truth.sort_values("id", kind="mergesort").reset_index(drop=True)


def _truth_from_roster(roster: Mapping[str, Mapping[str, Any]], authenticated_truth: Any | None = None):
    import pandas as pd

    if authenticated_truth is None:
        raise DataContractError("authenticated projection/split truth is required; OOF-derived truth is prohibited")
    if not isinstance(authenticated_truth, pd.DataFrame):
        raise DataContractError("authenticated Dev truth must be a DataFrame")
    frame = authenticated_truth[["id", "prompt_id", "r06_dev_fold", "model"]].copy().reset_index(drop=True)
    frame["id"] = frame["id"].astype(str)
    frame = frame.sort_values("id", kind="mergesort").reset_index(drop=True)
    _validate_dev_identity(frame)
    anchor_id = "R06_D2_b03_p1p2_2to1"
    anchor = roster.get(anchor_id, {})
    if anchor.get("status") != "AVAILABLE":
        raise DataContractError("B03_D2 Dev-50 OOF is not available from the Volume")
    for run_id, entry in roster.items():
        if entry.get("status") != "AVAILABLE":
            continue
        member = entry["_frame"]
        if len(member) != len(frame) or set(member["id"].astype(str)) != set(frame["id"].astype(str)):
            raise DataContractError(f"OOF ID set differs from authenticated Dev truth: {run_id}")
        other = member.set_index(member["id"].astype(str)).loc[frame["id"], ["prompt_id", "r06_dev_fold", "model"]].reset_index(drop=True)
        if not other["prompt_id"].astype(str).equals(frame["prompt_id"].astype(str)) or not other["r06_dev_fold"].astype(int).equals(frame["r06_dev_fold"].astype(int)) or not other["model"].astype(str).equals(frame["model"].astype(str)):
            raise DataContractError(f"OOF identity differs from B03_D2: {run_id}")
    _validate_dev_identity(frame)
    return frame.reset_index(drop=True)


def _family_members_available(roster: Mapping[str, Mapping[str, Any]], family: str) -> bool:
    return all(roster.get(run_id, {}).get("status") == "AVAILABLE" for run_id in EXPECTED_ROSTER[family])


def complete_family_roster(roster: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return only whole declared families, preserving canonical order."""
    return [family for family in EXPECTED_ROSTER if _family_members_available(roster, family)]


def validate_nested_partition_coverage(outer_fold: int, present_partitions: Iterable[tuple[int, int]]) -> None:
    expected = {(int(outer_fold), inner) for inner in range(5) if inner != int(outer_fold)}
    observed = {(int(outer), int(inner)) for outer, inner in present_partitions}
    if observed != expected:
        missing, extra = sorted(expected - observed), sorted(observed - expected)
        raise DataContractError(f"nested inner coverage differs for outer {outer_fold}; missing={missing}, extra={extra}")


def _logs_from_roster(roster: Mapping[str, Mapping[str, Any]], truth: Any, *, families: Sequence[str], member_overrides: Mapping[str, np.ndarray] | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    member_overrides = member_overrides or {}
    family_logs: dict[str, np.ndarray] = {}
    positions = {str(identifier): index for index, identifier in enumerate(truth["id"].astype(str).tolist())}
    for family in families:
        member_logs = []
        for run_id in EXPECTED_ROSTER[family]:
            if run_id in member_overrides:
                p = member_overrides[run_id]
            else:
                entry = roster.get(run_id, {})
                if entry.get("status") != "AVAILABLE":
                    raise DataContractError(f"family {family} is incomplete at member {run_id}")
                frame = entry["_frame"]
                member_p = entry["_probabilities"]
                member_by_id = {str(identifier): index for index, identifier in enumerate(frame["id"].astype(str).tolist())}
                p = member_p[[member_by_id[str(identifier)] for identifier in truth["id"].astype(str).tolist()]]
            member_logs.append(np.log(normalize_member_probabilities(p)))
        if not member_logs:
            continue
        family_logs[family] = np.mean(np.stack(member_logs, axis=0), axis=0, dtype=np.float64)
    if not family_logs:
        return np.empty((0, len(truth), len(LABEL_ORDER)), dtype=np.float64), family_logs
    ordered = [family for family in families if family in family_logs]
    return np.stack([family_logs[name] for name in ordered], axis=0), family_logs


def _aligned_member_probabilities(entry: Mapping[str, Any], truth: Any) -> np.ndarray:
    frame = entry["_frame"]
    by_id = {str(identifier): index for index, identifier in enumerate(frame["id"].astype(str).tolist())}
    expected = truth["id"].astype(str).tolist()
    if set(by_id) != set(expected) or len(by_id) != len(expected):
        raise DataContractError("member OOF IDs differ from the registered Dev-50 IDs")
    return normalize_member_probabilities(entry["_probabilities"][[by_id[identifier] for identifier in expected]])


def _aligned_member_raw_probabilities(entry: Mapping[str, Any], truth: Any) -> np.ndarray:
    """Return validated source probabilities before E9's clip/renormalization."""
    frame = entry["_frame"]
    columns = [f"prob_{label}" for label in LABEL_ORDER]
    if not set(columns).issubset(frame.columns):
        raise DataContractError("member frame lacks the registered canonical probability columns")
    by_id = {str(identifier): index for index, identifier in enumerate(frame["id"].astype(str).tolist())}
    expected = truth["id"].astype(str).tolist()
    if set(by_id) != set(expected) or len(by_id) != len(expected):
        raise DataContractError("member raw probability IDs differ from the registered Dev-50 IDs")
    return frame.iloc[[by_id[identifier] for identifier in expected]][columns].to_numpy(dtype=np.float64)


def _label_indices(labels: Sequence[Any]) -> np.ndarray:
    index = {label: i for i, label in enumerate(LABEL_ORDER)}
    try:
        result = np.asarray([index[str(label)] for label in labels], dtype=np.int64)
    except KeyError as exc:
        raise DataContractError(f"unknown canonical target label: {exc.args[0]}") from exc
    return result


def _mean_prompt_loss(row_losses: np.ndarray, prompts: Sequence[Any]) -> float:
    prompt_values = np.asarray(list(map(str, prompts)), dtype=object)
    if row_losses.shape != prompt_values.shape or not len(row_losses):
        raise DataContractError("prompt losses and prompt IDs must be nonempty and aligned")
    unique = sorted(set(prompt_values.tolist()))
    per_prompt = [math.fsum(map(float, row_losses[prompt_values == prompt])) / int(np.sum(prompt_values == prompt)) for prompt in unique]
    return float(math.fsum(per_prompt) / len(per_prompt))


def _canonical_training_order(labels: Sequence[Any], prompts: Sequence[Any]) -> np.ndarray:
    """Canonicalize inner rows by prompt and target class for shuffle invariance."""
    y = _label_indices(labels)
    prompt_values = list(map(str, prompts))
    if len(y) != len(prompt_values) or not len(y):
        raise DataContractError("training labels and prompt IDs must be nonempty and aligned")
    pairs = list(zip(prompt_values, y.tolist()))
    if len(set(pairs)) != len(pairs):
        raise DataContractError("inner meta data contains duplicate prompt/class rows")
    unique_prompts = sorted(set(prompt_values))
    for prompt in unique_prompts:
        present = {label for prompt_id, label in pairs if prompt_id == prompt}
        if present != set(range(len(LABEL_ORDER))):
            raise DataContractError("each inner prompt must contain exactly one row per canonical class")
    return np.asarray(sorted(range(len(y)), key=lambda index: (prompt_values[index], int(y[index]))), dtype=np.int64)


def _row_nll(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    maximum = np.max(logits, axis=1)
    lse = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
    return lse - logits[np.arange(len(labels)), labels]


def _fit_temperature(group_logs: np.ndarray, labels: np.ndarray, prompts: Sequence[Any]) -> float:
    from scipy.optimize import minimize_scalar

    def objective(temperature: float) -> float:
        return _mean_prompt_loss(_row_nll(group_logs / float(temperature), labels), prompts)

    result = minimize_scalar(objective, bounds=(0.5, 2.0), method="bounded", options={"xatol": 1e-6})
    if not result.success or not math.isfinite(float(result.x)):
        raise DataContractError("M1 family temperature solver failed")
    return float(result.x)


def _entropic_objective(weights: np.ndarray, logs: np.ndarray, labels: np.ndarray, prompts: Sequence[Any]) -> float:
    logits = np.einsum("gnc,g->nc", logs, weights, optimize=True)
    ll = _mean_prompt_loss(_row_nll(logits, labels), prompts)
    positive = weights > 0.0
    entropy_penalty = float(np.sum(weights[positive] * np.log(len(weights) * weights[positive])))
    return ll + 0.10 * entropy_penalty


def fit_m1_parameters(group_logs: Any, labels: Sequence[Any], prompts: Sequence[Any]) -> dict[str, Any]:
    """Fit per-family temperatures and the registered simplex-constrained pool."""
    from scipy.optimize import minimize

    logs = np.asarray(group_logs, dtype=np.float64)
    y = _label_indices(labels)
    if logs.ndim != 3 or logs.shape[1:] != (len(y), len(LABEL_ORDER)) or len(prompts) != len(y):
        raise DataContractError("M1 expects families x rows x 18, labels, and prompt IDs")
    if not np.isfinite(logs).all():
        raise DataContractError("M1 input family logs are non-finite")
    order = _canonical_training_order(labels, prompts)
    logs = logs[:, order, :]
    y = y[order]
    prompts = [str(prompts[index]) for index in order]
    family_count = logs.shape[0]
    if family_count < 1:
        raise DataContractError("M1 requires at least one complete family")
    temperatures = np.asarray([_fit_temperature(logs[g], y, prompts) for g in range(family_count)], dtype=np.float64)
    tempered = logs / temperatures[:, None, None]
    maximum_concentration = 1.0 / float(min(3, family_count))
    constraints = (
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones_like(w)},
        {"type": "ineq", "fun": lambda w: float(maximum_concentration - np.dot(w, w)), "jac": lambda w: -2.0 * w},
    )
    result = minimize(
        lambda w: _entropic_objective(np.asarray(w, dtype=np.float64), tempered, y, prompts),
        np.full(family_count, 1.0 / family_count, dtype=np.float64),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * family_count,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500, "disp": False},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    residual = max(abs(float(weights.sum()) - 1.0), max(0.0, float(np.dot(weights, weights) - maximum_concentration)), float(np.maximum(-weights, 0.0).max(initial=0.0)))
    if not result.success or not np.isfinite(weights).all() or residual > 1e-7:
        raise DataContractError(f"M1 SLSQP failed or violated constraints: {result.message}; residual={residual}")
    return {
        "temperatures": temperatures.tolist(),
        "weights": weights.tolist(),
        "objective": float(result.fun),
        "iterations": int(getattr(result, "nit", -1)),
        "solver_status": str(result.message),
        "feasibility_residual": residual,
        "maximum_sum_squares": maximum_concentration,
    }


def _fit_m2_bias(logits: np.ndarray) -> dict[str, Any]:
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64)
    class_count = len(LABEL_ORDER)
    if z.ndim != 2 or z.shape[1] != class_count or not np.isfinite(z).all():
        raise DataContractError("M2 logits must be finite rows x 18")

    def centered(raw: np.ndarray) -> np.ndarray:
        return raw - raw.mean()

    def objective(raw: np.ndarray) -> tuple[float, np.ndarray]:
        bias = centered(np.asarray(raw, dtype=np.float64))
        shifted = z + bias
        maximum = np.max(shifted, axis=1)
        lse = maximum + np.log(np.exp(shifted - maximum[:, None]).sum(axis=1))
        value = float(np.mean(lse) - bias.sum() / class_count + 0.005 * np.dot(bias, bias))
        probabilities = _stable_softmax(shifted)
        gradient_bias = probabilities.mean(axis=0) - 1.0 / class_count + 0.01 * bias
        gradient = gradient_bias - gradient_bias.mean()
        return value, gradient

    result = minimize(
        lambda raw: objective(raw)[0],
        np.zeros(class_count, dtype=np.float64),
        jac=lambda raw: objective(raw)[1],
        method="L-BFGS-B",
        options={"gtol": 1e-7, "maxiter": 500, "ftol": 1e-15},
    )
    bias = centered(np.asarray(result.x, dtype=np.float64))
    grad_norm = float(np.linalg.norm(objective(result.x)[1]))
    if not result.success or not np.isfinite(bias).all() or abs(float(bias.mean())) > 1e-10 or grad_norm > 1e-5:
        raise DataContractError(f"M2 L-BFGS bias solver failed: {result.message}; gradient={grad_norm}")
    return {"bias": bias.tolist(), "objective": float(result.fun), "iterations": int(getattr(result, "nit", -1)), "solver_status": str(result.message), "gradient_norm": grad_norm, "bias_l2_norm": float(np.linalg.norm(bias))}


def _m1_logits(group_logs: np.ndarray, state: Mapping[str, Any]) -> np.ndarray:
    weights = np.asarray(state["weights"], dtype=np.float64)
    temperatures = np.asarray(state["temperatures"], dtype=np.float64)
    if group_logs.shape[0] != len(weights) or len(weights) != len(temperatures):
        raise DataContractError("M1 replay input family count differs from state")
    return np.einsum("gnc,g->nc", group_logs / temperatures[:, None, None], weights, optimize=True)


def _fit_m3(group_logs: np.ndarray, labels: Sequence[Any], prompts: Sequence[Any]) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    y = _label_indices(labels)
    logs = np.asarray(group_logs, dtype=np.float64)
    if logs.ndim != 3 or logs.shape[1:] != (len(y), len(LABEL_ORDER)):
        raise DataContractError("M3 expects families x rows x 18 and aligned labels")
    order = _canonical_training_order(labels, prompts)
    logs = logs[:, order, :]
    y = y[order]
    centered = logs - logs.mean(axis=2, keepdims=True)
    raw = centered.transpose(1, 0, 2).reshape(len(y), -1)
    mean = raw.mean(axis=0, dtype=np.float64)
    scale = raw.std(axis=0, ddof=0, dtype=np.float64)
    scale[scale == 0.0] = 1.0
    x = (raw - mean) / scale
    model = LogisticRegression(C=0.05, penalty="l2", solver="lbfgs", tol=1e-6, max_iter=1000, fit_intercept=True)
    model.fit(x, y, sample_weight=np.ones(len(y), dtype=np.float64))
    if int(np.max(model.n_iter_)) >= 1000:
        raise DataContractError("M3 multinomial LR did not converge within 1,000 iterations")
    if model.coef_.shape[0] != len(LABEL_ORDER) or tuple(map(int, model.classes_)) != tuple(range(len(LABEL_ORDER))):
        raise DataContractError("M3 logistic classes are not in frozen canonical index order")
    return {
        "format": "r06a_e9_m3_lr_numeric_state_v1",
        "families": int(logs.shape[0]),
        "n_features": int(raw.shape[1]),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": np.asarray(model.coef_, dtype=np.float64).tolist(),
        "intercept": np.asarray(model.intercept_, dtype=np.float64).tolist(),
        "classes": list(map(int, model.classes_)),
        "C": 0.05,
        "solver": "lbfgs",
        "tol": 1e-6,
        "max_iter": 1000,
        "n_iter": list(map(int, model.n_iter_)),
        "label_order": list(LABEL_ORDER),
    }


def replay_lr_json(group_logs: Any, state: Mapping[str, Any]) -> np.ndarray:
    """Replay M3 from numeric JSON state, without estimator deserialization."""
    logs = np.asarray(group_logs, dtype=np.float64)
    centered = logs - logs.mean(axis=2, keepdims=True)
    raw = centered.transpose(1, 0, 2).reshape(logs.shape[1], -1)
    if state.get("label_order") != list(LABEL_ORDER) or state.get("n_features") != raw.shape[1]:
        raise DataContractError("M3 JSON replay schema mismatch")
    mean = np.asarray(state["mean"], dtype=np.float64)
    scale = np.asarray(state["scale"], dtype=np.float64)
    coef = np.asarray(state["coef"], dtype=np.float64)
    intercept = np.asarray(state["intercept"], dtype=np.float64)
    if mean.shape != (raw.shape[1],) or scale.shape != mean.shape or coef.shape != (len(LABEL_ORDER), raw.shape[1]) or intercept.shape != (len(LABEL_ORDER),):
        raise DataContractError("M3 JSON state numeric shapes are invalid")
    if not all(np.isfinite(item).all() for item in (mean, scale, coef, intercept)) or np.any(scale <= 0.0):
        raise DataContractError("M3 JSON state contains invalid numeric values")
    x = (raw - mean) / scale
    return _stable_softmax(x @ coef.T + intercept)


def fit_fold_methods(group_meta: Any, labels: Sequence[Any], prompts: Sequence[Any], group_test: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit M1/M2/M3 on inner OOF only and produce M0..M3 outer probabilities."""
    meta = np.asarray(group_meta, dtype=np.float64)
    test = np.asarray(group_test, dtype=np.float64)
    if meta.ndim != 3 or test.ndim != 3 or meta.shape[0] != test.shape[0] or meta.shape[2] != len(LABEL_ORDER) or test.shape[2] != len(LABEL_ORDER):
        raise DataContractError("outer fit matrices must be families x rows x 18 and share families")
    order = _canonical_training_order(labels, prompts)
    meta = meta[:, order, :]
    labels = [labels[index] for index in order]
    prompts = [prompts[index] for index in order]
    # Only inner labels are accepted here, so outer-label permutations cannot
    # enter any fitted parameter path.
    m0 = m0_equal_family_pool(test)
    m1_state = fit_m1_parameters(meta, labels, prompts)
    logits_m1_meta = _m1_logits(meta, m1_state)
    logits_m1_test = _m1_logits(test, m1_state)
    m2_state = _fit_m2_bias(logits_m1_meta)
    m2_logits = logits_m1_test + np.asarray(m2_state["bias"], dtype=np.float64)
    m3_state = _fit_m3(meta, labels, prompts)
    probabilities = {
        "M0": m0,
        "M1": _stable_softmax(logits_m1_test),
        "M2": _stable_softmax(m2_logits),
        "M3": replay_lr_json(test, m3_state),
    }
    states = {"M1": m1_state, "M2": m2_state, "M3": m3_state}
    return probabilities, states


def _metric_triplet_from_confusion(confusion: np.ndarray, row_nll_sum: float, total_rows: float) -> dict[str, float]:
    matrix = np.asarray(confusion, dtype=np.float64)
    support = matrix.sum(axis=1)
    predictions = matrix.sum(axis=0)
    recalls = np.divide(np.diag(matrix), support, out=np.zeros_like(support), where=support > 0)
    precision = np.divide(np.diag(matrix), predictions, out=np.zeros_like(predictions), where=predictions > 0)
    f1 = np.divide(2.0 * precision * recalls, precision + recalls, out=np.zeros_like(precision), where=(precision + recalls) > 0)
    return {
        "balanced_accuracy_18": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1)),
        "multi_class_log_loss": float(row_nll_sum / total_rows) if total_rows > 0 else float("nan"),
    }


def weighted_prompt_cluster_metrics(
    truth_indices: Any,
    probabilities: Any,
    prompt_ids: Sequence[Any],
    prompt_multiplicities: Mapping[str, int],
) -> dict[str, Any]:
    """Recompute BA/F1/LL with prompt multiplicities and weighted confusion."""
    y = np.asarray(truth_indices, dtype=np.int64)
    p = normalize_member_probabilities(probabilities)
    prompts = np.asarray(list(map(str, prompt_ids)), dtype=object)
    if len(y) != len(p) or len(prompts) != len(y):
        raise DataContractError("bootstrap inputs are not row-aligned")
    weights = np.asarray([int(prompt_multiplicities.get(str(prompt), 0)) for prompt in prompts], dtype=np.float64)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise DataContractError("bootstrap prompt multiplicities must have positive total mass")
    predicted = p.argmax(axis=1)
    confusion = np.zeros((len(LABEL_ORDER), len(LABEL_ORDER)), dtype=np.float64)
    np.add.at(confusion, (y, predicted), weights)
    row_nll = -np.log(np.clip(p[np.arange(len(y)), y], EPSILON, 1.0))
    return {**_metric_triplet_from_confusion(confusion, float(np.dot(weights, row_nll)), float(weights.sum())), "confusion_matrix_18": confusion.astype(int).tolist(), "total_weight": int(weights.sum())}


def _prompt_draw_matrix(prompt_ids: Sequence[Any], *, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple[list[str], np.ndarray]:
    unique = sorted(set(map(str, prompt_ids)))
    if not unique:
        raise DataContractError("bootstrap needs at least one prompt")
    if n_resamples <= 0:
        raise DataContractError("bootstrap draw count must be positive")
    rng = np.random.default_rng(seed)
    return unique, rng.integers(0, len(unique), size=(n_resamples, len(unique)), endpoint=False)


def paired_prompt_cluster_bootstrap(
    truth: Any,
    probability_sets: Mapping[str, Any],
    comparators: Mapping[str, Any],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    draw_matrix: tuple[list[str], np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Paired prompt bootstrap; repeated prompts become integer row weights."""
    ids = truth["id"].astype(str).tolist()
    prompt_ids = truth["prompt_id"].astype(str).tolist()
    y = _label_indices(truth["model"].astype(str).tolist())
    names, draw_indices = draw_matrix or _prompt_draw_matrix(prompt_ids, n_resamples=n_resamples, seed=seed)
    position = {prompt: index for index, prompt in enumerate(names)}
    candidates = {name: normalize_member_probabilities(value) for name, value in probability_sets.items()}
    refs = {name: normalize_member_probabilities(value) for name, value in comparators.items()}
    if any(len(value) != len(ids) for value in [*candidates.values(), *refs.values()]):
        raise DataContractError("bootstrap probability rows differ from truth")
    metrics = {"balanced_accuracy_18": "higher", "macro_f1": "higher", "multi_class_log_loss": "lower"}
    rows: list[dict[str, Any]] = []
    # Materialize metrics for each model/draw once, then form paired deltas.
    metric_draws: dict[str, dict[str, np.ndarray]] = {}
    all_sets = {**refs, **candidates}
    for model_name, probs in all_sets.items():
        metric_draws[model_name] = _draw_metric_rows(y, probs, prompt_ids, (names, draw_indices))
    baseline_names = list(refs)
    for candidate_name in candidates:
        compare_names = list(baseline_names)
        same_roster_m0 = "M0_secondary_G1_G9" if "secondary_G1_G9" in candidate_name else "M0"
        if candidate_name.startswith(("M1", "M2", "M3")) and same_roster_m0 in all_sets and same_roster_m0 not in compare_names:
            compare_names.append(same_roster_m0)
        improvement_names = [name for name in compare_names if name in metric_draws and name != candidate_name]
        for comparator_name in compare_names:
            if comparator_name not in metric_draws:
                continue
            for metric, direction in metrics.items():
                candidate_probs = candidates[candidate_name]
                comparator_probs = all_sets[comparator_name]
                candidate_nll = float(np.sum(-np.log(np.clip(candidate_probs[np.arange(len(y)), y], EPSILON, 1.0))))
                comparator_nll = float(np.sum(-np.log(np.clip(comparator_probs[np.arange(len(y)), y], EPSILON, 1.0))))
                candidate_metric = _metric_triplet_from_confusion(
                    _confusion_for_probabilities(y, candidate_probs), candidate_nll, float(len(y))
                )[metric]
                comparator_metric = _metric_triplet_from_confusion(
                    _confusion_for_probabilities(y, comparator_probs), comparator_nll, float(len(y))
                )[metric]
                point = float(candidate_metric - comparator_metric)
                # BA/F1/LL are all deltas with candidate-minus-comparator sign.
                deltas = metric_draws[candidate_name][metric] - metric_draws[comparator_name][metric]
                improves = deltas > 0.0 if direction == "higher" else deltas < 0.0
                if improvement_names:
                    all_improved = np.ones(len(deltas), dtype=bool)
                    for other in improvement_names:
                        other_delta = metric_draws[candidate_name][metric] - metric_draws[other][metric]
                        all_improved &= other_delta > 0.0 if direction == "higher" else other_delta < 0.0
                    improve_fraction = float(np.mean(all_improved))
                else:
                    improve_fraction = float(np.mean(improves))
                rows.append({
                    "candidate": candidate_name,
                    "comparator": comparator_name,
                    "metric": metric,
                    "point_delta": point,
                    "ci95_low": float(np.percentile(deltas, 2.5, method="linear")),
                    "ci95_high": float(np.percentile(deltas, 97.5, method="linear")),
                    "fraction_strictly_improving_vs_both": improve_fraction,
                    "n_resamples": int(len(draw_indices)),
                    "seed": int(seed),
                    "prompt_count": int(len(names)),
                })
    return rows


def _confusion_for_probabilities(y: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(LABEL_ORDER), len(LABEL_ORDER)), dtype=np.int64)
    np.add.at(matrix, (y, probabilities.argmax(axis=1)), 1)
    return matrix


def _metric_from_predictions(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    return evaluate_probability_matrix(truth, probabilities)


def _fit_method_name(method: str, *, panel: bool) -> str:
    return f"{method}_secondary_G1_G9" if panel else method


def _canonical_prompt_digest(prompt_ids: Sequence[Any]) -> str:
    values = sorted(set(map(str, prompt_ids)))
    return _sha256_bytes(_canonical_json_bytes(values))


def _canonical_id_prompt_digest(pairs: Any) -> str:
    if isinstance(pairs, Mapping):
        normalized = [(str(identifier), str(prompt)) for identifier, prompt in pairs.items()]
    elif isinstance(pairs, (list, tuple)):
        normalized = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise DataContractError("ID/prompt mapping entries must be two-item sequences")
            identifier, prompt = pair
            if not isinstance(identifier, str) or not isinstance(prompt, str) or not identifier or not prompt:
                raise DataContractError("ID/prompt mapping values must be nonempty strings")
            normalized.append((identifier, prompt))
    else:
        raise DataContractError("ID/prompt mapping must be a list, tuple, or mapping")
    if len({identifier for identifier, _ in normalized}) != len(normalized):
        raise DataContractError("ID/prompt mapping contains duplicate IDs")
    return _sha256_bytes(_canonical_json_bytes(sorted(normalized)))


def _prompt_ids_field(value: Any, *, field: str, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise DataContractError(f"{field} must be a sequence of prompt IDs")
    values = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise DataContractError(f"{field} contains a wrong-type or empty prompt ID")
        values.append(item)
    if len(set(values)) != len(values):
        raise DataContractError(f"{field} contains duplicate prompt IDs")
    if not values and not allow_empty:
        raise DataContractError(f"{field} cannot be empty")
    return values


def _pair_list_field(value: Any, *, field: str) -> list[tuple[str, str]]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise DataContractError(f"{field} must be a sequence of [id, prompt_id] pairs")
    output: list[tuple[str, str]] = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise DataContractError(f"{field} has a malformed ID/prompt pair")
        identifier, prompt = pair
        if not isinstance(identifier, str) or not identifier or not isinstance(prompt, str) or not prompt:
            raise DataContractError(f"{field} has a wrong-type ID/prompt pair")
        output.append((identifier, prompt))
    if len({identifier for identifier, _ in output}) != len(output):
        raise DataContractError(f"{field} contains duplicate IDs")
    return output


def _ancestor_identity(record: Mapping[str, Any], *, where: str) -> str:
    identities: list[str] = []
    for key in ("member_run_id", "experiment_id", "member"):
        if key not in record:
            continue
        value = record[key]
        if not isinstance(value, str) or not value:
            raise DataContractError(f"{where}.{key} must be a nonempty string")
        identities.append(value)
    if not identities or len(set(identities)) != 1:
        raise DataContractError(f"{where} lacks a consistent string member/experiment identity")
    return identities[0]


def _validate_ancestor_manifest_contents(
    manifest: Any,
    ancestor: Mapping[str, Any],
    *,
    where: str,
) -> None:
    if not isinstance(manifest, dict):
        raise DataContractError(f"{where} upstream manifest JSON must be an object")
    ancestor_member = _ancestor_identity(ancestor, where=where)
    manifest_member = _ancestor_identity(manifest, where=f"{where}.manifest")
    if manifest_member != ancestor_member:
        raise DataContractError(f"{where} upstream manifest member identity mismatch")

    outer_fold = ancestor.get("outer_fold")
    inner_fold = ancestor.get("inner_fold")
    if isinstance(outer_fold, bool) or not isinstance(outer_fold, int):
        raise DataContractError(f"{where}.outer_fold must be an integer")
    if "inner_fold" not in ancestor or (inner_fold is not None and (isinstance(inner_fold, bool) or not isinstance(inner_fold, int))):
        raise DataContractError(f"{where}.inner_fold must be an integer or null")
    if isinstance(manifest.get("outer_fold"), bool) or manifest.get("outer_fold") != outer_fold:
        raise DataContractError(f"{where} upstream manifest outer_fold mismatch")
    manifest_inner = manifest.get("inner_fold")
    if (
        "inner_fold" not in manifest
        or (manifest_inner is not None and (isinstance(manifest_inner, bool) or not isinstance(manifest_inner, int)))
        or manifest_inner != inner_fold
    ):
        raise DataContractError(f"{where} upstream manifest inner_fold mismatch")

    for label, prompt_fields, digest_field in (
        ("fit", ("fit_prompt_ids", "fit_prompts"), "fit_prompt_digest"),
        ("predicted", ("predicted_prompt_ids", "predicted_prompts"), "predicted_prompt_digest"),
    ):
        node_prompts = _prompt_ids_field(
            ancestor.get(prompt_fields[0]),
            field=f"{where}.{prompt_fields[0]}",
            allow_empty=bool(ancestor.get("label_free_shared")),
        )
        node_digest = ancestor.get(digest_field)
        if not _valid_sha256(node_digest) or node_digest != _canonical_prompt_digest(node_prompts):
            raise DataContractError(f"{where} {label} prompt digest is invalid")
        manifest_prompt_fields = [field for field in prompt_fields if field in manifest and manifest[field] is not None]
        manifest_digest = manifest.get(digest_field)
        if not manifest_prompt_fields and manifest_digest is None:
            raise DataContractError(f"{where} upstream manifest does not bind {label} prompts")
        for manifest_prompt_field in manifest_prompt_fields:
            manifest_prompts = _prompt_ids_field(
                manifest[manifest_prompt_field],
                field=f"{where}.manifest.{manifest_prompt_field}",
                allow_empty=bool(ancestor.get("label_free_shared")),
            )
            if set(manifest_prompts) != set(node_prompts):
                raise DataContractError(f"{where} upstream manifest {label} prompts mismatch")
        if manifest_digest is not None and manifest_digest != node_digest:
            raise DataContractError(f"{where} upstream manifest {label} prompt digest mismatch")

    ancestor_artifact_sha = ancestor.get("artifact_sha256")
    manifest_artifact_shas = [manifest[key] for key in ("oof_sha256", "artifact_sha256") if key in manifest]
    if not _valid_sha256(ancestor_artifact_sha) or not manifest_artifact_shas:
        raise DataContractError(f"{where} upstream manifest does not bind its OOF/artifact digest")
    if any(value != ancestor_artifact_sha for value in manifest_artifact_shas):
        raise DataContractError(f"{where} upstream manifest OOF/artifact digest mismatch")


def _validate_upstream_ancestors(
    ancestors: Any,
    *,
    allowed_prompts: set[str],
    trusted_id_prompt: Mapping[str, str],
    path: str = "upstream",
    require_nonempty: bool = True,
) -> None:
    if not isinstance(ancestors, list) or (require_nonempty and not ancestors):
        raise DataContractError(f"{path} fitted lineage is missing")
    for index, ancestor in enumerate(ancestors):
        where = f"{path}[{index}]"
        if not isinstance(ancestor, Mapping):
            raise DataContractError(f"{where} must be an object")
        source_kind = ancestor.get("source_kind")
        if source_kind is not None and not isinstance(source_kind, str):
            raise DataContractError(f"{where}.source_kind must be a string")
        sliced = ancestor.get("slice_of_global_oof", False)
        if not isinstance(sliced, bool):
            raise DataContractError(f"{where}.slice_of_global_oof must be a boolean")
        if sliced or source_kind in {"sliced_global_oof", "conventional_global_oof"}:
            raise DataContractError(f"{where} is a slice of conventional global OOF")
        label_free = ancestor.get("label_free_shared")
        if not isinstance(label_free, bool):
            raise DataContractError(f"{where} label_free_shared must be a boolean")
        anc_fit_list = _prompt_ids_field(ancestor.get("fit_prompt_ids"), field=f"{where}.fit_prompt_ids", allow_empty=label_free)
        anc_pred_list = _prompt_ids_field(ancestor.get("predicted_prompt_ids"), field=f"{where}.predicted_prompt_ids", allow_empty=label_free)
        anc_fit = set(anc_fit_list)
        anc_pred = set(anc_pred_list)
        if (not label_free and not anc_fit) or not anc_fit.issubset(allowed_prompts) or not anc_pred.issubset(allowed_prompts):
            raise DataContractError(f"{where} fitted ancestor crosses an outer/inner exclusion boundary")
        if ancestor.get("fit_prompt_digest") != _canonical_prompt_digest(anc_fit):
            raise DataContractError(f"{where} fit prompt digest mismatch")
        if ancestor.get("predicted_prompt_digest") != _canonical_prompt_digest(anc_pred):
            raise DataContractError(f"{where} predicted prompt digest mismatch")
        fit_pairs = _pair_list_field(ancestor.get("fit_id_prompt_pairs"), field=f"{where}.fit_id_prompt_pairs")
        pred_pairs = _pair_list_field(ancestor.get("predicted_id_prompt_pairs"), field=f"{where}.predicted_id_prompt_pairs")
        if {prompt for _, prompt in fit_pairs} != anc_fit or {prompt for _, prompt in pred_pairs} != anc_pred:
            raise DataContractError(f"{where} ID/prompt pairs do not cover declared prompt partitions")
        expected_fit_pairs = {(identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in anc_fit}
        expected_pred_pairs = {(identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in anc_pred}
        if set(fit_pairs) != expected_fit_pairs or set(pred_pairs) != expected_pred_pairs:
            raise DataContractError(f"{where} ID/prompt mapping is not the complete authenticated partition")
        if ancestor.get("fit_id_prompt_digest") != _canonical_id_prompt_digest(fit_pairs):
            raise DataContractError(f"{where} fit ID/prompt mapping digest mismatch")
        if ancestor.get("predicted_id_prompt_digest") != _canonical_id_prompt_digest(pred_pairs):
            raise DataContractError(f"{where} predicted ID/prompt mapping digest mismatch")
        for identifier, prompt in [*fit_pairs, *pred_pairs]:
            if trusted_id_prompt.get(identifier) != prompt:
                raise DataContractError(f"{where} relabels an ID/prompt pair from the authenticated Dev mapping")
        artifact_sha = ancestor.get("artifact_sha256")
        if not _valid_sha256(artifact_sha) or ancestor.get("pinned_artifact_sha256") != artifact_sha:
            raise DataContractError(f"{where} lacks a matching pinned artifact SHA-256")
        if not _valid_sha256(ancestor.get("upstream_manifest_sha256")):
            raise DataContractError(f"{where} lacks its pinned upstream manifest SHA-256")
        upstream_manifest_path = ancestor.get("upstream_manifest_path")
        if not isinstance(upstream_manifest_path, str):
            raise DataContractError(f"{where}.upstream_manifest_path must pin an immutable Volume manifest")
        pinned_manifest_path = _assert_volume_path(Path(upstream_manifest_path), under_runs=True)
        if pinned_manifest_path.suffix != ".json":
            raise DataContractError(f"{where} upstream manifest must have a .json suffix")
        if not pinned_manifest_path.is_file():
            raise DataContractError(f"{where} upstream manifest is missing from the Volume")
        try:
            manifest_bytes = pinned_manifest_path.read_bytes()
            if _sha256_bytes(manifest_bytes) != ancestor["upstream_manifest_sha256"]:
                raise DataContractError(f"{where} upstream manifest SHA-256 does not match its Volume object")
            ancestor_manifest = json.loads(manifest_bytes)
        except DataContractError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise DataContractError(f"{where} upstream manifest is not valid JSON") from exc
        _validate_ancestor_manifest_contents(ancestor_manifest, ancestor, where=where)
        artifact_path = ancestor.get("artifact_path")
        if not isinstance(artifact_path, str):
            raise DataContractError(f"{where}.artifact_path must pin an immutable Volume artifact")
        pinned_path = _assert_volume_path(Path(artifact_path), under_runs=True)
        if not pinned_path.is_file() or _sha256_file(pinned_path) != artifact_sha:
            raise DataContractError(f"{where} pinned artifact SHA-256 does not match its Volume object")
        if label_free:
            if not _valid_sha256(ancestor.get("feature_sha256")):
                raise DataContractError(f"{where} shared label-free feature lacks its immutable digest")
        else:
            if not _valid_sha256(ancestor.get("model_sha256")):
                raise DataContractError(f"{where} fitted ancestor lacks model SHA-256")
            config_digest = ancestor.get("producer_config_sha256", ancestor.get("producer_config_digest"))
            if not _valid_sha256(config_digest):
                raise DataContractError(f"{where} fitted ancestor lacks config digest")
        children = ancestor.get("upstream_manifests")
        _validate_upstream_ancestors(
            children,
            allowed_prompts=anc_fit,
            trusted_id_prompt=trusted_id_prompt,
            path=f"{where}.upstream_manifests",
            require_nonempty=False,
        )


def _validate_lineage_record(
    manifest: Mapping[str, Any],
    *,
    member_run_id: str,
    expected_oof_sha256: str,
    outer_fold: int,
    inner_fold: int | None,
    fit_prompts: Sequence[Any],
    predicted_prompts: Sequence[Any],
    expected_fit_id_prompt_pairs: Sequence[tuple[str, str]],
    expected_predicted_id_prompt_pairs: Sequence[tuple[str, str]],
    trusted_id_prompt: Mapping[str, str],
) -> dict[str, Any]:
    """Validate producer identity and recursive exclusion evidence.

    Inner predictions must come from a fresh producer fit on the 30 prompts
    outside outer k and inner j. A conventional 900-row OOF slice is rejected
    even when its target prompt happened to be held out.
    """
    if not isinstance(manifest, Mapping):
        raise DataContractError("nested lineage manifest must be a JSON object")
    expected_fit = set(map(str, fit_prompts))
    expected_predicted = set(map(str, predicted_prompts))
    observed_member = manifest.get("member_run_id")
    if not isinstance(observed_member, str) or observed_member != member_run_id:
        raise DataContractError("nested producer member_run_id mismatch")
    observed_oof_digest = manifest.get("member_oof_sha256")
    if not isinstance(observed_oof_digest, str) or observed_oof_digest != expected_oof_sha256:
        raise DataContractError("nested producer member OOF digest mismatch")
    if isinstance(manifest.get("outer_fold"), bool) or not isinstance(manifest.get("outer_fold"), int) or manifest.get("outer_fold") != int(outer_fold):
        raise DataContractError("nested producer outer fold mismatch")
    if inner_fold is not None and (
        isinstance(manifest.get("inner_fold"), bool)
        or not isinstance(manifest.get("inner_fold"), int)
        or manifest.get("inner_fold") != int(inner_fold)
    ):
        raise DataContractError("nested producer inner fold mismatch")
    source_kind = manifest.get("source_kind")
    if source_kind is not None and not isinstance(source_kind, str):
        raise DataContractError("producer source_kind must be a string")
    sliced = manifest.get("slice_of_global_oof", False)
    if not isinstance(sliced, bool):
        raise DataContractError("producer slice_of_global_oof must be a boolean")
    if sliced or source_kind in {"sliced_global_oof", "conventional_global_oof"}:
        raise DataContractError("sliced conventional global OOF is not an admissible nested producer")
    if not _valid_sha256(manifest.get("producer_config_sha256", manifest.get("producer_config_digest"))):
        raise DataContractError("producer config digest is absent or invalid")
    if not _valid_sha256(manifest.get("model_sha256")):
        raise DataContractError("producer model SHA-256 is absent or invalid")
    producer_artifact_path = manifest.get("producer_artifact_path")
    producer_artifact_sha256 = manifest.get("producer_artifact_sha256")
    if not isinstance(producer_artifact_path, str) or not _valid_sha256(producer_artifact_sha256):
        raise DataContractError("producer lineage lacks a pinned model artifact path and SHA-256")
    if producer_artifact_sha256 != manifest.get("model_sha256"):
        raise DataContractError("producer model and artifact SHA-256 fields disagree")
    producer_artifact = _assert_volume_path(Path(producer_artifact_path), under_runs=True)
    if not producer_artifact.is_file() or _sha256_file(producer_artifact) != producer_artifact_sha256:
        raise DataContractError("producer model artifact SHA-256 does not match its Volume object")
    producer_manifest_path = manifest.get("producer_manifest_path")
    producer_manifest_sha256 = manifest.get("producer_manifest_sha256")
    if not isinstance(producer_manifest_path, str) or not _valid_sha256(producer_manifest_sha256):
        raise DataContractError("producer lineage lacks its actual upstream manifest path and SHA-256")
    producer_manifest = _assert_volume_path(Path(producer_manifest_path), under_runs=True)
    if not producer_manifest.is_file() or _sha256_file(producer_manifest) != producer_manifest_sha256:
        raise DataContractError("producer upstream manifest SHA-256 does not match its Volume object")
    if _parse_label_order(manifest.get("label_order")) != LABEL_ORDER:
        raise DataContractError("producer lineage label order differs from canonical order")
    actual_fit = set(_prompt_ids_field(manifest.get("fit_prompt_ids"), field="fit_prompt_ids"))
    actual_predicted = set(_prompt_ids_field(manifest.get("predicted_prompt_ids"), field="predicted_prompt_ids"))
    if actual_fit != expected_fit or actual_predicted != expected_predicted:
        raise DataContractError("producer fit/predicted prompt membership differs from registered partition")
    if manifest.get("fit_prompt_digest") != _canonical_prompt_digest(actual_fit):
        raise DataContractError("producer fit_prompt_digest does not authenticate its membership")
    if manifest.get("predicted_prompt_digest") != _canonical_prompt_digest(actual_predicted):
        raise DataContractError("producer predicted_prompt_digest does not authenticate its membership")
    actual_fit_pairs = _pair_list_field(manifest.get("fit_id_prompt_pairs"), field="fit_id_prompt_pairs")
    actual_predicted_pairs = _pair_list_field(manifest.get("predicted_id_prompt_pairs"), field="predicted_id_prompt_pairs")
    if set(actual_fit_pairs) != set(expected_fit_id_prompt_pairs) or set(actual_predicted_pairs) != set(expected_predicted_id_prompt_pairs):
        raise DataContractError("producer ID/prompt mapping differs from authenticated partition")
    if manifest.get("fit_id_prompt_digest") != _canonical_id_prompt_digest(actual_fit_pairs):
        raise DataContractError("producer fit ID/prompt mapping digest mismatch")
    if manifest.get("predicted_id_prompt_digest") != _canonical_id_prompt_digest(actual_predicted_pairs):
        raise DataContractError("producer predicted ID/prompt mapping digest mismatch")
    for identifier, prompt in [*actual_fit_pairs, *actual_predicted_pairs]:
        if trusted_id_prompt.get(identifier) != prompt:
            raise DataContractError("producer relabels an ID/prompt pair from authenticated Dev truth")
    if inner_fold is not None and len(actual_fit) != 30:
        raise DataContractError("nested producer must train on exactly 30 prompts")
    if inner_fold is None and len(actual_fit) != 40:
        raise DataContractError("outer producer must train on exactly 40 prompts")
    _validate_upstream_ancestors(
        manifest.get("upstream_manifests"),
        allowed_prompts=expected_fit,
        trusted_id_prompt=trusted_id_prompt,
    )
    return {
        "status": "VERIFIED",
        "member_run_id": member_run_id,
        "outer_fold": int(outer_fold),
        "inner_fold": None if inner_fold is None else int(inner_fold),
        "fit_prompt_digest": _canonical_prompt_digest(actual_fit),
        "predicted_prompt_digest": _canonical_prompt_digest(actual_predicted),
        "fit_id_prompt_digest": _canonical_id_prompt_digest(actual_fit_pairs),
        "predicted_id_prompt_digest": _canonical_id_prompt_digest(actual_predicted_pairs),
        "producer_config_sha256": manifest.get("producer_config_sha256", manifest.get("producer_config_digest")),
        "model_sha256": manifest["model_sha256"],
        "producer_manifest_sha256": producer_manifest_sha256,
    }


def validate_nested_lineage(
    manifest: Mapping[str, Any],
    *,
    member_run_id: str,
    expected_oof_sha256: str,
    outer_fold: int,
    inner_fold: int,
    fit_prompt_ids: Sequence[Any],
    predicted_prompt_ids: Sequence[Any],
    expected_fit_id_prompt_pairs: Sequence[tuple[str, str]],
    expected_predicted_id_prompt_pairs: Sequence[tuple[str, str]],
    trusted_id_prompt: Mapping[str, str],
) -> dict[str, Any]:
    return _validate_lineage_record(
        manifest,
        member_run_id=member_run_id,
        expected_oof_sha256=expected_oof_sha256,
        outer_fold=outer_fold,
        inner_fold=inner_fold,
        fit_prompts=fit_prompt_ids,
        predicted_prompts=predicted_prompt_ids,
        expected_fit_id_prompt_pairs=expected_fit_id_prompt_pairs,
        expected_predicted_id_prompt_pairs=expected_predicted_id_prompt_pairs,
        trusted_id_prompt=trusted_id_prompt,
    )


def _load_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DataContractError(f"JSON manifest must be an object: {path}")
    return value


def _outer_fold_prompt_sets(truth: Any, outer_fold: int) -> tuple[list[str], list[str]]:
    frame = truth[["prompt_id", "r06_dev_fold"]].drop_duplicates()
    prompts = frame["prompt_id"].astype(str).tolist()
    test = sorted(frame.loc[frame["r06_dev_fold"].astype(int) == int(outer_fold), "prompt_id"].astype(str).unique())
    fit = sorted(set(prompts) - set(test))
    if len(test) != 10 or len(fit) != 40:
        raise DataContractError("frozen outer prompt partition is not 10/40")
    return fit, test


def _audit_nested_member(member: Mapping[str, Any], truth: Any) -> tuple[dict[str, Any], dict[tuple[int, int], np.ndarray]]:
    """Load and verify one member's five outer and twenty nested partitions."""
    run_id = str(member["run_id"])
    digest = str(member.get("sha256", ""))
    attempt_root = Path(str(member.get("_attempt_root", "")))
    report: dict[str, Any] = {"member_run_id": run_id, "oof_sha256": digest, "outer": {}, "nested": {}}
    nested: dict[tuple[int, int], np.ndarray] = {}
    if not attempt_root.is_dir():
        return {**report, "status": "INCOMPLETE", "reason": "member attempt root is unavailable for lineage audit"}, nested
    row_by_id = {str(value): i for i, value in enumerate(truth["id"].astype(str).tolist())}
    prompt_fold = truth.drop_duplicates("prompt_id").set_index(truth.drop_duplicates("prompt_id")["prompt_id"].astype(str))["r06_dev_fold"].astype(int).to_dict()
    trusted_id_prompt = dict(zip(truth["id"].astype(str), truth["prompt_id"].astype(str)))
    member_probabilities = member["_probabilities"]
    member_ids = member["_frame"]["id"].astype(str).tolist()
    member_positions = {identifier: idx for idx, identifier in enumerate(member_ids)}
    for k in range(5):
        fit_prompts, test_prompts = _outer_fold_prompt_sets(truth, k)
        fit_set = set(fit_prompts)
        test_set = set(test_prompts)
        fit_pairs = sorted((identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in fit_set)
        test_pairs = sorted((identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in test_set)
        outer_dir = attempt_root / f"outer_{k}"
        outer_manifest_path = outer_dir / "artifact_manifest.json"
        try:
            _assert_volume_path(outer_manifest_path, under_runs=True)
            manifest = _load_json_object(outer_manifest_path)
            checked = _validate_lineage_record(
                manifest,
                member_run_id=run_id,
                expected_oof_sha256=digest,
                outer_fold=k,
                inner_fold=None,
                fit_prompts=fit_prompts,
                predicted_prompts=test_prompts,
                expected_fit_id_prompt_pairs=fit_pairs,
                expected_predicted_id_prompt_pairs=test_pairs,
                trusted_id_prompt=trusted_id_prompt,
            )
            checked["lineage_manifest_sha256"] = _sha256_file(outer_manifest_path)
            report["outer"][str(k)] = checked
        except (OSError, ValueError, TypeError, OverflowError, DataContractError, json.JSONDecodeError) as exc:
            report["outer"][str(k)] = {"status": "INCOMPLETE", "reason": str(exc)}
        for j in range(5):
            if j == k:
                continue
            expected_fit = sorted(prompt for prompt, fold in prompt_fold.items() if fold not in {k, j})
            predicted = sorted(prompt for prompt, fold in prompt_fold.items() if fold == j)
            expected_fit_set = set(expected_fit)
            predicted_set = set(predicted)
            expected_fit_pairs = sorted((identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in expected_fit_set)
            expected_predicted_pairs = sorted((identifier, prompt) for identifier, prompt in trusted_id_prompt.items() if prompt in predicted_set)
            nested_dir = attempt_root / "nested" / f"outer_{k}" / f"inner_{j}"
            manifest_path = nested_dir / "artifact_manifest.json"
            oof_path = nested_dir / "fold_oof.parquet"
            try:
                _assert_volume_path(manifest_path, under_runs=True)
                manifest = _load_json_object(manifest_path)
                checked = validate_nested_lineage(
                    manifest,
                    member_run_id=run_id,
                    expected_oof_sha256=digest,
                    outer_fold=k,
                    inner_fold=j,
                    fit_prompt_ids=expected_fit,
                    predicted_prompt_ids=predicted,
                    expected_fit_id_prompt_pairs=expected_fit_pairs,
                    expected_predicted_id_prompt_pairs=expected_predicted_pairs,
                    trusted_id_prompt=trusted_id_prompt,
                )
                _assert_volume_path(oof_path, under_runs=True)
                expected_oof_digest = manifest.get("fold_oof_sha256")
                if not _valid_sha256(expected_oof_digest) or not oof_path.is_file() or _sha256_file(oof_path) != expected_oof_digest:
                    raise DataContractError("nested fold OOF missing or digest mismatch")
                import pyarrow.parquet as pq

                table = pq.read_table(oof_path)
                metadata = table.schema.metadata or {}
                _scope_from_arrow(metadata, experiment_id=run_id)
                nested_frame = table.to_pandas()
                prob_cols = [f"prob_{label}" for label in LABEL_ORDER]
                if not {"id", "prompt_id", "r06_dev_fold", "model", "pred_model", *prob_cols}.issubset(nested_frame.columns):
                    raise DataContractError("nested OOF schema incomplete")
                identity_columns = ["id", "prompt_id", "r06_dev_fold", "model", "pred_model"]
                if nested_frame[identity_columns].isna().any().any():
                    raise DataContractError("nested OOF identity contains null values")
                nested_folds = nested_frame["r06_dev_fold"].to_numpy(dtype=np.float64)
                if not np.isfinite(nested_folds).all() or not np.equal(nested_folds, np.floor(nested_folds)).all():
                    raise DataContractError("nested OOF fold values are not finite integers")
                nested_frame["id"] = nested_frame["id"].astype(str)
                nested_frame["prompt_id"] = nested_frame["prompt_id"].astype(str)
                nested_frame["model"] = nested_frame["model"].astype(str)
                nested_frame = nested_frame.sort_values("id", kind="mergesort").reset_index(drop=True)
                expected_ids = set(truth.loc[truth["prompt_id"].astype(str).isin(predicted), "id"].astype(str))
                if set(nested_frame["id"]) != expected_ids or len(nested_frame) != len(expected_ids):
                    raise DataContractError("nested partition does not predict exactly its registered inner block")
                observed_pairs = sorted(zip(nested_frame["id"].astype(str), nested_frame["prompt_id"].astype(str)))
                if observed_pairs != expected_predicted_pairs or _canonical_id_prompt_digest(observed_pairs) != manifest.get("predicted_id_prompt_digest"):
                    raise DataContractError("nested OOF ID/prompt mapping differs from its authenticated partition digest")
                nested_by_id = nested_frame.set_index("id")
                expected_truth = truth.set_index(truth["id"].astype(str))
                for identifier in expected_ids:
                    if (
                        str(nested_by_id.loc[identifier, "prompt_id"]) != str(expected_truth.loc[identifier, "prompt_id"])
                        or str(nested_by_id.loc[identifier, "model"]) != str(expected_truth.loc[identifier, "model"])
                        or int(nested_by_id.loc[identifier, "r06_dev_fold"]) != int(expected_truth.loc[identifier, "r06_dev_fold"])
                    ):
                        raise DataContractError("nested partition identity differs from frozen Dev truth")
                aligned = nested_frame[prob_cols].to_numpy(dtype=np.float64)
                if (
                    not np.isfinite(aligned).all()
                    or np.any(aligned < 0.0)
                    or np.any(aligned > 1.0)
                    or not np.allclose(aligned.sum(axis=1), 1.0, rtol=0.0, atol=1e-5)
                ):
                    raise DataContractError("nested probabilities violate the finite [0,1] or row-sum contract")
                expected_pred = np.asarray(LABEL_ORDER, dtype=object)[aligned.argmax(axis=1)]
                if nested_frame["pred_model"].astype(str).tolist() != expected_pred.tolist():
                    raise DataContractError("nested pred_model is not the first-canonical-label argmax")
                nested[(k, j)] = normalize_member_probabilities(aligned)
                report["nested"][f"{k}:{j}"] = checked | {"fold_oof_sha256": manifest["fold_oof_sha256"], "lineage_manifest_sha256": _sha256_file(manifest_path), "status": "VERIFIED"}
            except (OSError, ValueError, TypeError, OverflowError, DataContractError, json.JSONDecodeError) as exc:
                report["nested"][f"{k}:{j}"] = {"status": "INCOMPLETE", "reason": str(exc)}
    all_ok = all(value.get("status") == "VERIFIED" for value in report["outer"].values()) and all(value.get("status") == "VERIFIED" for value in report["nested"].values())
    report["status"] = "VERIFIED" if all_ok else "INCOMPLETE"
    return report, nested


def _assemble_nested_family_logs(
    roster: Mapping[str, Mapping[str, Any]],
    nested_predictions: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    truth: Any,
    *,
    families: Sequence[str],
    outer_fold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Assemble aligned X_meta[k], y_meta, prompts, X_test[k] by exact IDs."""
    for family in families:
        for run_id in EXPECTED_ROSTER[family]:
            validate_nested_partition_coverage(outer_fold, nested_predictions.get(run_id, {}).keys())
    outer_ids = truth.loc[truth["r06_dev_fold"].astype(int) == int(outer_fold), "id"].astype(str).tolist()
    meta_parts: list[tuple[list[str], np.ndarray]] = []
    for inner_fold in range(5):
        if inner_fold == outer_fold:
            continue
        predicted_prompts = sorted(truth.loc[truth["r06_dev_fold"].astype(int) == inner_fold, "prompt_id"].astype(str).unique())
        inner_rows = truth.loc[truth["prompt_id"].astype(str).isin(predicted_prompts)].sort_values("id", kind="mergesort")
        inner_ids = inner_rows["id"].astype(str).tolist()
        group_arrays = []
        for family in families:
            member_logs = []
            for run_id in EXPECTED_ROSTER[family]:
                if run_id not in nested_predictions or (outer_fold, inner_fold) not in nested_predictions[run_id]:
                    raise DataContractError(f"nested predictions missing for {run_id}, outer {outer_fold}, inner {inner_fold}")
                arr = nested_predictions[run_id][(outer_fold, inner_fold)]
                if len(arr) != len(inner_ids):
                    raise DataContractError(f"nested prediction row count mismatch for {run_id}, outer {outer_fold}, inner {inner_fold}")
                # _audit_nested_member stores every partition in sorted-ID
                # order, matching this explicitly sorted truth partition.
                member_aligned = arr
                member_logs.append(np.log(normalize_member_probabilities(member_aligned)))
            group_arrays.append(np.mean(np.stack(member_logs, axis=0), axis=0, dtype=np.float64))
        meta_parts.append((inner_ids, np.stack(group_arrays, axis=0)))
    meta_map: dict[str, np.ndarray] = {}
    for ids, array in meta_parts:
        for position, row_id in enumerate(ids):
            if row_id in meta_map:
                raise DataContractError("nested prediction ID occurs in more than one inner block")
            meta_map[row_id] = array[:, position, :]
    expected_meta = truth.loc[truth["r06_dev_fold"].astype(int) != int(outer_fold), "id"].astype(str).tolist()
    if set(meta_map) != set(expected_meta) or len(meta_map) != len(expected_meta):
        raise DataContractError("X_meta does not cover every one of the 40 outer-train prompts exactly once")
    ordered_meta = sorted(expected_meta)
    x_meta = np.stack([meta_map[row_id] for row_id in ordered_meta], axis=1)
    indexed = truth.set_index(truth["id"].astype(str))
    labels = indexed.loc[ordered_meta, "model"].astype(str).tolist()
    prompts = indexed.loc[ordered_meta, "prompt_id"].astype(str).tolist()
    # X_test is assembled from normal outer OOF members in the same exact ID order.
    test_groups = []
    row_positions = {str(identifier): index for index, identifier in enumerate(truth["id"].astype(str).tolist())}
    for family in families:
        member_logs = []
        for run_id in EXPECTED_ROSTER[family]:
            entry = roster[run_id]
            member_frame = entry["_frame"]
            p_by_id = {str(identifier): pos for pos, identifier in enumerate(member_frame["id"].astype(str).tolist())}
            p = entry["_probabilities"][[p_by_id[row_id] for row_id in outer_ids]]
            member_logs.append(np.log(normalize_member_probabilities(p)))
        test_groups.append(np.mean(np.stack(member_logs, axis=0), axis=0, dtype=np.float64))
    return x_meta, np.asarray(labels, dtype=object), np.asarray(prompts, dtype=object), np.stack(test_groups, axis=0)


def _per_class_rows(truth: Any, predictions: Mapping[str, np.ndarray], *, comparator_probabilities: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    labels = truth["model"].astype(str).tolist()
    rows: list[dict[str, Any]] = []
    arrays = dict(comparator_probabilities) | dict(predictions)
    for method, matrix in arrays.items():
        pred_indices = normalize_member_probabilities(matrix).argmax(axis=1)
        for class_index, label in enumerate(LABEL_ORDER):
            mask = np.asarray(labels, dtype=object) == label
            support = int(mask.sum())
            tp = int(np.sum(mask & (pred_indices == class_index)))
            recall = float(tp / support) if support else 0.0
            row: dict[str, Any] = {"method": method, "label": label, "support": support, "predictions": int(np.sum(pred_indices == class_index)), "tp": tp, "recall": recall}
            for comparator_name, comparator_matrix in comparator_probabilities.items():
                comp_pred = normalize_member_probabilities(comparator_matrix).argmax(axis=1)
                comp_tp = int(np.sum(mask & (comp_pred == class_index)))
                row[f"delta_recall_vs_{comparator_name}"] = recall - (float(comp_tp / support) if support else 0.0)
            m0_name = "M0_secondary_G1_G9" if "secondary_G1_G9" in method else "M0"
            if m0_name in predictions and method.startswith(("M1", "M2", "M3")):
                m0_pred = normalize_member_probabilities(predictions[m0_name]).argmax(axis=1)
                m0_tp = int(np.sum(mask & (m0_pred == class_index)))
                row["delta_recall_vs_M0"] = recall - (float(m0_tp / support) if support else 0.0)
            rows.append(row)
    return rows


def _leave_one_family_rows(
    truth: Any,
    family_test: np.ndarray,
    family_meta_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    families: Sequence[str],
    full_probabilities: Mapping[str, np.ndarray],
    draw_matrix: tuple[list[str], np.ndarray],
) -> list[dict[str, Any]]:
    loo: dict[str, np.ndarray] = {}
    y = _label_indices(truth["model"].astype(str).tolist())
    prompt_ids = truth["prompt_id"].astype(str).tolist()
    full_metrics = {method: evaluate_probability_matrix(truth, matrix) for method, matrix in full_probabilities.items()}
    full_draws = {method: _draw_metric_rows(y, matrix, prompt_ids, draw_matrix) for method, matrix in full_probabilities.items()}
    for omitted_idx, omitted in enumerate(families):
        keep = [idx for idx in range(len(families)) if idx != omitted_idx]
        if not keep:
            raise DataContractError("leave-one-family-out cannot remove the only family")
        out = {name: np.empty_like(matrix, dtype=np.float64) for name, matrix in full_probabilities.items()}
        for fold in range(5):
            meta, labels, prompts = family_meta_by_fold[fold]
            test_mask = truth["r06_dev_fold"].astype(int).to_numpy() == fold
            fold_probs, _state = fit_fold_methods(meta[keep], labels, prompts, family_test[keep, test_mask, :])
            for name in out:
                out[name][test_mask] = fold_probs[name]
        for name, matrix in out.items():
            loo[f"{name}_minus_{omitted}"] = matrix
    rows = []
    for omitted in families:
        for method, full in full_probabilities.items():
            reduced = loo[f"{method}_minus_{omitted}"]
            reduced_metrics = evaluate_probability_matrix(truth, reduced)
            reduced_draws = _draw_metric_rows(y, reduced, prompt_ids, draw_matrix)
            for metric in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1"):
                deltas = reduced_draws[metric] - full_draws[method][metric]
                rows.append({
                    "method": method,
                    "omitted_family": omitted,
                    "metric": metric,
                    "point_delta_vs_full": float(reduced_metrics[metric] - full_metrics[method][metric]),
                    "ci95_low": float(np.percentile(deltas, 2.5, method="linear")),
                    "ci95_high": float(np.percentile(deltas, 97.5, method="linear")),
                    "n_resamples": int(len(deltas)),
                    "seed": BOOTSTRAP_SEED,
                })
    return rows


def _leave_one_family_m0_rows(
    truth: Any,
    family_logs: Mapping[str, np.ndarray],
    *,
    method_name: str,
    draw_matrix: tuple[list[str], np.ndarray],
) -> list[dict[str, Any]]:
    """M0-only whole-family ablations for certified available subsets."""
    families = list(family_logs)
    if len(families) < 2:
        return []
    full = m0_equal_family_pool(np.stack([family_logs[name] for name in families], axis=0))
    y = _label_indices(truth["model"].astype(str).tolist())
    prompts = truth["prompt_id"].astype(str).tolist()
    full_metrics = evaluate_probability_matrix(truth, full)
    full_draws = _draw_metric_rows(y, full, prompts, draw_matrix)
    rows = []
    for omitted in families:
        remaining = [name for name in families if name != omitted]
        reduced = m0_equal_family_pool(np.stack([family_logs[name] for name in remaining], axis=0))
        reduced_metrics = evaluate_probability_matrix(truth, reduced)
        reduced_draws = _draw_metric_rows(y, reduced, prompts, draw_matrix)
        for metric in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1"):
            deltas = reduced_draws[metric] - full_draws[metric]
            rows.append({
                "method": method_name,
                "omitted_family": omitted,
                "metric": metric,
                "point_delta_vs_full": float(reduced_metrics[metric] - full_metrics[metric]),
                "ci95_low": float(np.percentile(deltas, 2.5, method="linear")),
                "ci95_high": float(np.percentile(deltas, 97.5, method="linear")),
                "n_resamples": int(len(deltas)),
                "seed": BOOTSTRAP_SEED,
            })
    return rows


def _draw_metric_rows(y: np.ndarray, probs: np.ndarray, prompt_ids: Sequence[Any], draw_matrix: tuple[list[str], np.ndarray]) -> dict[str, np.ndarray]:
    names, draw_indices = draw_matrix
    values = {key: np.empty(len(draw_indices), dtype=np.float64) for key in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1")}
    prompts = np.asarray(list(map(str, prompt_ids)), dtype=object)
    prompt_positions = {prompt: index for index, prompt in enumerate(names)}
    row_prompt_index = np.asarray([prompt_positions[str(prompt)] for prompt in prompts], dtype=np.int64)
    normalized = normalize_member_probabilities(probs)
    predicted = normalized.argmax(axis=1)
    row_nll = -np.log(np.clip(normalized[np.arange(len(y)), y], EPSILON, 1.0))
    for i, selected in enumerate(draw_indices):
        prompt_counts = np.bincount(np.asarray(selected, dtype=np.int64), minlength=len(names))
        row_weights = prompt_counts[row_prompt_index].astype(np.float64, copy=False)
        confusion = np.bincount(y * len(LABEL_ORDER) + predicted, weights=row_weights, minlength=len(LABEL_ORDER) ** 2).reshape(len(LABEL_ORDER), len(LABEL_ORDER))
        total_weight = float(row_weights.sum())
        metrics = _metric_triplet_from_confusion(confusion, float(np.dot(row_weights, row_nll)), total_weight)
        for key in values:
            values[key][i] = metrics[key]
    return values


def _parquet_bytes(frame: Any, *, experiment_id: str):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({key.encode("ascii"): value.encode("ascii") for key, value in _scope_metadata().items()})
    metadata[b"experiment_id"] = experiment_id.encode("utf-8")
    metadata[b"label_order"] = json.dumps(list(LABEL_ORDER), separators=(",", ":")).encode("ascii")
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def validate_oof_scope_metadata(frame: Any, metadata: Mapping[bytes, bytes], *, experiment_id: str, expected_rows: int | None = None) -> None:
    _scope_from_arrow(metadata, experiment_id=experiment_id)
    if expected_rows is not None and len(frame) != expected_rows:
        raise DataContractError("OOF row count differs from registered expectation")


def _write_new_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"


def _manifest_files(directory: Path, files: Mapping[str, bytes]) -> dict[str, dict[str, Any]]:
    return {name: {"size_bytes": len(payload), "sha256": _sha256_bytes(payload)} for name, payload in sorted(files.items())}


def _write_output_bundle(
    *,
    attempt_root: Path,
    payloads: Mapping[str, bytes],
    run_metadata: Mapping[str, Any],
    allow_precommitted: bool = False,
) -> dict[str, Any]:
    if attempt_root.exists() and not allow_precommitted:
        raise DataContractError("E9 immutable attempt path already exists; use a fresh attempt ID")
    if not attempt_root.exists():
        attempt_root.mkdir(parents=True, exist_ok=False)
    for name, payload in payloads.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise DataContractError("E9 output path escapes immutable attempt root")
        target = attempt_root / relative
        if target.exists():
            if not allow_precommitted or not target.is_file() or target.read_bytes() != payload:
                raise DataContractError(f"E9 output would overwrite an existing immutable artifact: {name}")
        else:
            _write_new_bytes(target, payload)
    manifest = {
        "format": "r06a_wave2_e9_artifact_manifest_v1",
        "files": _manifest_files(attempt_root, payloads),
        **dict(run_metadata),
        **_scope_metadata(),
    }
    manifest_bytes = _json_bytes(manifest)
    _write_new_bytes(attempt_root / "artifact_manifest.json", manifest_bytes)
    for name, entry in manifest["files"].items():
        path = attempt_root / name
        if path.stat().st_size != entry["size_bytes"] or _sha256_file(path) != entry["sha256"]:
            raise DataContractError(f"post-write E9 digest verification failed: {name}")
    return {"manifest_sha256": _sha256_file(attempt_root / "artifact_manifest.json"), "output_paths": [str(attempt_root / name) for name in payloads]}


def _status_rows(status: str, reason: str) -> list[dict[str, Any]]:
    return [{"method": method, "status": status, "reason": reason} for method in ("M0", "M1", "M2", "M3")]


def _public_roster(roster: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    full = True
    for family, members in EXPECTED_ROSTER.items():
        group_rows = []
        for run_id in members:
            entry = roster.get(run_id, {"status": "MISSING"})
            if entry.get("status") != "AVAILABLE":
                full = False
            group_rows.append({key: value for key, value in entry.items() if not key.startswith("_")})
        groups[family] = group_rows
    complete_families = [family for family in EXPECTED_ROSTER if _family_members_available(roster, family)]
    missing = [run_id for run_id in [item for family in EXPECTED_ROSTER.values() for item in family] if roster.get(run_id, {}).get("status") != "AVAILABLE"]
    digest_payload = {
        family: [
            {"run_id": item["run_id"], "sha256": item.get("sha256")}
            for item in groups[family]
            if item.get("status") == "AVAILABLE"
        ]
        for family in complete_families
    }
    return {
        "format": "r06a_wave2_e9_roster_v1",
        "expected_members": sum(map(len, EXPECTED_ROSTER.values())),
        "available_members": sum(entry.get("status") == "AVAILABLE" for entry in roster.values()),
        "full_roster_status": "AVAILABLE" if full else "INCOMPLETE",
        "groups": groups,
        "complete_families": complete_families,
        "missing_members": missing,
        "available_complete_family_pool_digest": _sha256_bytes(_canonical_json_bytes(digest_payload)),
        "available_complete_family_pool": digest_payload,
        "pool_policy": "only whole families with all declared members available",
    }


def _clipped_nll(truth: Any, probabilities: Any) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape != (len(truth), len(LABEL_ORDER)) or not np.isfinite(p).all():
        raise DataContractError("clipped-NLL input must be a finite rows x 18 matrix")
    labels = _label_indices(truth["model"].astype(str).tolist())
    values = np.clip(p[np.arange(len(labels)), labels], EPSILON, 1.0)
    return float(-np.log(values).mean())


def _inventory_and_replay(*, volume_root: Path = VOLUME_ROOT) -> dict[str, Any]:
    """Authenticate truth and replay fixed comparators before candidate reads."""
    inventory_errors: list[str] = []
    try:
        authenticated_truth = _authenticated_dev_truth(volume_root)
    except (OSError, ValueError, TypeError, OverflowError, DataContractError) as exc:
        authenticated_truth = None
        inventory_errors.append(f"authenticated Dev truth: {exc}")
    historical_roster, wave1_manifest, roster_errors = _load_roster(
        volume_root,
        requested_run_ids=HISTORICAL_RUN_IDS,
    )
    inventory_errors.extend(roster_errors)
    outcome: dict[str, Any] = {
        "format": "r06a_wave2_e9_inventory_v1",
        "roster": {},
        "wave1_manifest_status": "AVAILABLE" if wave1_manifest is not None else "MISSING_OR_INVALID",
        "inventory_errors": inventory_errors,
        "baseline_replay": {"status": "INCOMPLETE", "reason": None},
        "_roster": historical_roster,
        "_wave1_manifest": wave1_manifest,
        "_truth": None,
        "_baseline_probabilities": {},
        "_baseline_metrics": {},
    }
    truth = None
    try:
        if authenticated_truth is None:
            raise DataContractError("approved projection/split truth is unavailable")
        truth = _truth_from_roster(historical_roster, authenticated_truth)
        outcome["_truth"] = truth
        b03 = _aligned_member_probabilities(historical_roster["R06_D2_b03_p1p2_2to1"], truth)
        outcome["_baseline_probabilities"]["B03_D2"] = b03
        b03_raw = _aligned_member_raw_probabilities(historical_roster["R06_D2_b03_p1p2_2to1"], truth)
        b03_metrics = evaluate_probability_matrix(truth, b03_raw, normalize=False)
        b03_check = _check_baseline_headline("B03_D2", b03_metrics, clipped_nll=_clipped_nll(truth, b03_raw))
        outcome["_baseline_metrics"]["B03_D2"] = b03_metrics
        outcome["baseline_replay"]["B03_D2"] = b03_check
        if b03_check["status"] != "PASS":
            outcome["baseline_replay"].update({
                "status": "FAIL",
                "headline_gate_passed": False,
                "reason": "B03_D2 replay failed its frozen headline; Wave-1 pooling and all candidate decisions are stopped",
                "memo_quote_discrepancy": {
                    "memo_b03_log_loss_quote": 2.1923,
                    "observed_evaluate_predictions_log_loss": b03_metrics["multi_class_log_loss"],
                    "observed_clip_1e_12_nll": b03_check["observed"]["clipped_nll"],
                    "resolution": "recorded as a memo quote discrepancy; replay gates use evaluator 2.177502499414 and clipped NLL 2.1672",
                },
            })
            raise DataContractError(outcome["baseline_replay"]["reason"])

        if wave1_manifest is None:
            raise DataContractError("Wave-1 ensemble manifest is unavailable on Volume")
        if any(historical_roster.get(run_id, {}).get("status") != "AVAILABLE" for run_id in HISTORICAL_RUN_IDS):
            raise DataContractError("one or more historical Wave-1 OOFs are unavailable or invalid on Volume")
        all_group_logs: dict[str, np.ndarray] = {}
        for family, run_ids in HISTORICAL_GROUPS.items():
            aligned_members = [_aligned_member_probabilities(historical_roster[run_id], truth) for run_id in run_ids]
            all_group_logs[family] = group_log_probabilities(aligned_members)
        wave1_logs = np.stack([all_group_logs[family] for family in HISTORICAL_GROUPS], axis=0)
        wave1_probabilities = m0_equal_family_pool(wave1_logs)
        wave1_metrics = evaluate_probability_matrix(truth, wave1_probabilities)
        wave1_check = _check_baseline_headline(
            "logpool_7group_equal",
            wave1_metrics,
            clipped_nll=_clipped_nll(truth, wave1_probabilities),
        )
        outcome["_baseline_probabilities"]["logpool_7group_equal"] = wave1_probabilities
        outcome["_baseline_metrics"]["logpool_7group_equal"] = wave1_metrics
        outcome["baseline_replay"]["logpool_7group_equal"] = wave1_check
        all_passed = b03_check["status"] == "PASS" and wave1_check["status"] == "PASS"
        outcome["baseline_replay"].update({
            "status": "PASS" if all_passed else "FAIL",
            "headline_gate_passed": all_passed,
            "memo_quote_discrepancy": {
                "memo_b03_log_loss_quote": 2.1923,
                "observed_evaluate_predictions_log_loss": b03_metrics["multi_class_log_loss"],
                "observed_clip_1e_12_nll": b03_check["observed"]["clipped_nll"],
                "resolution": "recorded as a memo quote discrepancy; replay gates use evaluator 2.177502499414 and clipped NLL 2.1672",
            },
        })
        outcome["baseline_replay"]["historical_member_digests_verified"] = True
        if not all_passed:
            outcome["baseline_replay"]["reason"] = "replayed metrics do not match the registered evaluator/clipped-NLL headlines"
    except (OSError, ValueError, TypeError, OverflowError, DataContractError, KeyError, json.JSONDecodeError) as exc:
        prior_status = outcome["baseline_replay"].get("status")
        outcome["baseline_replay"].update({"status": "FAIL" if prior_status == "FAIL" else "INCOMPLETE", "reason": str(exc)})

    # Candidate OOFs are not inspected after a missing or failed comparator
    # replay, so no registered M0 decision can escape the replay gate.
    if outcome["baseline_replay"].get("status") != "PASS":
        wave2_roster = {
            run_id: {
                "run_id": run_id,
                "family": family,
                "historical": False,
                "status": "SKIPPED_BASELINE_GATE",
                "reason": "fixed comparator replay did not pass; candidate Volume objects were not opened",
            }
            for family, run_ids in EXPECTED_ROSTER.items()
            for run_id in run_ids
            if run_id in WAVE2_RUN_IDS
        }
        outcome["roster"] = _public_roster(historical_roster | wave2_roster)
        outcome["_roster"] = historical_roster | wave2_roster
        return outcome

    # Candidate OOFs are opened only after both fixed comparators pass.
    try:
        wave2_roster, _candidate_manifest, candidate_errors = _load_roster(
            volume_root,
            requested_run_ids=WAVE2_RUN_IDS,
        )
        outcome["inventory_errors"].extend(candidate_errors)
    except (OSError, ValueError, TypeError, OverflowError, DataContractError, json.JSONDecodeError) as exc:
        wave2_roster = {}
        outcome["inventory_errors"].append(f"Wave-2 candidates: {exc}")
    if truth is not None:
        for run_id, entry in wave2_roster.items():
            if entry.get("status") != "AVAILABLE":
                continue
            try:
                other = entry["_frame"].set_index("id").loc[truth["id"].astype(str), ["prompt_id", "r06_dev_fold", "model"]].reset_index()
                if (
                    not other["prompt_id"].astype(str).equals(truth["prompt_id"].astype(str))
                    or not other["r06_dev_fold"].astype(int).equals(truth["r06_dev_fold"].astype(int))
                    or not other["model"].astype(str).equals(truth["model"].astype(str))
                ):
                    raise DataContractError("candidate IDs, prompts, folds, or labels differ from frozen B03_D2 truth")
            except (KeyError, ValueError, TypeError, OverflowError, DataContractError) as exc:
                entry.update({"status": "INVALID", "reason": str(exc)})
                outcome["inventory_errors"].append(f"{run_id}: {exc}")
    elif wave2_roster:
        for run_id, entry in wave2_roster.items():
            if entry.get("status") == "AVAILABLE":
                entry.update({"status": "INVALID", "reason": "B03_D2 anchor unavailable for cross-member identity verification"})
    roster = historical_roster | wave2_roster
    outcome["roster"] = _public_roster(roster)
    outcome["_roster"] = roster
    return outcome


def _time_fixture_bootstrap() -> float:
    rng = np.random.default_rng(11)
    row_count = 900
    y = np.tile(np.arange(len(LABEL_ORDER), dtype=np.int64), 50)
    prompt = np.repeat(np.asarray([f"prompt-{i:02d}" for i in range(50)], dtype=object), 18)
    draw = _prompt_draw_matrix(prompt, n_resamples=100, seed=BOOTSTRAP_SEED)
    start = time.perf_counter()
    # 60 distributions conservatively cover the two comparators, four full
    # methods, and full/reduced method states used by whole-family ablations.
    for _ in range(60):
        p = rng.random((row_count, len(LABEL_ORDER)), dtype=np.float64)
        p /= p.sum(axis=1, keepdims=True)
        _draw_metric_rows(y, p, prompt, draw)
    return time.perf_counter() - start


def _fold_metrics(truth: Any, probability: np.ndarray) -> dict[str, Any]:
    return evaluate_probability_matrix(truth, probability)


def _output_oof_frame(truth: Any, probabilities: np.ndarray, *, method: str):
    import pandas as pd

    matrix = normalize_member_probabilities(probabilities)
    frame = truth[["id", "prompt_id", "r06_dev_fold", "model"]].copy().reset_index(drop=True)
    frame["pred_model"] = np.asarray(LABEL_ORDER, dtype=object)[matrix.argmax(axis=1)]
    for index, label in enumerate(LABEL_ORDER):
        frame[f"prob_{label}"] = matrix[:, index]
    # Method identity is held in Arrow metadata so Section 2's row schema stays exact.
    frame.attrs["method"] = method
    return frame


def _fold_output_payloads(
    truth: Any,
    predictions: Mapping[str, np.ndarray],
    *,
    families: Sequence[str],
    roster: Mapping[str, Mapping[str, Any]],
    fold_states: Mapping[str, Any],
    attempt_id: str,
) -> dict[str, bytes]:
    """Build five immutable outer-fold bundles, each with its manifest last."""
    payloads: dict[str, bytes] = {}
    fold_values = truth["r06_dev_fold"].astype(int).to_numpy()
    used_run_ids = [run_id for family in families for run_id in EXPECTED_ROSTER[family]]
    input_digests = {run_id: roster.get(run_id, {}).get("sha256") for run_id in used_run_ids}
    for fold in range(5):
        selected = fold_values == fold
        if int(selected.sum()) != 180:
            raise DataContractError(f"outer fold {fold} does not have exactly 180 prediction rows")
        prefix = f"outer_{fold}"
        fold_files: dict[str, bytes] = {}
        for method, matrix in predictions.items():
            relative = f"oof/{method}.parquet"
            frame = _output_oof_frame(truth.loc[selected].reset_index(drop=True), matrix[selected], method=method)
            fold_files[relative] = _parquet_bytes(frame, experiment_id=method)
        state = {
            "format": "r06a_wave2_e9_fold_meta_state_v1",
            "fold": fold,
            "methods": fold_states.get(str(fold), {}).get("estimators", {}),
            "producer_inputs": fold_states.get(str(fold), {}).get("producer_inputs", {}),
            "families": list(families),
            "input_oof_sha256": input_digests,
            "attempt_id": attempt_id,
            **_scope_metadata(),
        }
        fold_files["meta_state.json"] = _json_bytes(state)
        fold_files["fold_report.json"] = _json_bytes({
            "format": "r06a_wave2_e9_fold_report_v1",
            "fold": fold,
            "row_count": int(selected.sum()),
            "methods": sorted(predictions),
            "families": list(families),
            "predictions_committed_before_outer_label_evaluation": True,
            "input_oof_sha256": input_digests,
            **_scope_metadata(),
        })
        manifest = {
            "format": "r06a_wave2_e9_fold_artifact_manifest_v1",
            "experiment_id": "E9_nested_ensemble",
            "attempt_id": attempt_id,
            "fold": fold,
            "families": list(families),
            "files": _manifest_files(Path("."), fold_files),
            **_scope_metadata(),
        }
        # Keep per-fold manifest last in insertion/write order.
        for relative, payload in fold_files.items():
            payloads[f"{prefix}/{relative}"] = payload
        payloads[f"{prefix}/artifact_manifest.json"] = _json_bytes(manifest)
    return payloads


def _lineage_document(roster: Mapping[str, Mapping[str, Any]], truth: Any | None) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    nested_predictions: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    if truth is None:
        for run_id, member in roster.items():
            reports[run_id] = {"status": "INCOMPLETE", "reason": "truth identity unavailable from Volume"}
        return {"format": "r06a_wave2_e9_lineage_v1", "status": "INCOMPLETE", "members": reports}, nested_predictions
    for run_id in EXPECTED_ROSTER_RUNS:
        member = roster.get(run_id, {})
        if member.get("status") != "AVAILABLE":
            reports[run_id] = {"status": "INCOMPLETE", "reason": "outer OOF is missing or invalid"}
            nested_predictions[run_id] = {}
            continue
        report, nested = _audit_nested_member(member, truth)
        reports[run_id] = report
        nested_predictions[run_id] = nested
    return {
        "format": "r06a_wave2_e9_lineage_v1",
        "status": "VERIFIED" if all(value.get("status") == "VERIFIED" for value in reports.values()) else "INCOMPLETE",
        "members": reports,
        "producer_consumer_contract": {
            "outer_train_prompts": 40,
            "inner_fit_prompts": 30,
            "inner_predicted_prompts": 10,
            "outer_and_inner_exclusions_required": True,
            "sliced_global_oof_allowed": False,
        },
    }, nested_predictions


EXPECTED_ROSTER_RUNS = tuple(run_id for members in EXPECTED_ROSTER.values() for run_id in members)


def _attempt_config_digest(roster: Mapping[str, Mapping[str, Any]]) -> str:
    value = {
        "format": "r06a_wave2_e9_config_v1",
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "label_order": list(LABEL_ORDER),
        "roster": {run_id: roster.get(run_id, {}).get("sha256") for run_id in EXPECTED_ROSTER_RUNS},
        "estimators": {"M0": "equal family mean log pool", "M1": "nested entropic pool", "M2": "M1 plus centered uniform-prior bias", "M3": "multinomial L2 LR C=0.05"},
        "bootstrap": {"draws": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
    }
    return _sha256_bytes(_canonical_json_bytes(value))


def _audit_only_result(inventory: dict[str, Any], *, volume: Any | None = None) -> dict[str, Any]:
    """Audit-only mode stops after inventory and Wave-1 replay; no fits."""
    public = {key: value for key, value in inventory.items() if not key.startswith("_")}
    public["mode"] = "audit_only"
    public["fitting"] = "NOT_RUN"
    public["status"] = "PASS" if inventory["baseline_replay"].get("status") == "PASS" else "INCOMPLETE"
    return public


def run_e9(*, audit_only: bool = False, volume: Any | None = None) -> dict[str, Any]:
    """Execute Volume E9 work; called only inside the Modal CPU container."""
    if Path("/vol").resolve() != VOLUME_ROOT.resolve() or not Path("/vol/runs").is_dir():
        raise DataContractError("E9 requires the mounted Volume at /vol and refuses local runs/ fallback")
    if volume is not None:
        volume.reload()
    start = time.perf_counter()
    inventory = _inventory_and_replay(volume_root=VOLUME_ROOT)
    roster = inventory["_roster"]
    truth = inventory["_truth"]
    baseline_metrics = inventory["_baseline_metrics"]
    run_stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt_id = f"{run_stamp}_{os.urandom(4).hex()}"
    config_digest = _attempt_config_digest(roster)
    attempt_root = _assert_volume_path(W2_OUTPUT_ROOT / config_digest / f"attempt_{attempt_id}", under_runs=True)

    if audit_only:
        result = _audit_only_result(inventory)
        public_roster = inventory["roster"]
        audit_metrics = {"format": "r06a_wave2_e9_metrics_v1", "status": result["status"], "baseline_replay": inventory["baseline_replay"], "mode": "audit_only", "fitting": "NOT_RUN", **_scope_metadata()}
        payloads = {
            "roster.json": _json_bytes(public_roster),
            "lineage.json": _json_bytes({"format": "r06a_wave2_e9_lineage_v1", "status": "NOT_AUDITED_IN_AUDIT_ONLY_MODE", "mode": "audit_only"}),
            "baseline_replay.json": _json_bytes(inventory["baseline_replay"]),
            "metrics_summary.json": _json_bytes(audit_metrics),
            "metrics.json": _json_bytes(audit_metrics),
            "summary.json": _json_bytes({"status": result["status"], "mode": "audit_only", "baseline_status": inventory["baseline_replay"].get("status"), **_scope_metadata()}),
        }
        import pandas as pd

        payloads["metrics_summary.csv"] = pd.DataFrame([{"mode": "audit_only", "status": result["status"], "baseline_status": inventory["baseline_replay"].get("status"), "fitting": "NOT_RUN"}]).to_csv(index=False).encode("utf-8")
        payloads["per_class.parquet"] = _parquet_bytes(pd.DataFrame(columns=["method", "label", "support", "predictions", "tp", "recall"]), experiment_id="E9_per_class")
        payloads["bootstrap.parquet"] = _parquet_bytes(pd.DataFrame(columns=["candidate", "comparator", "metric", "point_delta", "ci95_low", "ci95_high"]), experiment_id="E9_bootstrap")
        payloads["leave_one_family_out.parquet"] = _parquet_bytes(pd.DataFrame(columns=["method", "omitted_family", "metric", "point_delta_vs_full"]), experiment_id="E9_leave_one_family_out")
        output = _write_output_bundle(attempt_root=attempt_root, payloads=payloads, run_metadata={"experiment_id": "E9_audit_only", "config_digest": config_digest, "attempt_id": attempt_id, "mode": "audit_only", "wall_seconds": time.perf_counter() - start})
        if volume is not None:
            volume.commit()
            volume.reload()
        return {**result, **output, "attempt_root": attempt_root.as_posix(), "wall_seconds": time.perf_counter() - start}

    if inventory["baseline_replay"].get("status") != "PASS":
        lineage = {"format": "r06a_wave2_e9_lineage_v1", "status": "NOT_RUN_BASELINE_GATE_FAILED", "members": {}}
        return _write_incomplete_bundle(
            attempt_root,
            inventory,
            lineage,
            inventory["baseline_replay"].get("reason") or "frozen comparator replay failed; candidate scores and M0 were not opened",
            start,
            volume,
        )

    lineage, nested_predictions = _lineage_document(roster, truth)
    if truth is None:
        reason = inventory["baseline_replay"].get("reason") or "Dev-50 truth identity is unavailable on Volume"
        return _write_incomplete_bundle(attempt_root, inventory, lineage, reason, start, volume)
    complete_families = [family for family in EXPECTED_ROSTER if _family_members_available(roster, family)]
    subset_logs: dict[str, np.ndarray] = {}
    subset_probabilities: dict[str, np.ndarray] = {}
    if complete_families:
        _subset, subset_logs = _logs_from_roster(roster, truth, families=complete_families)
        subset_probabilities["M0_available_subset"] = m0_equal_family_pool(_subset)
        if complete_families == list(EXPECTED_ROSTER):
            subset_probabilities["M0"] = subset_probabilities["M0_available_subset"]
    subset_probabilities.update(inventory["_baseline_probabilities"])
    fit_families: list[str] = []
    panel = False
    full_roster_ready = all(roster.get(run_id, {}).get("status") == "AVAILABLE" for run_id in EXPECTED_ROSTER_RUNS)
    baseline_ready = inventory["baseline_replay"].get("status") == "PASS"
    if baseline_ready and full_roster_ready and lineage.get("status") == "VERIFIED":
        fit_families = list(EXPECTED_ROSTER)
    else:
        panel_ids = {
            "R06_D2_b03_p1p2_2to1",
            "E8a_B04_lexical_stylometry_fertility",
            "E8b_qwen3_cross_scale_fingerprint",
        }
        if baseline_ready and panel_ids.issubset(roster) and all(roster[name].get("status") == "AVAILABLE" for name in panel_ids) and all(lineage.get("members", {}).get(name, {}).get("status") == "VERIFIED" for name in panel_ids):
            fit_families = ["G1_lexical", "G9_cross_scale_fingerprint"]
            panel = True

    fitted_probabilities: dict[str, np.ndarray] = {}
    fold_states: dict[str, Any] = {}
    fold_metrics: dict[str, Any] = {}
    fold_zero_seconds = None
    fixture_seconds = None
    projected_seconds = None
    cost_gate: dict[str, Any] = {"status": "NOT_EVALUATED"}
    meta_by_fold: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if fit_families:
        # Readiness and timing gate happen before folds 1..4. The sample is
        # outer fold 0 plus its full leave-family-out refits.
        fold0_start = time.perf_counter()
        x_meta, y_meta, prompts_meta, x_test = _assemble_nested_family_logs(
            roster, nested_predictions, truth, families=fit_families, outer_fold=0
        )
        meta_by_fold[0] = (x_meta, y_meta, prompts_meta)
        try:
            fold0_probs, fold0_state = fit_fold_methods(x_meta, y_meta.tolist(), prompts_meta.tolist(), x_test)
        except DataContractError as exc:
            return _write_incomplete_bundle(attempt_root, inventory, lineage, f"outer fold 0 fit failed: {exc}", start, volume, extra={"failed_fold": 0})
        for method, matrix in fold0_probs.items():
            method_name = _fit_method_name(method, panel=panel)
            fitted_probabilities[method_name] = np.zeros((len(truth), len(LABEL_ORDER)), dtype=np.float64)
            fitted_probabilities[method_name][truth["r06_dev_fold"].astype(int).to_numpy() == 0] = matrix
        fold_states["0"] = {
            "estimators": fold0_state,
            "producer_inputs": {run_id: {"outer_oof_sha256": roster[run_id].get("sha256"), "nested_oof_sha256": {key: value.get("fold_oof_sha256") for key, value in lineage.get("members", {}).get(run_id, {}).get("nested", {}).items() if key.startswith("0:")}} for family in fit_families for run_id in EXPECTED_ROSTER[family]},
        }
        for omitted_idx in range(len(fit_families)):
            keep = [idx for idx in range(len(fit_families)) if idx != omitted_idx]
            if keep:
                try:
                    fit_fold_methods(x_meta[keep], y_meta.tolist(), prompts_meta.tolist(), x_test[keep])
                except DataContractError as exc:
                    return _write_incomplete_bundle(attempt_root, inventory, lineage, f"outer fold 0 leave-family-out fit failed: {exc}", start, volume, extra={"failed_fold": 0, "failed_ablation_family": fit_families[omitted_idx]})
        fold_zero_seconds = time.perf_counter() - fold0_start
        fixture_seconds = _time_fixture_bootstrap()
        # The full leave-family-out workload is projected for all five folds;
        # bootstrap is scaled from a registered 100-draw fixture. Add 30 s
        # for Volume reads, commits, JSON/Parquet serialization, and reload.
        unreserved_projection = 5.0 * float(fold_zero_seconds) + (BOOTSTRAP_RESAMPLES / 100.0) * float(fixture_seconds) + 30.0
        projected_seconds = BILLING_RESERVE_MULTIPLIER * unreserved_projection
        cost = _cost_for_wall_seconds(unreserved_projection)
        cost_gate = {
            "status": "PASS" if projected_seconds <= MAX_INVOCATION_SECONDS and cost["reserved_usd"] <= MAX_E9_COST_USD else "FAIL",
            "fold_0_plus_logo_seconds": float(fold_zero_seconds),
            "bootstrap_100_draw_fixture_seconds": float(fixture_seconds),
            "projected_unreserved_wall_seconds": float(unreserved_projection),
            "projected_wall_seconds_with_reserve": float(projected_seconds),
            "projected_base_cost_usd": cost["base_usd"],
            "projected_cost_with_15_percent_reserve_usd": cost["reserved_usd"],
            "budget_usd": MAX_E9_COST_USD,
            "invocation_cap_seconds": MAX_INVOCATION_SECONDS,
            "cpu_cores": CPU_CORES,
            "memory_gib": MEMORY_GIB,
        }
        if cost_gate["status"] != "PASS":
            return _write_incomplete_bundle(attempt_root, inventory, lineage, "E9 CPU timing/cost gate exceeded", start, volume, extra={"timing_cost_gate": cost_gate})
        for fold in range(1, 5):
            x_meta, y_meta, prompts_meta, x_test = _assemble_nested_family_logs(
                roster, nested_predictions, truth, families=fit_families, outer_fold=fold
            )
            meta_by_fold[fold] = (x_meta, y_meta, prompts_meta)
            try:
                fold_probs, state = fit_fold_methods(x_meta, y_meta.tolist(), prompts_meta.tolist(), x_test)
            except DataContractError as exc:
                return _write_incomplete_bundle(attempt_root, inventory, lineage, f"outer fold {fold} fit failed: {exc}", start, volume, extra={"failed_fold": fold})
            mask = truth["r06_dev_fold"].astype(int).to_numpy() == fold
            for method, matrix in fold_probs.items():
                method_name = _fit_method_name(method, panel=panel)
                fitted_probabilities[method_name][mask] = matrix
            fold_states[str(fold)] = {
                "estimators": state,
                "producer_inputs": {run_id: {"outer_oof_sha256": roster[run_id].get("sha256"), "nested_oof_sha256": {key: value.get("fold_oof_sha256") for key, value in lineage.get("members", {}).get(run_id, {}).get("nested", {}).items() if key.startswith(f"{fold}:")}} for family in fit_families for run_id in EXPECTED_ROSTER[family]},
            }
    else:
        reason = inventory["baseline_replay"].get("reason") or "verified full nested lineage unavailable; fitted estimators were not substituted with sliced global OOFs"
        cost_gate = {"status": "INCOMPLETE", "reason": reason}

    comparison_probabilities = dict(subset_probabilities)
    comparison_probabilities.update(fitted_probabilities)
    comparator_probs = {name: inventory["_baseline_probabilities"][name] for name in ("B03_D2", "logpool_7group_equal") if name in inventory["_baseline_probabilities"]}
    candidate_outputs = {name: matrix for name, matrix in comparison_probabilities.items() if name not in comparator_probs}
    precommitted_payloads: dict[str, bytes] = {
        f"{name}/oof.parquet": _parquet_bytes(_output_oof_frame(truth, matrix, method=name), experiment_id=name)
        for name, matrix in candidate_outputs.items()
    }
    fold_payloads = _fold_output_payloads(
        truth,
        candidate_outputs,
        families=fit_families if fitted_probabilities else complete_families,
        roster=roster,
        fold_states=fold_states,
        attempt_id=attempt_id,
    )
    precommitted_payloads.update(fold_payloads)
    commit_marker = _json_bytes({"methods": sorted(candidate_outputs), "status": "COMMITTED_BEFORE_OUTER_EVALUATION", "scope": _scope_metadata()})
    precommitted_payloads["predictions_committed.json"] = commit_marker
    attempt_root.mkdir(parents=True, exist_ok=False)
    for name, payload in precommitted_payloads.items():
        _write_new_bytes(attempt_root / name, payload)
    if volume is not None:
        volume.commit()
        volume.reload()
    for name, payload in precommitted_payloads.items():
        path = attempt_root / name
        if not path.is_file() or path.read_bytes() != payload:
            raise DataContractError(f"committed E9 prediction payload failed Volume reload: {name}")
    # Outer labels are consumed only after every method OOF is committed.
    for name, matrix in comparison_probabilities.items():
        fold_summaries = []
        for fold in range(5):
            selected = truth["r06_dev_fold"].astype(int).to_numpy() == fold
            fold_summaries.append({"fold": fold, **evaluate_probability_matrix(truth.loc[selected].reset_index(drop=True), matrix[selected])})
        fold_metrics[name] = {
            "folds": fold_summaries,
            "fold_metric_mean_sd": {
                metric: {"mean": float(np.mean([item[metric] for item in fold_summaries])), "sd": float(np.std([item[metric] for item in fold_summaries], ddof=0))}
                for metric in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1")
            },
            "pooled": evaluate_probability_matrix(truth, matrix),
        }

    draw_matrix = _prompt_draw_matrix(truth["prompt_id"].astype(str).tolist(), n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    bootstrap_rows: list[dict[str, Any]] = []
    bootstrap_candidates = {name: matrix for name, matrix in candidate_outputs.items()}
    if bootstrap_candidates and comparator_probs:
        bootstrap_rows = paired_prompt_cluster_bootstrap(
            truth,
            bootstrap_candidates,
            comparator_probs,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
            draw_matrix=draw_matrix,
        )
    leave_rows: list[dict[str, Any]] = []
    if fitted_probabilities:
        family_test = np.zeros((len(fit_families), len(truth), len(LABEL_ORDER)), dtype=np.float64)
        for fold in range(5):
            mask = truth["r06_dev_fold"].astype(int).to_numpy() == fold
            # Rebuild X_test family logs from the OOF probabilities.
            for family_idx, family in enumerate(fit_families):
                member_logs = []
                for run_id in EXPECTED_ROSTER[family]:
                    member = roster[run_id]
                    by_id = {str(identifier): pos for pos, identifier in enumerate(member["_frame"]["id"].astype(str).tolist())}
                    ids = truth.loc[mask, "id"].astype(str).tolist()
                    p = member["_probabilities"][[by_id[item] for item in ids]]
                    member_logs.append(np.log(normalize_member_probabilities(p)))
                family_test[family_idx, mask] = np.mean(np.stack(member_logs, axis=0), axis=0)
        normalized_full = {name.split("_secondary_", 1)[0]: value for name, value in fitted_probabilities.items()}
        meta_state_for_loo = {fold: meta_by_fold[fold] for fold in range(5)}
        # Use normalized method keys for the common leave-family implementation.
        try:
            leave_rows = _leave_one_family_rows(truth, family_test, meta_state_for_loo, families=fit_families, full_probabilities=normalized_full, draw_matrix=draw_matrix)
        except DataContractError as exc:
            return _write_incomplete_bundle(attempt_root, inventory, lineage, f"leave-family-out estimator fit failed: {exc}", start, volume)
        if panel:
            for row in leave_rows:
                row["method"] = f"{row['method']}_secondary_G1_G9"
        if subset_logs and len(subset_logs) >= 2 and complete_families != fit_families:
            subset_method = "M0" if complete_families == list(EXPECTED_ROSTER) else "M0_available_subset"
            leave_rows.extend(_leave_one_family_m0_rows(truth, subset_logs, method_name=subset_method, draw_matrix=draw_matrix))
    elif subset_logs and len(subset_logs) >= 2:
        leave_method = "M0" if complete_families == list(EXPECTED_ROSTER) else "M0_available_subset"
        leave_rows = _leave_one_family_m0_rows(truth, subset_logs, method_name=leave_method, draw_matrix=draw_matrix)
    per_class = _per_class_rows(truth, comparison_probabilities, comparator_probabilities=comparator_probs) if truth is not None else []
    summary_metrics: dict[str, Any] = {
        "format": "r06a_wave2_e9_metrics_v1",
        "status": ("COMPLETED_SECONDARY" if panel else "COMPLETED") if fitted_probabilities else "INCOMPLETE",
        "baseline_replay": inventory["baseline_replay"],
        "full_roster_status": inventory["roster"]["full_roster_status"],
        "available_complete_family_pool": inventory["roster"]["available_complete_family_pool"],
        "fitted_comparison_status": ("COMPLETED_SECONDARY" if panel else "COMPLETED") if fitted_probabilities else "INCOMPLETE",
        "fitted_comparison_panel": fit_families,
        "fitted_comparison_is_secondary_G1_G9": panel,
        "fitted_comparison_reason": None if fitted_probabilities else cost_gate.get("reason"),
        "timing_cost_gate": cost_gate,
        "metrics": {name: _metric_from_predictions(truth, matrix) for name, matrix in comparison_probabilities.items()},
        "fold_level": fold_metrics,
        "five_weak_class_mean_recall": {},
        "prediction_count_ranges": {},
        "confusion_matrices": {},
        **_scope_metadata(),
    }
    for method, matrix in comparison_probabilities.items():
        metric = evaluate_probability_matrix(truth, matrix)
        recalls = metric["per_class_recall"]
        if method in {"M0", "M0_secondary_G1_G9", "M0_available_subset"}:
            summary_metrics["five_weak_class_mean_recall"][method] = float(np.mean([recalls[label] for label in WEAK_LABELS]))
        counts = np.bincount(normalize_member_probabilities(matrix).argmax(axis=1), minlength=len(LABEL_ORDER))
        summary_metrics["prediction_count_ranges"][method] = {"minimum": int(counts.min()), "maximum": int(counts.max()), "by_label": {label: int(counts[index]) for index, label in enumerate(LABEL_ORDER)}}
        summary_metrics["confusion_matrices"][method] = metric["confusion_matrix_18"]
    summary_metrics["deltas"] = {}
    for method, matrix in comparison_probabilities.items():
        if method in comparator_probs:
            continue
        summary_metrics["deltas"][method] = {}
        for comp_name, comp_matrix in comparator_probs.items():
            left, right = evaluate_probability_matrix(truth, matrix), evaluate_probability_matrix(truth, comp_matrix)
            summary_metrics["deltas"][method][comp_name] = {key: float(left[key] - right[key]) for key in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1")}
    if fitted_probabilities:
        for method in fitted_probabilities:
            base_method = "M0_secondary_G1_G9" if panel else "M0"
            summary_metrics["deltas"].setdefault(method, {})[base_method] = {
                key: float(evaluate_probability_matrix(truth, fitted_probabilities[method])[key] - evaluate_probability_matrix(truth, fitted_probabilities[base_method])[key])
                for key in ("balanced_accuracy_18", "multi_class_log_loss", "macro_f1")
            }
    full_m0 = comparison_probabilities.get("M0")
    if full_m0 is not None:
        summary_metrics["registered_gates"] = {
            "M0_vs_wave1_equal": {
                "delta_ba_at_least_0_010": summary_metrics["deltas"].get("M0", {}).get("logpool_7group_equal", {}).get("balanced_accuracy_18", -math.inf) >= 0.010,
                "delta_ll_at_most_zero": summary_metrics["deltas"].get("M0", {}).get("logpool_7group_equal", {}).get("multi_class_log_loss", math.inf) <= 0.0,
            },
            "fitted_methods": {},
        }
        for method in fitted_probabilities:
            delta_m0 = summary_metrics["deltas"][method][base_method]
            delta_wave1 = summary_metrics["deltas"][method].get("logpool_7group_equal", {})
            summary_metrics["registered_gates"]["fitted_methods"][method] = {
                "delta_ba_vs_M0_at_least_0_005": delta_m0["balanced_accuracy_18"] >= 0.005,
                "delta_ll_vs_M0_at_most_zero": delta_m0["multi_class_log_loss"] <= 0.0,
                "delta_ba_vs_wave1_at_least_0_010": delta_wave1.get("balanced_accuracy_18", -math.inf) >= 0.010,
            }
    import pandas as pd

    csv_rows = []
    for method, metrics in summary_metrics["metrics"].items():
        csv_rows.append({"method": method, "status": summary_metrics["status"], "balanced_accuracy_18": metrics.get("balanced_accuracy_18"), "multi_class_log_loss": metrics.get("multi_class_log_loss"), "macro_f1": metrics.get("macro_f1"), "n_rows": metrics.get("n_rows")})
    summary_metrics["attempt_id"] = attempt_id
    summary_metrics["config_digest"] = config_digest
    summary_metrics["outer_oof_scope_status"] = SUBMISSION_SCOPE
    payloads: dict[str, bytes] = {
        "predictions_committed.json": commit_marker,
        "roster.json": _json_bytes(inventory["roster"]),
        "lineage.json": _json_bytes(lineage),
        "baseline_replay.json": _json_bytes(inventory["baseline_replay"]),
        "metrics_summary.json": _json_bytes(summary_metrics),
        "metrics.json": _json_bytes(summary_metrics),
        "summary.json": _json_bytes({"status": summary_metrics["status"], "attempt_id": attempt_id, "config_digest": config_digest, "baseline_replay": inventory["baseline_replay"], "fitted_comparison_status": summary_metrics["fitted_comparison_status"], **_scope_metadata()}),
        "metrics_summary.csv": pd.DataFrame(csv_rows).to_csv(index=False, quoting=csv.QUOTE_MINIMAL).encode("utf-8"),
        "per_class.parquet": _parquet_bytes(pd.DataFrame(per_class), experiment_id="E9_per_class"),
        "bootstrap.parquet": _parquet_bytes(pd.DataFrame(bootstrap_rows), experiment_id="E9_bootstrap"),
        "leave_one_family_out.parquet": _parquet_bytes(pd.DataFrame(leave_rows), experiment_id="E9_leave_one_family_out"),
        "meta_state.json": _json_bytes({"format": "r06a_wave2_e9_meta_state_v1", "fold_states": fold_states, "families": fit_families, "input_digests": {run_id: roster.get(run_id, {}).get("sha256") for run_id in EXPECTED_ROSTER_RUNS}, "status": "COMPLETED" if fitted_probabilities else "INCOMPLETE"}),
    }
    payloads.update(fold_payloads)
    for method, matrix in fitted_probabilities.items():
        payloads[f"{method}/oof.parquet"] = _parquet_bytes(_output_oof_frame(truth, matrix, method=method), experiment_id=method)
    for name, matrix in subset_probabilities.items():
        if name not in fitted_probabilities:
            payloads[f"{name}/oof.parquet"] = _parquet_bytes(_output_oof_frame(truth, matrix, method=name), experiment_id=name)
    wall_seconds = time.perf_counter() - start
    # Reserve a fixed 30 seconds for final manifest writes, Volume commit and
    # reload; the remote wrapper measures those phases exactly for the ledger.
    projected_final_wall_seconds = wall_seconds + 30.0
    if projected_final_wall_seconds > MAX_INVOCATION_SECONDS:
        # No outputs are committed after a timing stop; the full work remains
        # explicitly incomplete and a fresh immutable attempt is required.
        return _write_incomplete_bundle(attempt_root, inventory, lineage, f"invocation wall projection {projected_final_wall_seconds:.3f}s exceeded {MAX_INVOCATION_SECONDS:.0f}s", start, volume, extra={"actual_wall_seconds_before_finalization": wall_seconds, "projected_final_wall_seconds": projected_final_wall_seconds, "timing_cost_gate": cost_gate})
    if projected_final_wall_seconds > 0:
        actual_cost = _cost_for_wall_seconds(projected_final_wall_seconds)
        summary_metrics["actual_wall_seconds"] = wall_seconds
        summary_metrics["projected_final_wall_seconds"] = projected_final_wall_seconds
        summary_metrics["actual_cost_usd"] = actual_cost["base_usd"]
        summary_metrics["actual_cost_with_15_percent_reserve_usd"] = actual_cost["reserved_usd"]
        if actual_cost["reserved_usd"] > MAX_E9_COST_USD:
            return _write_incomplete_bundle(attempt_root, inventory, lineage, "projected final E9 CPU cost exceeded $0.15", start, volume, extra={"actual_wall_seconds_before_finalization": wall_seconds, "projected_final_wall_seconds": projected_final_wall_seconds, "actual_cost": actual_cost, "timing_cost_gate": cost_gate})
        payloads["metrics_summary.json"] = _json_bytes(summary_metrics)
        payloads["metrics.json"] = _json_bytes(summary_metrics)
        payloads["summary.json"] = _json_bytes({"status": summary_metrics["status"], "attempt_id": attempt_id, "config_digest": config_digest, "baseline_replay": inventory["baseline_replay"], "fitted_comparison_status": summary_metrics["fitted_comparison_status"], "actual_wall_seconds": wall_seconds, "actual_cost_usd": actual_cost["base_usd"], **_scope_metadata()})
    if fitted_probabilities:
        for method, matrix in fitted_probabilities.items():
            payloads[f"{method}/oof.parquet"] = _parquet_bytes(_output_oof_frame(truth, matrix, method=method), experiment_id=method)
    output = _write_output_bundle(attempt_root=attempt_root, payloads=payloads, run_metadata={"experiment_id": "E9_nested_ensemble", "config_digest": config_digest, "attempt_id": attempt_id, "wall_seconds": wall_seconds, "status": summary_metrics["status"]}, allow_precommitted=True)
    if volume is not None:
        volume.commit()
        volume.reload()
        for rel, entry in _manifest_files(attempt_root, payloads).items():
            path = attempt_root / rel
            if path.stat().st_size != entry["size_bytes"] or _sha256_file(path) != entry["sha256"]:
                raise DataContractError(f"E9 committed artifact did not reload with its recorded digest: {rel}")
    return {"status": summary_metrics["status"], "attempt_root": attempt_root.as_posix(), "baseline_replay": inventory["baseline_replay"], **output, "wall_seconds": wall_seconds, "fitted_comparison_status": summary_metrics["fitted_comparison_status"], "timing_cost_gate": cost_gate}


def _write_incomplete_bundle(
    attempt_root: Path,
    inventory: Mapping[str, Any],
    lineage: Mapping[str, Any],
    reason: str,
    started: float,
    volume: Any | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import pandas as pd

    inventory_public = {key: value for key, value in inventory.items() if not key.startswith("_")}
    summary = {
        "format": "r06a_wave2_e9_metrics_v1",
        "status": "INCOMPLETE",
        "reason": reason,
        "baseline_replay": inventory_public.get("baseline_replay"),
        "roster": inventory_public.get("roster"),
        "fitted_comparison_status": "INCOMPLETE",
        "fitted_comparison_reason": reason,
        "wall_seconds": time.perf_counter() - started,
        **dict(extra or {}),
        **_scope_metadata(),
    }
    payloads: dict[str, bytes] = {}
    precommitted = False
    if attempt_root.exists():
        precommitted = True
        for path in sorted(attempt_root.rglob("*")):
            if path.is_symlink():
                raise DataContractError("symlink found inside immutable E9 output attempt")
            if path.is_file() and path.name != "artifact_manifest.json":
                payloads[path.relative_to(attempt_root).as_posix()] = path.read_bytes()
    payloads.update({
        "roster.json": _json_bytes(inventory_public.get("roster", {})),
        "lineage.json": _json_bytes(dict(lineage)),
        "baseline_replay.json": _json_bytes(inventory_public.get("baseline_replay", {})),
        "metrics_summary.json": _json_bytes(summary),
        "metrics.json": _json_bytes(summary),
        "summary.json": _json_bytes({"status": "INCOMPLETE", "reason": reason, "baseline_replay": inventory_public.get("baseline_replay"), **_scope_metadata()}),
        "metrics_summary.csv": pd.DataFrame([{"status": "INCOMPLETE", "reason": reason}]).to_csv(index=False).encode("utf-8"),
        "per_class.parquet": _parquet_bytes(pd.DataFrame(columns=["method", "label", "support", "predictions", "tp", "recall"]), experiment_id="E9_per_class"),
        "bootstrap.parquet": _parquet_bytes(pd.DataFrame(columns=["candidate", "comparator", "metric", "point_delta", "ci95_low", "ci95_high"]), experiment_id="E9_bootstrap"),
        "leave_one_family_out.parquet": _parquet_bytes(pd.DataFrame(columns=["method", "omitted_family", "metric", "point_delta_vs_full"]), experiment_id="E9_leave_one_family_out"),
        "meta_state.json": _json_bytes({"format": "r06a_wave2_e9_meta_state_v1", "status": "INCOMPLETE", "reason": reason}),
    })
    output = _write_output_bundle(attempt_root=attempt_root, payloads=payloads, run_metadata={"experiment_id": "E9_nested_ensemble", "attempt_id": attempt_root.name.removeprefix("attempt_"), "status": "INCOMPLETE"}, allow_precommitted=precommitted)
    if volume is not None:
        volume.commit()
        volume.reload()
    return {"status": "INCOMPLETE", "reason": reason, "attempt_root": attempt_root.as_posix(), "baseline_replay": inventory_public.get("baseline_replay"), **output}


def dry_run_manifest(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Pure local upload accounting; it never constructs or calls Modal."""
    return build_upload_manifest(root)


def _parse_timestamp(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str):
        raise DataContractError(f"Modal ledger {field} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataContractError(f"Modal ledger {field} timestamp is malformed") from exc
    if parsed.tzinfo is None:
        raise DataContractError(f"Modal ledger {field} timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


_LEDGER_TIMESTAMP_FIELDS = (
    "end_time_utc",
    "completed_at_utc",
    "end_time_iso",
    "started_at_utc",
    "start_time_iso",
)
_LEDGER_END_TIMESTAMP_FIELDS = ("end_time_utc", "completed_at_utc", "end_time_iso")
_LEDGER_RAW_FORMULA_FIELDS = (
    "raw_gpu_formula_usd",
    "formula_cost_usd",
    "estimated_gpu_cost_usd",
    "estimated_cost_usd",
    "gpu_formula_usd",
)
_LEDGER_RESERVED_FORMULA_FIELDS = (
    "gpu_formula_with_15pct_reserve_usd",
    "estimated_cost_with_15_percent_reserve_usd",
    "estimated_cost_with_15pct_reserve_usd",
    "estimated_cost_with_reserve_usd",
)
_LEDGER_CPU_COST_FIELDS = ("cpu_cost_estimate_usd", "cpu_cost_usd", "estimated_cpu_cost_usd")
_LEDGER_EXPLICIT_REAL_COST_FIELDS = ("real_cost_estimate_usd", "real_cost_usd")


def _all_ledger_records(ledger: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Read jobs and runs across tracks, removing only exact shared records."""
    records: list[Mapping[str, Any]] = []
    seen_shared_pairs: set[tuple[str, str]] = set()
    for collection_name in ("jobs", "runs"):
        collection = ledger.get(collection_name, [])
        if not isinstance(collection, list):
            raise DataContractError(f"Modal ledger {collection_name} inventory is malformed")
        for index, record in enumerate(collection):
            if not isinstance(record, Mapping):
                raise DataContractError(f"Modal ledger {collection_name}[{index}] is malformed")
            identifier = record.get("job_id")
            if identifier is None:
                identifier = record.get("task_id")
            end_timestamp = next(
                (record.get(key) for key in _LEDGER_END_TIMESTAMP_FIELDS if record.get(key) is not None),
                None,
            )
            shared_key = None
            if isinstance(identifier, (str, int)) and not isinstance(identifier, bool) and isinstance(end_timestamp, str):
                shared_key = (str(identifier), end_timestamp)
            if shared_key is not None and shared_key in seen_shared_pairs:
                continue
            if shared_key is not None:
                seen_shared_pairs.add(shared_key)
            records.append(record)
    return records


def _ledger_number(record: Mapping[str, Any], fields: Sequence[str], *, field: str) -> tuple[float, bool]:
    for key in fields:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise DataContractError(f"Modal ledger {field} field {key} must be numeric")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise DataContractError(f"Modal ledger {field} field {key} must be finite and non-negative")
        return number, True
    return 0.0, False


def _ledger_record_cost(record: Mapping[str, Any]) -> float:
    raw_formula, _ = _ledger_number(record, _LEDGER_RAW_FORMULA_FIELDS, field="raw formula cost")
    reserve_formula, has_reserve_key = _ledger_number(
        record,
        _LEDGER_RESERVED_FORMULA_FIELDS,
        field="reserve-inclusive formula cost",
    )
    if not has_reserve_key:
        reserve_formula = raw_formula * BILLING_RESERVE_MULTIPLIER
    cpu_cost, has_cpu_key = _ledger_number(record, _LEDGER_CPU_COST_FIELDS, field="CPU cost")
    if not has_cpu_key and not has_reserve_key:
        # No CPU charge was supplied; the default is zero and remains zero.
        # This branch is the only place a future CPU fallback reserve belongs.
        cpu_cost *= BILLING_RESERVE_MULTIPLIER
    explicit_real, _ = _ledger_number(record, _LEDGER_EXPLICIT_REAL_COST_FIELDS, field="explicit real cost")
    return max(explicit_real, reserve_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER + cpu_cost)


def _ledger_record_is_post_observation(record: Mapping[str, Any], observed_at: datetime, *, index: int) -> bool:
    found_timestamp = False
    after_observation = False
    for field in _LEDGER_TIMESTAMP_FIELDS:
        value = record.get(field)
        if value is None:
            continue
        timestamp = _parse_timestamp(value, field=f"ledger_record[{index}].{field}")
        found_timestamp = True
        after_observation = after_observation or timestamp > observed_at
    if not found_timestamp:
        raise DataContractError(f"Modal ledger record {index} has no recognized timestamp")
    return after_observation


def _dispatch_guard(root: Path, upload_manifest: Mapping[str, Any]) -> dict[str, Any]:
    records = upload_manifest.get("files")
    if not isinstance(records, list):
        raise DataContractError("upload manifest file inventory is malformed")
    expected_paths = set(MODAL_CODE_FILES)
    if len(records) != len(expected_paths) or {item.get("path") for item in records if isinstance(item, Mapping)} != expected_paths:
        raise DataContractError("dispatch upload manifest does not match the exact explicit path whitelist")
    total_bytes = account_upload_bytes([(item["path"], item["size_bytes"]) for item in records])
    if total_bytes != upload_manifest.get("total_transmitted_bytes"):
        raise DataContractError("dispatch upload manifest byte total changed after validation")

    ledger_path = Path(root) / MODAL_COST_LEDGER_RELATIVE
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise DataContractError("fresh Modal cost ledger is unavailable; dispatch denied")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(ledger, Mapping) or not isinstance(ledger.get("profiles"), Mapping):
        raise DataContractError("Modal cost ledger profile inventory is malformed")
    now = datetime.now(timezone.utc)
    ledger_age = (now - _parse_timestamp(ledger.get("updated_at_iso"), field="updated_at_iso")).total_seconds()
    if ledger_age < 0 or ledger_age > MODAL_COST_LEDGER_MAX_AGE_SECONDS:
        raise DataContractError(f"Modal cost ledger is stale ({ledger_age:.1f}s); dispatch denied")
    profile = ledger["profiles"].get(MODAL_PROFILE_NAME)
    if not isinstance(profile, Mapping) or profile.get("status") != "ACTIVE":
        raise DataContractError(f"Modal profile {MODAL_PROFILE_NAME} is not active")
    observed = _parse_timestamp(
        profile.get("observed_at_utc", profile.get("observed_at", profile.get("real_ui_observed_at_iso"))),
        field="observed_at",
    )
    observation_age = (now - observed).total_seconds()
    if observation_age < 0 or observation_age > MODAL_COST_LEDGER_MAX_AGE_SECONDS:
        raise DataContractError(f"Modal balance observation is stale ({observation_age:.1f}s); dispatch denied")
    try:
        real_spent = float(profile["real_ui_spent_usd"])
        remaining = float(profile["real_ui_remaining_credit_usd"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DataContractError("Modal real-credit values are malformed") from exc
    if not math.isfinite(real_spent) or not math.isfinite(remaining) or real_spent < 0 or remaining < 0:
        raise DataContractError("Modal real-credit values must be finite and non-negative")
    ledger_records = _all_ledger_records(ledger)
    post_observation_spend = 0.0
    post_observation_jobs: list[str] = []
    for index, record in enumerate(ledger_records):
        if not _ledger_record_is_post_observation(record, observed, index=index):
            continue
        job_cost = _ledger_record_cost(record)
        post_observation_spend += job_cost
        post_observation_jobs.append(str(record.get("experiment", record.get("app", record.get("job_id", record.get("task_id", f"ledger-record-{index}"))))))
    adjusted_remaining = remaining - post_observation_spend
    adjusted_spent = real_spent + post_observation_spend
    if adjusted_remaining < 0:
        raise DataContractError("post-observation Modal ledger spend exceeds the observed remaining balance")
    reserved_formula = _cost_for_wall_seconds(MAX_INVOCATION_SECONDS)["reserved_usd"]
    projected_real = reserved_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER
    if reserved_formula > MAX_E9_COST_USD:
        raise DataContractError("projected E9 formula cost exceeds the $0.15 cap")
    if adjusted_spent + projected_real >= MODAL_REAL_SPEND_SOFT_STOP_USD:
        raise DataContractError("projected Modal real spend would reach the $27.50 soft cap")
    if adjusted_remaining - projected_real < MODAL_REAL_CREDIT_RESERVE_USD:
        raise DataContractError("projected Modal spend would consume the $1.50 credit reserve")
    return {
        "ledger_path": ledger_path.as_posix(),
        "ledger_age_seconds": ledger_age,
        "balance_observation_age_seconds": observation_age,
        "profile": MODAL_PROFILE_NAME,
        "observed_real_credit_remaining_usd": remaining,
        "post_observation_spend_usd": post_observation_spend,
        "post_observation_jobs": post_observation_jobs,
        "real_credit_remaining_usd": adjusted_remaining,
        "real_ui_spent_usd_after_ledger_reconciliation": adjusted_spent,
        "projected_formula_reserved_usd": reserved_formula,
        "projected_real_cost_usd": projected_real,
        "real_soft_cap_usd": MODAL_REAL_SPEND_SOFT_STOP_USD,
        "upload_bytes": total_bytes,
        "status": "PASS",
    }


def _validate_dispatch_headroom(root: Path, upload_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Compatibility wrapper for earlier E9 offline callers."""
    return _dispatch_guard(root, upload_manifest)


def _append_dispatch_cost_record(
    root: Path,
    *,
    started_at: str,
    container_elapsed_seconds: float,
    call_status: str,
    audit_only: bool,
    headroom: Mapping[str, Any],
    error: str | None = None,
) -> None:
    ledger_path = Path(root) / MODAL_COST_LEDGER_RELATIVE
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise DataContractError("Modal cost ledger changed or became symlinked during dispatch")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(ledger, Mapping):
        raise DataContractError("Modal cost ledger root must be an object")
    _all_ledger_records(ledger)
    finished = datetime.now(timezone.utc)
    elapsed = max(0.0, float(container_elapsed_seconds))
    cost = _cost_for_wall_seconds(elapsed)
    profile = ledger["profiles"][MODAL_PROFILE_NAME]
    record = {
        "experiment": "R06A_W2_E9_nested_ensemble_audit" if audit_only else "R06A_W2_E9_nested_ensemble",
        "app": APP_NAME,
        "profile": MODAL_PROFILE_NAME,
        "status": call_status,
        "started_at_utc": started_at,
        "completed_at_utc": finished.isoformat().replace("+00:00", "Z"),
        "container_elapsed_seconds": elapsed,
        "cpu_cores": CPU_CORES,
        "memory_gib": MEMORY_GIB,
        "formula_cost_usd": cost["base_usd"],
        "formula_cost_with_15_percent_reserve_usd": cost["reserved_usd"],
        "estimated_real_cost_usd": cost["reserved_usd"] * OBSERVED_FORMULA_TO_REAL_MULTIPLIER,
        "ui_balance_observation_age_seconds_at_dispatch": headroom.get("balance_observation_age_seconds"),
        "ui_remaining_credit_usd_at_dispatch": headroom.get("real_credit_remaining_usd"),
        "real_soft_cap_usd": MODAL_REAL_SPEND_SOFT_STOP_USD,
        "e9_cost_cap_usd": MAX_E9_COST_USD,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
    }
    if error:
        record["error"] = str(error)[:1200]
    run_records = ledger.setdefault("runs", [])
    if not isinstance(run_records, list):
        raise DataContractError("Modal ledger runs inventory is malformed during append")
    run_records.append(record)
    profile["conservative_cumulative_usd"] = float(profile.get("conservative_cumulative_usd", 0.0)) + cost["reserved_usd"]
    ledger["updated_at_iso"] = finished.isoformat()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=ledger_path.parent, prefix=".e9-ledger-", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(ledger, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, ledger_path)


def _save_pullback_artifacts(root: Path, response: Mapping[str, Any]) -> dict[str, list[str]]:
    encoded = response.get("pullback_artifacts")
    attempt_root = response.get("attempt_root")
    if not isinstance(encoded, Mapping) or not isinstance(attempt_root, str):
        raise DataContractError("Modal response has no E9 attempt artifact pullback")
    attempt_id = Path(attempt_root).name.removeprefix("attempt_")
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise DataContractError("Modal response attempt ID is unsafe")
    contents: dict[str, bytes] = {}
    for name in MODAL_REQUIRED_PULLBACK_FILES:
        record = encoded.get(name)
        if not isinstance(record, Mapping) or not _valid_sha256(record.get("sha256")) or not isinstance(record.get("content_base64"), str):
            raise DataContractError(f"Modal pullback is missing a verified {name}")
        try:
            data = base64.b64decode(record["content_base64"], validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise DataContractError(f"Modal pullback base64 is malformed for {name}") from exc
        if _sha256_bytes(data) != record["sha256"]:
            raise DataContractError(f"Modal pullback SHA-256 mismatch: {name}")
        contents[name] = data

    root = Path(root).resolve(strict=True)
    destinations = {
        "runs": root / "runs" / "NTL-R06A" / "W2" / "E9" / attempt_id,
        "research": root / "research" / "NTL-R06A" / "artifacts" / "E9" / attempt_id,
    }
    manifest = {
        "format": "r06a_wave2_e9_local_pullback_v1",
        "attempt_id": attempt_id,
        "source_attempt_root": attempt_root,
        "files": _manifest_files(Path("."), contents),
        **_scope_metadata(),
    }
    locations: dict[str, list[str]] = {}
    for key, destination in destinations.items():
        relative_destination = destination.relative_to(root)
        cursor = root
        for part in relative_destination.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise DataContractError(f"local E9 pullback traverses a symlink: {cursor}")
        if destination.exists() or destination.is_symlink():
            raise DataContractError(f"local E9 pullback path already exists and is immutable: {destination}")
        destination.mkdir(parents=True, exist_ok=False)
        for name, data in contents.items():
            _write_new_bytes(destination / name, data)
        _write_new_bytes(destination / "pullback_manifest.json", _json_bytes(manifest))
        locations[key] = [str(destination / name) for name in MODAL_REQUIRED_PULLBACK_FILES] + [str(destination / "pullback_manifest.json")]
    return locations


def _modal_list_inventory(*arguments: str, timeout_seconds: float = MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS) -> Any:
    cli = shutil.which("modal")
    if cli is None:
        raise DataContractError("Modal CLI is unavailable to verify container drain")
    try:
        bounded_timeout = min(MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS, float(timeout_seconds))
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal CLI timeout must be numeric") from exc
    if not math.isfinite(bounded_timeout) or bounded_timeout <= 0:
        raise DataContractError("Modal CLI timeout must be finite and positive")
    completed = subprocess.run(
        [cli, *arguments, "--json"],
        capture_output=True,
        text=True,
        timeout=bounded_timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise DataContractError(f"modal {' '.join(arguments)} failed: {completed.stderr[-500:]}")
    text = completed.stdout.strip()
    if not text or "no active container" in text.lower() or "no containers" in text.lower() or "no apps" in text.lower():
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataContractError(f"modal {' '.join(arguments)} did not return parseable JSON") from exc


def _modal_container_inventory(timeout_seconds: float = MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS) -> Any:
    return _modal_list_inventory("container", "list", timeout_seconds=timeout_seconds)


def _modal_app_inventory(timeout_seconds: float = MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS) -> Any:
    return _modal_list_inventory("app", "list", timeout_seconds=timeout_seconds)


def _container_records(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, Mapping):
        for key in ("containers", "apps", "applications", "items", "results"):
            if key in value:
                return _container_records(value[key])
        if any(key in value for key in ("container_id", "containerId", "container_id_short", "task_id", "app_id", "appId")):
            return [value]
        nested = [record for item in value.values() for record in _container_records(item)]
        return nested
    return []


def _application_records(value: Any) -> list[Any]:
    if isinstance(value, list):
        return [record for item in value for record in _application_records(item)]
    if isinstance(value, Mapping):
        for key in ("apps", "applications", "items", "results"):
            if key in value:
                return _application_records(value[key])
        if any(key in value for key in ("app_name", "name", "description", "app_id", "appId")):
            return [value]
        return [record for item in value.values() for record in _application_records(item)]
    return []


def _modal_drain_inventory_snapshot(
    *, timeout_seconds: float = MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS
) -> tuple[Any | None, Any | None, dict[str, str]]:
    """Execute both bounded CLI inventories independently in the same poll."""
    try:
        bounded_timeout = min(MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS, float(timeout_seconds))
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal inventory timeout must be numeric") from exc
    if not math.isfinite(bounded_timeout) or bounded_timeout <= 0:
        raise DataContractError("Modal inventory timeout must be finite and positive")
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        container_future = executor.submit(_modal_container_inventory, bounded_timeout)
        app_future = executor.submit(_modal_app_inventory, bounded_timeout)
        results: dict[str, Any | None] = {"container": None, "app": None}
        for name, future in (("container", container_future), ("app", app_future)):
            try:
                results[name] = future.result(timeout=bounded_timeout)
            except (Exception, FutureTimeoutError) as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
    return results["container"], results["app"], errors


def _drain_deadline_expired(started: float, timeout_seconds: float) -> bool:
    return time.monotonic() - started >= timeout_seconds


def _wait_for_modal_container_drain(
    *,
    timeout_seconds: float = MODAL_DRAIN_TIMEOUT_SECONDS,
    poll_seconds: float = 3.0,
    verify_post_exit: bool = False,
) -> dict[str, Any]:
    try:
        requested_timeout = float(timeout_seconds)
        poll = float(poll_seconds)
    except (TypeError, ValueError) as exc:
        raise DataContractError("Modal drain timeouts must be numeric") from exc
    if not math.isfinite(requested_timeout) or not math.isfinite(poll) or poll <= 0:
        raise DataContractError("Modal drain timeout and poll values must be finite; poll must be positive")
    bounded_timeout = max(MODAL_DRAIN_TIMEOUT_SECONDS, requested_timeout)
    started = time.monotonic()
    deadline = started + bounded_timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DataContractError("Modal drain verification reached its deadline before inventory")
        snapshot_timeout = min(MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS, remaining)
        container_inventory, app_inventory, inventory_errors = _modal_drain_inventory_snapshot(
            timeout_seconds=snapshot_timeout
        )
        if time.monotonic() >= deadline:
            raise DataContractError("Modal drain inventory completed after its deadline")
        containers = _container_records(container_inventory) if container_inventory is not None else []
        apps = _application_records(app_inventory) if app_inventory is not None else []
        terminal_states = {"STOPPED", "COMPLETED", "TERMINATED", "FAILED", "INACTIVE", "DELETED", "DONE"}
        deployed_apps: list[Mapping[str, Any]] = []
        ephemeral_apps: list[Mapping[str, Any]] = []
        other_active_apps: list[Mapping[str, Any]] = []
        for app_record in apps:
            if not isinstance(app_record, Mapping):
                continue
            name = app_record.get("app_name", app_record.get("name", app_record.get("description")))
            if name != APP_NAME:
                continue
            state = str(app_record.get("state", app_record.get("status", ""))).upper()
            try:
                tasks = int(app_record.get("tasks", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                tasks = -1
            is_deployed = (
                state in {"DEPLOYED", "PUBLISHED"}
                or bool(app_record.get("deployed"))
                or bool(app_record.get("is_deployed"))
            )
            is_ephemeral = (
                state == "EPHEMERAL"
                or bool(app_record.get("ephemeral"))
                or bool(app_record.get("is_ephemeral"))
            )
            if state in terminal_states and tasks == 0 and not is_deployed and not is_ephemeral:
                continue
            if is_deployed:
                deployed_apps.append(app_record)
            elif is_ephemeral:
                ephemeral_apps.append(app_record)
            else:
                other_active_apps.append(app_record)
        caller_ephemeral_pending = len(ephemeral_apps) == 1 and not verify_post_exit
        drained = (
            not inventory_errors
            and not containers
            and not deployed_apps
            and not other_active_apps
            and len(ephemeral_apps) <= 1
            and (not verify_post_exit or not ephemeral_apps)
        )
        if drained:
            return {
                "status": "DRAINED_PENDING_CLI_EXIT" if caller_ephemeral_pending else "DRAINED",
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "active_container_count": 0,
                "deployed_e9_app_count": 0,
                "non_caller_e9_app_count": 0,
                "ephemeral_caller_apps_pending_cli_exit": len(ephemeral_apps) if caller_ephemeral_pending else 0,
                "post_exit_verification": bool(verify_post_exit),
            }
        if _drain_deadline_expired(started, bounded_timeout):
            raise DataContractError(
                "Modal drain verification failed before deadline: "
                f"containers={len(containers)}, deployed_e9_apps={len(deployed_apps)}, "
                f"ephemeral_e9_apps={len(ephemeral_apps)}, other_active_e9_apps={len(other_active_apps)}, "
                f"inventory_errors={inventory_errors}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DataContractError("Modal drain verification reached its deadline before the next inventory")
        time.sleep(min(poll, remaining))


def _dispatch_e9_remote(*, audit_only: bool, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if _modal is None:
        raise DataContractError("Modal SDK is unavailable; local execution is prohibited")
    local_start = time.perf_counter()
    upload_manifest: dict[str, Any] | None = None
    headroom: dict[str, Any] | None = None
    started_at: str | None = None
    remote_call_started = False
    response: Mapping[str, Any] | None = None
    call_status = "FAILED"
    failure: str | None = None
    drain: dict[str, Any] | None = None
    caught: Exception | None = None
    pullback: dict[str, list[str]] | None = None
    container_gate: Any = {"status": "NOT_REPORTED"}
    try:
        upload_manifest = build_upload_manifest(root)
        headroom = _dispatch_guard(root, upload_manifest)
        started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        remote_call_started = True
        received = _run_e9_remote.remote(audit_only=bool(audit_only))
        if not isinstance(received, Mapping):
            raise DataContractError("Modal E9 remote response must be a JSON object")
        response = received
        if response.get("status") == "FAILED":
            raise DataContractError(str(response.get("error", "remote E9 failed")))
        pullback = _save_pullback_artifacts(root, response)
        container_gate = response.get("container_timing_cost_gate", {"status": "NOT_REPORTED"})
        call_status = "FAILED" if isinstance(container_gate, Mapping) and container_gate.get("status") == "FAIL" else "SUCCEEDED"
    except Exception as exc:
        caught = exc
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            # Drain checks also cover upload or headroom failures after the
            # caller's ephemeral Modal app has started.
            drain = _wait_for_modal_container_drain()
        except Exception as exc:
            drain = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
            call_status = "FAILED"
            failure = failure or drain["reason"]
        elapsed = time.perf_counter() - local_start
        remote_elapsed = response.get("container_elapsed_seconds") if response is not None else None
        measured = float(remote_elapsed) if isinstance(remote_elapsed, (int, float)) and math.isfinite(float(remote_elapsed)) else elapsed
        if remote_call_started and started_at is not None and headroom is not None:
            _append_dispatch_cost_record(
                root,
                started_at=started_at,
                container_elapsed_seconds=measured,
                call_status=call_status,
                audit_only=audit_only,
                headroom=headroom,
                error=failure,
            )
    if failure is not None:
        if caught is not None:
            raise caught
        raise DataContractError(failure)
    return {
        "status": response.get("status") if response is not None else "FAILED",
        "attempt_root": response.get("attempt_root") if response is not None else None,
        "container_elapsed_seconds": response.get("container_elapsed_seconds") if response is not None else None,
        "pullback_locations": pullback,
        "container_drain": drain,
        "container_timing_cost_gate": container_gate,
        "baseline_replay": response.get("baseline_replay") if response is not None else None,
        "timing_cost_gate": response.get("timing_cost_gate") if response is not None else None,
        "upload_manifest": upload_manifest,
    }


if "--dry-run-manifest" in sys.argv or "--verify-drained" in sys.argv:
    # Keep offline accounting and post-exit CLI verification out of app setup.
    _modal = None
else:
    try:  # Modal remains optional for synthetic tests and source inspection.
        import modal as _modal
    except ModuleNotFoundError:  # pragma: no cover - depends on host environment
        _modal = None

if _modal is not None:  # pragma: no cover - decorated code is inspected when SDK is installed
    _app = _modal.App(APP_NAME, include_source=False)
    _image = _modal.Image.debian_slim(python_version="3.11").pip_install(
        "numpy==2.2.2",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "scipy==1.15.1",
        "scikit-learn==1.6.1",
        "threadpoolctl==3.5.0",
    ).env({"PYTHONPATH": "/root/src:/root/src/whatsllm/experiments/r06a"})
    # include_source=False disables implicit project/entrypoint source upload.
    # Mount only the exact explicit file list measured by build_upload_manifest.
    if _modal.is_local():
        for relative_source in MODAL_CODE_FILES:
            suffix = relative_source.removeprefix("src/whatsllm/")
            if suffix == relative_source:
                raise DataContractError(f"code mount is outside src/whatsllm: {relative_source}")
            _image = _image.add_local_file(
                str(PROJECT_ROOT / relative_source),
                remote_path=f"/root/src/whatsllm/{suffix}",
                copy=True,
            )
    _volume = _modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

    @_app.function(image=_image, volumes={"/vol": _volume}, **MODAL_FUNCTION_OPTIONS)
    def _run_e9_remote(audit_only: bool = False):
        import os
        from threadpoolctl import threadpool_limits

        started = time.perf_counter()
        result: dict[str, Any] = {}
        failure: str | None = None
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "2"
        try:
            with threadpool_limits(limits=2):
                result = run_e9(audit_only=bool(audit_only), volume=_volume)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        try:
            _volume.commit()
            _volume.reload()
        except Exception as exc:
            failure = failure or f"Volume final commit/reload failed: {type(exc).__name__}: {exc}"
        if failure is not None:
            result = {"status": "FAILED", "error": failure}
        result = dict(result)
        attempt_root = result.get("attempt_root")
        if isinstance(attempt_root, str):
            root_path = Path(attempt_root)
            bundle: dict[str, Any] = {}
            for name in MODAL_REQUIRED_PULLBACK_FILES:
                artifact = root_path / name
                if not artifact.is_file() or artifact.is_symlink():
                    failure = f"required E9 pullback artifact missing after final reload: {name}"
                    break
                payload = artifact.read_bytes()
                bundle[name] = {"sha256": _sha256_bytes(payload), "content_base64": base64.b64encode(payload).decode("ascii")}
            if failure is None:
                result["pullback_artifacts"] = bundle
            else:
                result = {"status": "FAILED", "error": failure, "attempt_root": attempt_root}
        elapsed = time.perf_counter() - started
        actual_cost = _cost_for_wall_seconds(elapsed)
        result["container_elapsed_seconds"] = elapsed
        result["container_timing_cost_gate"] = {
            "status": "PASS" if elapsed <= MAX_INVOCATION_SECONDS and actual_cost["reserved_usd"] <= MAX_E9_COST_USD else "FAIL",
            "container_elapsed_seconds": elapsed,
            "reserved_formula_cost_usd": actual_cost["reserved_usd"],
            "invocation_cap_seconds": MAX_INVOCATION_SECONDS,
            "formula_cost_cap_usd": MAX_E9_COST_USD,
        }
        if result["container_timing_cost_gate"]["status"] == "FAIL":
            result["status"] = "INCOMPLETE"
            result["container_timing_cost_gate"]["reason"] = "whole remote body exceeded the E9 timing or cost gate"
        return result

    @_app.local_entrypoint()
    def _modal_entrypoint(audit_only: bool = False):
        return _dispatch_e9_remote(audit_only=bool(audit_only))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R06A Wave-2 E9 Volume nested ensemble")
    parser.add_argument("--dry-run-manifest", action="store_true", help="print the explicit upload manifest, byte total, and planned cost offline")
    parser.add_argument("--audit-only", action="store_true", help="run Volume inventory + Wave-1 replay only via Modal")
    parser.add_argument("--verify-drained", action="store_true", help="post-exit verification that E9 has no active containers or apps")
    args = parser.parse_args(argv)
    if args.dry_run_manifest:
        if args.audit_only or args.verify_drained:
            parser.error("--dry-run-manifest cannot be combined with Modal operation flags")
        print(json.dumps(dry_run_manifest(), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.verify_drained:
        if args.audit_only:
            parser.error("--verify-drained is a post-exit check and cannot be combined with --audit-only")
        print(json.dumps(_wait_for_modal_container_drain(verify_post_exit=True), indent=2, sort_keys=True))
        return 0
    if args.audit_only:
        if _modal is None:
            parser.error("Modal is required for --audit-only; local runs/ fallback is prohibited")
        parser.error("use `modal run src/whatsllm/experiments/r06a/modal_r06a_wave2_e9_nested_ensemble.py --audit-only`; local dispatch is prohibited")
    parser.error("local execution is prohibited; use --dry-run-manifest or `modal run ... --audit-only`")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke check
    raise SystemExit(main())

