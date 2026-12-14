"""R06A E3: Tri-LM UID90 features and unified seven-group log-pool.

The module is offline-safe at import time. The local entrypoint is intended
for the host orchestrator after the offline manifest and synthetic checks
pass; Codex must not invoke ``modal run``. Model extraction and all fitting
are remote Modal functions. No pickle or joblib artifacts are created.
"""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = (
    Path("/root")
    if Path("/root/research/NTL-R06/artifacts/r06_split_assignments.csv").is_file()
    else Path(__file__).resolve().parents[4]
)
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    from whatsllm.schema import CANONICAL_LABELS, DataContractError
except ModuleNotFoundError as _schema_error:  # pragma: no cover - minimal host fallback
    if _schema_error.name not in {"pandas", "pyarrow"}:
        raise
    CANONICAL_LABELS = (
        "claude-3-haiku", "claude-3-opus", "claude-3-sonnet",
        "claude-3.5-haiku", "claude-3.5-sonnet", "claude-3.7-sonnet",
        "gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash",
        "gemini-2.5-flash", "gemini-2.5-pro", "gpt-4o",
        "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
        "gpt-5", "gpt-5-mini",
    )

    class DataContractError(ValueError):
        """Raised when an R06A E3 input or artifact violates its contract."""


APP_NAME = "whatsllm-r06a-explore-e3"
VOLUME_NAME = "whatsllm-r06-cache"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
EXPLORATORY_DIAGNOSTIC_TAG = "EXPLORATORY_OUTER_OOF_META_DIAGNOSTIC"
EPSILON = 1e-12
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
PYTHIA_REPO_ID = "EleutherAI/pythia-1.4b"
PYTHIA_MODEL_PATH = Path("/vol/models/pythia-1.4b")
PYTHIA_DOWNLOAD_MANIFEST_PATH = Path("/vol/models/r06a_e3_download_manifest.json")
PYTHIA_FEATURES_RELATIVE = "runs/NTL-R06A/M7B_tri_90/pythia1p4b_features_cache.parquet"
TRI90_RUN_RELATIVE = "runs/NTL-R06A/M7B_tri_90"
ARTIFACTS_RELATIVE = "research/NTL-R06A/artifacts"

CORE_UPLOADS: tuple[str, ...] = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
    "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet",
    "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet",
    "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet",
    "runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet",
    "runs/NTL-R06A/E1a_modernbert_large_d2_512/oof.parquet",
    "runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet",
    "runs/NTL-R06A/E1c_deberta_v3_large_d2_512/oof.parquet",
    "runs/NTL-R06A/M7C0_byte_C0/oof.parquet",
    "runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s/oof.parquet",
)
OPTIONAL_OOF_PATHS: tuple[str, ...] = (
    "runs/NTL-R06A/E4_hier_margin/oof.parquet",
    "runs/NTL-R06A/E5_span_uid_fusion/oof.parquet",
    "runs/NTL-R06A/E2a_qwen3_4b_lora_d2_512/oof.parquet",
    "runs/NTL-R06A/M7C1_qwen3_1p7b_C1n_l40s/oof.parquet",
)
CODE_UPLOAD_DIRECTORY = "src/whatsllm"
FORBIDDEN_PATH_MARKERS = (
    "train.csv", "holdout", "lockbox", "remote_gpu", ".modal.toml",
    ".env", "secret", "prompt_bank",
)
IGNORED_CODE_SUFFIXES = {".pyc", ".pt", ".parquet", ".csv", ".npz"}
UPLOAD_IGNORE = (
    "**/__pycache__/**", "**/*.pyc", "**/*.pt", "**/*.parquet",
    "**/*.csv", "**/*.npz", "**/*prompt_bank*", "**/*holdout*",
    "**/*lockbox*", "**/*remote_gpu*", "**/*secret*", "**/*.env",
    "**/.env", "**/*.modal.toml",
)

RELEASE_CONFIG = {
    "single_use_containers": True,
    "min_containers": 0,
    "scaledown_window": 2,
    "max_containers": 1,
}
MODAL_FUNCTION_OPTIONS = {
    "cache_pythia_1p4b": {"cpu": 2.0, "memory": 8192, "timeout": 900, **RELEASE_CONFIG},
    "extract_pythia1p4b_uid_a10": {"gpu": "A10", "cpu": 4.0, "memory": 16384, "timeout": 1800, **RELEASE_CONFIG},
    "train_m7b_tri90_cpu": {"cpu": 4.0, "memory": 16384, "timeout": 1800, **RELEASE_CONFIG},
    "evaluate_unified_7group_cpu": {"cpu": 4.0, "memory": 16384, "timeout": 1800, **RELEASE_CONFIG},
}

GROUP_MEMBERS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "G1_lexical": (("R06_D2_b03_p1p2_2to1", CORE_UPLOADS[5], True),),
    "G2_modernbert": (
        ("R06_D2_modernbert_p1p2_2to1_l4", CORE_UPLOADS[9], True),
        ("E1a_modernbert_large_d2_512", CORE_UPLOADS[10], True),
        ("E1b_modernbert_large_h4_conf_512", CORE_UPLOADS[11], True),
        ("E4_hier_margin", OPTIONAL_OOF_PATHS[0], True),
        ("E5_span_uid_fusion", OPTIONAL_OOF_PATHS[1], True),
    ),
    "G3_deberta": (("E1c_deberta_v3_large_d2_512", CORE_UPLOADS[12], True),),
    "G4_causal_lora": (("E2a_qwen3_4b_lora_d2_512", OPTIONAL_OOF_PATHS[2], True),),
    "G5_uid90": (
        ("M7B_tri_90_lr", f"{TRI90_RUN_RELATIVE}/oof_lr.parquet", True),
        ("M7B_tri_90_hgb", f"{TRI90_RUN_RELATIVE}/oof_hgb.parquet", True),
    ),
    # M7C0 is deliberately local-upload-only and never searched on /vol.
    "G6_byte_ngram": (("M7C0_byte_C0", CORE_UPLOADS[13], False),),
    "G7_gen_shared_trunk": (
        ("M7C1_qwen3_1p7b_C1n_l40s", OPTIONAL_OOF_PATHS[3], True),
        ("M7C2_qwen3_1p7b_discrim_l40s", CORE_UPLOADS[14], True),
    ),
}


def _is_forbidden_path(value: str | os.PathLike[str]) -> bool:
    normalized = str(value).replace("\\", "/").casefold()
    return any(marker in normalized for marker in FORBIDDEN_PATH_MARKERS)


def _upload_paths(
    paths: Sequence[str | os.PathLike[str]],
    *,
    root: Path = PROJECT_ROOT,
) -> list[Path]:
    """Normalize upload inputs against the strict E3 file allowlist."""
    if isinstance(paths, (str, os.PathLike)):
        raise DataContractError("Modal upload paths must be a sequence")
    root = root.resolve()
    core = {Path(item) for item in CORE_UPLOADS}
    optional = {Path(item) for item in OPTIONAL_OOF_PATHS}
    seen: set[Path] = set()
    uploaded_core: set[Path] = set()
    included: list[Path] = []
    code_seen = False

    for supplied in paths:
        if _is_forbidden_path(supplied):
            raise DataContractError(f"forbidden path in Modal upload list: {supplied}")
        candidate = Path(supplied)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise DataContractError(f"Modal upload path escapes project root: {supplied}") from exc
        if relative in seen:
            raise DataContractError(f"duplicate Modal upload path: {relative.as_posix()}")
        seen.add(relative)

        if relative in core or relative in optional:
            if not candidate.is_file():
                raise DataContractError(f"approved Modal input is missing: {relative.as_posix()}")
            included.append(candidate)
            if relative in core:
                uploaded_core.add(relative)
            continue

        if relative == Path(CODE_UPLOAD_DIRECTORY):
            if not candidate.is_dir():
                raise DataContractError("approved src/whatsllm source directory is unavailable")
            code_seen = True
            for child in sorted(candidate.rglob("*")):
                if child.is_dir():
                    continue
                resolved = child.resolve(strict=False)
                try:
                    child_relative = resolved.relative_to(root)
                except ValueError as exc:
                    raise DataContractError("source symlink escapes project root") from exc
                if child_relative.parts[:2] != ("src", "whatsllm"):
                    raise DataContractError("source directory contains a path outside src/whatsllm")
                # These files are excluded from the image and are never part of
                # the upload list. In particular, lockbox code is not shipped.
                if _is_forbidden_path(child_relative):
                    continue
                if "__pycache__" in child_relative.parts or child.suffix.casefold() in IGNORED_CODE_SUFFIXES:
                    continue
                included.append(resolved)
            continue

        if relative.parts[:2] == ("src", "whatsllm"):
            if not candidate.is_file():
                raise DataContractError(f"source upload is not a regular file: {relative.as_posix()}")
            if "__pycache__" in relative.parts or candidate.suffix.casefold() in IGNORED_CODE_SUFFIXES:
                continue
            included.append(candidate)
            continue

        raise DataContractError(f"unapproved Modal upload path: {relative.as_posix()}")

    missing = sorted(item.as_posix() for item in core - uploaded_core)
    if missing or not code_seen:
        raise DataContractError(
            f"upload list must include all 15 core files and src/whatsllm; missing={missing}"
        )
    return sorted(set(included))


def build_upload_path_list(root: Path = PROJECT_ROOT) -> list[Path]:
    """Build the image uploads, including optional OOFs present at launch."""
    root = root.resolve()
    paths = [root / item for item in CORE_UPLOADS]
    paths.extend(root / item for item in OPTIONAL_OOF_PATHS if (root / item).is_file())
    paths.append(root / CODE_UPLOAD_DIRECTORY)
    return paths


def _validate_dev50_projection(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Check only Dev-50 IDs/prompts and split metadata; never read holdout rows."""
    root = root.resolve()
    projection = root / CORE_UPLOADS[0]
    split_path = root / CORE_UPLOADS[4]
    split_file_sha256 = _sha256_file(split_path)
    if split_file_sha256 != EXPECTED_SPLIT_SHA256:
        raise DataContractError("frozen R06 split assignment SHA-256 differs")
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(projection, columns=["id", "prompt_id"])
        metadata = pq.read_metadata(projection).metadata or {}
        rows = int(table.num_rows)
        prompts = len(set(map(str, table["prompt_id"].to_pylist())))
        split_binding = metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict")
        holdout_excluded = metadata.get(b"holdout_100_excluded", b"") == b"true"
    except ModuleNotFoundError as missing:
        if missing.name != "pyarrow":
            raise
        python = root / "reproduction/.venvs/ntl-r01-n09-mps/bin/python"
        if not python.is_file():
            raise DataContractError("PyArrow and the offline verification venv are unavailable") from missing
        checker = (
            "import json,sys; import pyarrow.parquet as pq; p=sys.argv[1]; "
            "t=pq.read_table(p,columns=['id','prompt_id']); m=pq.read_metadata(p).metadata or {}; "
            "print(json.dumps({'rows':t.num_rows,'prompts':len(set(map(str,t['prompt_id'].to_pylist()))),"
            "'split':m.get(b'r06_split_sha256',b'').decode('ascii'),"
            "'excluded':m.get(b'holdout_100_excluded',b'')==b'true'}))"
        )
        completed = subprocess.run(
            [str(python), "-c", checker, str(projection)], cwd=root,
            capture_output=True, text=True, check=False, timeout=30,
        )
        if completed.returncode:
            raise DataContractError("offline PyArrow verifier could not read Dev-50 projection")
        try:
            parsed = json.loads(completed.stdout.strip().splitlines()[-1])
            rows, prompts = int(parsed["rows"]), int(parsed["prompts"])
            split_binding, holdout_excluded = str(parsed["split"]), bool(parsed["excluded"])
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise DataContractError("offline PyArrow verifier returned malformed output") from exc
    except Exception as exc:
        raise DataContractError(f"Dev-50 projection preflight failed: {type(exc).__name__}") from exc
    if rows != 900 or prompts != 50:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows and 50 prompts")
    if split_binding != EXPECTED_SPLIT_SHA256 or not holdout_excluded:
        raise DataContractError("Dev-50 split or sealed-scope metadata differs from the frozen contract")
    return {
        "path": CORE_UPLOADS[0],
        "rows": rows,
        "prompts": prompts,
        "split_file_sha256": split_file_sha256,
        "r06_split_sha256": split_binding,
        "holdout_100_excluded": holdout_excluded,
    }


def validate_e3_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Validate exact E3 data uploads and source-path filtering."""
    normalized = _upload_paths(paths)
    _validate_dev50_projection()
    return normalized


def dry_run_manifest() -> dict[str, Any]:
    """Return local-only upload and Modal plan without starting any function."""
    uploads = validate_e3_upload_whitelist(build_upload_path_list())
    optional_status = {
        relative: ("present" if (PROJECT_ROOT / relative).is_file() else "expect_on_volume")
        for relative in OPTIONAL_OOF_PATHS
    }
    return {
        "format": "r06a_explore_e3_m7b_tri90_7group_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        "pythia_download_manifest_path": PYTHIA_DOWNLOAD_MANIFEST_PATH.as_posix(),
        "model": {"repo_id": PYTHIA_REPO_ID, "volume_path": PYTHIA_MODEL_PATH.as_posix(), "dtype": "torch.float32"},
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "projection_preflight": _validate_dev50_projection(),
        "core_uploads": list(CORE_UPLOADS),
        "optional_dev50_oofs": optional_status,
        "actual_optional_uploads": [p for p, status in optional_status.items() if status == "present"],
        "code_upload_directory": CODE_UPLOAD_DIRECTORY,
        "code_upload_ignored": list(UPLOAD_IGNORE),
        "validated_upload_file_count": len(uploads),
        "functions": MODAL_FUNCTION_OPTIONS,
        "groups": {group: [name for name, _relative, _volume in members] for group, members in GROUP_MEMBERS.items()},
        "exploratory_meta_diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        "no_local_modal_run": True,
        "no_local_model_load_or_training": True,
        "no_pickle_or_joblib": True,
    }


def _scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash_ids(ids: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    for value in ids:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _hash_feature_values(frame: Any, columns: Sequence[str]) -> str:
    matrix = frame.loc[:, list(columns)].to_numpy(dtype="<f8", copy=True)
    if not np.isfinite(matrix).all():
        raise DataContractError("feature cache contains NaN or infinite values")
    return hashlib.sha256(matrix.tobytes(order="C")).hexdigest()


def _runtime_project_root(
    mounted_root: Path = Path("/root"),
    fallback_root: Path = PROJECT_ROOT,
) -> Path:
    """Use Modal's mounted /root tree when its frozen split file is present."""
    if (mounted_root / "research/NTL-R06/artifacts/r06_split_assignments.csv").is_file():
        return mounted_root
    return fallback_root


def _resolve_input(relative: str, *, root: Path | None = None, volume_root: Path = Path("/vol")) -> Path:
    selected_root = root or _runtime_project_root()
    local_candidate = selected_root / relative
    if local_candidate.is_file():
        return local_candidate
    volume_candidate = volume_root / relative
    if volume_candidate.is_file():
        return volume_candidate
    raise DataContractError(f"required input is absent from /root and /vol: {relative}")


def _validate_dev_rows(dev: Any) -> None:
    required = {"id", "prompt_id", "model", "r06_dev_fold"}
    if len(dev) != 900 or not required.issubset(dev.columns):
        raise DataContractError("Dev-50 truth must contain 900 rows with IDs, prompts, labels, and folds")
    ids = dev["id"].astype(str)
    labels = dev["model"].astype(str)
    prompts = dev["prompt_id"].astype(str)
    folds = dev["r06_dev_fold"].to_numpy(dtype=np.int64)
    if ids.duplicated().any() or set(labels) != set(CANONICAL_LABELS) or set(folds.tolist()) != set(range(5)):
        raise DataContractError("Dev-50 IDs, labels, or outer folds violate the frozen contract")
    if labels.value_counts().reindex(CANONICAL_LABELS, fill_value=0).tolist() != [50] * len(CANONICAL_LABELS):
        raise DataContractError("Dev-50 must contain exactly 50 rows per canonical label")
    prompt_counts = dev.assign(_prompt=prompts, _label=labels).groupby("_prompt").agg(
        rows=("_label", "size"), labels=("_label", "nunique"), folds=("r06_dev_fold", "nunique"),
    )
    if len(prompt_counts) != 50 or not (prompt_counts["rows"] == 18).all() or not (prompt_counts["labels"] == 18).all() or not (prompt_counts["folds"] == 1).all():
        raise DataContractError("each Dev-50 prompt must contain one row per canonical label in one frozen fold")
    fold_counts = dev.assign(_prompt=prompts, _fold=folds).groupby("_fold").agg(
        rows=("_prompt", "size"), prompts=("_prompt", "nunique"),
    ).reindex(range(5), fill_value=0)
    if fold_counts["rows"].tolist() != [180] * 5 or fold_counts["prompts"].tolist() != [10] * 5:
        raise DataContractError("each frozen Dev-50 fold must contain 180 rows from 10 prompts")


def _read_input_rows(root: Path | None = None):
    import pandas as pd

    root = root or _runtime_project_root()
    _validate_dev50_projection(root)
    admission_path = root / CORE_UPLOADS[3]
    try:
        admission = json.loads(admission_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("P1/P2 admission manifest is unreadable") from exc
    if (
        admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 admission manifest does not authorize local-research training")
    expected_artifacts = {
        "P1": (CORE_UPLOADS[1], 2466),
        "P2": (CORE_UPLOADS[2], 767),
    }
    artifacts = admission.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 2:
        raise DataContractError("admission manifest must name exactly the P1 and P2 inputs")
    artifact_by_name = {str(item.get("name")): item for item in artifacts if isinstance(item, dict)}
    if set(artifact_by_name) != set(expected_artifacts):
        raise DataContractError("admission manifest has missing or unknown P1/P2 sources")
    for source, (relative, expected_count) in expected_artifacts.items():
        item = artifact_by_name[source]
        source_path = root / relative
        if item.get("path") != relative or item.get("admitted_rows") != expected_count:
            raise DataContractError(f"admission manifest path or row count differs for {source}")
        if _sha256_file(source_path) != item.get("sha256"):
            raise DataContractError(f"admitted {source} SHA-256 differs from its manifest")

    dev = pd.read_parquet(root / CORE_UPLOADS[0])
    p1 = pd.read_parquet(root / CORE_UPLOADS[1])
    p2 = pd.read_parquet(root / CORE_UPLOADS[2])
    for name, frame in (("Dev-50", dev), ("P1", p1), ("P2", p2)):
        if not {"id", "text", "model"}.issubset(frame.columns):
            raise DataContractError(f"{name} rows must contain id, text, and model")
    if not {"prompt_id", "r06_dev_fold"}.issubset(dev.columns):
        raise DataContractError("Dev-50 rows lack prompt_id or r06_dev_fold")
    if len(dev) != 900 or len(p1) != 2466 or len(p2) != 767:
        raise DataContractError("E3 requires exactly 900 Dev-50, 2,466 P1, and 767 P2 rows")
    if "r03_linked_component_match" in p1:
        p1 = p1.loc[~p1["r03_linked_component_match"].fillna(False).astype(bool)].copy()
    if "r03_linked_component_match" in p2:
        p2 = p2.loc[~p2["r03_linked_component_match"].fillna(False).astype(bool)].copy()
    if len(p1) != 2466 or len(p2) != 767:
        raise DataContractError("admitted P1/P2 pools must contain exactly 2,466 and 767 rows after overlap filtering")

    dev_rows = pd.DataFrame({
        "id": dev["id"].astype(str), "text": dev["text"].astype(str),
        "model": dev["model"].astype(str), "source": "DEV50",
        "prompt_id": dev["prompt_id"].astype(str),
        "r06_dev_fold": dev["r06_dev_fold"].astype(int),
    })
    external_rows = []
    for source, frame in (("P1", p1), ("P2", p2)):
        external_rows.append(pd.DataFrame({
            "id": frame["id"].astype(str), "text": frame["text"].astype(str),
            "model": frame["model"].astype(str), "source": source,
            "prompt_id": "", "r06_dev_fold": -1,
        }))
    rows = pd.concat([dev_rows, *external_rows], ignore_index=True)
    if len(rows) != 4133 or rows["id"].duplicated().any():
        raise DataContractError("E3 source rows must have 4,133 unique IDs")
    labels = set(rows["model"].astype(str))
    if labels != set(CANONICAL_LABELS):
        raise DataContractError("E3 source rows must cover exactly the 18 canonical labels")
    _validate_dev_rows(dev)
    rows["utf8_bytes"] = rows["text"].map(lambda value: len(value.encode("utf-8"))).astype(np.int64)
    return rows


def _write_parquet_with_metadata(frame: Any, path: Path, metadata: Mapping[str, str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    raw = dict(table.schema.metadata or {})
    raw.update({str(key).encode("utf-8"): str(value).encode("utf-8") for key, value in metadata.items()})
    table = table.replace_schema_metadata(raw)
    pq.write_table(table, path, compression="zstd")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _file_sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256.json")


def _write_file_sidecar(path: Path, *, rows: int, id_sha256: str, values_sha256: str) -> None:
    _write_json(_file_sidecar_path(path), {
        "file_sha256": _sha256_file(path), "size_bytes": path.stat().st_size,
        "rows": int(rows), "id_sha256": id_sha256, "feature_values_sha256": values_sha256,
    })


def _feature_cache_valid(path: Path, input_rows: Any, feature_columns: Sequence[str]):
    import pyarrow.parquet as pq
    import pandas as pd

    if not path.is_file() or not _file_sidecar_path(path).is_file():
        return None
    try:
        metadata = pq.read_metadata(path).metadata or {}
        frame = pd.read_parquet(path)
        sidecar = json.loads(_file_sidecar_path(path).read_text(encoding="utf-8"))
        ids = frame["id"].astype(str).tolist()
        expected_ids = input_rows["id"].astype(str).tolist()
        if len(frame) != 4133 or ids != expected_ids or "utf8_bytes" not in frame:
            return None
        if not np.array_equal(frame["utf8_bytes"].to_numpy(dtype=np.int64), input_rows["utf8_bytes"].to_numpy(dtype=np.int64)):
            return None
        actual_id_sha = _hash_ids(ids)
        actual_value_sha = _hash_feature_values(frame, feature_columns)
        if sidecar.get("file_sha256") != _sha256_file(path) or sidecar.get("rows") != 4133:
            return None
        if sidecar.get("id_sha256") != actual_id_sha or sidecar.get("feature_values_sha256") != actual_value_sha:
            return None
        if metadata.get(b"row_count", b"").decode("ascii") != "4133":
            return None
        if metadata.get(b"id_sha256", b"").decode("ascii") != actual_id_sha:
            return None
        if metadata.get(b"feature_values_sha256", b"").decode("ascii") != actual_value_sha:
            return None
        if metadata.get(b"r06_split_sha256", b"").decode("ascii") != EXPECTED_SPLIT_SHA256:
            return None
        if metadata.get(b"training_scope", b"").decode("ascii") != TRAINING_SCOPE:
            return None
        if metadata.get(b"competition_submission_scope_status", b"").decode("ascii") != SUBMISSION_SCOPE:
            return None
        return frame
    except Exception as exc:
        print(f"[E3] Pythia feature cache verification failed ({type(exc).__name__}); recomputing", flush=True)
        return None


def _model_file_entries(model_dir: Path) -> list[dict[str, Any]]:
    return [
        {"path": item.relative_to(model_dir).as_posix(), "size_bytes": item.stat().st_size, "sha256": _sha256_file(item)}
        for item in sorted(model_dir.rglob("*")) if item.is_file()
    ]


def _verified_pythia_manifest(manifest_path: Path, model_dir: Path) -> dict[str, Any] | None:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["models"]["pythia1p4b"]
        recorded = {item["path"]: item for item in entry["files"]}
        actual = _model_file_entries(model_dir)
        actual_map = {item["path"]: item for item in actual}
        revision = str(entry.get("resolved_commit_sha", ""))
        valid = (
            manifest.get("training_scope") == TRAINING_SCOPE
            and manifest.get("r06_split_sha256") == EXPECTED_SPLIT_SHA256
            and entry.get("repo_id") == PYTHIA_REPO_ID
            and len(revision) == 40
            and bool(recorded)
            and set(actual_map) == set(recorded)
            and all(actual_map[name] == item for name, item in recorded.items())
            and any(Path(name).suffix.casefold() == ".safetensors" for name in actual_map)
        )
        return entry if valid else None
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _safe_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def normalize_probabilities(probabilities: Any, *, eps: float = EPSILON) -> tuple[np.ndarray, dict[str, Any]]:
    """Clip, validate, and row-normalize a probability matrix."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(CANONICAL_LABELS):
        raise DataContractError("probability matrix must have 18 canonical columns")
    if not np.isfinite(matrix).all():
        raise DataContractError("probability matrix contains NaN or infinite values")
    clipped_count = int(np.count_nonzero((matrix < eps) | (matrix > 1.0)))
    clipped = np.clip(matrix, eps, 1.0)
    row_sums = clipped.sum(axis=1, dtype=np.float64)
    if not np.isfinite(row_sums).all() or np.any(row_sums <= 0):
        raise DataContractError("probability rows cannot be normalized")
    normalized = clipped / row_sums[:, None]
    if not np.isfinite(normalized).all() or not np.allclose(normalized.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise DataContractError("normalized probabilities failed row-sum validation")
    return normalized, {
        "eps": float(eps), "clipped_entries": clipped_count,
        "max_abs_input_row_sum_delta": float(np.max(np.abs(np.asarray(probabilities, dtype=np.float64).sum(axis=1) - 1.0))),
    }


def logpool_group_logps(
    group_log_probabilities: Mapping[str, Any],
    weights: Mapping[str, float],
) -> np.ndarray:
    """Combine group log-probabilities and return normalized probabilities."""
    if not weights or set(weights) - set(group_log_probabilities):
        raise DataContractError("log-pool weights must name available groups")
    names = list(weights)
    values = np.asarray([float(weights[name]) for name in names], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0) or not math.isclose(float(values.sum()), 1.0, abs_tol=1e-10):
        raise DataContractError("log-pool weights must be finite, non-negative, and sum to one")
    logs = [np.asarray(group_log_probabilities[name], dtype=np.float64) for name in names]
    if any(item.ndim != 2 or item.shape[1] != len(CANONICAL_LABELS) for item in logs):
        raise DataContractError("each group log-probability matrix must have 18 columns")
    if len({item.shape for item in logs}) != 1 or any(not np.isfinite(item).all() for item in logs):
        raise DataContractError("group log-probabilities must be finite and row-aligned")
    pooled_logits = np.zeros_like(logs[0], dtype=np.float64)
    for weight, matrix in zip(values, logs):
        pooled_logits += weight * matrix
    return _safe_softmax(pooled_logits)


def predefined_ensemble_weights(groups: Sequence[str]) -> dict[str, dict[str, float]]:
    """Return the pre-registered equal, LOGO, and fixed-weight ensembles."""
    ordered = list(groups)
    if len(ordered) != 7 or len(set(ordered)) != 7:
        raise DataContractError("seven distinct groups are required")

    def equal(selected: Sequence[str]) -> dict[str, float]:
        return {name: 1.0 / len(selected) for name in selected}

    specs: dict[str, dict[str, float]] = {
        "logpool_7group_equal": equal(ordered),
        "logpool_neural_lexical_G1_G2_G3_G4_equal": equal(ordered[:4]),
        # Five groups remain after omitting both weak UID90 and byte groups.
        "logpool_6group_no_weak_uid_equal": equal([ordered[i] for i in (0, 1, 2, 3, 6)]),
    }
    for index, omitted in enumerate(ordered, start=1):
        specs[f"logpool_minus_G{index}"] = equal([name for name in ordered if name != omitted])
    fixed = (0.35, 0.25, 0.15, 0.15, 0.0, 0.0, 0.10)
    specs["fixed_b03_modernbert_deberta_qwen4b_m7c2"] = {
        name: weight for name, weight in zip(ordered, fixed) if weight > 0
    }
    if len(specs) != 11:
        raise AssertionError("predefined E3 ensemble count must be eleven")
    return specs


def _logsumexp(values: np.ndarray, axis: int = -1) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    answer = maximum + np.log(np.exp(values - maximum).sum(axis=axis, keepdims=True))
    return np.squeeze(answer, axis=axis)


def _entropic_objective(
    weights: np.ndarray,
    group_log_probabilities: np.ndarray,
    labels: np.ndarray,
    prompt_ids: Sequence[Any],
) -> float:
    logits = np.einsum("ngk,g->nk", group_log_probabilities, weights, optimize=True)
    target = logits[np.arange(len(labels)), labels]
    row_nll = _logsumexp(logits, axis=1) - target
    prompt_array = np.asarray(prompt_ids, dtype=object)
    prompt_losses = [float(np.mean(row_nll[prompt_array == prompt])) for prompt in dict.fromkeys(prompt_ids)]
    mean_prompt_ll = float(np.mean(prompt_losses))
    safe_weights = np.clip(weights, 1e-15, 1.0)
    kl_to_uniform = float(np.sum(weights * np.log(len(weights) * safe_weights)))
    return mean_prompt_ll + 0.10 * kl_to_uniform


def fit_entropic_logpool_weights(
    group_log_probabilities: Any,
    labels: Sequence[int],
    prompt_ids: Sequence[Any],
) -> dict[str, Any]:
    """Fit the explicitly exploratory constrained SLSQP upper-bound weights."""
    from scipy.optimize import minimize

    group_logs = np.asarray(group_log_probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    prompts = list(prompt_ids)
    if group_logs.ndim != 3 or group_logs.shape[2] != len(CANONICAL_LABELS):
        raise DataContractError("SLSQP input must be rows x groups x 18 labels")
    if len(y) != len(group_logs) or len(prompts) != len(y) or not len(y):
        raise DataContractError("SLSQP rows, labels, and prompt IDs must align")
    if not np.isfinite(group_logs).all() or np.any(y < 0) or np.any(y >= len(CANONICAL_LABELS)):
        raise DataContractError("SLSQP input contains non-finite scores or invalid labels")
    n_groups = group_logs.shape[1]
    uniform = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)
    constraints = (
        {"type": "eq", "fun": lambda weight: float(np.sum(weight) - 1.0)},
        {"type": "ineq", "fun": lambda weight: float(1.0 / 3.0 - np.dot(weight, weight))},
    )
    result = minimize(
        _entropic_objective, uniform,
        args=(group_logs, y, prompts), method="SLSQP",
        bounds=[(0.0, 1.0)] * n_groups, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12, "disp": False},
    )
    learned = np.asarray(result.x, dtype=np.float64)
    if (
        not result.success or not np.isfinite(learned).all()
        or np.any(learned < -1e-9) or not math.isclose(float(learned.sum()), 1.0, abs_tol=1e-6)
        or float(np.dot(learned, learned)) > 1.0 / 3.0 + 1e-6
    ):
        raise DataContractError(f"constrained SLSQP failed: {result.message}")
    learned = np.maximum(learned, 0.0)
    learned /= learned.sum()
    return {
        "weights": learned,
        "objective": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "sum_weights": float(learned.sum()),
        "min_weight": float(learned.min()),
        "sum_squared_weights": float(np.dot(learned, learned)),
        "effective_group_count": float(1.0 / np.dot(learned, learned)),
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
    }


def _pred_frames(truth: Any, probabilities: np.ndarray):
    import pandas as pd

    canonical_probs, _ = normalize_probabilities(probabilities)
    ids = truth["id"].astype(str).tolist()
    probs = pd.DataFrame(canonical_probs, columns=list(CANONICAL_LABELS))
    probs.insert(0, "id", ids)
    preds = pd.DataFrame({"id": ids, "model": np.asarray(CANONICAL_LABELS, dtype=object)[canonical_probs.argmax(axis=1)]})
    return preds, probs


def _evaluate_probs(truth: Any, probabilities: np.ndarray) -> dict[str, Any]:
    from whatsllm.metrics import evaluate_predictions

    pred, probs = _pred_frames(truth, probabilities)
    # `evaluate_predictions` requires bare canonical label names here.
    if list(probs.columns[1:]) != list(CANONICAL_LABELS):
        raise DataContractError("evaluate_predictions probability columns must be bare CANONICAL_LABELS")
    return evaluate_predictions(truth[["id", "model"]], pred, probs)


def _make_outer_oof_diagnostic(
    truth: Any,
    group_logps: Mapping[str, np.ndarray],
    group_names: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = np.asarray([CANONICAL_LABELS.index(str(label)) for label in truth["model"]], dtype=np.int64)
    prompts = truth["prompt_id"].astype(str).to_numpy()
    folds = truth["r06_dev_fold"].to_numpy(dtype=np.int64)
    group_tensor = np.stack([group_logps[name] for name in group_names], axis=1).astype(np.float64)
    probabilities = np.full((len(truth), len(CANONICAL_LABELS)), np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    for fold in sorted(set(folds.tolist())):
        train_mask, valid_mask = folds != fold, folds == fold
        fit = fit_entropic_logpool_weights(group_tensor[train_mask], labels[train_mask], prompts[train_mask])
        weights = fit["weights"]
        valid_logits = np.einsum("ngk,g->nk", group_tensor[valid_mask], weights, optimize=True)
        valid_probs = _safe_softmax(valid_logits)
        probabilities[valid_mask] = valid_probs
        fold_truth = truth.loc[valid_mask, ["id", "model"]].reset_index(drop=True)
        metrics = _evaluate_probs(fold_truth, valid_probs)
        fold_records.append({
            "held_out_dev_fold": int(fold),
            "train_rows": int(train_mask.sum()),
            "held_out_rows": int(valid_mask.sum()),
            "weights": {name: float(weight) for name, weight in zip(group_names, weights)},
            "objective": fit["objective"],
            "sum_weights": fit["sum_weights"],
            "sum_squared_weights": fit["sum_squared_weights"],
            "effective_group_count": fit["effective_group_count"],
            "metrics": metrics,
            "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        })
    if not np.isfinite(probabilities).all():
        raise DataContractError("outer-OOF diagnostic failed to predict every Dev-50 row")
    average = np.mean(np.stack([
        np.asarray([row["weights"][name] for name in group_names], dtype=np.float64)
        for row in fold_records
    ]), axis=0)
    return probabilities, {
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        "method": "5-fold outer-OOF SLSQP; fitted only on other Dev-50 outer OOF rows",
        "penalty": "0.10 * sum_g w_g * log(7 * w_g)",
        "constraints": {"sum_weights": 1.0, "min_weight": 0.0, "sum_squared_weights_max": 1.0 / 3.0},
        "average_learned_group_weights": {name: float(weight) for name, weight in zip(group_names, average)},
        "out_of_fold_metrics": _evaluate_probs(truth[["id", "model"]].reset_index(drop=True), probabilities),
        "folds": fold_records,
    }


def _paired_prompt_bootstrap(
    truth: Any,
    candidate_probabilities: Mapping[str, np.ndarray],
    comparator_probabilities: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    y = np.asarray([CANONICAL_LABELS.index(str(label)) for label in truth["model"]], dtype=np.int64)
    prompts = truth["prompt_id"].astype(str).to_numpy()
    unique_prompts = list(dict.fromkeys(prompts.tolist()))
    rows_by_prompt = {prompt: np.flatnonzero(prompts == prompt) for prompt in unique_prompts}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(unique_prompts), size=(BOOTSTRAP_RESAMPLES, len(unique_prompts)))

    def score(probabilities: np.ndarray, indices: np.ndarray) -> tuple[float, float]:
        target = y[indices]
        pred = probabilities[indices].argmax(axis=1)
        recalls = [float(np.mean(pred[target == label] == label)) for label in range(len(CANONICAL_LABELS))]
        selected = np.clip(probabilities[indices, target], EPSILON, 1.0)
        return float(np.mean(recalls)), float(-np.mean(np.log(selected)))

    rows: list[dict[str, Any]] = []
    for candidate_name, probabilities in candidate_probabilities.items():
        for comparator_name, comparator in comparator_probabilities.items():
            delta_ba = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
            delta_ll = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
            for draw_index, draw in enumerate(draws):
                indices = np.concatenate([rows_by_prompt[unique_prompts[int(p)]] for p in draw])
                ba_a, ll_a = score(comparator, indices)
                ba_b, ll_b = score(probabilities, indices)
                delta_ba[draw_index] = ba_b - ba_a
                delta_ll[draw_index] = ll_b - ll_a
            ba_low, ba_high = np.percentile(delta_ba, [2.5, 97.5])
            ll_low, ll_high = np.percentile(delta_ll, [2.5, 97.5])
            rows.append({
                "candidate": candidate_name,
                "comparator": comparator_name,
                "n_prompt_clusters": len(unique_prompts),
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "delta_balanced_accuracy_mean": float(delta_ba.mean()),
                "delta_balanced_accuracy_ci95_low": float(ba_low),
                "delta_balanced_accuracy_ci95_high": float(ba_high),
                "delta_log_loss_mean": float(delta_ll.mean()),
                "delta_log_loss_ci95_low": float(ll_low),
                "delta_log_loss_ci95_high": float(ll_high),
                "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
            })
    return rows


def append_cost_ledger_job(ledger: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
    """Return a ledger with one appended job while preserving all prior keys."""
    updated = copy.deepcopy(dict(ledger))
    if "jobs" not in updated:
        updated["jobs"] = []
    if not isinstance(updated["jobs"], list):
        raise DataContractError("existing modal_cost_ledger.json jobs field must be a list")
    updated["jobs"].append(dict(job))
    updated["updated_at_iso"] = str(job.get("end_time_iso", datetime.now(timezone.utc).isoformat()))
    return updated


def _record_cost_ledger_job(
    *, started_at: datetime, ended_at: datetime, stage_results: Mapping[str, Mapping[str, Any]], status: str,
) -> None:
    ledger_path = PROJECT_ROOT / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
    if ledger_path.is_file():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        existing = {"format_version": "modal_cost_ledger_v1", "jobs": []}
    if not isinstance(existing, dict):
        raise DataContractError("existing modal cost ledger must be a JSON object")
    gpu_seconds = float(stage_results.get("extract", {}).get("wall_seconds", 0.0))
    cache_seconds = float(stage_results.get("cache", {}).get("wall_seconds", 0.0))
    cpu_seconds = sum(float(stage_results.get(key, {}).get("wall_seconds", 0.0)) for key in ("train", "evaluate"))
    wall_seconds = max(0.0, (ended_at - started_at).total_seconds())
    job = {
        "app_name": APP_NAME,
        "job_id": f"r06a_e3_m7b_tri90_7group_{started_at.strftime('%Y%m%dT%H%M%SZ')}",
        "start_time_iso": started_at.isoformat(),
        "end_time_iso": ended_at.isoformat(),
        "gpu_type": "A10 + CPU",
        "hourly_rate_usd": 0.99,
        "gpu_wall_seconds": gpu_seconds,
        "cpu_wall_seconds": cache_seconds + cpu_seconds,
        "wall_seconds": wall_seconds,
        "formula_cost_usd": gpu_seconds * 0.99 / 3600.0,
        "estimated_cost_with_15_percent_reserve_usd": gpu_seconds * 0.99 / 3600.0 * 1.15,
        "status": status,
        "profile": "modal_new_01",
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
    }
    _write_json(ledger_path, append_cost_ledger_job(existing, job))


def _model_file_bundle(paths: Sequence[str]) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative in paths:
        path = Path("/vol") / relative
        if not path.is_file():
            raise DataContractError(f"compact pullback output is missing: {relative}")
        files[relative] = base64.b64encode(path.read_bytes()).decode("ascii")
    return files


def _write_local_file_bundle(files: Mapping[str, str]) -> list[str]:
    written: list[str] = []
    for relative, encoded in files.items():
        path = PROJECT_ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded, validate=True))
        written.append(relative)
    return written


def _make_input_rows_for_cache(root: Path):
    rows = _read_input_rows(root)
    return rows, rows["id"].astype(str).tolist(), rows["utf8_bytes"].to_numpy(dtype=np.int64)


def _extract_pythia_features(input_rows: Any, model_dir: Path, *, batch_size: int = 8):
    """Extract full-text UID statistics with FP32 CUDA reductions in batches."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from whatsllm.experiments.r06a.m7b_uid_features import (
        LOGIT_POSITION_CHUNK,
        iter_disjoint_target_windows,
        single_lm_feature_names,
        summarize_token_statistics,
        token_surprisal_rank_entropy_torch,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise DataContractError("Pythia feature extraction requires the remote A10 CUDA device")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if start_id is None:
        raise DataContractError("Pythia tokenizer must provide BOS or EOS context token")
    excluded = {int(start_id)}
    for token in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if token is not None:
            excluded.add(int(token))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=torch.float32,
        low_cpu_mem_usage=True, use_safetensors=True, weights_only=True,
        attn_implementation="eager",
    ).to("cuda")
    model.eval()
    feature_names = single_lm_feature_names("pythia1p4b")
    all_stats: list[dict[str, list[np.ndarray]]] = [
        {"s": [], "r": [], "h": []} for _ in range(len(input_rows))
    ]
    texts = input_rows["text"].astype(str).tolist()

    def iter_windows():
        for row_index, text in enumerate(texts):
            encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
            if encoded and isinstance(encoded[0], list):
                encoded = encoded[0]
            token_ids = np.asarray(encoded, dtype=np.int64)
            for input_ids, target_ids, positions in iter_disjoint_target_windows(
                token_ids, start_token_id=int(start_id), max_ctx=512, excluded_target_ids=excluded,
            ):
                yield row_index, input_ids, target_ids, positions

    window_iter = iter(iter_windows())
    completed_rows = 0
    token_count = 0
    with torch.inference_mode():
        while True:
            batch = []
            for _ in range(batch_size):
                try:
                    batch.append(next(window_iter))
                except StopIteration:
                    break
            if not batch:
                break
            max_len = max(len(item[1]) for item in batch)
            input_batch = torch.full(
                (len(batch), max_len), int(tokenizer.pad_token_id),
                dtype=torch.long, device="cuda",
            )
            attention = torch.zeros_like(input_batch)
            for batch_index, (_row, input_ids, _targets, _positions) in enumerate(batch):
                input_batch[batch_index, :len(input_ids)] = torch.as_tensor(input_ids, dtype=torch.long, device="cuda")
                attention[batch_index, :len(input_ids)] = 1
            output = model(input_ids=input_batch, attention_mask=attention, use_cache=False)
            for batch_index, (row_index, _input, target_ids, positions) in enumerate(batch):
                for start in range(0, len(target_ids), LOGIT_POSITION_CHUNK):
                    end = min(len(target_ids), start + LOGIT_POSITION_CHUNK)
                    position_tensor = torch.as_tensor(positions[start:end], dtype=torch.long, device="cuda")
                    target_tensor = torch.as_tensor(target_ids[start:end], dtype=torch.long, device="cuda")
                    logits = output.logits[batch_index].index_select(0, position_tensor).to(torch.float32)
                    stats = token_surprisal_rank_entropy_torch(logits, target_tensor)
                    all_stats[row_index]["s"].append(stats.surprisal.cpu().numpy())
                    all_stats[row_index]["r"].append(stats.rank.cpu().numpy())
                    all_stats[row_index]["h"].append(stats.entropy.cpu().numpy())
                    token_count += len(target_ids[start:end])
                    del logits, stats, position_tensor, target_tensor
            del output, input_batch, attention
            if len(all_stats) and (token_count and token_count % 500000 < batch_size * 512):
                print(f"[E3] Pythia windows scored; tokens={token_count}", flush=True)

    feature_rows: list[dict[str, float]] = []
    for index, row in enumerate(all_stats):
        def concat(key: str, dtype: Any) -> np.ndarray:
            return np.concatenate(row[key]).astype(dtype, copy=False) if row[key] else np.empty(0, dtype=dtype)

        summarized = summarize_token_statistics(
            concat("s", np.float64), concat("r", np.int64), concat("h", np.float64),
            utf8_bytes=int(input_rows.iloc[index]["utf8_bytes"]),
        )
        feature_rows.append({name: float(summarized[name.removeprefix("pythia1p4b_")]) for name in feature_names})
        if all_stats[index]["s"]:
            completed_rows += 1
        if index and index % 1000 == 0:
            print(f"[E3] Pythia feature rows summarized: {index}/{len(input_rows)}", flush=True)
    for row in feature_rows:
        if tuple(row) != feature_names:
            raise DataContractError("Pythia feature names differ from the registered 30-column contract")
    return feature_rows, {"scored_rows": completed_rows, "scored_tokens": token_count, "batch_size": batch_size, "max_ctx": 512}


def _load_oof(
    relative: str,
    *,
    expected_truth: Any,
    root: Path,
    volume_root: Path = Path("/vol"),
    allow_volume: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    import pyarrow.parquet as pq
    import pandas as pd

    local = root / relative
    volume = volume_root / relative
    path = local if local.is_file() else (volume if allow_volume and volume.is_file() else None)
    if path is None:
        raise DataContractError(f"required Dev-50 OOF is missing from /root and /vol: {relative}")
    metadata = pq.read_metadata(path).metadata or {}
    for key, expected in _scope_metadata().items():
        raw_val = metadata.get(key.encode("ascii"), b"").decode("ascii", errors="strict")
        if raw_val not in {expected, json.dumps(expected)}:
            raise DataContractError(f"{relative} metadata mismatch for {key}")
    frame = pd.read_parquet(path)
    named_prob_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    indexed_prob_columns = [f"prob_{index:02d}" for index in range(len(CANONICAL_LABELS))]
    if {"id", *named_prob_columns}.issubset(frame.columns):
        prob_columns = named_prob_columns
    elif {"id", *indexed_prob_columns}.issubset(frame.columns):
        prob_columns = indexed_prob_columns
    else:
        missing = sorted({"id", *named_prob_columns} - set(frame.columns))
        raise DataContractError(f"{relative} lacks required OOF columns: {missing}")
    if frame["id"].astype(str).duplicated().any() or len(frame) != 900:
        raise DataContractError(f"{relative} must have exactly 900 unique Dev-50 IDs")
    by_id = frame.assign(id=frame["id"].astype(str)).set_index("id", drop=False)
    truth_ids = expected_truth["id"].astype(str).tolist()
    if set(by_id.index) != set(truth_ids):
        raise DataContractError(f"{relative} ID set does not match the 900 Dev-50 IDs")
    aligned = by_id.loc[truth_ids].reset_index(drop=True)
    if "model" in aligned and aligned["model"].astype(str).tolist() != expected_truth["model"].astype(str).tolist():
        raise DataContractError(f"{relative} labels differ after ID alignment")
    if "prompt_id" in aligned and aligned["prompt_id"].astype(str).tolist() != expected_truth["prompt_id"].astype(str).tolist():
        raise DataContractError(f"{relative} prompt IDs differ after ID alignment")
    fold_column = next((name for name in ("r06_dev_fold", "dev_fold", "fold") if name in aligned.columns), None)
    if fold_column is not None and aligned[fold_column].to_numpy(dtype=np.int64).tolist() != expected_truth["r06_dev_fold"].to_numpy(dtype=np.int64).tolist():
        raise DataContractError(f"{relative} outer folds differ after ID alignment")
    raw = aligned[prob_columns].to_numpy(dtype=np.float64)
    if prob_columns == indexed_prob_columns and "pred_model" in aligned.columns:
        derived_pred = [CANONICAL_LABELS[index] for index in raw.argmax(axis=1)]
        if derived_pred != aligned["pred_model"].astype(str).tolist():
            raise DataContractError(f"{relative} prob_00..prob_17 order does not match CANONICAL_LABELS")
    probabilities, clip_stats = normalize_probabilities(raw)
    digest = _sha256_file(path)
    return probabilities, {
        "path": str(path), "relative_path": relative, "file_sha256": digest,
        "rows": len(frame), "source_location": "root" if path == local else "volume",
        "renormalization": clip_stats,
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
    }


def _group_log_probabilities(member_probabilities: Mapping[str, np.ndarray]) -> np.ndarray:
    if not member_probabilities:
        raise DataContractError("a model family must contain at least one OOF")
    arrays = [np.asarray(value, dtype=np.float64) for value in member_probabilities.values()]
    if len({value.shape for value in arrays}) != 1:
        raise DataContractError("group member probabilities must be aligned")
    return np.mean(np.stack([np.log(np.clip(value, EPSILON, 1.0)) for value in arrays], axis=0), axis=0)


def _write_unified_outputs(
    summary: Mapping[str, Any], metric_rows: Sequence[Mapping[str, Any]], bootstrap_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    import pandas as pd

    artifact_root = Path("/vol") / ARTIFACTS_RELATIVE
    artifact_root.mkdir(parents=True, exist_ok=True)
    summary_path = artifact_root / "unified_blend_summary.json"
    metrics_path = artifact_root / "unified_blend_metrics.csv"
    bootstrap_path = artifact_root / "unified_blend_paired_bootstrap.csv"
    _write_json(summary_path, dict(summary))
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(bootstrap_rows).to_csv(bootstrap_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return [summary_path.relative_to("/vol").as_posix(), metrics_path.relative_to("/vol").as_posix(), bootstrap_path.relative_to("/vol").as_posix()]


def _evaluate_unified_groups(root: Path | None = None, volume_root: Path = Path("/vol")) -> dict[str, Any]:
    import pandas as pd

    root = root or _runtime_project_root()
    _validate_dev50_projection(root)
    projection_path = root / CORE_UPLOADS[0]
    projection = pd.read_parquet(projection_path, columns=["id", "prompt_id", "model", "r06_dev_fold"])
    truth = projection.copy()
    truth["id"] = truth["id"].astype(str)
    truth["prompt_id"] = truth["prompt_id"].astype(str)
    truth["model"] = truth["model"].astype(str)
    truth = truth.rename(columns={"r06_dev_fold": "r06_dev_fold"}).reset_index(drop=True)
    _validate_dev_rows(truth)

    probabilities_by_model: dict[str, np.ndarray] = {}
    oof_audit: dict[str, Any] = {}
    for group_name, members in GROUP_MEMBERS.items():
        for model_name, relative, allow_volume in members:
            probabilities, audit = _load_oof(
                relative, expected_truth=truth, root=root, volume_root=volume_root,
                allow_volume=allow_volume,
            )
            probabilities_by_model[model_name] = probabilities
            oof_audit[model_name] = audit

    group_logs: dict[str, np.ndarray] = {}
    for group_name, members in GROUP_MEMBERS.items():
        group_logs[group_name] = _group_log_probabilities({
            model_name: probabilities_by_model[model_name] for model_name, _relative, _fallback in members
        })
    group_names = list(GROUP_MEMBERS)
    weight_specs = predefined_ensemble_weights(group_names)
    ensemble_probabilities: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    ensemble_summary: dict[str, Any] = {}

    baseline_b03 = probabilities_by_model["R06_D2_b03_p1p2_2to1"]
    e1a = probabilities_by_model["E1a_modernbert_large_d2_512"]
    comparator_blend = normalize_probabilities(0.5 * baseline_b03 + 0.5 * e1a)[0]
    comparator_probabilities = {
        "B03_D2": baseline_b03,
        "blend_0p5_E1a_0p5_B03_D2": comparator_blend,
    }
    metric_targets: dict[str, np.ndarray] = dict(comparator_probabilities)

    for name, weights in weight_specs.items():
        probabilities = logpool_group_logps(group_logs, weights)
        ensemble_probabilities[name] = probabilities
        metric_targets[name] = probabilities
        metrics = _evaluate_probs(truth[["id", "model"]], probabilities)
        ensemble_summary[name] = {
            "weights": weights,
            "metrics": metrics,
            "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        }

    for name, probabilities in comparator_probabilities.items():
        metrics = _evaluate_probs(truth[["id", "model"]], probabilities)
        ensemble_summary[name] = {"weights": {}, "metrics": metrics, "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG}

    diagnostic_probabilities, diagnostic_summary = _make_outer_oof_diagnostic(truth, group_logs, group_names)
    ensemble_probabilities["logpool_entropic_slsqp_outer_oof"] = diagnostic_probabilities
    metric_targets["logpool_entropic_slsqp_outer_oof"] = diagnostic_probabilities
    ensemble_summary["logpool_entropic_slsqp_outer_oof"] = {
        "weights": diagnostic_summary["average_learned_group_weights"],
        "metrics": diagnostic_summary["out_of_fold_metrics"],
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
    }

    for name, probabilities in metric_targets.items():
        metrics = ensemble_summary[name]["metrics"]
        metric_rows.append({
            "ensemble": name,
            "balanced_accuracy_18": metrics.get("balanced_accuracy_18"),
            "multi_class_log_loss": metrics.get("multi_class_log_loss"),
            "macro_f1": metrics.get("macro_f1"),
            "n_rows": metrics.get("n_rows"),
            "weights_json": json.dumps(ensemble_summary[name]["weights"], sort_keys=True, allow_nan=False),
            "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        })
    bootstrap_candidates = {
        name: ensemble_probabilities[name] for name in [*weight_specs, "logpool_entropic_slsqp_outer_oof"]
    }
    bootstrap_rows = _paired_prompt_bootstrap(truth, bootstrap_candidates, comparator_probabilities)
    summary = {
        "format": "r06a_e3_unified_7group_logpool_v1",
        "app": APP_NAME,
        **_scope_metadata(),
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        "exploratory_upper_bound_note": "Outer-OOF meta-fitted weights are exploratory and are not zero-leakage nested evidence.",
        "probability_normalization": {"clip_eps": EPSILON, "clip_upper": 1.0, "row_normalized": True},
        "groups": {name: [member[0] for member in members] for name, members in GROUP_MEMBERS.items()},
        "oof_sources": oof_audit,
        "ensembles": ensemble_summary,
        "outer_oof_entropic_diagnostic": diagnostic_summary,
        "paired_prompt_cluster_bootstrap": {
            "n_resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
            "comparators": list(comparator_probabilities), "rows": len(bootstrap_rows),
            "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        },
    }
    outputs = _write_unified_outputs(summary, metric_rows, bootstrap_rows)
    return {
        "status": "COMPLETED",
        "output_paths": outputs,
        "groups": len(group_logs),
        "required_oof_count": len(oof_audit),
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        "wall_seconds": 0.0,
    }


def _record_to_oof_frame(dev: Any, probabilities: np.ndarray):
    import pandas as pd

    probs, _ = normalize_probabilities(probabilities)
    frame = pd.DataFrame({
        "id": dev["id"].astype(str).to_numpy(),
        "prompt_id": dev["prompt_id"].astype(str).to_numpy(),
        "dev_fold": dev["r06_dev_fold"].astype(int).to_numpy(),
        "model": dev["model"].astype(str).to_numpy(),
        "pred_model": np.asarray(CANONICAL_LABELS, dtype=object)[probs.argmax(axis=1)],
    })
    for index, label in enumerate(CANONICAL_LABELS):
        frame[f"prob_{label}"] = probs[:, index]
    return frame


def _class_mass_weights(labels: Sequence[str], is_official: Sequence[bool]) -> np.ndarray:
    y = np.asarray(list(map(str, labels)), dtype=object)
    official = np.asarray(is_official, dtype=bool)
    if y.ndim != 1 or official.shape != y.shape or not len(y):
        raise DataContractError("D2 labels and source mask must be non-empty and aligned")
    weights = np.zeros(len(y), dtype=np.float64)
    for label in CANONICAL_LABELS:
        official_mask = (y == label) & official
        external_mask = (y == label) & ~official
        if not official_mask.any() or not external_mask.any():
            raise DataContractError(f"D2 2:1 class mass requires official and external rows for {label}")
        weights[official_mask] = 2.0 / int(official_mask.sum())
        weights[external_mask] = 1.0 / int(external_mask.sum())
    weights *= len(weights) / weights.sum(dtype=np.float64)
    for label in CANONICAL_LABELS:
        mask = y == label
        official_mass = weights[mask & official].sum(dtype=np.float64)
        external_mass = weights[mask & ~official].sum(dtype=np.float64)
        if not math.isclose(float(official_mass / external_mass), 2.0, abs_tol=1e-12):
            raise DataContractError(f"D2 class-mass ratio is not 2:1 for {label}")
    return weights


def _serialize_lr_model(model: Any, scaler: Any) -> dict[str, Any]:
    return {
        "format": "r06a_e3_lr_json_v1", "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(), "classes": [str(x) for x in model.classes_],
        "coef": model.coef_.astype(float).tolist(), "intercept": model.intercept_.astype(float).tolist(),
    }


def _predict_lr_json(payload: Mapping[str, Any], matrix: np.ndarray, batch_size: int) -> np.ndarray:
    classes = list(payload["classes"])
    mean = np.asarray(payload["mean"], dtype=np.float64)
    scale = np.asarray(payload["scale"], dtype=np.float64)
    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = np.asarray(payload["intercept"], dtype=np.float64)
    output = np.empty((len(matrix), len(CANONICAL_LABELS)), dtype=np.float64)
    for start in range(0, len(matrix), batch_size):
        batch = np.asarray(matrix[start:start + batch_size], dtype=np.float64)
        logits = ((batch - mean) / scale) @ coef.T + intercept
        values = _safe_softmax(logits)
        for class_index, label in enumerate(classes):
            output[start:start + len(batch), CANONICAL_LABELS.index(label)] = values[:, class_index]
    return output


def _serialize_hgb_model(model: Any, scaler: Any) -> dict[str, Any]:
    trees = []
    for iteration in model._predictors:
        iteration_trees = []
        for predictor in iteration:
            nodes = []
            for node in predictor.nodes:
                leaf = bool(node["is_leaf"])
                item = {"leaf": leaf, "value": float(node["value"])}
                if not leaf:
                    if bool(node["is_categorical"]):
                        raise DataContractError("HGB JSON serializer does not accept categorical splits")
                    item.update({
                        "feature": int(node["feature_idx"]), "threshold": float(node["num_threshold"]),
                        "left": int(node["left"]), "right": int(node["right"]),
                        "missing_left": bool(node["missing_go_to_left"]),
                    })
                nodes.append(item)
            iteration_trees.append(nodes)
        trees.append(iteration_trees)
    return {
        "format": "r06a_e3_hgb_json_v1", "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(), "classes": [str(x) for x in model.classes_],
        "baseline": np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1).tolist(),
        "trees": trees,
    }


def _predict_hgb_json(payload: Mapping[str, Any], matrix: np.ndarray, batch_size: int) -> np.ndarray:
    classes = list(payload["classes"])
    mean = np.asarray(payload["mean"], dtype=np.float64)
    scale = np.asarray(payload["scale"], dtype=np.float64)
    baseline = np.asarray(payload["baseline"], dtype=np.float64)
    output = np.empty((len(matrix), len(CANONICAL_LABELS)), dtype=np.float64)
    for start in range(0, len(matrix), batch_size):
        raw = np.tile(baseline, (min(batch_size, len(matrix) - start), 1))
        batch = (np.asarray(matrix[start:start + batch_size], dtype=np.float64) - mean) / scale
        for iteration in payload["trees"]:
            for class_index, nodes in enumerate(iteration):
                for row_index, sample in enumerate(batch):
                    node_index = 0
                    while not nodes[node_index]["leaf"]:
                        node = nodes[node_index]
                        value = sample[node["feature"]]
                        if math.isnan(float(value)):
                            node_index = node["left"] if node["missing_left"] else node["right"]
                        else:
                            node_index = node["left"] if value <= node["threshold"] else node["right"]
                    raw[row_index, class_index] += nodes[node_index]["value"]
        probabilities = _safe_softmax(raw)
        for class_index, label in enumerate(classes):
            output[start:start + len(batch), CANONICAL_LABELS.index(label)] = probabilities[:, class_index]
    return output


def _cold_start_parity(model_name: str, serialized: str, model: Any, scaler: Any, x_valid: np.ndarray) -> dict[str, Any]:
    payload = json.loads(serialized)
    if model_name == "lr":
        predict = lambda batch, size: _predict_lr_json(payload, batch, size)
    else:
        predict = lambda batch, size: _predict_hgb_json(payload, batch, size)
    batch_one = predict(x_valid, 1)
    batch_four = predict(x_valid, 4)
    baseline = model.predict_proba(scaler.transform(x_valid))
    remapped = np.zeros_like(baseline, dtype=np.float64)
    for index, label in enumerate(model.classes_):
        remapped[:, CANONICAL_LABELS.index(str(label))] = baseline[:, index]
    max_abs = float(np.max(np.abs(batch_one - batch_four)))
    baseline_max_abs = float(max(np.max(np.abs(batch_one - remapped)), np.max(np.abs(batch_four - remapped))))
    mismatch = int(np.count_nonzero(batch_one.argmax(axis=1) != batch_four.argmax(axis=1)))
    if max_abs >= 1e-6 or baseline_max_abs >= 1e-6 or mismatch:
        raise DataContractError(f"{model_name} serialized cold-start batch parity failed")
    return {
        "max_abs_batch1_vs_batch4": max_abs,
        "max_abs_serialized_vs_sklearn": baseline_max_abs,
        "label_mismatches": mismatch,
        "serialized_bytes": len(serialized.encode("utf-8")),
        "passed": True,
    }


def _train_tri90_remote(root: Path | None = None, volume_root: Path = Path("/vol")) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from whatsllm.experiments.r06a.m7b_uid_features import single_lm_feature_names
    from whatsllm.metrics import evaluate_predictions

    root = root or _runtime_project_root()
    rows = _read_input_rows(root)
    prefixes = ("smollm2", "qwen3", "pythia1p4b")
    feature_columns = [column for prefix in prefixes for column in single_lm_feature_names(prefix)]
    cache_paths = {
        "smollm2": _resolve_input("runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet", root=root, volume_root=volume_root),
        "qwen3": _resolve_input("runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet", root=root, volume_root=volume_root),
        "m7b_uid": _resolve_input("runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet", root=root, volume_root=volume_root),
        "pythia": _resolve_input(PYTHIA_FEATURES_RELATIVE, root=root, volume_root=volume_root),
    }
    frames = {name: pd.read_parquet(path) for name, path in cache_paths.items()}
    expected_ids = rows["id"].astype(str).tolist()
    expected_bytes = rows["utf8_bytes"].to_numpy(dtype=np.int64)
    for name, frame in frames.items():
        if len(frame) != 4133 or "id" not in frame or "utf8_bytes" not in frame:
            raise DataContractError(f"{name} feature cache must have 4,133 rows with id and utf8_bytes")
        if frame["id"].astype(str).tolist() != expected_ids:
            raise DataContractError(f"{name} feature cache IDs differ from source row order")
        if not np.array_equal(frame["utf8_bytes"].to_numpy(dtype=np.int64), expected_bytes):
            raise DataContractError(f"{name} feature cache utf8_bytes differ from the source text")
    for model_prefix in ("smollm2", "qwen3"):
        names = single_lm_feature_names(model_prefix)
        if not set(names).issubset(frames["m7b_uid"].columns):
            raise DataContractError(f"m7b_uid_features is missing {model_prefix} columns")
        if not np.allclose(
            frames[model_prefix][list(names)].to_numpy(dtype=np.float64),
            frames["m7b_uid"][list(names)].to_numpy(dtype=np.float64),
            rtol=0.0, atol=1e-10,
        ):
            raise DataContractError(f"{model_prefix} cache values differ from m7b_uid_features")
    feature_frame = rows.drop(columns=["text"]).copy()
    for prefix in prefixes:
        source_frame = frames["pythia" if prefix == "pythia1p4b" else prefix]
        names = single_lm_feature_names(prefix)
        if not set(names).issubset(source_frame.columns):
            raise DataContractError(f"{prefix} cache is missing registered feature columns")
        for name in names:
            feature_frame[name] = source_frame[name].to_numpy(dtype=np.float64)
    x_all = feature_frame[feature_columns].to_numpy(dtype=np.float64)
    if x_all.shape != (4133, 90) or not np.isfinite(x_all).all():
        raise DataContractError("M7B_tri_90 must be finite with exact shape 4,133 x 90")

    dev_mask = rows["source"].to_numpy() == "DEV50"
    dev = rows.loc[dev_mask].reset_index(drop=True)
    y_all = rows["model"].astype(str).to_numpy()
    fold_all = rows["r06_dev_fold"].to_numpy(dtype=np.int64)
    official_all = dev_mask
    oof = {"lr": np.full((900, 18), np.nan), "hgb": np.full((900, 18), np.nan)}
    folds_report: list[dict[str, Any]] = []
    parity: dict[str, Any] = {}

    for fold in range(5):
        validation_mask = dev_mask & (fold_all == fold)
        train_mask = ~validation_mask
        x_train = x_all[train_mask]
        y_train = y_all[train_mask]
        x_valid = x_all[validation_mask]
        y_valid = y_all[validation_mask]
        weights = _class_mass_weights(y_train, official_all[train_mask])
        if len(x_train) != 3953 or len(x_valid) != 180:
            raise DataContractError(f"fold {fold} must have 3,953 train and 180 validation rows")
        scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
        x_train_scaled = scaler.fit_transform(x_train)
        lr = LogisticRegression(
            C=0.3, penalty="l2", solver="lbfgs", multi_class="multinomial",
            max_iter=2000, random_state=20261210 + fold,
        )
        lr.fit(x_train_scaled, y_train, sample_weight=weights)
        hgb = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            random_state=20261210 + fold,
        )
        hgb.fit(x_train_scaled, y_train, sample_weight=weights)
        lr_probs = np.zeros((len(x_valid), len(CANONICAL_LABELS)), dtype=np.float64)
        for index, label in enumerate(lr.classes_):
            lr_probs[:, CANONICAL_LABELS.index(str(label))] = lr.predict_proba(scaler.transform(x_valid))[:, index]
        hgb_raw = hgb.predict_proba(scaler.transform(x_valid))
        hgb_probs = np.zeros_like(lr_probs)
        for index, label in enumerate(hgb.classes_):
            hgb_probs[:, CANONICAL_LABELS.index(str(label))] = hgb_raw[:, index]
        valid_positions = np.flatnonzero(validation_mask)
        oof["lr"][valid_positions] = lr_probs
        oof["hgb"][valid_positions] = hgb_probs

        if fold == 0:
            lr_json = json.dumps(_serialize_lr_model(lr, scaler), sort_keys=True, separators=(",", ":"), allow_nan=False)
            hgb_json = json.dumps(_serialize_hgb_model(hgb, scaler), sort_keys=True, separators=(",", ":"), allow_nan=False)
            parity["lr"] = _cold_start_parity("lr", lr_json, lr, scaler, x_valid)
            parity["hgb"] = _cold_start_parity("hgb", hgb_json, hgb, scaler, x_valid)
        folds_report.append({
            "fold": fold, "train_rows": len(x_train), "validation_rows": len(x_valid),
            "d2_weight_sum": float(weights.sum()), "d2_weight_mean": float(weights.mean()),
            "lr_iterations": int(np.max(lr.n_iter_)), "hgb_iterations": int(hgb.n_iter_),
        })
        print(f"[E3] M7B_tri_90 fold {fold} complete", flush=True)

    if any(not np.isfinite(matrix).all() for matrix in oof.values()):
        raise DataContractError("M7B_tri_90 OOF predictions are incomplete or non-finite")
    truth = dev[["id", "prompt_id", "model", "r06_dev_fold"]].rename(columns={"r06_dev_fold": "dev_fold"})
    oof_outputs = {}
    metrics_by_model = {}
    for key, experiment in (("lr", "M7B_tri_90_lr"), ("hgb", "M7B_tri_90_hgb")):
        frame = _record_to_oof_frame(dev, oof[key])
        frame["experiment_id"] = experiment
        output_path = volume_root / TRI90_RUN_RELATIVE / f"oof_{key}.parquet"
        _write_parquet_with_metadata(frame, output_path, {
            **_scope_metadata(), "experiment_id": experiment,
            "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
            "feature_count": "90", "folds": "5", "d2_class_mass": "2:1",
        })
        oof_outputs[key] = output_path
        # Keep metric probabilities in canonical order with the required bare names.
        probabilities = pd.DataFrame(oof[key], columns=list(CANONICAL_LABELS))
        probabilities.insert(0, "id", dev["id"].astype(str).to_numpy())
        pred = pd.DataFrame({"id": dev["id"].astype(str), "model": np.asarray(CANONICAL_LABELS, dtype=object)[oof[key].argmax(axis=1)]})
        metrics_by_model[experiment] = evaluate_predictions(truth[["id", "model"]], pred, probabilities)

    features_path = volume_root / TRI90_RUN_RELATIVE / "m7b_tri90_features.parquet"
    _write_parquet_with_metadata(feature_frame, features_path, {
        **_scope_metadata(), "feature_format": "M7B_tri_90",
        "feature_count": "90", "row_count": "4133",
        "exploratory_diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
    })
    report = {
        "format": "r06a_e3_m7b_tri90_report_v1",
        **_scope_metadata(),
        "diagnostic_tag": EXPLORATORY_DIAGNOSTIC_TAG,
        "feature_count": 90, "feature_names": feature_columns,
        "rows": 4133, "dev50_rows": 900, "train_rows_per_fold": 3953,
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "models": metrics_by_model,
        "folds": folds_report,
        "fold0_cold_start_batch_parity": parity,
        "model_serialization": "in-memory JSON numeric state only; no pickle/joblib model artifact",
        "outputs": [
            f"{TRI90_RUN_RELATIVE}/m7b_tri90_features.parquet",
            f"{TRI90_RUN_RELATIVE}/oof_lr.parquet",
            f"{TRI90_RUN_RELATIVE}/oof_hgb.parquet",
        ],
    }
    report_path = volume_root / TRI90_RUN_RELATIVE / "m7b_tri90_report.json"
    _write_json(report_path, report)
    return {
        "status": "COMPLETED", "rows": 4133, "feature_count": 90,
        "folds": folds_report, "cold_start_parity": parity,
        "metrics": metrics_by_model, "wall_seconds": 0.0,
    }


def _extract_pythia_remote(root: Path | None = None, volume_root: Path = Path("/vol")) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.experiments.r06a.m7b_uid_features import single_lm_feature_names

    started = time.perf_counter()
    root = root or _runtime_project_root()
    rows, expected_ids, expected_bytes = _make_input_rows_for_cache(root)
    feature_names = single_lm_feature_names("pythia1p4b")
    output_path = volume_root / PYTHIA_FEATURES_RELATIVE
    cached = _feature_cache_valid(output_path, rows, feature_names)
    if cached is not None:
        print(f"[E3] Reusing verified Pythia feature cache: {len(cached)} rows", flush=True)
        return {
            "status": "VERIFIED_CACHE_REUSED", "rows": len(cached),
            "file_sha256": _sha256_file(output_path), "wall_seconds": time.perf_counter() - started,
        }
    feature_rows, extraction = _extract_pythia_features(rows, PYTHIA_MODEL_PATH, batch_size=8)
    frame = rows.drop(columns=["text"]).copy()
    for name in feature_names:
        frame[name] = [row[name] for row in feature_rows]
    if len(frame) != 4133 or frame["id"].astype(str).tolist() != expected_ids:
        raise DataContractError("new Pythia feature cache failed ID/row verification")
    if not np.array_equal(frame["utf8_bytes"].to_numpy(dtype=np.int64), expected_bytes):
        raise DataContractError("new Pythia feature cache failed utf8_bytes verification")
    id_sha = _hash_ids(expected_ids)
    feature_sha = _hash_feature_values(frame, feature_names)
    metadata = {
        **_scope_metadata(), "m7b_cache_format": "r06a_e3_pythia1p4b_features_v1",
        "model_repo_id": PYTHIA_REPO_ID, "feature_prefix": "pythia1p4b",
        "row_count": "4133", "id_sha256": id_sha, "feature_values_sha256": feature_sha,
        "feature_names": json.dumps(list(feature_names), separators=(",", ":")),
    }
    _write_parquet_with_metadata(frame, output_path, metadata)
    _write_file_sidecar(output_path, rows=4133, id_sha256=id_sha, values_sha256=feature_sha)
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    # Read back the just-written file and authenticate its row, ID, values, and file hash.
    verified = _feature_cache_valid(output_path, rows, feature_names)
    if verified is None or len(verified) != 4133:
        raise DataContractError("persisted Pythia feature cache did not pass SHA/ID/row verification")
    return {
        "status": "EXTRACTED_AND_VERIFIED", "rows": 4133,
        "file_sha256": _sha256_file(output_path), "id_sha256": id_sha,
        "feature_values_sha256": feature_sha, "extraction": extraction,
        "wall_seconds": time.perf_counter() - started,
    }


def _cache_pythia_remote() -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    started = time.perf_counter()
    model_dir = PYTHIA_MODEL_PATH
    manifest_path = PYTHIA_DOWNLOAD_MANIFEST_PATH
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    verified = _verified_pythia_manifest(manifest_path, model_dir)
    if verified is not None:
        return {
            "status": "VERIFIED_CACHE_REUSED", "repo_id": PYTHIA_REPO_ID,
            "resolved_commit_sha": verified["resolved_commit_sha"], "wall_seconds": time.perf_counter() - started,
        }
    info = HfApi().model_info(PYTHIA_REPO_ID, revision="main")
    revision = str(info.sha)
    snapshot_download(
        repo_id=PYTHIA_REPO_ID,
        revision=revision,
        local_dir=str(model_dir),
        cache_dir="/vol/huggingface/hub",
        local_files_only=False,
        allow_patterns=(
            "*.safetensors", "config.json", "generation_config.json", "tokenizer*",
            "special_tokens_map.json", "vocab.json", "merges.txt", "*.model",
        ),
    )
    entries = _model_file_entries(model_dir)
    if not entries or not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in entries):
        raise DataContractError("Pythia cache did not contain safetensors weights")
    manifest = {
        "format": "r06a_e3_model_download_manifest_v1",
        **_scope_metadata(),
        "models": {"pythia1p4b": {
            "repo_id": PYTHIA_REPO_ID, "local_path": str(model_dir),
            "resolved_commit_sha": revision, "files": entries,
        }},
    }
    _write_json(manifest_path, manifest)
    if _verified_pythia_manifest(manifest_path, model_dir) is None:
        raise DataContractError("isolated E3 Pythia download manifest failed verification")
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    return {
        "status": "DOWNLOADED_AND_VERIFIED", "repo_id": PYTHIA_REPO_ID,
        "resolved_commit_sha": revision, "file_count": len(entries),
        "wall_seconds": time.perf_counter() - started,
    }


def _evaluate_unified_remote() -> dict[str, Any]:
    started = time.perf_counter()
    result = _evaluate_unified_groups()
    result["wall_seconds"] = time.perf_counter() - started
    paths = result["output_paths"]
    result["files"] = _model_file_bundle(paths)
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    return result


def _train_remote() -> dict[str, Any]:
    started = time.perf_counter()
    result = _train_tri90_remote()
    result["wall_seconds"] = time.perf_counter() - started
    result["files"] = _model_file_bundle([
        f"{TRI90_RUN_RELATIVE}/oof_lr.parquet",
        f"{TRI90_RUN_RELATIVE}/oof_hgb.parquet",
        f"{TRI90_RUN_RELATIVE}/m7b_tri90_report.json",
    ])
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    return result


def _extract_remote() -> dict[str, Any]:
    result = _extract_pythia_remote()
    # The extractor commits the cache after a write; commit reused state too.
    volume = globals().get("MODEL_VOLUME")
    if volume is not None:
        volume.commit()
    return result


try:  # Modal is optional for offline unit tests and manifest generation.
    import modal  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - depends on host SDK installation
    modal = None  # type: ignore[assignment]
    app = None
    MODEL_VOLUME = None
else:  # pragma: no cover - decorators are exercised by the host orchestrator
    app = modal.App(APP_NAME)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    _BASE_PACKAGES = (
        "numpy==2.2.2", "pandas==2.2.3", "pyarrow==19.0.1",
        "scipy==1.15.1", "scikit-learn==1.6.1", "huggingface_hub==0.30.2",
    )
    _CPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(*_BASE_PACKAGES)
    _GPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
        *_BASE_PACKAGES, "torch==2.6.0", "transformers==4.51.3",
        "accelerate==1.6.0", "safetensors==0.5.3",
    )

    def _attach_e3_uploads(image):
        paths = validate_e3_upload_whitelist(build_upload_path_list())
        for path in paths:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            if relative.startswith(f"{CODE_UPLOAD_DIRECTORY}/"):
                continue
            image = image.add_local_file(str(path), f"/root/{relative}", copy=False)
        return image.add_local_dir(
            str(PROJECT_ROOT / CODE_UPLOAD_DIRECTORY), "/root/src/whatsllm",
            copy=False, ignore=UPLOAD_IGNORE,
        )

    if getattr(modal, "is_local", lambda: True)():
        _CPU_IMAGE = _attach_e3_uploads(_CPU_IMAGE)
        _GPU_IMAGE = _attach_e3_uploads(_GPU_IMAGE)

    @app.function(
        image=_CPU_IMAGE, volumes={"/vol": MODEL_VOLUME},
        cpu=2.0, memory=8192, timeout=900,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def cache_pythia_1p4b() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _cache_pythia_remote()

    @app.function(
        image=_GPU_IMAGE, volumes={"/vol": MODEL_VOLUME},
        gpu="A10", cpu=4.0, memory=16384, timeout=1800,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def extract_pythia1p4b_uid_a10() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _extract_remote()

    @app.function(
        image=_CPU_IMAGE, volumes={"/vol": MODEL_VOLUME},
        cpu=4.0, memory=16384, timeout=1800,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def train_m7b_tri90_cpu() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _train_remote()

    @app.function(
        image=_CPU_IMAGE, volumes={"/vol": MODEL_VOLUME},
        cpu=4.0, memory=16384, timeout=1800,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def evaluate_unified_7group_cpu() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _evaluate_unified_remote()

    @app.local_entrypoint()
    def modal_entrypoint() -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        stage_results: dict[str, dict[str, Any]] = {}
        status = "FAILED"
        try:
            stage_results["cache"] = cache_pythia_1p4b.remote()
            stage_results["extract"] = extract_pythia1p4b_uid_a10.remote()
            stage_results["train"] = train_m7b_tri90_cpu.remote()
            local_tri = _write_local_file_bundle(stage_results["train"].pop("files"))
            stage_results["train"]["local_files_written"] = local_tri
            stage_results["evaluate"] = evaluate_unified_7group_cpu.remote()
            local_unified = _write_local_file_bundle(stage_results["evaluate"].pop("files"))
            stage_results["evaluate"]["local_files_written"] = local_unified
            status = "COMPLETED_PASS"
            return stage_results
        finally:
            _record_cost_ledger_job(
                started_at=started_at, ended_at=datetime.now(timezone.utc),
                stage_results=stage_results, status=status,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("only --dry-run-manifest is available as a local command; the host orchestrator owns modal run")
    print(json.dumps(dry_run_manifest(), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
