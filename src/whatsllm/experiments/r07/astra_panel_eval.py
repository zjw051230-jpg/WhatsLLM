"""Deterministic, read-only Astra-1 R07 OOF panel evaluator.

This module consumes frozen 900-row OOF probability tables and bounded CT
residuals. It never fits a model. Every alignment is performed by passage ID.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    FAMILY_MAP,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    evaluate_oof_probabilities,
    load_baseline_7group_oof,
    logpool_probs,
    normalize_probs,
    paired_prompt_cluster_bootstrap,
    scope_metadata,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


DEFAULT_C2_OOF = pathlib.Path("runs/NTL-R07/C/C2_patch_multiprototype_shrinkage/oof.parquet")
MANIFEST_FILENAME = "artifact_manifest.json"
TRANSITION_STATES = ("correct", "within_family_error", "cross_family_error")
AUDIT_COLUMNS = (
    "glm->claude",
    "claude->glm",
    "kimi->openai",
    "kimi->claude",
    "gemini_38_37",
    "gpt_sol_terra_luna",
    "claude_48_46",
)
NON_ASTRA_TRACKS = {
    "A2_ctrl_flat_ce_frozen": "W1",
    "A2_ctrl_random_neg_supcon": "W1",
    "B1_sibling_fused_deconfounded_a035": "W1",
    "A2_gpu_modernbert_large_matched_pccfe": "W2",
}


@dataclass(frozen=True)
class InputSpec:
    name: str
    path: pathlib.Path
    expected_sha256: str | None = None


def _as_rooted_path(value: str | pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _parse_named_path(value: str, *, kind: str, root: pathlib.Path) -> InputSpec:
    if "=" not in value:
        raise ValueError(f"{kind} must use name=path syntax: {value!r}")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not name or not raw_path:
        raise ValueError(f"{kind} must use non-empty name=path values")
    return InputSpec(name=name, path=_as_rooted_path(raw_path, root))


def _config_specs(value: Any, *, kind: str, root: pathlib.Path) -> list[InputSpec]:
    if value is None:
        return []
    items: list[tuple[str, Any]]
    if isinstance(value, Mapping):
        items = [(str(name), info) for name, info in value.items()]
    elif isinstance(value, list):
        items = []
        for item in value:
            if not isinstance(item, Mapping) or "name" not in item or "path" not in item:
                raise ValueError(f"{kind} list items must have name and path fields")
            items.append((str(item["name"]), item))
    else:
        raise ValueError(f"{kind} in manifest config must be an object or list")

    result: list[InputSpec] = []
    for name, info in items:
        if isinstance(info, Mapping):
            raw_path = info.get("path")
            expected_sha = info.get("sha256") or info.get("file_sha256")
        else:
            raw_path = info
            expected_sha = None
        if not raw_path:
            raise ValueError(f"{kind} entry {name!r} has no path")
        result.append(
            InputSpec(
                name=name,
                path=_as_rooted_path(str(raw_path), root),
                expected_sha256=str(expected_sha) if expected_sha else None,
            )
        )
    return result


def load_input_config(
    *,
    root: pathlib.Path,
    manifest_config: pathlib.Path | None = None,
    oof_flags: Sequence[str] = (),
    residual_flags: Sequence[str] = (),
) -> tuple[list[InputSpec], list[InputSpec], dict[str, str], str | None]:
    """Merge the optional JSON configuration and explicit ``name=path`` flags."""
    oofs: list[InputSpec] = []
    residuals: list[InputSpec] = []
    components: dict[str, str] = {}
    config_sha: str | None = None
    if manifest_config is not None:
        config_path = _as_rooted_path(manifest_config, root)
        if not config_path.is_file():
            raise ValueError(f"Manifest config does not exist: {config_path}")
        config_sha = sha256_file(config_path)
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read manifest config {config_path}: {exc}") from exc
        if not isinstance(config, Mapping):
            raise ValueError("Manifest config must be a JSON object")
        oofs.extend(_config_specs(config.get("oofs", config.get("candidates")), kind="oofs", root=root))
        residuals.extend(_config_specs(config.get("residuals"), kind="residuals", root=root))
        raw_components = config.get("components", {})
        if raw_components:
            if not isinstance(raw_components, Mapping):
                raise ValueError("Manifest config components must be an object")
            components = {str(key).upper(): str(value) for key, value in raw_components.items()}
    oofs.extend(_parse_named_path(flag, kind="--oof", root=root) for flag in oof_flags)
    residuals.extend(_parse_named_path(flag, kind="--residual", root=root) for flag in residual_flags)
    _ensure_unique_names(oofs, kind="OOF")
    _ensure_unique_names(residuals, kind="residual")
    return oofs, residuals, components, config_sha


def _ensure_unique_names(specs: Sequence[InputSpec], *, kind: str) -> None:
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"Duplicate {kind} name(s): {duplicates}")


def _fold_column(frame: pd.DataFrame, source: str) -> str:
    for column in ("r06_dev_fold", "fold", "dev_fold"):
        if column in frame.columns:
            return column
    raise ValueError(f"{source} has no R06 fold column")


def _fold_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in ("r06_dev_fold", "fold", "dev_fold") if column in frame.columns]


def _manifest_records(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    files = manifest.get("files")
    if isinstance(files, list):
        return [record for record in files if isinstance(record, Mapping)]
    if isinstance(files, Mapping):
        records = []
        for filename, item in files.items():
            if isinstance(item, Mapping):
                records.append({"path": filename, **item})
            elif isinstance(item, str):
                records.append({"path": filename, "sha256": item})
        return records
    return []


def verify_adjacent_manifest(path: pathlib.Path, *, required: bool = False) -> str | None:
    """Verify an adjacent artifact manifest and return the artifact SHA-256."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise ValueError(f"Missing OOF/residual file: {path}")
    manifest_path = path.parent / MANIFEST_FILENAME
    actual_sha = sha256_file(path)
    if not manifest_path.is_file():
        if required:
            raise ValueError(f"Required {MANIFEST_FILENAME} is missing beside {path}")
        return actual_sha
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid artifact manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Artifact manifest must be a JSON object: {manifest_path}")
    expected_split = manifest.get("r06_split_sha256")
    if expected_split is not None and str(expected_split) != scope_metadata()["r06_split_sha256"]:
        raise ValueError(f"Artifact manifest R06 split SHA mismatch for {path}")
    matching = [
        record
        for record in _manifest_records(manifest)
        if record.get("path") is not None and pathlib.Path(str(record["path"])).name == path.name
    ]
    if not matching:
        # Also accept the concise one-file form used by some frozen artifacts.
        direct_digest = manifest.get("sha256") or manifest.get("file_sha256")
        if direct_digest is not None and (manifest.get("artifact") in (None, path.name)):
            matching = [{"sha256": direct_digest}]
    if not matching:
        raise ValueError(f"{MANIFEST_FILENAME} does not list {path.name}")
    digests = {str(record.get("sha256") or record.get("file_sha256") or "").lower() for record in matching}
    if "" in digests or len(digests) != 1:
        raise ValueError(f"Conflicting or missing SHA-256 entries for {path.name}")
    expected_sha = next(iter(digests))
    if expected_sha != actual_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: {actual_sha} != {expected_sha}")
    for record in matching:
        if record.get("size_bytes") is not None and int(record["size_bytes"]) != path.stat().st_size:
            raise ValueError(f"Artifact size mismatch for {path}")
    return actual_sha


def _canonical_probability_columns(frame: pd.DataFrame, *, source: str) -> list[str]:
    expected = [f"prob_{label}" for label in LABELS]
    found = [str(column) for column in frame.columns if str(column).startswith("prob_")]
    if len(found) != NUM_CLASSES or set(found) != set(expected):
        raise ValueError(f"{source} probability columns are not the canonical prob_<label> schema")
    return expected


def align_oof_frame(dev: pd.DataFrame, oof: pd.DataFrame, *, source: str = "OOF") -> pd.DataFrame:
    """Validate an OOF frame and return it in Dev order via a one-to-one ID join."""
    if len(dev) != 900:
        raise ValueError(f"Dev must have exactly 900 rows, got {len(dev)}")
    if len(oof) != 900:
        raise ValueError(f"{source} must have exactly 900 rows, got {len(oof)}")
    if oof.columns.duplicated().any():
        raise ValueError(f"{source} contains duplicate column names")
    if "id" not in dev.columns or "id" not in oof.columns:
        raise ValueError(f"{source} and Dev must both contain id")
    if "model" not in dev.columns or "model" not in oof.columns:
        raise ValueError(f"{source} and Dev must both contain model labels")
    dev_fold_col = _fold_column(dev, "Dev")
    oof_fold_col = _fold_column(oof, source)
    _canonical_probability_columns(oof, source=source)

    dev_ids = dev["id"]
    oof_ids = oof["id"]
    if dev_ids.isna().any() or oof_ids.isna().any():
        raise ValueError(f"{source} contains null IDs")
    dev_ids = dev_ids.astype(str)
    oof_ids = oof_ids.astype(str)
    if dev_ids.duplicated().any():
        raise ValueError("Dev contains duplicate IDs")
    if oof_ids.duplicated().any():
        raise ValueError(f"{source} contains duplicate IDs")
    missing = set(dev_ids) - set(oof_ids)
    extra = set(oof_ids) - set(dev_ids)
    if missing or extra:
        raise ValueError(f"{source} ID mismatch: missing={len(missing)}, extra={len(extra)}")

    dev_fold_values = pd.to_numeric(dev[dev_fold_col], errors="raise").to_numpy()
    for column in _fold_columns(dev):
        values = pd.to_numeric(dev[column], errors="raise").to_numpy()
        if not np.array_equal(values, dev_fold_values):
            raise ValueError("Dev fold columns disagree")

    right = oof.copy()
    right["id"] = oof_ids.to_numpy()
    right["_oof_model"] = right["model"].astype(str)
    for index, column in enumerate(_fold_columns(oof)):
        right[f"_oof_fold_{index}"] = pd.to_numeric(right[column], errors="raise").to_numpy()
    indexed = right.set_index("id", drop=False)
    aligned = indexed.loc[dev_ids.to_list()].reset_index(drop=True)
    if not np.array_equal(aligned["_oof_model"].to_numpy(), dev["model"].astype(str).to_numpy()):
        raise ValueError(f"{source} label mismatch against Dev")
    for index, column in enumerate(_fold_columns(oof)):
        if not np.array_equal(aligned[f"_oof_fold_{index}"].to_numpy(), dev_fold_values):
            raise ValueError(f"{source} fold mismatch against Dev in {column}")
    if "prompt_id" in dev.columns and "prompt_id" in aligned.columns:
        if not np.array_equal(aligned["prompt_id"].astype(str).to_numpy(), dev["prompt_id"].astype(str).to_numpy()):
            raise ValueError(f"{source} prompt_id mismatch against Dev")
    raw = aligned[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError(f"{source} contains NaN or Inf probabilities")
    if (raw < 0.0).any() or (raw.sum(axis=1) <= 0.0).any():
        raise ValueError(f"{source} contains invalid probability values")
    return aligned.drop(columns=["_oof_model", *[f"_oof_fold_{index}" for index in range(len(_fold_columns(oof)))]])


def probability_matrix(aligned: pd.DataFrame, *, source: str = "OOF") -> np.ndarray:
    columns = _canonical_probability_columns(aligned, source=source)
    raw = aligned[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or (raw < 0.0).any() or (raw.sum(axis=1) <= 0.0).any():
        raise ValueError(f"{source} contains invalid probability values")
    return normalize_probs(raw)


def load_oof_predictions(
    path: pathlib.Path,
    dev: pd.DataFrame,
    *,
    source: str | None = None,
    expected_sha256: str | None = None,
    require_manifest: bool = False,
) -> tuple[np.ndarray, str]:
    """Load one frozen OOF parquet, verify available hashes, and align strictly by ID."""
    path = pathlib.Path(path)
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"OOF input must be a Parquet file: {path}")
    digest = verify_adjacent_manifest(path, required=require_manifest)
    if expected_sha256 is not None and digest.lower() != str(expected_sha256).lower():
        raise ValueError(f"Configured SHA-256 mismatch for {path}")
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise ValueError(f"Could not read OOF Parquet {path}: {exc}") from exc
    aligned = align_oof_frame(dev, frame, source=source or path.stem)
    return probability_matrix(aligned, source=source or path.stem), digest


def _residual_columns(frame: pd.DataFrame) -> list[str] | None:
    patterns = (
        tuple(f"residual_{label}" for label in LABELS),
        tuple(f"resid_{label}" for label in LABELS),
        tuple(f"r_{label}" for label in LABELS),
        tuple(f"R_{label}" for label in LABELS),
        tuple(LABELS),
    )
    for columns in patterns:
        if set(columns).issubset(frame.columns):
            return list(columns)
    residual_prefixes = ("residual_", "resid_", "r_")
    found = [str(column) for column in frame.columns if str(column).startswith(residual_prefixes)]
    if len(found) == NUM_CLASSES:
        for prefix in residual_prefixes:
            columns = [f"{prefix}{label}" for label in LABELS]
            if set(columns) == set(found):
                return columns
    return None


def _validate_residual_matrix(values: np.ndarray, *, source: str) -> np.ndarray:
    residual = np.asarray(values, dtype=np.float64)
    if residual.shape != (900, NUM_CLASSES):
        raise ValueError(f"{source} residual must have shape (900, {NUM_CLASSES}), got {residual.shape}")
    if not np.isfinite(residual).all():
        raise ValueError(f"{source} residual contains NaN or Inf")
    if (np.abs(residual) > 1.0 + 1e-12).any():
        raise ValueError(f"{source} residual is outside the registered [-1, 1] bound")
    return residual


def load_residual(
    path: pathlib.Path,
    dev: pd.DataFrame,
    *,
    source: str = "R_CT",
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load an ID-aligned bounded class-logit residual from numeric NPZ or Parquet."""
    path = pathlib.Path(path)
    digest = verify_adjacent_manifest(path, required=False)
    if expected_sha256 is not None and digest.lower() != str(expected_sha256).lower():
        raise ValueError(f"Configured SHA-256 mismatch for {path}")
    if path.suffix.lower() == ".parquet":
        try:
            frame = pd.read_parquet(path)
        except Exception as exc:
            raise ValueError(f"Could not read residual Parquet {path}: {exc}") from exc
        if len(frame) != 900 or "id" not in frame or "model" not in frame:
            raise ValueError(f"{source} residual Parquet must have 900 rows, id, and model")
        columns = _residual_columns(frame)
        if columns is None:
            raise ValueError(f"{source} residual columns do not match the canonical 18-class schema")
        # Adapt to the strict OOF alignment contract without treating residuals as probabilities.
        id_oof = frame.copy()
        id_oof["prob_placeholder"] = 1.0
        aligned = _align_identity_frame(dev, id_oof, source=source)
        original = frame.set_index(frame["id"].astype(str), drop=False).loc[dev["id"].astype(str).to_list()]
        matrix = original[columns].to_numpy(dtype=np.float64)
        return _validate_residual_matrix(matrix, source=source), digest
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Residual input must be .npz or .parquet: {path}")
    try:
        with np.load(path, allow_pickle=False) as saved:
            keys = set(saved.files)
            id_key = "id" if "id" in keys else "ids" if "ids" in keys else None
            fold_key = next((key for key in ("r06_dev_fold", "fold", "dev_fold") if key in keys), None)
            if id_key is None or fold_key is None or "model" not in keys:
                raise ValueError(f"{source} residual NPZ must contain id, model, and fold arrays")
            ids = np.asarray(saved[id_key])
            labels = np.asarray(saved["model"])
            folds = np.asarray(saved[fold_key])
            if ids.dtype.hasobject or labels.dtype.hasobject or folds.dtype.hasobject:
                raise ValueError(f"{source} residual NPZ contains forbidden object arrays")
            if ids.shape != (900,) or labels.shape != (900,) or folds.shape != (900,):
                raise ValueError(f"{source} residual identity arrays must each have 900 entries")
            dev_ids = dev["id"].astype(str)
            frame = pd.DataFrame({"id": ids.astype(str), "model": labels.astype(str), "r06_dev_fold": folds})
            if frame["id"].duplicated().any():
                raise ValueError(f"{source} residual contains duplicate IDs")
            missing, extra = set(dev_ids) - set(frame["id"]), set(frame["id"]) - set(dev_ids)
            if missing or extra:
                raise ValueError(f"{source} residual ID mismatch: missing={len(missing)}, extra={len(extra)}")
            indexed = frame.set_index("id", drop=False).loc[dev_ids.to_list()]
            dev_fold = pd.to_numeric(dev[_fold_column(dev, "Dev")], errors="raise").to_numpy()
            if not np.array_equal(indexed["model"].to_numpy(), dev["model"].astype(str).to_numpy()):
                raise ValueError(f"{source} residual label mismatch against Dev")
            if not np.array_equal(pd.to_numeric(indexed["r06_dev_fold"], errors="raise").to_numpy(), dev_fold):
                raise ValueError(f"{source} residual fold mismatch against Dev")

            matrix_key = next((key for key in ("R_CT", "residual", "residuals", "values") if key in keys), None)
            if matrix_key is not None:
                matrix = np.asarray(saved[matrix_key])
                class_order_key = next((key for key in ("class_order", "classes", "labels_order") if key in keys), None)
                if class_order_key is None:
                    raise ValueError(f"{source} residual NPZ matrix requires class_order metadata")
                class_order = np.asarray(saved[class_order_key])
                if class_order.dtype.hasobject or class_order.shape != (NUM_CLASSES,) or tuple(class_order.astype(str)) != LABELS:
                    raise ValueError(f"{source} residual NPZ class_order is not canonical")
                if matrix.shape != (900, NUM_CLASSES):
                    raise ValueError(f"{source} residual NPZ matrix has wrong shape: {matrix.shape}")
                stored_index = frame.set_index("id", drop=False)
                matrix = np.asarray(saved[matrix_key])[stored_index.index.get_indexer(dev_ids.to_list())]
            else:
                matrix = np.column_stack([saved[f"residual_{label}"] for label in LABELS])
                matrix = matrix[frame.set_index("id").index.get_indexer(dev_ids.to_list())]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read residual NPZ {path}: {exc}") from exc
    return _validate_residual_matrix(matrix, source=source), digest


def _align_identity_frame(dev: pd.DataFrame, frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """ID/fold/label checks for residual Parquet tables."""
    if frame["id"].isna().any() or frame["id"].astype(str).duplicated().any():
        raise ValueError(f"{source} residual contains null or duplicate IDs")
    if dev["id"].astype(str).duplicated().any():
        raise ValueError("Dev contains duplicate IDs")
    if set(frame["id"].astype(str)) != set(dev["id"].astype(str)):
        raise ValueError(f"{source} residual ID mismatch")
    fold_col = _fold_column(frame, source)
    indexed = frame.assign(id=frame["id"].astype(str)).set_index("id", drop=False)
    aligned = indexed.loc[dev["id"].astype(str).to_list()]
    if not np.array_equal(aligned["model"].astype(str).to_numpy(), dev["model"].astype(str).to_numpy()):
        raise ValueError(f"{source} residual label mismatch against Dev")
    dev_fold_col = _fold_column(dev, "Dev")
    dev_fold = pd.to_numeric(dev[dev_fold_col], errors="raise").to_numpy()
    for column in _fold_columns(dev):
        if not np.array_equal(pd.to_numeric(dev[column], errors="raise").to_numpy(), dev_fold):
            raise ValueError("Dev fold columns disagree")
    for column in _fold_columns(frame):
        if not np.array_equal(pd.to_numeric(aligned[column], errors="raise").to_numpy(), dev_fold):
            raise ValueError(f"{source} residual fold mismatch against Dev in {column}")
    return aligned.reset_index(drop=True)


def _softmax_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != NUM_CLASSES or not np.isfinite(values).all():
        raise ValueError(f"Expected finite (N, {NUM_CLASSES}) logits")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _component_name(name: str, key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    tokens = set(normalized.split("_"))
    if key == "NP":
        return normalized in {"np", "q_np", "np_primary", "neural_patch", "q_neural_patch"} or "neural_patch" in normalized or "np" in tokens
    if key == "SR":
        return normalized in {"sr", "q_sr", "sr_primary"} or "sr" in tokens
    if key == "R_CT":
        return normalized in {"ct", "r_ct", "ct_residual", "residual_ct", "punctuation_residual"} or "r_ct" in normalized
    return False


def _resolve_components(
    oofs: Mapping[str, np.ndarray],
    residuals: Mapping[str, np.ndarray],
    configured: Mapping[str, str] | None = None,
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for raw_key, raw_name in (configured or {}).items():
        key = str(raw_key).upper()
        if key in {"NP", "SR"}:
            if raw_name not in oofs:
                raise ValueError(f"Configured {key} component is not a supplied OOF: {raw_name}")
        elif key == "R_CT":
            if raw_name not in residuals:
                raise ValueError(f"Configured R_CT component is not a supplied residual: {raw_name}")
        else:
            continue
        resolved[key] = str(raw_name)
    for key in ("NP", "SR"):
        if key not in resolved:
            matches = [name for name in oofs if _component_name(name, key)]
            if len(matches) > 1:
                raise ValueError(f"Multiple supplied OOFs match the {key} component: {matches}; configure one explicitly")
            if matches:
                resolved[key] = matches[0]
    if "R_CT" not in resolved:
        matches = [name for name in residuals if _component_name(name, "R_CT")]
        if len(matches) > 1:
            raise ValueError(f"Multiple residuals match R_CT: {matches}; configure one explicitly")
        if matches:
            resolved["R_CT"] = matches[0]
        elif len(residuals) == 1:
            resolved["R_CT"] = next(iter(residuals))
    return resolved


def _add_unique(predictors: dict[str, np.ndarray], name: str, probs: np.ndarray) -> None:
    if name in predictors:
        raise ValueError(f"Predictor name collision: {name}")
    predictors[name] = normalize_probs(probs)


def build_registered_predictors(
    p7: np.ndarray,
    pb8: np.ndarray,
    oofs: Mapping[str, np.ndarray],
    residuals: Mapping[str, np.ndarray] | None = None,
    *,
    components: Mapping[str, str] | None = None,
    p_c2: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Build every supplied standalone, fixed blend, and frozen Astra-1 portfolio."""
    p7 = normalize_probs(p7)
    pb8 = normalize_probs(pb8)
    if p7.shape[0] != 900 or pb8.shape[0] != 900:
        raise ValueError("7g and B8 incumbents must each contain 900 rows")
    residuals = residuals or {}
    predictors: dict[str, np.ndarray] = {"7g": p7, "B8": pb8}
    tracks: dict[str, str] = {"7g": "baseline", "B8": "baseline"}
    component_map = _resolve_components(oofs, residuals, components)

    for name, probs in oofs.items():
        matrix = normalize_probs(probs)
        if matrix.shape != (900, NUM_CLASSES):
            raise ValueError(f"OOF {name} must have shape (900, {NUM_CLASSES})")
        _add_unique(predictors, name, matrix)
        tracks[name] = NON_ASTRA_TRACKS.get(name, "Astra-1 component" if name in component_map.values() else "supplied candidate/control")
        _add_unique(predictors, f"7g_plus_{name}", logpool_probs([p7] * 7 + [matrix]))
        _add_unique(predictors, f"B8_plus_{name}", logpool_probs([pb8] * 8 + [matrix]))
        blend_track = NON_ASTRA_TRACKS.get(name)
        tracks[f"7g_plus_{name}"] = f"{blend_track} track fixed blend" if blend_track else "fixed 7g blend"
        tracks[f"B8_plus_{name}"] = f"{blend_track} track fixed blend" if blend_track else "fixed B8 blend"

    for name, values in residuals.items():
        residual = _validate_residual_matrix(values, source=name)
        if len(residual) != 900:
            raise ValueError(f"Residual {name} must contain 900 rows")
        is_primary_ct = component_map.get("R_CT") == name
        standalone_name = "R_CT_softmax" if is_primary_ct else f"Residual_{name}_softmax"
        blend_name = "R_CT" if is_primary_ct else f"residual_{name}"
        _add_unique(predictors, standalone_name, _softmax_logits(residual))
        _add_unique(predictors, f"7g_plus_{blend_name}", _softmax_logits(np.log(p7) + 0.35 * residual))
        _add_unique(predictors, f"B8_plus_{blend_name}", _softmax_logits(np.log(pb8) + 0.35 * residual))
        residual_track = "Astra-1 CT diagnostic" if is_primary_ct else "supplied residual/control"
        tracks[standalone_name] = residual_track
        tracks[f"7g_plus_{blend_name}"] = residual_track
        tracks[f"B8_plus_{blend_name}"] = residual_track

    np_name, sr_name, ct_name = component_map.get("NP"), component_map.get("SR"), component_map.get("R_CT")
    if np_name and ct_name:
        np_probs = normalize_probs(oofs[np_name])
        residual = _validate_residual_matrix(residuals[ct_name], source=ct_name)
        _add_unique(
            predictors,
            "Portfolio_NP_CT",
            _softmax_logits((8.0 * np.log(pb8) + np.log(np_probs)) / 9.0 + 0.35 * residual),
        )
        tracks["Portfolio_NP_CT"] = "Astra-1 primary portfolio"
    if np_name and sr_name and ct_name:
        assert p_c2 is not None, "C2 probabilities are required for the registered drop-C2 ablation"
        np_probs = normalize_probs(oofs[np_name])
        sr_probs = normalize_probs(oofs[sr_name])
        residual = _validate_residual_matrix(residuals[ct_name], source=ct_name)
        _add_unique(
            predictors,
            "Portfolio_NP_CT_SR",
            _softmax_logits((8.0 * np.log(pb8) + np.log(np_probs) + np.log(sr_probs)) / 10.0 + 0.35 * residual),
        )
        # A dropped log-pool component is removed and the remaining voters are reweighted equally.
        _add_unique(
            predictors,
            "Portfolio_NP_CT_SR_drop_NP",
            _softmax_logits((8.0 * np.log(pb8) + np.log(sr_probs)) / 9.0 + 0.35 * residual),
        )
        _add_unique(
            predictors,
            "Portfolio_NP_CT_SR_drop_CT",
            _softmax_logits((8.0 * np.log(pb8) + np.log(np_probs) + np.log(sr_probs)) / 10.0),
        )
        _add_unique(
            predictors,
            "Portfolio_NP_CT_SR_drop_SR",
            _softmax_logits((8.0 * np.log(pb8) + np.log(np_probs)) / 9.0 + 0.35 * residual),
        )
        p7 = normalize_probs(p7)
        _add_unique(
            predictors,
            "Portfolio_NP_CT_SR_drop_C2",
            _softmax_logits((7.0 * np.log(p7) + np.log(np_probs) + np.log(sr_probs)) / 9.0 + 0.35 * residual),
        )
        for name in (
            "Portfolio_NP_CT_SR",
            "Portfolio_NP_CT_SR_drop_NP",
            "Portfolio_NP_CT_SR_drop_CT",
            "Portfolio_NP_CT_SR_drop_SR",
            "Portfolio_NP_CT_SR_drop_C2",
        ):
            tracks[name] = "Astra-1 primary portfolio / registered ablation"
    return predictors, tracks


def _row_state(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    state = np.zeros(len(y), dtype=np.int8)
    for i, (actual, guessed) in enumerate(zip(y, pred)):
        if actual == guessed:
            state[i] = 0
        elif FAMILY_MAP[LABELS[int(actual)]] == FAMILY_MAP[LABELS[int(guessed)]]:
            state[i] = 1
        else:
            state[i] = 2
    return state


def transition_matrix(dev: pd.DataFrame, reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    y = np.asarray([LABEL_TO_IDX[str(label)] for label in dev["model"]], dtype=np.int64)
    ref_pred = normalize_probs(reference).argmax(axis=1)
    candidate_pred = normalize_probs(candidate).argmax(axis=1)
    ref_state = _row_state(y, ref_pred)
    candidate_state = _row_state(y, candidate_pred)
    table = np.zeros((3, 3), dtype=np.int64)
    np.add.at(table, (ref_state, candidate_state), 1)
    rescued = int(table[1:, 0].sum())
    spoiled = int(table[0, 1:].sum())
    return {
        "row_states": list(TRANSITION_STATES),
        "column_states": list(TRANSITION_STATES),
        "counts": table.tolist(),
        "n_rows": int(table.sum()),
        "rescued": rescued,
        "spoiled": spoiled,
        "net_hits": rescued - spoiled,
    }


def _audited_errors(dev: pd.DataFrame, probs: np.ndarray) -> dict[str, int]:
    y = dev["model"].astype(str).to_numpy()
    predicted = np.asarray(LABELS, dtype=object)[normalize_probs(probs).argmax(axis=1)]
    family = np.asarray([FAMILY_MAP[label] for label in LABELS], dtype=object)
    idx = {label: i for i, label in enumerate(LABELS)}
    true_index = np.asarray([idx[label] for label in y], dtype=np.int64)
    pred_index = np.asarray([idx[label] for label in predicted], dtype=np.int64)
    counts = {
        "glm->claude": int(np.sum((family[true_index] == "zai") & (family[pred_index] == "anthropic"))),
        "claude->glm": int(np.sum((family[true_index] == "anthropic") & (family[pred_index] == "zai"))),
        "kimi->openai": int(np.sum((y == "kimi-k3") & np.isin(predicted, [label for label in LABELS if label.startswith("gpt-")]))),
        "kimi->claude": int(np.sum((y == "kimi-k3") & np.isin(predicted, [label for label in LABELS if label.startswith("claude-")]))),
        "gemini_38_37": int(
            np.sum((y == "gemini-3.8-flash") & (predicted == "gemini-3.7-flash"))
            + np.sum((y == "gemini-3.7-flash") & (predicted == "gemini-3.8-flash"))
        ),
        "gpt_sol_terra_luna": int(
            np.sum(np.isin(y, ["gpt-5.6-sol", "gpt-5.6-terra"]) & (predicted == "gpt-5.6-luna"))
        ),
        "claude_48_46": int(np.sum((y == "claude-opus-4-8") & (predicted == "claude-opus-4-6"))),
    }
    return counts


def _fold_summary(dev: pd.DataFrame, probs: np.ndarray, ref7: np.ndarray, ref8: np.ndarray) -> dict[str, dict[str, float]]:
    folds = pd.to_numeric(dev[_fold_column(dev, "Dev")], errors="raise").to_numpy()
    y = np.asarray([LABEL_TO_IDX[str(label)] for label in dev["model"]], dtype=np.int64)
    p = normalize_probs(probs)
    p7, p8 = normalize_probs(ref7), normalize_probs(ref8)
    result: dict[str, dict[str, float]] = {}
    for fold in sorted(np.unique(folds).tolist()):
        mask = folds == fold
        row_ix = np.flatnonzero(mask)
        pred = p[mask].argmax(axis=1)
        pred7, pred8 = p7[mask].argmax(axis=1), p8[mask].argmax(axis=1)
        candidate_ll = float(-np.log(p[row_ix, y[mask]]).mean())
        ll7 = float(-np.log(p7[row_ix, y[mask]]).mean())
        ll8 = float(-np.log(p8[row_ix, y[mask]]).mean())
        ba = float(np.mean(pred == y[mask]))
        ba7, ba8 = float(np.mean(pred7 == y[mask])), float(np.mean(pred8 == y[mask]))
        result[str(int(fold))] = {
            "n": int(mask.sum()),
            "ba": ba,
            "ll": candidate_ll,
            "delta_ba_vs_7g": ba - ba7,
            "delta_ll_vs_7g": candidate_ll - ll7,
            "delta_ba_vs_b8": ba - ba8,
            "delta_ll_vs_b8": candidate_ll - ll8,
        }
    return result


def evaluate_panel(
    dev: pd.DataFrame,
    predictors: Mapping[str, np.ndarray],
    *,
    p7: np.ndarray,
    pb8: np.ndarray,
    provenance: Mapping[str, Mapping[str, Any]] | None = None,
    tracks: Mapping[str, str] | None = None,
    code_sha256: str = "",
) -> dict[str, Any]:
    """Compute canonical metrics, folds, paired transitions, and both bootstraps."""
    if len(dev) != 900 or dev["prompt_id"].astype(str).nunique() != 50:
        raise ValueError("Panel evaluation requires the complete 900-row / 50-prompt Dev-50")
    if set(dev["model"].astype(str)) != set(LABELS):
        raise ValueError("Dev labels do not match the canonical 18-class schema")
    p7, pb8 = normalize_probs(p7), normalize_probs(pb8)
    if p7.shape != (900, NUM_CLASSES) or pb8.shape != (900, NUM_CLASSES):
        raise ValueError("Baseline arrays must each have shape (900, 18)")

    results = dict(predictors)
    if "7g" not in results or "B8" not in results:
        results = {"7g": p7, "B8": pb8, **results}
    else:
        results["7g"] = p7
        results["B8"] = pb8
    provenance = provenance or {}
    tracks = tracks or {}
    y = np.asarray([LABEL_TO_IDX[str(label)] for label in dev["model"]], dtype=np.int64)
    truth = dev["model"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}

    for name, raw_probs in results.items():
        probs = normalize_probs(raw_probs)
        if probs.shape != (900, NUM_CLASSES):
            raise ValueError(f"Predictor {name} must have shape (900, 18)")
        metric = evaluate_oof_probabilities(dev, probs, name=name)
        boot7 = paired_prompt_cluster_bootstrap(dev, probs, p7, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
        boot8 = paired_prompt_cluster_bootstrap(dev, probs, pb8, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
        trans7 = transition_matrix(dev, p7, probs)
        trans8 = transition_matrix(dev, pb8, probs)
        folds = _fold_summary(dev, probs, p7, pb8)
        audit = _audited_errors(dev, probs)
        candidate_pred = probs.argmax(axis=1)
        p8_pred = pb8.argmax(axis=1)
        rescued_rows = (candidate_pred == y) & (p8_pred != y)
        distinct_surviving = int(np.count_nonzero(rescued_rows))
        delta_ll_b8 = float(boot8["observed_delta_ll"])
        ci_low_b8 = float(boot8["delta_ba_ci95_low"])
        n_folds_gt_b8 = int(sum(row["delta_ba_vs_b8"] > 0.0 for row in folds.values()))
        prov = {
            **dict(provenance.get(name, {})),
            "code_sha256": code_sha256,
            "r06_split_sha256": scope_metadata()["r06_split_sha256"],
            **scope_metadata(),
        }
        row: dict[str, Any] = {
            "predictor": name,
            "track": tracks.get(name, "baseline" if name in {"7g", "B8"} else "supplied candidate/control"),
            "n_rows": 900,
            "hits": int(metric["exact_hits"]),
            "ba": float(metric["balanced_accuracy_18"]),
            "macro_f1": float(metric["macro_f1"]),
            "ll": float(metric["multi_class_log_loss"]),
            "family_hits": int(metric["family_hits"]),
            "within_family_errors": int(metric["within_family_errors"]),
            "cross_family_errors": int(metric["cross_family_errors"]),
            "n_folds_ba_gt_7g": int(sum(item["delta_ba_vs_7g"] > 0.0 for item in folds.values())),
            "n_folds_ba_gt_b8": n_folds_gt_b8,
            "rescued_vs_7g": trans7["rescued"],
            "spoiled_vs_7g": trans7["spoiled"],
            "net_hits_vs_7g": trans7["net_hits"],
            "transition_vs_7g_json": json.dumps(trans7["counts"], separators=(",", ":")),
            "rescued_vs_b8": trans8["rescued"],
            "spoiled_vs_b8": trans8["spoiled"],
            "net_hits_vs_b8": trans8["net_hits"],
            "transition_vs_b8_json": json.dumps(trans8["counts"], separators=(",", ":")),
            "delta_ba_vs_7g": float(boot7["observed_delta_ba"]),
            "delta_ll_vs_7g": float(boot7["observed_delta_ll"]),
            "delta_ba_vs_b8": float(boot8["observed_delta_ba"]),
            "delta_ll_vs_b8": delta_ll_b8,
            "ci95_low_vs_b8": ci_low_b8,
            "ci95_high_vs_b8": float(boot8["delta_ba_ci95_high"]),
            "distinct_rescued_rows_surviving_fusion": distinct_surviving,
            "flag_hits_ge_396": bool(metric["exact_hits"] >= 396),
            "flag_hits_ge_423": bool(metric["exact_hits"] >= 423),
            "flag_delta_ll_vs_b8_le_0p005": bool(delta_ll_b8 <= 0.005),
            "flag_ci95_low_vs_b8_gt_0": bool(ci_low_b8 > 0.0),
            "flag_n_folds_ba_gt_b8_ge_3": bool(n_folds_gt_b8 >= 3),
            "flag_distinct_rescues_survive_fusion": bool(distinct_surviving > 0),
            "promotion_rule_pass": bool(
                metric["exact_hits"] >= 396
                and delta_ll_b8 <= 0.005
                and ci_low_b8 > 0.0
                and n_folds_gt_b8 >= 3
                and distinct_surviving > 0
            ),
            **audit,
            "code_sha256": code_sha256,
            "input_oof_sha256_json": json.dumps(prov.get("input_oof_sha256", {}), sort_keys=True, separators=(",", ":")),
            "input_residual_sha256_json": json.dumps(prov.get("input_residual_sha256", {}), sort_keys=True, separators=(",", ":")),
            "r06_split_sha256": scope_metadata()["r06_split_sha256"],
            "scope_metadata_json": json.dumps(scope_metadata(), sort_keys=True, separators=(",", ":")),
            "provenance_json": json.dumps(prov, sort_keys=True, separators=(",", ":")),
        }
        for fold, fold_metric in folds.items():
            for key, value in fold_metric.items():
                row[f"fold_{fold}_{key}"] = value
        rows.append(row)

        for reference, bootstrap in (("7g", boot7), ("B8", boot8)):
            bootstrap_rows.append(
                {
                    "predictor": name,
                    "reference": reference,
                    "delta_ba": float(bootstrap["observed_delta_ba"]),
                    "ci95_low": float(bootstrap["delta_ba_ci95_low"]),
                    "ci95_high": float(bootstrap["delta_ba_ci95_high"]),
                    "prob_gt_0": float(bootstrap["prob_delta_ba_gt_0"]),
                    "delta_ll": float(bootstrap["observed_delta_ll"]),
                    "ll_ci95_low": float(bootstrap["delta_ll_ci95_low"]),
                    "ll_ci95_high": float(bootstrap["delta_ll_ci95_high"]),
                    "prob_ll_lt_0": float(bootstrap["prob_delta_ll_lt_0"]),
                    "n_clusters": int(bootstrap["n_clusters"]),
                    "n_draws": int(bootstrap["n_draws"]),
                    "seed": int(bootstrap["seed"]),
                    "code_sha256": code_sha256,
                    "r06_split_sha256": scope_metadata()["r06_split_sha256"],
                }
            )
        pc = {"predictor": name}
        pc.update({label: float(metric["per_class_recall"][label]) for label in LABELS})
        per_class_rows.append(pc)
        detail[name] = {
            "metrics": metric,
            "folds": folds,
            "bootstrap_vs_7g": boot7,
            "bootstrap_vs_b8": boot8,
            "transition_vs_7g": trans7,
            "transition_vs_b8": trans8,
            "audited_errors": audit,
            "distinct_rescued_rows_surviving_fusion": distinct_surviving,
            "provenance": prov,
            "track": row["track"],
        }

    rows.sort(key=lambda item: (-item["hits"], item["predictor"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    bootstrap_rows.sort(key=lambda item: (item["predictor"], item["reference"]))
    per_class_rows.sort(key=lambda item: item["predictor"])
    return {
        "metrics_rows": rows,
        "paired_bootstrap_rows": bootstrap_rows,
        "per_class_rows": per_class_rows,
        "predictor_details": detail,
    }


def _baseline_oof_hashes(root: pathlib.Path) -> dict[str, str]:
    summary_path = root / "research/NTL-R06A/artifacts/unified_blend_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Missing frozen 7g source manifest: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid frozen 7g source manifest {summary_path}: {exc}") from exc
    hashes: dict[str, str] = {"7g_source_manifest": sha256_file(summary_path)}
    sources = summary.get("oof_sources")
    if not isinstance(sources, Mapping):
        raise ValueError("Frozen 7g source manifest has no oof_sources object")
    for name, info in sources.items():
        if not isinstance(info, Mapping) or not info.get("relative_path") or not info.get("file_sha256"):
            raise ValueError(f"Frozen 7g source manifest has incomplete entry for {name}")
        path = root / pathlib.Path(str(info["relative_path"]))
        digest = sha256_file(path)
        if digest.lower() != str(info["file_sha256"]).lower():
            raise ValueError(f"Frozen 7g OOF SHA-256 mismatch for {name}")
        hashes[str(name)] = digest
    return hashes


def load_incumbents(root: pathlib.Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Load verified Dev data and rebuild FP64 7g/B8 incumbents with exact hit gates."""
    data = verify_r06_split_and_load_datasets(root)
    dev = data["dev"].sort_values("id").reset_index(drop=True)
    if len(dev) != 900 or dev["prompt_id"].astype(str).nunique() != 50:
        raise ValueError("Verified Dev split is not 900 rows across 50 prompts")
    fold_col = _fold_column(dev, "Dev")
    folds = pd.to_numeric(dev[fold_col], errors="raise").to_numpy()
    if len(np.unique(folds)) != 5 or any(int(np.sum(folds == fold)) != 180 for fold in np.unique(folds)):
        raise ValueError("Verified Dev split does not contain five 180-row folds")

    _, group_probs = load_baseline_7group_oof(root)
    if len(group_probs) != 7:
        raise ValueError(f"Expected seven frozen baseline groups, found {len(group_probs)}")
    ordered_groups = [normalize_probs(group_probs[name]) for name in sorted(group_probs)]
    if any(group.shape != (900, NUM_CLASSES) for group in ordered_groups):
        raise ValueError("A frozen 7g group does not have shape (900, 18)")
    p7 = logpool_probs(ordered_groups)

    c2_path = root / DEFAULT_C2_OOF
    p_c2, c2_sha = load_oof_predictions(c2_path, dev, source="C2", require_manifest=True)
    pb8 = logpool_probs(ordered_groups + [p_c2])
    p7_hits = int(np.sum(p7.argmax(axis=1) == np.asarray([LABEL_TO_IDX[label] for label in dev["model"]])))
    b8_hits = int(np.sum(pb8.argmax(axis=1) == np.asarray([LABEL_TO_IDX[label] for label in dev["model"]])))
    if p7_hits != 371:
        raise ValueError(f"Frozen 7g incumbent has {p7_hits} hits; expected exact 371")
    if b8_hits != 384:
        raise ValueError(f"Frozen B8 incumbent has {b8_hits} hits; expected exact 384")
    hashes = _baseline_oof_hashes(root)
    hashes["C2"] = c2_sha
    return dev, p7, pb8, p_c2, hashes


def _predictor_provenance(
    name: str,
    *,
    input_hashes: Mapping[str, str],
    baseline_hashes: Mapping[str, str],
    components: Mapping[str, str],
    oof_names: set[str],
    residual_names: set[str],
) -> dict[str, Any]:
    group_hashes = {
        key: value for key, value in baseline_hashes.items() if key not in {"C2", "7g_source_manifest"}
    }
    b8_hashes = {key: value for key, value in baseline_hashes.items() if key != "7g_source_manifest"}
    source_manifest_hash = baseline_hashes.get("7g_source_manifest")
    oof_hashes: dict[str, str] = {}
    residual_hashes: dict[str, str] = {}

    def add_oof(candidate: str) -> None:
        if candidate in oof_names and candidate in input_hashes:
            oof_hashes[candidate] = input_hashes[candidate]

    def add_residual(candidate: str) -> None:
        if candidate in residual_names and candidate in input_hashes:
            residual_hashes[candidate] = input_hashes[candidate]

    if name == "7g":
        oof_hashes.update(group_hashes)
    elif name == "B8":
        oof_hashes.update(b8_hashes)
    elif name in oof_names:
        add_oof(name)
    elif name in residual_names:
        add_residual(name)
    elif name.startswith("7g_plus_"):
        suffix = name.removeprefix("7g_plus_")
        oof_hashes.update(group_hashes)
        if suffix == "R_CT":
            residual_name = components.get("R_CT")
            if residual_name:
                add_residual(residual_name)
        elif suffix.startswith("residual_"):
            add_residual(suffix.removeprefix("residual_"))
        else:
            add_oof(suffix)
    elif name.startswith("B8_plus_"):
        suffix = name.removeprefix("B8_plus_")
        oof_hashes.update(b8_hashes)
        if suffix == "R_CT":
            residual_name = components.get("R_CT")
            if residual_name:
                add_residual(residual_name)
        elif suffix.startswith("residual_"):
            add_residual(suffix.removeprefix("residual_"))
        else:
            add_oof(suffix)
    elif name == "R_CT_softmax":
        residual_name = components.get("R_CT")
        if residual_name:
            add_residual(residual_name)
    elif name.startswith("Residual_") and name.endswith("_softmax"):
        add_residual(name.removeprefix("Residual_").removesuffix("_softmax"))
    elif name.startswith("Portfolio_NP_CT_SR_drop_C2"):
        oof_hashes.update(group_hashes)
        add_oof(components.get("NP", ""))
        add_oof(components.get("SR", ""))
        add_residual(components.get("R_CT", ""))
    elif name.startswith("Portfolio_NP_CT_SR_drop_NP"):
        oof_hashes.update(b8_hashes)
        add_oof(components.get("SR", ""))
        add_residual(components.get("R_CT", ""))
    elif name.startswith("Portfolio_NP_CT_SR_drop_CT"):
        oof_hashes.update(b8_hashes)
        add_oof(components.get("NP", ""))
        add_oof(components.get("SR", ""))
    elif name.startswith("Portfolio_NP_CT_SR_drop_SR"):
        oof_hashes.update(b8_hashes)
        add_oof(components.get("NP", ""))
        add_residual(components.get("R_CT", ""))
    elif name.startswith("Portfolio_NP_CT_SR"):
        oof_hashes.update(b8_hashes)
        add_oof(components.get("NP", ""))
        add_oof(components.get("SR", ""))
        add_residual(components.get("R_CT", ""))
    elif name == "Portfolio_NP_CT":
        oof_hashes.update(b8_hashes)
        add_oof(components.get("NP", ""))
        add_residual(components.get("R_CT", ""))
    else:
        oof_hashes.update({key: value for key, value in input_hashes.items() if key in oof_names})
    result = {"input_oof_sha256": oof_hashes, "input_residual_sha256": residual_hashes}
    if source_manifest_hash:
        result["baseline_source_manifest_sha256"] = source_manifest_hash
    return result


def run_panel(
    *,
    root: pathlib.Path,
    out_dir: pathlib.Path,
    oof_specs: Sequence[InputSpec],
    residual_specs: Sequence[InputSpec],
    components: Mapping[str, str] | None = None,
    config_sha256: str | None = None,
) -> dict[str, Any]:
    if not oof_specs:
        raise ValueError("Provide at least one candidate OOF with --oof or manifest config")
    if {spec.name for spec in oof_specs} & {spec.name for spec in residual_specs}:
        raise ValueError("OOF and residual names must be distinct")
    started = time.perf_counter()
    dev, p7, pb8, p_c2, baseline_hashes = load_incumbents(root)
    oofs: dict[str, np.ndarray] = {}
    residuals: dict[str, np.ndarray] = {}
    input_hashes: dict[str, str] = {"C2": baseline_hashes["C2"]}
    input_paths: dict[str, str] = {"C2": str(DEFAULT_C2_OOF)}
    for spec in oof_specs:
        probs, digest = load_oof_predictions(
            spec.path,
            dev,
            source=spec.name,
            expected_sha256=spec.expected_sha256,
        )
        oofs[spec.name] = probs
        input_hashes[spec.name] = digest
        input_paths[spec.name] = str(spec.path)
    for spec in residual_specs:
        values, digest = load_residual(
            spec.path,
            dev,
            source=spec.name,
            expected_sha256=spec.expected_sha256,
        )
        residuals[spec.name] = values
        input_hashes[spec.name] = digest
        input_paths[spec.name] = str(spec.path)

    predictors, tracks = build_registered_predictors(
        p7,
        pb8,
        oofs,
        residuals,
        components=components,
        p_c2=p_c2,
    )
    code_sha = sha256_file(pathlib.Path(__file__))
    component_map = _resolve_components(oofs, residuals, components)
    provenance = {
        name: _predictor_provenance(
            name,
            input_hashes=input_hashes,
            baseline_hashes=baseline_hashes,
            components=component_map,
            oof_names=set(oofs),
            residual_names=set(residuals),
        )
        for name in predictors
    }
    for name in predictors:
        if name not in {"7g", "B8"}:
            provenance[name]["input_paths"] = dict(input_paths)
            if config_sha256:
                provenance[name]["manifest_config_sha256"] = config_sha256

    evaluated = evaluate_panel(
        dev,
        predictors,
        p7=p7,
        pb8=pb8,
        provenance=provenance,
        tracks=tracks,
        code_sha256=code_sha,
    )
    report = {
        "format": "ntl_r07_astra_panel_eval_v1",
        "predictor_count": len(predictors),
        "class_order": list(LABELS),
        "seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "portfolio_components": dict(component_map),
        "incumbent_hits": {"7g": 371, "B8": 384},
        "code_sha256": code_sha,
        "input_sha256": {"baseline": baseline_hashes, "candidates": input_hashes},
        "input_paths": input_paths,
        "manifest_config_sha256": config_sha256,
        "execution": {
            "status": "complete",
            "evaluation_elapsed_seconds": float(time.perf_counter() - started),
            "failures": [],
        },
        "scope_metadata": scope_metadata(),
        **evaluated,
    }
    output_dir = _as_rooted_path(out_dir, root)
    canonical_dir = root / "research/NTL-R07"
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "metrics.csv", evaluated["metrics_rows"])
    _write_csv(output_dir / "paired_bootstrap.csv", evaluated["paired_bootstrap_rows"])
    _write_csv(output_dir / "per_class.csv", evaluated["per_class_rows"])
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    # The shared R07 tables are part of this task's specified output contract.
    _write_csv(canonical_dir / "metrics.csv", evaluated["metrics_rows"])
    _write_csv(canonical_dir / "paired_bootstrap.csv", evaluated["paired_bootstrap_rows"])
    _write_csv(canonical_dir / "per_class.csv", evaluated["per_class_rows"])
    output_files = [output_dir / name for name in ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "report.json")]
    manifest = {
        "format": "ntl_r07_astra_panel_eval_manifest_v1",
        "files": [
            {"path": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in output_files
        ],
        "input_sha256": report["input_sha256"],
        "code_sha256": code_sha,
        **scope_metadata(),
    }
    (output_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def _write_csv(path: pathlib.Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("research/NTL-R07/panel_eval"))
    parser.add_argument("--manifest-config", type=pathlib.Path)
    parser.add_argument("--oof", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--residual", action="append", default=[], metavar="NAME=PATH")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.expanduser().resolve()
    oofs, residuals, components, config_sha = load_input_config(
        root=root,
        manifest_config=args.manifest_config,
        oof_flags=args.oof,
        residual_flags=args.residual,
    )
    report = run_panel(
        root=root,
        out_dir=args.out_dir,
        oof_specs=oofs,
        residual_specs=residuals,
        components=components,
        config_sha256=config_sha,
    )
    print(json.dumps({"predictor_count": report["predictor_count"], "out_dir": str(_as_rooted_path(args.out_dir, root))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
