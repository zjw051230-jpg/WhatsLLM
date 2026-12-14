"""Unified, seed-aware evaluation for the frozen NTL-R10 OOF population.

This module only reads canonical OOF artifacts and verified split metadata. It
does not inspect passage text and never changes the frozen Dev split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import sys
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from whatsllm.experiments.r10 import contracts


EPS = 1e-12
PRIMARY_SEED = 20261207
SECONDARY_SEED = 20261208
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261207
LABELS = tuple(contracts.CANONICAL_LABELS)
LABEL_TO_INDEX = dict(contracts.LABEL_TO_INDEX)
GROUP_NAMES = tuple(contracts.GROUP_INDICES)
FAMILY_NAMES = tuple(contracts.FAMILY_INDICES)
_HOST_FRAGMENTS = ("/" + "home" + "/", "/" + "Users" + "/")


def default_registry_path(project_root: str | pathlib.Path) -> pathlib.Path:
    """Return the frozen R10 registry location under a project checkout."""
    return pathlib.Path(project_root).resolve() / "research" / "NTL-R10" / "EXPERIMENT_REGISTRY.json"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validated_artifact(path: pathlib.Path, root: pathlib.Path, *, role: str = "r10_output", must_exist: bool = True) -> pathlib.Path:
    relative = contracts.to_project_relative_posix(path, project_root=root)
    return contracts.validate_artifact_path(relative, project_root=root, role=role, must_exist=must_exist)


def _preflight_output_path(path: pathlib.Path, root: pathlib.Path) -> None:
    relative = contracts.to_project_relative_posix(path, project_root=root)
    pure = pathlib.PurePosixPath(relative)
    if pure.parts[:2] not in {("runs", "NTL-R10"), ("research", "NTL-R10")} or pure.suffix not in {".json", ".csv", ".parquet", ".npz"}:
        raise ValueError("R10 output path is outside the allowlisted artifact roots")
    lowered = tuple(part.casefold() for part in pure.parts)
    if any("lockbox" in part or "holdout" in part or "quarantine" in part or part == "train.csv" for part in lowered):
        raise PermissionError("Protected output paths are forbidden")
    cursor = root.resolve()
    parents_exist = True
    for component in pure.parts[:-1]:
        cursor = cursor / component
        try:
            metadata = os.lstat(cursor)
        except FileNotFoundError:
            parents_exist = False
            break
        if metadata.st_mode & 0o170000 == 0o120000 or metadata.st_mode & 0o170000 != 0o040000:
            raise ValueError("R10 output parent must be a real directory")
    if parents_exist:
        _validated_artifact(path, root, must_exist=False)


def _read_validated(path: pathlib.Path, root: pathlib.Path, *, role: str = "r10_output") -> bytes:
    return _validated_artifact(path, root, role=role, must_exist=True).read_bytes()


_PRODUCER_STAGES = ("replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested")
_STAGE_DIAGNOSTICS = {
    "replay": "replay_diagnostics.json",
    "track_f_fixed": "track_f_fixed_diagnostics.json",
    "track_h": "track_h_diagnostics.json",
    "track_p": "track_p_diagnostics.json",
    "track_s": "track_s_diagnostics.json",
    "track_f_nested": "track_f_nested_dag.json",
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pathlib.Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _assert_serialized_paths_are_relative(value: Any) -> None:
    if isinstance(value, Mapping):
        for item in value.values():
            _assert_serialized_paths_are_relative(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _assert_serialized_paths_are_relative(item)
    elif isinstance(value, str) and any(fragment in value for fragment in _HOST_FRAGMENTS):
        raise ValueError("Serialized artifacts must not contain host absolute paths")


def _assert_payload_has_no_host_paths(payload: bytes) -> None:
    if any(fragment.encode("utf-8") in payload for fragment in _HOST_FRAGMENTS):
        raise ValueError("Serialized artifacts must not contain host absolute paths")


def _validate_manifest_attempt(manifest: Mapping[str, Any], manifest_path: pathlib.Path) -> None:
    """Bind a stage manifest to the attempt directory that contains it."""
    if manifest_path.parent.name != "manifests":
        raise ValueError("Stage manifest is outside an attempt manifest directory")
    attempt_id = manifest_path.parent.parent.name
    if re.fullmatch(r"run-[0-9]{3,}", attempt_id) is None or manifest.get("attempt_id") != attempt_id:
        raise ValueError("Stage manifest attempt_id does not match its attempt directory")


def _verify_manifest_inheritance(
    manifest: Mapping[str, Any], manifest_path: pathlib.Path, project_root: pathlib.Path,
    active: set[str] | None = None,
) -> bool:
    """Require cross-attempt artifacts to be pinned by a verified source manifest."""
    try:
        _validate_manifest_attempt(manifest, manifest_path)
    except ValueError:
        return False
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        return False
    cross_attempt: list[Mapping[str, Any]] = []
    for item in outputs:
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str):
            return False
        parts = pathlib.PurePosixPath(str(item["path"])).parts
        if (len(parts) < 4 or parts[:2] not in {("runs", "NTL-R10"), ("research", "NTL-R10")}
                or re.fullmatch(r"run-[0-9]{3,}", parts[2]) is None):
            return False
        if parts[2] != manifest_path.parent.parent.name:
            cross_attempt.append(item)
    if not cross_attempt:
        return True
    source_relative = manifest.get("inherited_from_manifest_path")
    source_digest = manifest.get("inherited_from_manifest_sha256")
    if (not isinstance(source_relative, str) or not isinstance(source_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", source_digest) is None):
        return False
    active = set() if active is None else active
    if source_relative in active:
        return False
    active.add(source_relative)
    try:
        source_path = _validated_artifact(
            project_root.joinpath(*pathlib.PurePosixPath(source_relative).parts),
            project_root, role="r10_output", must_exist=True,
        )
        source_raw = source_path.read_bytes()
        if _sha256_bytes(source_raw) != source_digest:
            return False
        source_manifest = json.loads(source_raw.decode("utf-8"))
        if (source_manifest.get("stage") != manifest.get("stage")
                or source_manifest.get("status") != "COMPLETE"
                or not _verify_manifest_inheritance(source_manifest, source_path, project_root, active)):
            return False
        source_outputs = {
            str(item.get("path")): str(item.get("sha256"))
            for item in source_manifest.get("outputs", []) if isinstance(item, Mapping)
        }
        return all(source_outputs.get(str(item["path"])) == str(item.get("sha256"))
                   for item in cross_attempt)
    except (OSError, ValueError, PermissionError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    finally:
        active.discard(source_relative)


def probability_matrix(values: Any, *, eps: float = EPS) -> np.ndarray:
    """Clip and row-normalize probabilities in FP64 using the R09 contract."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(LABELS) or not np.isfinite(matrix).all():
        raise ValueError("Probability matrix must be finite with 18 canonical columns")
    if (matrix < 0.0).any():
        raise ValueError("Probability values cannot be negative")
    raw_sums = matrix.sum(axis=1, dtype=np.float64)
    if not np.isfinite(raw_sums).all() or np.any(np.abs(raw_sums - 1.0) > 1e-4):
        raise ValueError("Raw probability rows must sum to one within 1e-4")
    floor = float(eps)
    if floor != EPS:
        raise ValueError("R10 probability clipping is frozen at 1e-12")
    clipped = np.clip(matrix, EPS, 1.0)
    sums = clipped.sum(axis=1, dtype=np.float64)
    if (sums <= 0.0).any() or not np.isfinite(sums).all():
        raise FloatingPointError("Probability row sums are invalid")
    normalized = clipped / sums[:, None]
    below_floor = normalized < EPS
    if below_floor.any():
        # Clipping followed by normalization can move the clipped floor a few
        # ulps below 1e-12. Restore the floor and repair material row-sum drift
        # while keeping the first canonical argmax fixed.
        for row_index in np.flatnonzero(below_floor.any(axis=1)):
            row = normalized[row_index]
            row[below_floor[row_index]] = EPS
            winner = int(np.argmax(row))
            residual = 1.0 - float(row.sum(dtype=np.float64))
            if abs(residual) <= 1e-12:
                continue
            if residual > 0.0:
                row[winner] += residual
            else:
                excess = -residual
                donors = sorted((index for index in range(len(row)) if index != winner),
                                key=lambda index: (row[index], index), reverse=True)
                for donor in donors:
                    capacity = max(0.0, float(row[donor] - EPS))
                    if capacity <= 0.0:
                        continue
                    deduction = min(excess, capacity)
                    if deduction >= capacity:
                        row[donor] = EPS
                    else:
                        row[donor] -= deduction
                    excess -= deduction
                    if excess <= 1e-15:
                        break
                if excess > 1e-15:
                    row[winner] -= excess
            # Rounding after the correction may leave a sub-ulp residual. It is
            # valid under the frozen tolerance and must not turn into rejection.
            residual = 1.0 - float(row.sum(dtype=np.float64))
            if abs(residual) > 1e-12:
                row[winner] += residual
            np.maximum(row, EPS, out=row)
    if not np.isfinite(normalized).all() or np.any(normalized < EPS):
        raise ValueError("Canonical probabilities violate the 1e-12 floor")
    canonical_sums = normalized.sum(axis=1, dtype=np.float64)
    if not np.isfinite(canonical_sums).all() or np.any(np.abs(canonical_sums - 1.0) > 1e-12):
        raise ValueError("Canonical probability rows exceed the 1e-12 normalization tolerance")
    return normalized


def _integer_values(values: Any, name: str) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(f"OOF {name} values must be finite integers")
    return numeric.astype(np.int64)


def _seed_child_frame_valid(frame: pd.DataFrame | None, base_seed: int) -> bool:
    if frame is None or not {"base_seed", "effective_seed", "fold"}.issubset(frame.columns):
        return False
    try:
        bases = _integer_values(frame["base_seed"], "base_seed")
        effective = _integer_values(frame["effective_seed"], "effective_seed")
        folds = _integer_values(frame["fold"], "fold")
        if (not np.all(bases == int(base_seed)) or np.any((folds < 0) | (folds > 4))):
            return False
        if "seed_fold_invariant" in frame:
            raw_invariant = frame["seed_fold_invariant"].tolist()
            if any(not isinstance(value, (bool, np.bool_)) for value in raw_invariant):
                return False
            invariant = np.asarray(raw_invariant, dtype=np.bool_)
        else:
            invariant = np.zeros(len(frame), dtype=np.bool_)
        expected = np.where(invariant, bases, bases + 10 * folds)
        if not np.array_equal(effective, expected):
            return False
        if "seed" in frame and not np.all(_integer_values(frame["seed"], "seed") == int(base_seed)):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _probability_columns(frame: pd.DataFrame) -> np.ndarray:
    label_columns = [f"prob_{label}" for label in LABELS]
    numeric_columns = [f"p_{index:02d}" for index in range(len(LABELS))]
    columns = label_columns if set(label_columns).issubset(frame.columns) else numeric_columns
    if not set(columns).issubset(frame.columns):
        raise ValueError("OOF frame lacks canonical prob_<label> or p_00..p_17 fields")
    values = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if frame.attrs.get("r10_canonical_probabilities") is True:
        if values.ndim != 2 or values.shape[1] != 18 or not np.isfinite(values).all():
            raise ValueError("Canonical probabilities must be finite with 18 columns")
        return values.astype(np.float64, copy=False)
    return probability_matrix(values)


def _bootstrap_probability_input(values: Any) -> np.ndarray:
    if isinstance(values, pd.DataFrame):
        return _probability_columns(values)
    return probability_matrix(values)


def _as_labels(values: Sequence[Any]) -> np.ndarray:
    result = np.empty(len(values), dtype=np.int64)
    for position, value in enumerate(values):
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            index = int(value)
        else:
            try:
                index = LABEL_TO_INDEX[str(value)]
            except KeyError as exc:
                raise ValueError("OOF labels must use the frozen canonical axis") from exc
        if index not in range(len(LABELS)):
            raise ValueError("OOF label index is outside the frozen canonical axis")
        result[position] = index
    return result


def normalize_oof_frame(frame: pd.DataFrame, *, model: str | None = None, seed: int | None = None) -> pd.DataFrame:
    """Validate one predictor table and retain the seed in its stable row key."""
    required = {"id", "prompt_id", "fold"}
    if not required.issubset(frame.columns):
        raise ValueError("OOF frame requires id, prompt_id, and fold")
    result = frame.copy()
    if model is None:
        if "model" not in result:
            raise ValueError("OOF frame needs a model name")
        result["model"] = result["model"].astype(str)
    else:
        result["model"] = str(model)
    if "seed" not in result:
        result["seed"] = PRIMARY_SEED if seed is None else int(seed)
    elif seed is not None:
        result["seed"] = int(seed)
    numeric_seeds = pd.to_numeric(result["seed"], errors="coerce")
    if numeric_seeds.isna().any() or not np.equal(numeric_seeds.to_numpy(), np.floor(numeric_seeds.to_numpy())).all():
        raise ValueError("OOF seeds must be integer values")
    result["seed"] = numeric_seeds.astype(np.int64)
    result["id"] = result["id"].astype(str)
    result["prompt_id"] = result["prompt_id"].astype(str)
    result["fold"] = _integer_values(result["fold"], "fold")
    if result["id"].duplicated().any():
        raise ValueError("A single predictor-seed OOF frame has duplicate IDs")
    if not result["fold"].isin(range(5)).all():
        raise ValueError("OOF fold values must be in 0..4")
    label_columns = [f"prob_{label}" for label in LABELS]
    numeric_columns = [f"p_{index:02d}" for index in range(len(LABELS))]
    has_label_axis = set(label_columns).issubset(result.columns)
    has_numeric_axis = set(numeric_columns).issubset(result.columns)
    primary_columns = label_columns if has_label_axis else numeric_columns
    raw_probs = np.asarray(result.loc[:, primary_columns], dtype=np.float64)
    probs = probability_matrix(raw_probs)
    if has_label_axis and has_numeric_axis:
        alternate = np.asarray(result[numeric_columns], dtype=np.float64)
        if not np.isfinite(alternate).all() or (alternate < 0.0).any():
            raise ValueError("Numeric OOF probability axis is invalid")
        alternate_sums = alternate.sum(axis=1, dtype=np.float64)
        if not np.isfinite(alternate_sums).all() or np.any(np.abs(alternate_sums - 1.0) > 1e-4):
            raise ValueError("Numeric OOF probability rows must sum to one within 1e-4")
        if not np.allclose(raw_probs, alternate, atol=1e-12, rtol=0.0):
            raise ValueError("Canonical probability axes disagree")
    for index, label in enumerate(LABELS):
        result[f"prob_{label}"] = probs[:, index]
        result[f"p_{index:02d}"] = probs[:, index]
    if "scope_tag" in result and not result["scope_tag"].astype(str).eq(contracts.SCOPE_TAG).all():
        raise ValueError("OOF scope tag is outside the local research scope")
    if "submission_clearance" in result and not result["submission_clearance"].astype(str).eq(contracts.SUBMISSION_CLEARANCE).all():
        raise ValueError("OOF submission clearance is not the frozen research-only value")
    result["scope_tag"] = contracts.SCOPE_TAG
    result["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
    result.attrs["r10_canonical_probabilities"] = True
    return result


def deduplicate_oof_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Combine OOF tables while rejecting collisions on model, seed, and row ID."""
    normalized = [normalize_oof_frame(frame) for frame in frames]
    if not normalized:
        raise ValueError("No OOF frames were supplied")
    combined = pd.concat(normalized, ignore_index=True, sort=False)
    key = ["model", "seed", "id"]
    if combined.duplicated(key).any():
        raise ValueError("OOF predictor/overlay key collision includes a repeated seed")
    combined = combined.sort_values(key, kind="stable").reset_index(drop=True)
    combined.attrs["r10_canonical_probabilities"] = True
    return combined


def _extract_predictor_frames(oof: pd.DataFrame) -> dict[tuple[str, int], pd.DataFrame]:
    if not {"model", "seed", "id", "prompt_id", "fold"}.issubset(oof.columns):
        raise ValueError("Combined OOF table is missing its model/seed identity key")
    normalized = oof.copy()
    outputs: dict[tuple[str, int], pd.DataFrame] = {}
    for (model, seed), part in normalized.groupby(["model", "seed"], sort=True):
        part = part.copy()
        part.attrs["r10_canonical_probabilities"] = True
        if len(part) != 900:
            raise ValueError(f"Predictor {model} seed {seed} must contain 900 OOF rows")
        part = part.sort_values("id", kind="stable").reset_index(drop=True)
        if part["id"].duplicated().any():
            raise ValueError("Predictor and seed key contains duplicate row IDs")
        outputs[(str(model), int(seed))] = part
    return outputs


def _align_pair(candidate: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = candidate.sort_values("id", kind="stable").reset_index(drop=True)
    right = reference.sort_values("id", kind="stable").reset_index(drop=True)
    left.attrs["r10_canonical_probabilities"] = True
    right.attrs["r10_canonical_probabilities"] = True
    fields = ("id", "prompt_id", "fold")
    for field in fields:
        if not np.array_equal(left[field].astype(str).to_numpy(), right[field].astype(str).to_numpy()):
            raise ValueError(f"Paired OOF identity mismatch in {field}")
    if "label" in left and "label" in right:
        if not np.array_equal(left["label"].astype(str).to_numpy(), right["label"].astype(str).to_numpy()):
            raise ValueError("Paired OOF labels disagree")
    return left, right


def paired_prompt_cluster_bootstrap(
    candidate_probabilities: Any,
    reference_probabilities: Any,
    labels: Sequence[Any],
    prompt_ids: Sequence[Any],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired 50-prompt bootstrap with int64 hit aggregation and exact ties."""
    candidate = _bootstrap_probability_input(candidate_probabilities)
    reference = _bootstrap_probability_input(reference_probabilities)
    y = _as_labels(labels)
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    if candidate.shape != reference.shape or len(candidate) != len(y) or len(prompts) != len(y):
        raise ValueError("Bootstrap candidate, reference, labels, and prompts must align")
    if candidate.shape != (900, len(LABELS)):
        raise ValueError("R10 paired bootstrap is frozen to exactly 900 rows")
    if int(draws) != BOOTSTRAP_DRAWS or int(seed) != BOOTSTRAP_SEED:
        raise ValueError("R10 bootstrap is frozen to 2,000 draws and PCG64(20261207)")
    unique_prompts = np.asarray(sorted(set(prompts.tolist())), dtype=object)
    if len(unique_prompts) != 50:
        raise ValueError("Paired prompt-cluster bootstrap requires exactly 50 prompts")
    prompt_sizes = np.asarray([np.count_nonzero(prompts == prompt) for prompt in unique_prompts], dtype=np.int64)
    if not np.array_equal(prompt_sizes, np.full(50, 18, dtype=np.int64)):
        raise ValueError("R10 paired bootstrap requires 18 canonical rows per prompt")
    prompt_hit_delta = np.zeros(len(unique_prompts), dtype=np.int64)
    prompt_ll_delta = np.zeros(len(unique_prompts), dtype=np.float64)
    candidate_pred = np.argmax(candidate, axis=1)
    reference_pred = np.argmax(reference, axis=1)
    row_ll_candidate = -np.log(np.clip(candidate[np.arange(len(y)), y], EPS, 1.0))
    row_ll_reference = -np.log(np.clip(reference[np.arange(len(y)), y], EPS, 1.0))
    prompt_index = {name: position for position, name in enumerate(unique_prompts.tolist())}
    for row, prompt in enumerate(prompts.tolist()):
        position = prompt_index[prompt]
        prompt_hit_delta[position] += np.int64(candidate_pred[row] == y[row]) - np.int64(reference_pred[row] == y[row])
        prompt_ll_delta[position] += float(row_ll_candidate[row] - row_ll_reference[row])
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sampled = rng.integers(0, len(unique_prompts), size=(BOOTSTRAP_DRAWS, len(unique_prompts)), dtype=np.int64)
    draw_sha256 = _sha256_bytes(np.asarray(sampled, dtype="<i8").tobytes(order="C"))
    if np.array_equal(candidate, reference):
        return {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "prompt_count": 50,
            "frac_pos": 0.0,
            "frac_neg": 0.0,
            "frac_tie": 1.0,
            "tie_draws": BOOTSTRAP_DRAWS,
            "draws_sha256": draw_sha256,
            "hits_delta_ci_low": 0.0,
            "hits_delta_ci_high": 0.0,
            "ba_delta_ci_low": 0.0,
            "ba_delta_ci_high": 0.0,
            "ll_delta_ci_low": 0.0,
            "ll_delta_ci_high": 0.0,
            "mean_ba_delta": 0.0,
            "mean_ll_delta": 0.0,
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
    hits_delta = prompt_hit_delta[sampled].sum(axis=1, dtype=np.int64)
    ll_delta = prompt_ll_delta[sampled].sum(axis=1, dtype=np.float64)
    ba_draws = hits_delta.astype(np.float64) / 900.0
    ll_draws = ll_delta / 900.0
    positive = int(np.count_nonzero(hits_delta > 0))
    negative = int(np.count_nonzero(hits_delta < 0))
    ties = int(np.count_nonzero(hits_delta == 0))
    return {
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
        "prompt_count": 50,
        "frac_pos": float(positive / BOOTSTRAP_DRAWS),
        "frac_neg": float(negative / BOOTSTRAP_DRAWS),
        "frac_tie": float(ties / BOOTSTRAP_DRAWS),
        "tie_draws": ties,
        "draws_sha256": draw_sha256,
        "hits_delta_ci_low": float(np.quantile(hits_delta.astype(np.float64), 0.025, method="linear")),
        "hits_delta_ci_high": float(np.quantile(hits_delta.astype(np.float64), 0.975, method="linear")),
        "ba_delta_ci_low": float(np.quantile(ba_draws, 0.025, method="linear")),
        "ba_delta_ci_high": float(np.quantile(ba_draws, 0.975, method="linear")),
        "ll_delta_ci_low": float(np.quantile(ll_draws, 0.025, method="linear")),
        "ll_delta_ci_high": float(np.quantile(ll_draws, 0.975, method="linear")),
        "mean_ba_delta": float(prompt_hit_delta.sum(dtype=np.int64) / 900.0),
        "mean_ll_delta": float(prompt_ll_delta.sum(dtype=np.float64) / 900.0),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }


def _family_indices() -> np.ndarray:
    result = np.empty(len(LABELS), dtype=np.int64)
    for family_index, family in enumerate(FAMILY_NAMES):
        result[np.asarray(contracts.FAMILY_INDICES[family], dtype=np.int64)] = family_index
    return result


def _group_indices() -> np.ndarray:
    result = np.empty(len(LABELS), dtype=np.int64)
    for group_index, group in enumerate(GROUP_NAMES):
        result[np.asarray(contracts.GROUP_INDICES[group], dtype=np.int64)] = group_index
    return result


def _aggregate(probabilities: np.ndarray, groups: Mapping[str, Sequence[int]]) -> np.ndarray:
    return np.stack([probabilities[:, np.asarray(indices, dtype=np.int64)].sum(axis=1, dtype=np.float64) for indices in groups.values()], axis=1)


def _directional_targets(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    lookup = {name: LABEL_TO_INDEX[name] for name in LABELS}
    pairs = {
        "GLM↔Claude": (("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5")),
        "Gemini 3.8↔3.7/3.6/3.1Pro": (("gemini-3.8-flash",), ("gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.1-pro-preview")),
        "Terra↔Sol": (("gpt-5.6-terra",), ("gpt-5.6-sol",)),
        "Qwen↔GPT5.5": (("qwen3.8-max",), ("gpt-5.5",)),
    }
    result: dict[str, Any] = {}
    for name, (left_names, right_names) in pairs.items():
        left = np.asarray([lookup[label] for label in left_names], dtype=np.int64)
        right = np.asarray([lookup[label] for label in right_names], dtype=np.int64)
        selected = np.isin(y, np.concatenate((left, right)))
        left_to_right = int(np.sum(np.isin(y, left) & np.isin(pred, right)))
        right_to_left = int(np.sum(np.isin(y, right) & np.isin(pred, left)))
        count = int(selected.sum())
        result[name] = {
            "rows": count,
            "left_to_right_errors": left_to_right,
            "right_to_left_errors": right_to_left,
            "pair_accuracy": None if count == 0 else float(np.mean(y[selected] == pred[selected])),
        }
    return result


def _length_quartiles(frame: pd.DataFrame, y: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    if "length_quartile" not in frame:
        return {}
    bins = pd.to_numeric(frame["length_quartile"], errors="raise").to_numpy(dtype=np.int64)
    if ((bins < 1) | (bins > 4)).any():
        raise ValueError("Train-only S length assignments must use quartiles 1..4")
    result: dict[str, Any] = {}
    pred = np.argmax(probabilities, axis=1)
    for quartile in range(1, 5):
        mask = bins == quartile
        result[f"Q{quartile}"] = {
            "rows": int(mask.sum()),
            "hits": int(np.sum(mask & (pred == y))),
            "accuracy": None if not mask.any() else float(np.mean(pred[mask] == y[mask])),
        }
    return result


def _predictor_metrics(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    probabilities = _probability_columns(frame)
    if "label" not in frame:
        raise ValueError("Evaluation OOF must include canonical label values")
    y = _as_labels(frame["label"].tolist())
    pred = np.argmax(probabilities, axis=1)
    group_lookup = _group_indices()
    family_lookup = _family_indices()
    true_group, pred_group = group_lookup[y], group_lookup[pred]
    group_probs = _aggregate(probabilities, contracts.GROUP_INDICES)
    sum_group_pred = np.argmax(group_probs, axis=1)
    true_family, pred_family = family_lookup[y], family_lookup[pred]
    family_probs = _aggregate(probabilities, contracts.FAMILY_INDICES)
    ll = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], EPS, 1.0)).mean(dtype=np.float64))
    class_rows = np.bincount(y, minlength=18)
    recalls = np.divide(np.bincount(y[pred == y], minlength=18), class_rows, out=np.zeros(18, dtype=np.float64), where=class_rows > 0)
    predicted_counts = np.bincount(pred, minlength=18)
    true_positives = np.bincount(y[pred == y], minlength=18)
    precisions = np.divide(true_positives, predicted_counts, out=np.zeros(18, dtype=np.float64), where=predicted_counts > 0)
    matrix = confusion_matrix(y, pred, labels=np.arange(18)).astype(np.int64)
    mapped_confusion = confusion_matrix(true_group, pred_group, labels=np.arange(3)).astype(np.int64)
    sum_confusion = confusion_matrix(true_group, sum_group_pred, labels=np.arange(3)).astype(np.int64)
    family_confusion = confusion_matrix(true_family, pred_family, labels=np.arange(6)).astype(np.int64)
    ba18 = float(recalls.mean(dtype=np.float64))
    group_recalls = []
    for index in range(3):
        mask = true_group == index
        group_recalls.append(float(np.mean(pred_group[mask] == index)) if mask.any() else 0.0)
    top_order = np.argsort(-probabilities, axis=1, kind="stable")
    metrics = {
        "hits": int(np.sum(pred == y)),
        "balanced_accuracy_18": ba18,
        "six_family_accuracy": float(np.mean(pred_family == true_family)),
        "mapped_group_accuracy": float(np.mean(pred_group == true_group)),
        "sum_prob_group_accuracy": float(np.mean(sum_group_pred == true_group)),
        "three_group_macro_recall": float(np.mean(group_recalls)),
        "macro_f1": float(f1_score(y, pred, labels=np.arange(18), average="macro", zero_division=0)),
        "multi_class_log_loss": ll,
        "within_group_errors": int(np.sum((pred != y) & (pred_group == true_group))),
        "cross_group_errors": int(np.sum((pred != y) & (pred_group != true_group))),
        "within_family_errors": int(np.sum((pred != y) & (pred_family == true_family))),
        "cross_family_errors": int(np.sum((pred != y) & (pred_family != true_family))),
        "top3_oracle_acc": float(np.mean(np.any(top_order[:, :3] == y[:, None], axis=1))),
        "top5_oracle_acc": float(np.mean(np.any(top_order[:, :5] == y[:, None], axis=1))),
        "directional_targets": _directional_targets(y, pred),
        "length_quartiles": _length_quartiles(frame, y, probabilities),
        "rows": int(len(frame)),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    fold_metrics: dict[str, Any] = {}
    for fold in range(5):
        mask = frame["fold"].to_numpy(dtype=np.int64) == fold
        if not mask.any():
            fold_metrics[str(fold)] = {"hits": None, "balanced_accuracy_18": None, "multi_class_log_loss": None}
            continue
        fold_y, fold_pred = y[mask], pred[mask]
        fold_recalls = []
        for label_index in range(18):
            label_mask = fold_y == label_index
            if label_mask.any():
                fold_recalls.append(float(np.mean(fold_pred[label_mask] == label_index)))
        fold_metrics[str(fold)] = {
            "hits": int(np.sum(fold_y == fold_pred)),
            "balanced_accuracy_18": float(np.mean(fold_recalls)),
            "multi_class_log_loss": float(-np.log(np.clip(probabilities[mask][np.arange(mask.sum()), fold_y], EPS, 1.0)).mean(dtype=np.float64)),
        }
    class_records = []
    for index, label in enumerate(LABELS):
        class_records.append({
            "label": label,
            "hits": int(true_positives[index]),
            "rows": int(class_rows[index]),
            "recall": None if class_rows[index] == 0 else float(recalls[index]),
            "precision": None if predicted_counts[index] == 0 else float(precisions[index]),
            "predicted_count": int(predicted_counts[index]),
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        })
    confusion_payload: dict[str, Any] = {
        "labels": list(LABELS),
        "matrix": matrix.tolist(),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    group_payload: dict[str, Any] = {
        "mapped_group": {"labels": list(GROUP_NAMES), "matrix": mapped_confusion.tolist()},
        "sum_prob_group": {"labels": list(GROUP_NAMES), "matrix": sum_confusion.tolist()},
        "six_family": {"labels": list(FAMILY_NAMES), "matrix": family_confusion.tolist()},
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    router_columns = [f"router_prob_{index}" for index in range(3)]
    if set(router_columns).issubset(frame.columns):
        router_present = frame[router_columns].notna()
        if router_present.any().any() and not router_present.all().all():
            raise ValueError("Router probability columns must be complete for a predictor seed")
        if not router_present.all().all():
            router = None
        else:
            router = np.asarray(frame[router_columns], dtype=np.float64)
    else:
        router = None
    if router is not None:
        if router.shape != (len(frame), 3) or not np.isfinite(router).all():
            raise ValueError("Router probabilities must be a finite three-column matrix")
        router_pred = np.argmax(router, axis=1)
        group_payload["router_group"] = {
            "labels": list(GROUP_NAMES),
            "matrix": confusion_matrix(true_group, router_pred, labels=np.arange(3)).astype(np.int64).tolist(),
        }
    return metrics, {"per_fold": fold_metrics}, class_records, {"aggregate": confusion_payload, "group": group_payload}


def _control_pairs(model: str, registered: Mapping[str, Any]) -> list[str]:
    names = {str(item) for item in registered}
    anchors = {"r08_Row10_B8", "ref_C9", "ref_B8"}
    result = set(anchors & names) if model not in anchors else set()
    explicit: dict[str, tuple[str, ...]] = {
        "R10-H02_cond": ("R10-H00_cond", "R10-H01_cond", "R10-H03_cond", "R10-H04_cond"),
        "R10-P01": ("R10-P02", "R10-P02_uniform", "R10-P02_mean", "R10-H02_cond"),
        "R10-P02": ("R10-P01", "R10-P02_uniform", "R10-P02_mean", "R10-H02_cond"),
        "R10-P02_uniform": ("R10-P01",),
        "R10-P02_mean": ("R10-P02",),
        "R10-P03": ("R10-P01",),
        "R10-F01": ("r08_Row10_B8", "ref_C9"),
        "R10-F02": ("r08_Row10_B8", "ref_C9"),
        "R10-F03_joint": ("R10-F03_B0", "R10-F03_fixed"),
        "R10-F03": ("R10-F03_B0", "R10-F03_fixed"),
        "R10-S01": ("R10-S00", "R10-S00_cap", "R10-S02", "R10-S02_full", "R10-S03"),
    }
    result.update(set(explicit.get(model, ())) & names)
    return sorted(result)


def _first_seed_frame(
    predictors: Mapping[tuple[str, int], pd.DataFrame], model: str, seed: int
) -> pd.DataFrame | None:
    return predictors.get((model, int(seed)))


def _is_average_before_blend(frame: pd.DataFrame | None) -> bool:
    return bool(
        frame is not None
        and "estimand" in frame
        and frame["estimand"].astype(str).eq(
            "two_seed_average_conditionals_then_single_blend_alpha_0_5"
        ).all()
    )


def _validate_authoritative_oof(frames: Sequence[pd.DataFrame], authoritative_dev: pd.DataFrame) -> list[pd.DataFrame]:
    required = {"id", "prompt_id", "fold", "label"}
    if not required.issubset(authoritative_dev.columns) or len(authoritative_dev) != 900:
        raise ValueError("Authoritative R10 Dev frame is incomplete")
    truth = authoritative_dev.loc[:, ["id", "prompt_id", "fold", "label"]].copy()
    truth["id"] = truth["id"].astype(str)
    truth["prompt_id"] = truth["prompt_id"].astype(str)
    truth["fold"] = _integer_values(truth["fold"], "authoritative fold")
    truth["label"] = truth["label"].astype(str)
    if truth["id"].duplicated().any() or set(truth["fold"].unique()) != set(range(5)):
        raise ValueError("Authoritative Dev identity roster is invalid")
    expected = truth.sort_values("id", kind="stable").reset_index(drop=True)
    expected_by_fold = {
        fold: expected.loc[expected["fold"].eq(fold)].reset_index(drop=True)
        for fold in range(5)
    }
    validated: list[pd.DataFrame] = []
    for frame in frames:
        value = frame.copy()
        required_oof = {"id", "prompt_id", "fold", "model"}
        if not required_oof.issubset(value.columns):
            raise ValueError("Every production OOF must include id, prompt_id, fold and model")
        if value["model"].isna().any() or value["model"].astype(str).nunique() != 1:
            raise ValueError("One OOF parquet must contain exactly one predictor model")
        value["id"] = value["id"].astype(str)
        value["prompt_id"] = value["prompt_id"].astype(str)
        value["fold"] = _integer_values(value["fold"], "fold")
        if value["id"].duplicated().any():
            raise ValueError("OOF parquet contains duplicate row IDs")
        if len(value) == len(expected):
            expected_rows = expected
        elif len(value) == 180 and value["fold"].nunique() == 1:
            expected_rows = expected_by_fold[int(value["fold"].iloc[0])]
        else:
            raise ValueError("OOF artifact must contain one complete held-out fold or all 900 Dev rows")
        if set(value["id"]) != set(expected_rows["id"]):
            raise ValueError("OOF row IDs do not equal the frozen Dev roster for their fold")
        joined = value.merge(expected, on="id", how="left", suffixes=("", "_authoritative"), validate="one_to_one")
        if joined["prompt_id_authoritative"].isna().any():
            raise ValueError("OOF contains an ID outside frozen Dev-50")
        for field in ("prompt_id", "fold"):
            if not np.array_equal(joined[field].astype(str).to_numpy(), joined[f"{field}_authoritative"].astype(str).to_numpy()):
                raise ValueError(f"OOF {field} values disagree with frozen Dev-50 row identities")
        if "label" in joined and not np.array_equal(joined["label"].astype(str).to_numpy(), joined["label_authoritative"].astype(str).to_numpy()):
            raise ValueError("Persisted OOF labels disagree with frozen Dev-50 truth")
        value["label"] = joined["label_authoritative"].astype(str).to_numpy()
        validated.append(value)
    return validated


def evaluate_oof_frames(
    oof_frames: Iterable[pd.DataFrame],
    *,
    registry: Mapping[str, Any],
    project_root: str | pathlib.Path,
    runs_dir: str | pathlib.Path,
    research_dir: str | pathlib.Path,
    registry_sha256: str | None = None,
    split_sha256: str = contracts.R06_SPLIT_SHA256,
    resource_ledger_path: str | pathlib.Path | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    authoritative_dev: pd.DataFrame | None = None,
    producer_lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce every unified aggregate from canonical OOF tables."""
    root = pathlib.Path(project_root).resolve()
    run_root = pathlib.Path(runs_dir)
    if not run_root.is_absolute():
        run_root = root / run_root
    run_root = run_root.resolve()
    research_root = pathlib.Path(research_dir)
    if not research_root.is_absolute():
        research_root = root / research_root
    research_root = research_root.resolve()
    aggregate_names = (
        "metrics.csv", "per_fold.csv", "paired_bootstrap.csv", "per_class.csv",
        "aggregate_confusion.json", "group_confusion.json", "pair_diagnostics.json",
        "rerank_diagnostics.json", "mechanism_ablation.json", "CANDIDATES.json",
        "length_diagnostics.json", "capacity_audit.json", "nested_calibration.json",
        "provenance_dag.json", "oof_inventory.json", "report.json",
    )
    for name in aggregate_names:
        _preflight_output_path(research_root / name, root)
    ledger_path = pathlib.Path(resource_ledger_path) if resource_ledger_path is not None else run_root / "resource_ledger.json"
    _preflight_output_path(ledger_path, root)
    research_root.mkdir(parents=True, exist_ok=True)
    input_frames = list(oof_frames)
    diagnostics = diagnostics or {}
    track_s_diagnostics = diagnostics.get("track_s_diagnostics", {})
    length_bins = track_s_diagnostics.get("length_bins_by_id", {}) if isinstance(track_s_diagnostics, Mapping) else {}
    if isinstance(length_bins, Mapping) and length_bins:
        if set(map(str, length_bins)) != {str(value) for frame in input_frames for value in frame.get("id", pd.Series(dtype=str)).astype(str)}:
            raise ValueError("Train-only Track S length assignments do not cover the loaded OOF inventory")
        for frame in input_frames:
            frame["length_quartile"] = frame["id"].astype(str).map({str(key): int(value) for key, value in length_bins.items()})
    if authoritative_dev is not None:
        input_frames = _validate_authoritative_oof(input_frames, authoritative_dev)
    if not input_frames:
        raise ValueError("Unified evaluation needs at least one OOF table")
    combined = deduplicate_oof_frames(input_frames)
    predictors = _extract_predictor_frames(combined)
    model_names = sorted({name for name, _seed in predictors})
    if "r08_Row10_B8" not in model_names or "ref_C9" not in model_names or "ref_B8" not in model_names:
        raise ValueError("Evaluation requires Row10+B8, C9, and B8 frozen anchors")
    primary_reference = predictors.get(("r08_Row10_B8", PRIMARY_SEED))
    reference = primary_reference
    if reference is None:
        raise ValueError("Frozen Row10+B8 primary reference seed is missing")

    metric_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    confusion_output: dict[str, Any] = {}
    group_confusion_output: dict[str, Any] = {}
    model_metrics: dict[tuple[str, int], dict[str, Any]] = {}
    for (model, seed), frame in sorted(predictors.items()):
        metrics, folds, per_class, confusions = _predictor_metrics(frame)
        key = f"{model}|seed={seed}"
        model_metrics[(model, seed)] = metrics
        metric_rows.append({"model": model, "seed": seed, **metrics,
                            "per_fold_hits": {fold: record["hits"] for fold, record in folds["per_fold"].items()},
                            "per_fold_ba": {fold: record["balanced_accuracy_18"] for fold, record in folds["per_fold"].items()},
                            "per_fold_ll": {fold: record["multi_class_log_loss"] for fold, record in folds["per_fold"].items()}})
        for fold, fold_metrics in folds["per_fold"].items():
            fold_rows.append({"model": model, "seed": seed, "fold": int(fold), **fold_metrics,
                              "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE})
        for record in per_class:
            class_rows.append({"model": model, "seed": seed, **record})
        confusion_output[key] = confusions["aggregate"]
        group_confusion_output[key] = confusions["group"]

    bootstrap_rows: list[dict[str, Any]] = []
    for (model, seed), frame in sorted(predictors.items()):
        if model in {"r08_Row10_B8", "ref_C9", "ref_B8"} or model.endswith("_seed_child"):
            continue
        if model.endswith("_cond") and not _is_average_before_blend(predictors.get((model, seed))):
            continue
        candidate, reference_frame = _align_pair(frame, reference)
        y = candidate["label"].tolist()
        prompts = candidate["prompt_id"].tolist()
        names = _control_pairs(model, model_names)
        for control in names:
            if control in {"r08_Row10_B8", "ref_C9", "ref_B8"}:
                control_frame = predictors.get((control, PRIMARY_SEED))
                if control_frame is None:
                    continue
            else:
                control_frame = predictors.get((control, seed))
                if control_frame is None and control == "R10-F03_joint":
                    control_frame = predictors.get(("R10-F03", seed))
                if control_frame is None:
                    continue
            left, right = _align_pair(candidate, control_frame)
            bootstrap = paired_prompt_cluster_bootstrap(
                left, right, left["label"].tolist(), left["prompt_id"].tolist()
            )
            bootstrap_seed = int(bootstrap["seed"])
            bootstrap_fields = {key: value for key, value in bootstrap.items() if key != "seed"}
            bootstrap_rows.append({"model": model, "seed": int(seed), "bootstrap_seed": bootstrap_seed,
                                   "reference": control,
                                   "reference_seed": int(control_frame["seed"].iloc[0]),
                                   "delta_hits": int(model_metrics[(model, seed)]["hits"] - _predictor_metrics(control_frame)[0]["hits"]),
                                   "delta_log_loss": float(model_metrics[(model, seed)]["multi_class_log_loss"] - _predictor_metrics(control_frame)[0]["multi_class_log_loss"]),
                                   **bootstrap_fields})

    primary_estimand_frame = predictors.get(("R10-H02_cond", PRIMARY_SEED))
    primary_row = model_metrics.get(("R10-H02_cond", PRIMARY_SEED)) if _is_average_before_blend(primary_estimand_frame) else None
    primary_status = "COMPLETE" if primary_row is not None and primary_reference is not None else "INCOMPLETE / MISSING"
    child_model = "R10-H02_cond_seed_child"
    available_h02_seeds = sorted(seed for name, seed in model_metrics if name == child_model)
    second_seed = SECONDARY_SEED if SECONDARY_SEED in available_h02_seeds else None
    second = model_metrics.get((child_model, second_seed)) if second_seed is not None else None
    if primary_row is None or primary_reference is None:
        replication = {"status": "INCOMPLETE / MISSING", "primary_seed": PRIMARY_SEED,
                       "second_seed": second_seed, "required_reference_seed": PRIMARY_SEED,
                       "positive_direction": False}
    elif second is None:
        replication = {"status": "INCOMPLETE / MISSING", "primary_seed": PRIMARY_SEED,
                       "second_seed": None, "positive_direction": False}
    else:
        second_record = predictors[(child_model, int(second_seed))]
        _align_pair(second_record, reference)
        second_hits = int(model_metrics[(child_model, int(second_seed))]["hits"])
        reference_hits = int(_predictor_metrics(reference)[0]["hits"])
        distinct_seed = int(second_seed) != PRIMARY_SEED
        positive_direction = second_hits > reference_hits
        h_diagnostics = diagnostics.get("track_h_diagnostics", {})
        fold_diagnostics = h_diagnostics.get("folds", {}) if isinstance(h_diagnostics, Mapping) else {}
        seed_provenance = []
        for fold in range(5):
            fold_entry = fold_diagnostics.get(str(fold), {}) if isinstance(fold_diagnostics, Mapping) else {}
            arm_entry = fold_entry.get("R10-H02", {}) if isinstance(fold_entry, Mapping) else {}
            artifacts = arm_entry.get("fit_artifacts", {}) if isinstance(arm_entry, Mapping) else {}
            children = artifacts.get("seed_weights_sha256", []) if isinstance(artifacts, Mapping) else []
            if children and (not isinstance(children, list) or len(children) != 2):
                raise ValueError("Track H seed-child provenance must contain exactly two seed records")
            if children:
                child_seeds = [item.get("base_seed") if isinstance(item, Mapping) else None for item in children]
                child_hashes = [item.get("sha256") if isinstance(item, Mapping) else None for item in children]
                child_effective = [item.get("effective_seed") if isinstance(item, Mapping) else None for item in children]
                child_invariant = [item.get("fold_invariant", False) if isinstance(item, Mapping) else None for item in children]
                expected_effective = []
                for base_seed, invariant in zip(child_seeds, child_invariant, strict=True):
                    if isinstance(base_seed, int) and not isinstance(base_seed, bool) and isinstance(invariant, bool):
                        expected_effective.append(base_seed if invariant else base_seed + 10 * fold)
                    else:
                        expected_effective.append(None)
                if (set(child_seeds) != {PRIMARY_SEED, SECONDARY_SEED}
                        or len(set(child_seeds)) != 2
                        or child_effective != expected_effective
                        or any(not isinstance(item, Mapping)
                               or item.get("seed") != item.get("effective_seed")
                               or not isinstance(item.get("fold_invariant", False), bool)
                               for item in children)
                        or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                               for value in child_hashes)
                        or len(set(child_hashes)) != 2):
                    raise ValueError("Track H seed-child provenance has invalid base/effective seeds or SHA-256 digests")
                child_rows = [predictors.get((child_model, seed)) for seed in (PRIMARY_SEED, SECONDARY_SEED)]
                if any(frame is None or not frame.get("estimand", pd.Series(dtype=str)).astype(str).eq(
                        "single_seed_conditional_child").all()
                       or not _seed_child_frame_valid(frame, seed)
                       for frame, seed in zip(child_rows, (PRIMARY_SEED, SECONDARY_SEED), strict=True)):
                    raise ValueError("Track H seed-child OOF artifacts are missing or mislabeled")
            seed_provenance.append(bool(children) and len(children) == 2)
        provenance_verified = bool(
            isinstance(producer_lineage, Mapping)
            and producer_lineage.get("status") == "COMPLETE"
            and len(fold_diagnostics) == 5
            and all(isinstance(fold_diagnostics.get(str(fold)), Mapping) for fold in range(5))
            and all(seed_provenance)
        )
        primary_child = model_metrics.get((child_model, PRIMARY_SEED))
        replication_pass = (distinct_seed and primary_child is not None and positive_direction
                            and provenance_verified)
        replication = {"status": "PASS" if replication_pass else "INCOMPLETE / MISSING" if not provenance_verified else "FAIL",
                       "primary_seed": PRIMARY_SEED, "second_seed": int(second_seed),
                       "distinct_seed": bool(distinct_seed), "second_seed_hits": second_hits,
                       "reference_hits": reference_hits, "positive_direction": bool(positive_direction),
                       "provenance_verified": provenance_verified, "required_second_seed": SECONDARY_SEED}

    primary_contrast: dict[str, Any] = {"status": primary_status, "model": "R10-H02_cond",
                                       "reference": "r08_Row10_B8", "required_seed": PRIMARY_SEED,
                                       "estimand": "two_seed_average_conditionals_then_single_blend_alpha_0_5",
                                       "required_reference_seed": PRIMARY_SEED,
                                       "replication_gate": replication}
    if primary_status == "COMPLETE":
        base = _predictor_metrics(primary_reference)[0]
        primary_contrast.update({"hits": int(primary_row["hits"]), "reference_hits": int(base["hits"]),
                                 "delta_hits": int(primary_row["hits"] - base["hits"]),
                                 "delta_log_loss": float(primary_row["multi_class_log_loss"] - base["multi_class_log_loss"])})

    p_diagnostics = diagnostics.get("track_p_diagnostics", {})
    gate_metrics = dict(model_metrics)
    for conditional_name in ("R10-H00_cond", "R10-H01_cond", "R10-H02_cond", "R10-H03_cond", "R10-H04_cond"):
        if not _is_average_before_blend(predictors.get((conditional_name, PRIMARY_SEED))):
            gate_metrics.pop((conditional_name, PRIMARY_SEED), None)
    track_gates = _track_gates(gate_metrics, primary_contrast, replication, p_diagnostics)
    pair_diagnostics = _aggregate_track_p_diagnostics(p_diagnostics)
    rerank_diagnostics = _aggregate_rerank_diagnostics(p_diagnostics, predictors)
    primary_bootstrap = next((row for row in bootstrap_rows
                              if row["model"] == "R10-H02_cond" and row["seed"] == PRIMARY_SEED
                              and row["reference"] == "r08_Row10_B8"), None)
    h02_mechanism_pass = bool(track_gates.get("H02_cond")) and all(
        value.get("status") == "PASS" for value in track_gates["H02_cond"].values()
    )
    primary_ci_low = None if primary_bootstrap is None else float(primary_bootstrap["ba_delta_ci_low"])
    strong_promotion_pass = bool(
        primary_row is not None
        and int(primary_row["hits"]) >= 423
        and float(primary_row["multi_class_log_loss"] - _predictor_metrics(reference)[0]["multi_class_log_loss"]) <= 0.02
        and primary_ci_low is not None and primary_ci_low > 0.0
        and h02_mechanism_pass
        and replication.get("status") == "PASS"
    )
    ablation = {
        "primary_contrast": primary_contrast,
        "track_gates": track_gates,
        "primary_promotion": _promotion_verdict(primary_row if primary_reference is not None else None, _predictor_metrics(reference)[0], registry, None),
        "practical_promotion": _promotion_verdict(primary_row if primary_reference is not None else None, _predictor_metrics(reference)[0], registry, "practical"),
        "strong_promotion": {
            **_promotion_verdict(primary_row if primary_reference is not None else None, _predictor_metrics(reference)[0], registry, "strong"),
            "status": "PASS" if strong_promotion_pass else "FAIL",
            "ba_delta_ci_low": primary_ci_low,
            "mechanism_pass": h02_mechanism_pass,
            "second_seed_pass": replication.get("status") == "PASS",
        },
        "parameter_qualifications": {
            "H00": {"total_trainable_per_seed": 15453, "active_conditional_per_seed": 15453,
                    "qualification": "The flat H00 conditional path uses its full 15,453 trainable parameters."},
            "H02": {"total_trainable_per_seed": 15453, "active_conditional_per_seed": 14562,
                    "qualification": "The H02 conditional path bypasses the 891-parameter router; report total and active-conditional counts separately."},
            "H04_cond": {"qualification": "H04 is a seeded random-partition system control; it does not qualify as a vendor or semantically mapped partition."},
        },
        "diagnostic_inventory": {
            name: bool(name in diagnostics)
            for name in ("replay_diagnostics", "track_f_fixed_diagnostics", "track_h_diagnostics",
                         "track_p_diagnostics", "track_s_diagnostics", "track_f_nested_dag")
        },
        "f03_provenance_verification": diagnostics.get("track_f_nested_dag", {}).get("provenance_verification"),
        "f03_complementarity_gate": diagnostics.get("track_f_nested_dag", {}).get("complementarity_gate"),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    candidate_records = []
    for key, metrics in model_metrics.items():
        model, seed = key
        if model in {"ref_7g", "ref_B8", "ref_C9", "r08_Row10_B8", "r08_Row06_B8"} or model.endswith("_seed_child"):
            continue
        if model.endswith("_cond") and not _is_average_before_blend(predictors.get((model, seed))):
            continue
        reference_hits = int(_predictor_metrics(reference)[0]["hits"])
        delta_hits = int(metrics["hits"] - reference_hits)
        delta_ll = float(metrics["multi_class_log_loss"] - _predictor_metrics(reference)[0]["multi_class_log_loss"])
        practical = metrics["hits"] >= 420 and delta_hits >= 9 and delta_ll <= 0.02
        paired_row = next((row for row in bootstrap_rows if row["model"] == model and row["seed"] == seed
                           and row["reference"] == "r08_Row10_B8"), None)
        ci_low = None if paired_row is None else float(paired_row["ba_delta_ci_low"])
        second_model = "R10-H02_cond_seed_child" if model == "R10-H02_cond" else model
        second_candidate = model_metrics.get((second_model, SECONDARY_SEED)) if seed == PRIMARY_SEED else None
        candidate_replication = bool(
            replication.get("status") == "PASS" if model == "R10-H02_cond"
            else second_candidate is not None and int(second_candidate["hits"]) > reference_hits
        )
        mechanism_status = False
        if model == "R10-H02_cond":
            mechanism_status = h02_mechanism_pass
        elif model == "R10-P02":
            mechanism_status = track_gates.get("P02", {}).get("combined_gate", {}).get("status") == "PASS"
        elif model == "R10-F03":
            mechanism_status = all(item.get("status") == "PASS" for item in track_gates.get("F03_joint", {}).values())
        strong_candidate = bool(metrics["hits"] >= 423 and delta_ll <= 0.02 and ci_low is not None and ci_low > 0.0
                                and mechanism_status and candidate_replication)
        candidate_records.append({"model": model, "seed": seed, "hits": int(metrics["hits"]),
                                  "delta_hits_vs_Row10_B8": delta_hits, "delta_log_loss_vs_Row10_B8": delta_ll,
                                  "practical_gate": "PASS" if practical else "FAIL",
                                  "strong_gate": "PASS" if strong_candidate else "FAIL",
                                  "ba_delta_ci_low": ci_low,
                                  "mechanism_pass": mechanism_status,
                                  "second_seed_pass": candidate_replication,
                                  "scope_tag": contracts.SCOPE_TAG,
                                  "submission_clearance": contracts.SUBMISSION_CLEARANCE})
    candidate_records.sort(key=lambda row: (-row["hits"], row["delta_log_loss_vs_Row10_B8"], row["model"], row["seed"]))
    candidate_payload = {
        "ranked_candidates": candidate_records,
        "frozen_anchors": {name: model_metrics[(name, min(seed for model, seed in model_metrics if model == name))]
                           for name in ("ref_7g", "ref_B8", "ref_C9", "r08_Row10_B8", "r08_Row06_B8")
                           if any(model == name for model, _seed in model_metrics)},
        "practical_gate": {"min_hits": 420, "min_delta_hits": 9, "max_delta_log_loss": 0.02},
        "strong_gate": {"min_hits": 423, "max_delta_log_loss": 0.02},
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }

    out = research_root
    aggregate_files: dict[str, bytes] = {}
    aggregate_files["metrics.csv"] = _csv_payload(metric_rows)
    aggregate_files["per_fold.csv"] = _csv_payload(fold_rows)
    aggregate_files["paired_bootstrap.csv"] = _csv_payload(bootstrap_rows, empty_columns=(
        "model", "seed", "bootstrap_seed", "reference", "reference_seed", "delta_hits", "delta_log_loss",
        "draws", "frac_pos", "frac_neg", "frac_tie", "tie_draws", "draws_sha256",
        "hits_delta_ci_low", "hits_delta_ci_high", "ba_delta_ci_low", "ba_delta_ci_high",
        "ll_delta_ci_low", "ll_delta_ci_high", "mean_ba_delta", "mean_ll_delta",
        "scope_tag", "submission_clearance",
    ))
    aggregate_files["per_class.csv"] = _csv_payload(class_rows)
    aggregate_files["aggregate_confusion.json"] = _canonical_json(confusion_output) + b"\n"
    aggregate_files["group_confusion.json"] = _canonical_json(group_confusion_output) + b"\n"
    aggregate_files["pair_diagnostics.json"] = _canonical_json(pair_diagnostics) + b"\n"
    aggregate_files["rerank_diagnostics.json"] = _canonical_json(rerank_diagnostics) + b"\n"
    aggregate_files["mechanism_ablation.json"] = _canonical_json(ablation) + b"\n"
    aggregate_files["CANDIDATES.json"] = _canonical_json(candidate_payload) + b"\n"
    track_s = diagnostics.get("track_s_diagnostics", {})
    track_h = diagnostics.get("track_h_diagnostics", {})
    track_f = diagnostics.get("track_f_nested_dag", {})
    aggregate_files["length_diagnostics.json"] = _canonical_json({
        "folds": _jsonable(track_s.get("folds", {})) if isinstance(track_s, Mapping) else {},
        "quartiles_by_predictor": {row["model"] + "|seed=" + str(row["seed"]): row.get("length_quartiles", {}) for row in metric_rows},
        "length_bins_by_id": _jsonable(track_s.get("length_bins_by_id", {})) if isinstance(track_s, Mapping) else {},
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }) + b"\n"
    aggregate_files["capacity_audit.json"] = _canonical_json({
        "track_h_folds": _jsonable(track_h.get("folds", {})) if isinstance(track_h, Mapping) else {},
        "track_s_folds": _jsonable(track_s.get("folds", {})) if isinstance(track_s, Mapping) else {},
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }) + b"\n"
    aggregate_files["nested_calibration.json"] = _canonical_json({
        "calibrations": _jsonable(track_f.get("calibrations", [])) if isinstance(track_f, Mapping) else [],
        "per_fold_metrics": _jsonable(track_f.get("per_fold_metrics", {})) if isinstance(track_f, Mapping) else {},
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }) + b"\n"
    aggregate_files["provenance_dag.json"] = _canonical_json({
        "provenance_dag": _jsonable(track_f.get("provenance_dag", {})) if isinstance(track_f, Mapping) else {},
        "provenance_verification": _jsonable(track_f.get("provenance_verification", {})) if isinstance(track_f, Mapping) else {},
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }) + b"\n"
    digests: dict[str, str] = {}
    for name, payload in aggregate_files.items():
        _assert_payload_has_no_host_paths(payload)
        _write_idempotent(out / name, payload, project_root=root)
        digests[contracts.to_project_relative_posix(out / name, project_root=root)] = _sha256_bytes(payload)
    inventory = [{"model": model, "seed": seed, "rows": len(frame),
                  "ids_sha256": _sha256_bytes("\n".join(frame["id"].astype(str)).encode("utf-8"))}
                 for (model, seed), frame in sorted(predictors.items())]
    inventory_payload = _canonical_json({"predictors": inventory,
                                         "scope_tag": contracts.SCOPE_TAG,
                                         "submission_clearance": contracts.SUBMISSION_CLEARANCE}) + b"\n"
    _assert_payload_has_no_host_paths(inventory_payload)
    _write_idempotent(out / "oof_inventory.json", inventory_payload, project_root=root)
    inventory_sha = _sha256_bytes(inventory_payload)
    digests[contracts.to_project_relative_posix(out / "oof_inventory.json", project_root=root)] = inventory_sha
    numerical = contracts.capture_numerical_environment()
    registry_sha = registry_sha256 or _sha256_bytes(_canonical_json(registry))
    ledger_path = pathlib.Path(resource_ledger_path) if resource_ledger_path is not None else run_root / "resource_ledger.json"
    ledger_path = ledger_path.resolve()
    ledger_relative = contracts.to_project_relative_posix(ledger_path, project_root=root)
    report_payload: dict[str, Any] = {
        "status": "COMPLETE" if primary_status == "COMPLETE" and isinstance(producer_lineage, Mapping) and producer_lineage.get("status") == "COMPLETE" else "INCOMPLETE",
        "primary_contrast": primary_contrast,
        "aggregate_sha256": digests,
        "numerical_environment": numerical["environment"],
        "numerical_environment_sha256": numerical["sha256"],
        "oof_inventory_sha256": inventory_sha,
        "split_sha256": str(split_sha256),
        "registry_sha256": str(registry_sha),
        "producer_lineage": _jsonable(producer_lineage or {"status": "UNVERIFIED"}),
        "resource_ledger_path": ledger_relative,
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    _assert_serialized_paths_are_relative(report_payload)
    report_bytes = _canonical_json(report_payload) + b"\n"
    _assert_payload_has_no_host_paths(report_bytes)
    _write_idempotent(out / "report.json", report_bytes, project_root=root)
    return {"metrics": pd.DataFrame(metric_rows), "primary_contrast": primary_contrast,
            "replication_gate": replication, "outputs": sorted([*aggregate_files, "oof_inventory.json", "report.json"]),
            "report": report_payload}


def _csv_payload(rows: Sequence[Mapping[str, Any]], *, empty_columns: Sequence[str] = ()) -> bytes:
    if not rows:
        if not empty_columns:
            return b"\n"
        return (",".join(str(column) for column in empty_columns) + "\n").encode("utf-8")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        native = {key: json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else _jsonable(value) for key, value in row.items()}
        writer.writerow(native)
    return buffer.getvalue().encode("utf-8")


def _write_idempotent(path: pathlib.Path, payload: bytes, *, project_root: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _validated_artifact(path, project_root, must_exist=False)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        existing = _read_validated(path, project_root)
        if existing != payload:
            raise FileExistsError(f"Immutable R10 aggregate differs at {path.name}")


def _promotion_verdict(candidate: Mapping[str, Any] | None, reference: Mapping[str, Any], registry: Mapping[str, Any], gate_name: str | None) -> dict[str, Any]:
    if candidate is None:
        return {"status": "INCOMPLETE / MISSING", "required_seed": PRIMARY_SEED}
    delta_hits = int(candidate["hits"] - reference["hits"])
    delta_ll = float(candidate["multi_class_log_loss"] - reference["multi_class_log_loss"])
    if gate_name is None:
        gate_name = "practical"
    gates = registry.get("promotion_gates", {}).get(gate_name, {})
    if gate_name == "practical":
        passed = candidate["hits"] >= int(gates.get("min_hits", 420)) and delta_hits >= int(gates.get("min_delta_hits", 9)) and delta_ll <= float(gates.get("max_delta_ll", 0.02))
    else:
        passed = candidate["hits"] >= int(gates.get("min_hits", 423)) and delta_ll <= float(gates.get("max_delta_ll", 0.02))
    return {"status": "PASS" if passed else "FAIL", "seed": PRIMARY_SEED,
            "hits": int(candidate["hits"]), "delta_hits": delta_hits, "delta_log_loss": delta_ll}


def _track_gates(
    metrics: Mapping[tuple[str, int], Mapping[str, Any]],
    primary: Mapping[str, Any],
    replication: Mapping[str, Any],
    track_p: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    def compare(
        left: str,
        right: str,
        *,
        min_hits: int = 0,
        max_ll: float = math.inf,
        strict_ll_improvement: bool = False,
    ) -> dict[str, Any]:
        a = metrics.get((left, PRIMARY_SEED))
        b = metrics.get((right, PRIMARY_SEED))
        if a is None or b is None:
            return {"status": "INCOMPLETE / MISSING", "left": left, "right": right}
        delta_hits = int(a["hits"] - b["hits"])
        delta_ll = float(a["multi_class_log_loss"] - b["multi_class_log_loss"])
        passes_ll = delta_ll < 0.0 if strict_ll_improvement else delta_ll <= max_ll
        return {"status": "PASS" if delta_hits >= min_hits and passes_ll else "FAIL",
                "left": left, "right": right, "delta_hits": delta_hits, "delta_log_loss": delta_ll}

    anchors = ("r08_Row10_B8", "ref_C9", "ref_B8")
    p01_controls = ("R10-P02", "R10-P02_uniform", "R10-P02_mean", "R10-H02_cond", *anchors)
    p02_controls = ("R10-P01", "R10-P02_uniform", "R10-P02_mean", "R10-H02_cond", *anchors)
    p02 = metrics.get(("R10-P02", PRIMARY_SEED))
    p01 = metrics.get(("R10-P01", PRIMARY_SEED))
    h02 = metrics.get(("R10-H02_cond", PRIMARY_SEED))
    uniform = metrics.get(("R10-P02_uniform", PRIMARY_SEED))
    mean_control = metrics.get(("R10-P02_mean", PRIMARY_SEED))
    nonconstant_groups: set[str] = set()
    if isinstance(track_p, Mapping):
        for fold in track_p.get("folds", {}).values():
            values = fold.get("P02_reliability_nonconstant_by_group", {}) if isinstance(fold, Mapping) else {}
            if isinstance(values, Mapping):
                nonconstant_groups.update(str(name) for name, enabled in values.items() if bool(enabled))
    p02_requirements: dict[str, Any]
    if p02 is None or p01 is None or h02 is None or uniform is None or mean_control is None:
        p02_requirements = {"status": "INCOMPLETE / MISSING", "nonconstant_reliability_groups": sorted(nonconstant_groups)}
    else:
        d_hits = int(p02["hits"] - p01["hits"])
        ll_deltas = {
            "vs_P01": float(p02["multi_class_log_loss"] - p01["multi_class_log_loss"]),
            "vs_P02_uniform": float(p02["multi_class_log_loss"] - uniform["multi_class_log_loss"]),
            "vs_P02_mean": float(p02["multi_class_log_loss"] - mean_control["multi_class_log_loss"]),
        }
        h02_delta_ll = float(p02["multi_class_log_loss"] - h02["multi_class_log_loss"])
        checks = {
            "delta_hits_at_least_5_vs_P01": d_hits >= 5,
            "strict_log_loss_decrease_vs_controls": all(value < 0.0 for value in ll_deltas.values()),
            "hits_at_least_H02": int(p02["hits"]) >= int(h02["hits"]),
            "log_loss_within_0_02_of_H02": h02_delta_ll <= 0.02,
            "nonconstant_reliability_at_least_one_group": bool(nonconstant_groups),
        }
        p02_requirements = {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "delta_hits_vs_P01": d_hits,
            "log_loss_deltas_vs_controls": ll_deltas,
            "delta_log_loss_vs_H02_cond": h02_delta_ll,
            "nonconstant_reliability_groups": sorted(nonconstant_groups),
            "checks": checks,
        }

    return {
        "H02_cond": {control: compare("R10-H02_cond", control, min_hits=1, max_ll=0.02) for control in ("R10-H00_cond", "R10-H01_cond", "R10-H03_cond", "R10-H04_cond")},
        "P01": {f"vs_{control}": compare("R10-P01", control) for control in p01_controls},
        "P02": {
            **{f"vs_{control}": compare("R10-P02", control) for control in p02_controls},
            "combined_gate": p02_requirements,
        },
        "P03": {"vs_P01": compare("R10-P03", "R10-P01")},
        "F01": {"vs_Row10_B8": compare("R10-F01", "r08_Row10_B8"), "vs_C9": compare("R10-F01", "ref_C9")},
        "F02": {"vs_Row10_B8": compare("R10-F02", "r08_Row10_B8"), "vs_C9": compare("R10-F02", "ref_C9")},
        "F03_joint": {
            "vs_refit_b0": compare("R10-F03", "R10-F03_B0", strict_ll_improvement=True),
            "vs_fixed_a1_b0": compare("R10-F03", "R10-F03_fixed", strict_ll_improvement=True),
        },
        "S01": {control: compare("R10-S01", control) for control in ("R10-S00", "R10-S00_cap", "R10-S02", "R10-S02_full", "R10-S03")},
        "second_seed_replication": replication,
        "primary_status": primary.get("status"),
    }


def _aggregate_track_p_diagnostics(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value.get("folds"):
        return {"status": "NO_TRACK_P_DIAGNOSTICS", "models": {}, "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE}

    def weighted_mean(records: Sequence[Mapping[str, Any]], value_key: str, weight_key: str) -> float | None:
        valid = [(float(row[value_key]), float(row.get(weight_key, 0))) for row in records
                 if row.get(value_key) is not None and math.isfinite(float(row[value_key]))]
        denominator = sum(weight for _number, weight in valid)
        if not valid:
            return None
        if denominator <= 0.0:
            return float(np.mean([number for number, _weight in valid], dtype=np.float64))
        return float(sum(number * weight for number, weight in valid) / denominator)

    def pooled_rms(records: Sequence[Mapping[str, Any]], value_key: str, weight_key: str) -> float | None:
        valid = [(float(row[value_key]), float(row.get(weight_key, 0))) for row in records
                 if row.get(value_key) is not None and math.isfinite(float(row[value_key]))]
        if not valid:
            return None
        denominator = sum(weight for _number, weight in valid)
        if denominator <= 0.0:
            return float(np.sqrt(np.mean([number * number for number, _weight in valid], dtype=np.float64)))
        return float(np.sqrt(sum(number * number * weight for number, weight in valid) / denominator))

    fold_items = sorted(value["folds"].items(), key=lambda item: int(item[0]))
    model_outputs: dict[str, Any] = {}
    for model_name in ("P01", "P02"):
        fold_records = [(int(fold), payload[model_name]) for fold, payload in fold_items
                        if isinstance(payload, Mapping) and isinstance(payload.get(model_name), Mapping)]
        if not fold_records:
            continue
        by_edge: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
        for fold, record in fold_records:
            for edge in record.get("edges", []):
                if isinstance(edge, Mapping):
                    edge_key = ",".join(str(index) for index in edge.get("edge", ()))
                    by_edge[edge_key].append((fold, edge))
        edges: list[dict[str, Any]] = []
        for edge_key, entries in sorted(by_edge.items(), key=lambda item: tuple(int(x) for x in item[0].split(","))):
            records = [record for _fold, record in entries]
            edge_pair = [int(part) for part in edge_key.split(",")]
            edges.append({
                "edge": edge_pair,
                "group": records[0].get("group"),
                "outer_folds": [fold for fold, _record in entries],
                "train_rows_total": int(sum(int(row.get("train_rows", 0)) for row in records)),
                "class_i_rows_total": int(sum(int(row.get("class_i_rows", 0)) for row in records)),
                "class_j_rows_total": int(sum(int(row.get("class_j_rows", 0)) for row in records)),
                "official_rows_total": int(sum(int(row.get("official_rows", 0)) for row in records)),
                "external_rows_total": int(sum(int(row.get("external_rows", 0)) for row in records)),
                "class_i_weight_mean": float(np.mean([float(row.get("class_i_weight", 0.0)) for row in records], dtype=np.float64)),
                "class_j_weight_mean": float(np.mean([float(row.get("class_j_weight", 0.0)) for row in records], dtype=np.float64)),
                "kish_ess_rows_mean": float(np.mean([float(row["kish_ess_rows"]) for row in records], dtype=np.float64)),
                "kish_ess_source_qualified_prompts_mean": float(np.mean(
                    [float(row["kish_ess_source_qualified_prompts"]) for row in records
                     if row.get("kish_ess_source_qualified_prompts") is not None], dtype=np.float64
                )) if any(row.get("kish_ess_source_qualified_prompts") is not None for row in records) else None,
                "heldout_true_pair_rows_total": int(sum(int(row.get("heldout_true_pair_rows", 0)) for row in records)),
                "heldout_binary_balanced_accuracy_weighted": weighted_mean(records, "heldout_binary_balanced_accuracy", "heldout_true_pair_rows"),
                "heldout_binary_auc_weighted": weighted_mean(records, "heldout_binary_auc", "heldout_true_pair_rows"),
                "within_group_false_positives_total": int(sum(int(row.get("within_group_false_positives", 0)) for row in records)),
                "weighted_coupling_residual_rms_pooled": pooled_rms(records, "weighted_coupling_residual_rms", "heldout_true_pair_rows"),
            })
        triangle_records = [record.get("triangles", {}) for _fold, record in fold_records]
        residual_records = [record.get("weighted_coupling_residual_rms_by_group", {}) for _fold, record in fold_records]
        parameter_count = int(fold_records[0][1].get("parameter_count", 0))
        model_outputs[model_name] = {
            "fold_count": len(fold_records),
            "parameter_count_per_fit": parameter_count,
            "parameter_count_across_outer_fits": parameter_count * len(fold_records),
            "training_rows_mean": float(np.mean([int(record.get("training_rows", 0)) for _fold, record in fold_records], dtype=np.float64)),
            "heldout_rows_total": int(sum(int(record.get("heldout_rows", 0)) for _fold, record in fold_records)),
            "edges": edges,
            "triangles": {
                "triangle_count": max((int(record.get("triangle_count", 0)) for record in triangle_records), default=0),
                "unweighted_rms_by_fold": {str(fold): record.get("unweighted_rms") for (fold, _), record in zip(fold_records, triangle_records, strict=True)},
                "unweighted_rms_mean": float(np.mean([float(record["unweighted_rms"]) for record in triangle_records
                                                       if record.get("unweighted_rms") is not None], dtype=np.float64))
                    if any(record.get("unweighted_rms") is not None for record in triangle_records) else None,
                "weighted_rms_mean": float(np.mean([float(record["weighted_rms"]) for record in triangle_records
                                                     if record.get("weighted_rms") is not None], dtype=np.float64))
                    if any(record.get("weighted_rms") is not None for record in triangle_records) else None,
            },
            "weighted_coupling_residual_rms_by_group_mean": {
                str(group): float(np.sqrt(np.mean([float(record[group]) ** 2 for record in residual_records
                                                    if record.get(group) is not None], dtype=np.float64)))
                if any(record.get(group) is not None for record in residual_records) else None
                for group in GROUP_NAMES
            },
            "within_group_false_positives_total": int(sum(int(record.get("within_group_false_positives", 0)) for _fold, record in fold_records)),
        }
    return {"status": "COMPLETE", "models": model_outputs,
            "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE}


def _aggregate_rerank_diagnostics(track_p: Any, predictors: Mapping[tuple[str, int], pd.DataFrame]) -> dict[str, Any]:
    if isinstance(track_p, Mapping) and track_p.get("rerank_diagnostics"):
        return _jsonable(track_p["rerank_diagnostics"])
    return {"status": "NO_RERANK_DIAGNOSTICS", "models": [name for name, _seed in predictors if name.startswith("R10-P")],
            "top3_coverage": None, "active_rerank_fraction": None, "out_of_set_fallback_rate": None,
            "rescues_vs_p0": None, "losses_vs_p0": None, "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE}


def _discover_oof_paths(runs_dir: pathlib.Path, project_root: pathlib.Path) -> list[pathlib.Path]:
    paths = sorted((runs_dir / "oof").rglob("*.parquet"), key=lambda path: path.as_posix())
    return [_validated_artifact(path, project_root, must_exist=True) for path in paths]


def _load_oof_directory(runs_dir: pathlib.Path, project_root: pathlib.Path, paths: Sequence[pathlib.Path] | None = None) -> list[pd.DataFrame]:
    paths = _discover_oof_paths(runs_dir, project_root) if paths is None else list(paths)
    frames: list[pd.DataFrame] = []
    for path in paths:
        safe = _validated_artifact(path, project_root, must_exist=True)
        frame = pd.read_parquet(safe)
        relative = pathlib.PurePosixPath(contracts.to_project_relative_posix(safe, project_root=project_root))
        components = relative.parts
        if "oof" not in components:
            raise ValueError("Discovered OOF parquet is outside the canonical OOF directory")
        offset = components.index("oof")
        if len(components) != offset + 4 or not components[offset + 2].startswith("seed-"):
            raise ValueError("Discovered OOF parquet path does not carry model, seed and fold identity")
        try:
            expected_seed = int(components[offset + 2].removeprefix("seed-"))
            expected_fold = int(safe.stem.removeprefix("fold-"))
        except ValueError as exc:
            raise ValueError("Discovered OOF parquet path has malformed seed or fold") from exc
        if safe.name != f"fold-{expected_fold}.parquet" or not {"model", "seed", "fold"}.issubset(frame.columns):
            raise ValueError("OOF parquet identity columns are missing or malformed")
        model_values = frame["model"].astype(str)
        seed_values = _integer_values(frame["seed"], "seed")
        fold_values = _integer_values(frame["fold"], "fold")
        if (model_values.nunique() != 1 or model_values.iloc[0] != components[offset + 1]
                or np.unique(seed_values).size != 1 or int(seed_values[0]) != expected_seed
                or np.unique(fold_values).size != 1 or int(fold_values[0]) != expected_fold):
            raise ValueError("OOF row model, seed or fold disagrees with its artifact path")
        frames.append(frame)
    return frames


def _load_diagnostics(
    runs_dir: pathlib.Path,
    project_root: pathlib.Path,
    bound_paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name in _STAGE_DIAGNOSTICS.values():
        key = name.removesuffix(".json")
        if bound_paths is not None:
            relative = bound_paths.get(key)
            if relative is None:
                continue
            path = project_root.joinpath(*pathlib.PurePosixPath(relative).parts)
        else:
            path = runs_dir / "diagnostics" / name
        try:
            payload = _read_validated(path, project_root)
        except (ValueError, FileNotFoundError):
            continue
        values[name.removesuffix(".json")] = json.loads(payload.decode("utf-8"))
    return values


def _load_producer_lineage(
    runs_dir: pathlib.Path, project_root: pathlib.Path, *, registry_sha256: str,
    references: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    stage_parents = {
        "replay": (),
        "track_f_fixed": ("replay",),
        "track_h": ("replay",),
        "track_p": ("replay", "track_h"),
        "track_s": ("replay", "track_h"),
        "track_f_nested": ("replay", "track_h"),
    }
    stage_hashes: dict[str, str] = {}
    verified: dict[str, Any] = {}
    bound_oof_paths: list[str] = []
    bound_diagnostic_paths: dict[str, str] = {}
    stage_recipes = {
        "replay": "verified-archived-anchor-replay-v1",
        "track_f_fixed": "deduplicated-anchor-overlays-v1",
        "track_h": "shared-z296-track-h-cpu-fp64-v1",
        "track_p": "shared-z296-track-p-nested-carrier-v1",
        "track_s": "shared-z296-track-s-official-inference-v1",
        "track_f_nested": "fresh-three-voter-f03-lineage-v1",
    }
    split_payload = b"".join(
        frame[["id", "prompt_id", "fold", "label"]].astype(str).sort_values("id", kind="stable").to_csv(index=False).encode("utf-8")
        for frame in (references["dev"], references["p1"], references["p2"])
    )
    split_content_sha = _sha256_bytes(split_payload)

    def source_sha(relative: str) -> str:
        pure = pathlib.PurePosixPath(relative)
        if pure.is_absolute() or ".." in pure.parts or not relative.startswith("src/whatsllm/") or pure.suffix != ".py":
            raise ValueError("Producer source binding is outside the project source tree")
        source_root = pathlib.Path(__file__).resolve().parents[4]
        path = source_root.joinpath(*pure.parts)
        cursor = source_root
        for part in pure.parts:
            cursor = cursor / part
            if os.lstat(cursor).st_mode & 0o170000 == 0o120000:
                raise ValueError("Producer source symlinks are forbidden")
        return _sha256_bytes(path.read_bytes())

    manifest_dir = runs_dir / "manifests"
    try:
        for discovered in manifest_dir.glob("*.manifest.json"):
            safe_discovered = _validated_artifact(discovered, project_root, role="r10_output", must_exist=True)
            discovered_manifest = json.loads(safe_discovered.read_bytes().decode("utf-8"))
            _validate_manifest_attempt(discovered_manifest, safe_discovered)
            if not _verify_manifest_inheritance(discovered_manifest, safe_discovered, project_root):
                return {"status": "INVALID", "reason": "inherited_manifest", "verified_stages": verified}
    except (OSError, ValueError, PermissionError, json.JSONDecodeError, UnicodeDecodeError):
        return {"status": "INVALID", "reason": "attempt_manifest", "verified_stages": verified}

    for stage in _PRODUCER_STAGES:
        manifest_path = runs_dir / "manifests" / f"{stage}.manifest.json"
        try:
            raw = _read_validated(manifest_path, project_root)
            manifest = json.loads(raw.decode("utf-8"))
        except (ValueError, FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return {"status": "INCOMPLETE / MISSING", "verified_stages": verified}
        if manifest.get("status") != "COMPLETE" or manifest.get("stage") != stage:
            return {"status": "INCOMPLETE / MISSING", "verified_stages": verified}
        try:
            _validate_manifest_attempt(manifest, manifest_path)
        except ValueError:
            return {"status": "INVALID", "stage": stage, "reason": "attempt_id", "verified_stages": verified}
        if not _verify_manifest_inheritance(manifest, manifest_path, project_root):
            return {"status": "INVALID", "stage": stage, "reason": "inherited_manifest", "verified_stages": verified}
        bindings = manifest.get("bindings", {})
        if bindings.get("registry_sha256") != registry_sha256 or bindings.get("split_sha256") != contracts.R06_SPLIT_SHA256:
            return {"status": "INVALID", "stage": stage, "reason": "registry_or_split_binding", "verified_stages": verified}
        if bindings.get("stage_recipe") != stage_recipes[stage] or set(bindings.get("seeds", [])) != {PRIMARY_SEED, SECONDARY_SEED}:
            return {"status": "INVALID", "stage": stage, "reason": "recipe_or_seed_binding", "verified_stages": verified}
        implementation = bindings.get("implementation_sha256")
        if not isinstance(implementation, Mapping) or not implementation:
            return {"status": "INVALID", "stage": stage, "reason": "implementation_binding", "verified_stages": verified}
        try:
            if any(source_sha(str(path)) != str(digest) for path, digest in implementation.items()):
                return {"status": "INVALID", "stage": stage, "reason": "implementation_digest", "verified_stages": verified}
        except (OSError, ValueError):
            return {"status": "INVALID", "stage": stage, "reason": "implementation_path", "verified_stages": verified}
        inputs = bindings.get("input_sha256")
        if not isinstance(inputs, Mapping) or inputs.get("verified_split_content") != split_content_sha:
            return {"status": "INVALID", "stage": stage, "reason": "split_content", "verified_stages": verified}
        for relative, expected_digest in inputs.items():
            if relative == "verified_split_content":
                continue
            try:
                safe_input = contracts.validate_artifact_path(str(relative), project_root=project_root, must_exist=True)
                current_digest = _sha256_bytes(safe_input.read_bytes())
            except (OSError, ValueError, PermissionError):
                return {"status": "INVALID", "stage": stage, "reason": "input_path", "verified_stages": verified}
            if current_digest != expected_digest:
                return {"status": "INVALID", "stage": stage, "reason": "input_digest", "verified_stages": verified}
        upstream = bindings.get("upstream_stage_manifest_sha256", {})
        if any(upstream.get(parent) != stage_hashes.get(parent) for parent in stage_parents[stage]):
            return {"status": "INVALID", "stage": stage, "verified_stages": verified,
                    "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
        upstream_refs = bindings.get("upstream_stage_manifests")
        if not isinstance(upstream_refs, Mapping) or set(upstream_refs) != set(stage_parents[stage]):
            return {"status": "INVALID", "stage": stage, "verified_stages": verified,
                    "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
        for parent in stage_parents[stage]:
            reference = upstream_refs.get(parent)
            if not isinstance(reference, Mapping) or not isinstance(reference.get("path"), str):
                return {"status": "INVALID", "stage": stage, "verified_stages": verified,
                        "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
            try:
                parent_path = contracts.validate_artifact_path(str(reference["path"]), project_root=project_root,
                                                               role="r10_output", must_exist=True)
                parent_digest = _sha256_bytes(parent_path.read_bytes())
                parent_manifest = json.loads(parent_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, PermissionError, json.JSONDecodeError, UnicodeDecodeError):
                return {"status": "INVALID", "stage": stage, "verified_stages": verified,
                        "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
            if (parent_digest != reference.get("sha256") or parent_digest != stage_hashes.get(parent)
                    or parent_manifest.get("stage") != parent or parent_manifest.get("status") != "COMPLETE"):
                return {"status": "INVALID", "stage": stage, "verified_stages": verified,
                        "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
            try:
                _validate_manifest_attempt(parent_manifest, parent_path)
            except ValueError:
                return {"status": "INVALID", "stage": stage, "reason": "upstream_attempt_id",
                        "verified_stages": verified, "bound_oof_paths": bound_oof_paths,
                        "bound_diagnostic_paths": bound_diagnostic_paths}
            if not _verify_manifest_inheritance(parent_manifest, parent_path, project_root):
                return {"status": "INVALID", "stage": stage, "reason": "upstream_inheritance",
                        "verified_stages": verified, "bound_oof_paths": bound_oof_paths,
                        "bound_diagnostic_paths": bound_diagnostic_paths}
        outputs = manifest.get("outputs")
        if not isinstance(outputs, list) or not outputs or manifest.get("row_level_oof_emitted") is not True:
            return {"status": "INCOMPLETE / MISSING", "stage": stage, "verified_stages": verified}
        names = set()
        parquet_count = 0
        for item in outputs:
            if not isinstance(item, Mapping) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
                return {"status": "INVALID", "stage": stage, "verified_stages": verified}
            try:
                path = contracts.validate_artifact_path(str(item["path"]), project_root=project_root,
                                                        role="r10_output", must_exist=True)
            except (ValueError, FileNotFoundError, PermissionError):
                return {"status": "INVALID", "stage": stage, "verified_stages": verified}
            if not path.is_file():
                return {"status": "INVALID", "stage": stage, "verified_stages": verified}
            if _sha256_bytes(path.read_bytes()) != item["sha256"]:
                return {"status": "INVALID", "stage": stage, "verified_stages": verified}
            names.add(path.name)
            parquet_count += int(path.suffix == ".parquet")
            relative_output = str(item["path"])
            if path.suffix == ".parquet":
                bound_oof_paths.append(relative_output)
            if path.name == _STAGE_DIAGNOSTICS[stage]:
                bound_diagnostic_paths[path.name.removesuffix(".json")] = relative_output
        if _STAGE_DIAGNOSTICS[stage] not in names or parquet_count == 0:
            return {"status": "INCOMPLETE / MISSING", "stage": stage, "verified_stages": verified,
                    "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
        from whatsllm.experiments.r10 import run as runner
        expected_keys = runner._expected_oof_keys(stage, (PRIMARY_SEED, SECONDARY_SEED))
        if not expected_keys.issubset(runner._manifest_oof_keys(outputs)):
            return {"status": "INCOMPLETE / MISSING", "stage": stage, "verified_stages": verified,
                    "bound_oof_paths": bound_oof_paths, "bound_diagnostic_paths": bound_diagnostic_paths}
        digest = _sha256_bytes(raw)
        stage_hashes[stage] = digest
        verified[stage] = {"manifest_sha256": digest, "output_count": len(outputs)}
    return {"status": "COMPLETE", "verified_stages": verified,
            "producer_manifest_sha256": stage_hashes,
            "bound_oof_paths": sorted(set(bound_oof_paths)),
            "bound_diagnostic_paths": bound_diagnostic_paths}


def run_evaluation(
    project_dir: str | pathlib.Path,
    *,
    runs_dir: str | pathlib.Path = "runs/NTL-R10",
    research_dir: str | pathlib.Path = "research/NTL-R10",
    registry_path: str | pathlib.Path | None = None,
    oof_frames: Iterable[pd.DataFrame] | None = None,
    labels_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    root = pathlib.Path(project_dir).resolve()
    registry_file = pathlib.Path(registry_path) if registry_path is not None else default_registry_path(root)
    if not registry_file.is_absolute():
        registry_file = root / registry_file
    safe_registry = _validated_artifact(registry_file, root, role="r10_freeze", must_exist=True)
    run_root = pathlib.Path(runs_dir)
    if not run_root.is_absolute():
        run_root = root / run_root
    research_root = pathlib.Path(research_dir)
    if not research_root.is_absolute():
        research_root = root / research_root
    for name in _STAGE_DIAGNOSTICS.values():
        try:
            _validated_artifact(run_root / "diagnostics" / name, root, must_exist=False)
        except (ValueError, FileNotFoundError):
            pass
    for stage in _PRODUCER_STAGES:
        try:
            _validated_artifact(run_root / "manifests" / f"{stage}.manifest.json", root, must_exist=False)
        except (ValueError, FileNotFoundError):
            pass
    discovered_paths = _discover_oof_paths(run_root, root) if oof_frames is None else []
    raw_registry = safe_registry.read_bytes()
    registry = json.loads(raw_registry.decode("utf-8"))
    references = contracts.verify_split_and_admission_r10(root) if labels_frame is None else None
    authoritative_dev = labels_frame if labels_frame is not None else references["dev"]
    lineage = ({"status": "UNVERIFIED_SYNTHETIC"} if references is None else
               _load_producer_lineage(run_root, root, registry_sha256=_sha256_bytes(raw_registry), references=references))
    if oof_frames is None:
        bound_paths = [root.joinpath(*pathlib.PurePosixPath(relative).parts)
                       for relative in lineage.get("bound_oof_paths", [])]
        bound_current = set()
        current_oof_root = (run_root / "oof").resolve()
        for path in bound_paths:
            safe = _validated_artifact(path, root, must_exist=True)
            try:
                safe.resolve().relative_to(current_oof_root)
                bound_current.add(safe)
            except ValueError:
                pass
        if {path.resolve() for path in discovered_paths} != {path.resolve() for path in bound_current}:
            raise ValueError(
                "Selected attempt contains an unbound or missing OOF parquet "
                f"(lineage={lineage.get('status')}:{lineage.get('stage')}:{lineage.get('reason')}, "
                f"discovered={len(discovered_paths)}, bound={len(bound_current)})"
            )
        if lineage.get("status") != "COMPLETE":
            raise ValueError("Selected attempt does not have a complete verified producer manifest chain")
        frames = _load_oof_directory(run_root, root, bound_paths)
    else:
        frames = list(oof_frames)
    diagnostics = _load_diagnostics(run_root, root, lineage.get("bound_diagnostic_paths"))
    return evaluate_oof_frames(
        frames,
        registry=registry,
        project_root=root,
        runs_dir=run_root,
        research_dir=research_root,
        registry_sha256=_sha256_bytes(raw_registry),
        diagnostics=diagnostics,
        authoritative_dev=authoritative_dev,
        producer_lineage=lineage,
        resource_ledger_path=run_root / "resource_ledger.json",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate canonical NTL-R10 OOF artifacts")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--runs-dir", default="runs/NTL-R10")
    parser.add_argument("--research-dir", default="research/NTL-R10")
    parser.add_argument("--registry", default="research/NTL-R10/EXPERIMENT_REGISTRY.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_evaluation(args.project_dir, runs_dir=args.runs_dir, research_dir=args.research_dir,
                   registry_path=args.registry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
