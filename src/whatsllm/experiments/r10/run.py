"""Staged CPU-first runner for the NTL-R10 experiment."""

from __future__ import annotations

import os

for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "16")

import argparse
import contextlib
import datetime as _datetime
import hashlib
import io
import json
import pathlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r10 import contracts, evaluate, track_f_fusion, track_h_experts, track_p_coupling, track_s_domain


PRIMARY_SEED = evaluate.PRIMARY_SEED
SECONDARY_SEED = evaluate.SECONDARY_SEED
STAGE_ORDER = ("replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested", "eval", "bench")
STAGE_PARENTS: Mapping[str, tuple[str, ...]] = {
    "replay": (),
    "track_f_fixed": ("replay",),
    "track_h": ("replay",),
    "track_p": ("replay", "track_h"),
    "track_s": ("replay", "track_h"),
    "track_f_nested": ("replay", "track_h"),
    "eval": ("replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested"),
    "bench": (),
}
STAGE_RECIPES: Mapping[str, str] = {
    "replay": "verified-archived-anchor-replay-v1",
    "track_f_fixed": "deduplicated-anchor-overlays-v1",
    "track_h": "shared-z296-track-h-cpu-fp64-v1",
    "track_p": "shared-z296-track-p-nested-carrier-v1",
    "track_s": "shared-z296-track-s-official-inference-v1",
    "track_f_nested": "fresh-three-voter-f03-lineage-v1",
    "eval": "unified-r10-fp64-prompt-bootstrap-v1",
    "bench": "single-outer-and-pair-timing-only-v1",
}
_PROBABILITY_COLUMNS = tuple(f"p_{index:02d}" for index in range(18))
_LABEL_COLUMNS = tuple(f"prob_{label}" for label in contracts.CANONICAL_LABELS)


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_path(path: pathlib.Path, project_root: pathlib.Path, *, role: str = "r10_output", must_exist: bool = True) -> pathlib.Path:
    relative = contracts.to_project_relative_posix(path, project_root=project_root)
    return contracts.validate_artifact_path(relative, project_root=project_root, role=role, must_exist=must_exist)


def _preflight_output_path(path: pathlib.Path, project_root: pathlib.Path) -> str:
    relative = contracts.to_project_relative_posix(path, project_root=project_root)
    pure = pathlib.PurePosixPath(relative)
    if pure.suffix not in {".json", ".npz", ".parquet", ".csv"} or pure.parts[:2] not in {
        ("runs", "NTL-R10"), ("research", "NTL-R10"),
    }:
        raise ValueError("R10 output path is outside the allowlisted artifact roots")
    lowered = tuple(part.casefold() for part in pure.parts)
    if any("lockbox" in part or "holdout" in part or "quarantine" in part or part in {"train.csv"} for part in lowered):
        raise PermissionError("Protected output paths are forbidden")
    cursor = pathlib.Path(project_root).resolve()
    parents_exist = True
    for component in pure.parts[:-1]:
        cursor = cursor / component
        try:
            metadata = os.lstat(cursor)
        except FileNotFoundError:
            parents_exist = False
            break
        if os.path.islink(cursor) or not os.path.isdir(cursor):
            raise ValueError("R10 output parent must be a real directory")
    if parents_exist:
        _validate_path(path, project_root, must_exist=False)
    return relative


def _guarded_sha256(path: pathlib.Path, project_root: pathlib.Path, *, role: str = "r10_output") -> str:
    return _sha256_file(_validate_path(path, project_root, role=role, must_exist=True))


def _sha256_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _capture_numerical_environment(cpu_threads: int) -> dict[str, Any]:
    captured = contracts.capture_numerical_environment()
    contracts.configure_cpu_threads(cpu_threads)
    try:
        import torch

        torch_threads: int | None = int(torch.get_num_threads())
    except Exception:
        torch_threads = None
    try:
        from threadpoolctl import threadpool_info

        pool_counts = sorted(int(item["num_threads"]) for item in threadpool_info()
                             if isinstance(item.get("num_threads"), int))
    except Exception:
        pool_counts = []
    cpu_environment = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", str(cpu_threads)),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", str(cpu_threads)),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", str(cpu_threads)),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", str(cpu_threads)),
        "torch": torch_threads,
        "threadpoolctl": pool_counts,
        "maximum": 16,
    }
    environment = {**captured["environment"], "cpu_threads": cpu_environment}
    return {"environment": environment, "sha256": _sha256_json(environment)}


def _native(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(item) for item in value]
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pathlib.Path):
        return value.as_posix()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json_bytes(value: Any) -> bytes:
    payload = _native(value)
    contracts._assert_no_home_strings(payload)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"


def _id_hash(values: Sequence[Any]) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest()


def _stable_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("id", key=lambda series: series.astype(str), kind="stable").reset_index(drop=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def _ensure_fp64_unit_probs(probabilities: Any, *, name: str, sum_tolerance: float = 1e-5) -> np.ndarray:
    """Validate rounding-sized probability drift, then return normalized FP64 rows."""
    values = np.array(probabilities, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != len(contracts.CANONICAL_LABELS):
        raise ValueError(f"{name} must be a two-dimensional 18-label probability matrix")
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError(f"{name} contains non-finite or negative probabilities")
    row_sums = values.sum(axis=1, dtype=np.float64)
    if not np.isfinite(row_sums).all() or (row_sums <= 0.0).any():
        raise ValueError(f"{name} has a non-positive or non-finite row sum")
    if (np.abs(row_sums - 1.0) > float(sum_tolerance)).any():
        raise ValueError(f"{name} rows exceed the allowed normalization tolerance")
    values /= row_sums[:, None]
    row_sums = values.sum(axis=1, dtype=np.float64)
    if (np.abs(row_sums - 1.0) > 1e-12).any():
        values /= row_sums[:, None]
        row_sums = values.sum(axis=1, dtype=np.float64)
    if not np.isfinite(values).all() or (np.abs(row_sums - 1.0) > 1e-12).any():
        raise FloatingPointError(f"{name} could not be normalized to FP64 unit rows")
    return values


def _average_before_blend_conditionals(
    anchor_probabilities: Any,
    per_seed_conditionals: Sequence[Mapping[str, np.ndarray]],
    partition: Sequence[tuple[str, Sequence[int]]],
    *,
    alpha: float = 0.5,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Average seed conditionals first, then perform one frozen log blend."""
    if len(per_seed_conditionals) != 2:
        raise ValueError("The frozen Track H aggregate requires exactly two seed members")
    averaged = {
        name: np.mean([item[name] for item in per_seed_conditionals], axis=0, dtype=np.float64)
        for name, _indices in partition
    }
    blended = track_h_experts.blend_conditionals(anchor_probabilities, averaged, partition, alpha=alpha)
    return averaged, blended


def _frame_probabilities(frame: pd.DataFrame) -> np.ndarray:
    columns = _LABEL_COLUMNS if set(_LABEL_COLUMNS).issubset(frame.columns) else _PROBABILITY_COLUMNS
    if not set(columns).issubset(frame.columns):
        raise ValueError("OOF frame does not carry both canonical probability axes")
    values = np.asarray(frame.loc[:, columns], dtype=np.float64)
    values = np.clip(values, 1e-12, 1.0)
    return values / values.sum(axis=1, keepdims=True)


@contextlib.contextmanager
def _masked_fit_features(raw_by_backbone: Mapping[str, np.ndarray], excluded_indices: Sequence[int]) -> Any:
    """Hide held-out feature rows while train-only split APIs execute."""
    indices = np.asarray(excluded_indices, dtype=np.int64)
    originals: dict[str, np.ndarray] = {}
    try:
        for name, value in raw_by_backbone.items():
            array = np.asarray(value)
            if not array.flags.writeable:
                raise ValueError("F03 split fitting requires writable in-memory cache arrays for temporary masking")
            originals[name] = np.array(array[indices], copy=True)
            array[indices] = 0
        yield
    finally:
        for name, value in originals.items():
            np.asarray(raw_by_backbone[name])[indices] = value


def _unique_read(path: pathlib.Path, project_root: pathlib.Path) -> bytes:
    return _validate_path(path, project_root, must_exist=True).read_bytes()


def _write_immutable(path: pathlib.Path, payload: bytes, *, project_root: pathlib.Path) -> None:
    _preflight_output_path(path, project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_path(path, project_root, must_exist=False)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        if _unique_read(path, project_root) != payload:
            raise FileExistsError(f"An immutable R10 artifact already differs at {path.name}")


def _write_dataframe_immutable(path: pathlib.Path, frame: pd.DataFrame, *, project_root: pathlib.Path) -> None:
    _preflight_output_path(path, project_root)
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_path(path, project_root, must_exist=False)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        _validate_path(path, project_root, must_exist=True)
        existing = pd.read_parquet(path)
        if not existing.equals(frame.reset_index(drop=True)):
            raise FileExistsError(f"An immutable OOF artifact already differs at {path.name}")


@dataclass
class RunOptions:
    project_dir: pathlib.Path
    cache_dir: pathlib.Path
    runs_dir: pathlib.Path
    research_dir: pathlib.Path
    registry_path: pathlib.Path
    stages: tuple[str, ...]
    seeds: tuple[int, ...]
    cpu_threads: int = 16
    preferred_gpu: int = 0
    force_cpu: bool = True
    skip_completed: bool = False
    max_stage_minutes: float = 90.0
    max_total_hours: float = 8.0


@dataclass
class RunContext:
    options: RunOptions
    registry: Mapping[str, Any]
    registry_sha256: str
    numerical_environment: Mapping[str, Any]
    refs: Mapping[str, pd.DataFrame] | None = None
    cache: Mapping[str, Any] | None = None
    replay: Mapping[str, Any] | None = None
    anchor_p0: np.ndarray | None = None
    carrier_states: dict[tuple[str, tuple[int, ...], bool], tuple[Any, str]] = field(default_factory=dict)
    carrier_paths: list[pathlib.Path] = field(default_factory=list)
    p02_inner_fit_cache: Any = field(default_factory=track_p_coupling.P02InnerFitCache)
    stage_started_at: float | None = None
    run_started_at: float | None = None
    binding_input_cache: dict[str, Any] = field(default_factory=dict)
    carrier_feature_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = field(default_factory=dict)
    row_positions: dict[str, int] = field(default_factory=dict)
    stage_handlers: Mapping[str, Callable[["RunContext"], Sequence[pathlib.Path]]] | None = None
    prior_attempt_roots: tuple[pathlib.Path, ...] = ()
    inherited_oof_paths: set[str] = field(default_factory=set)
    pinned_stage_manifests: dict[str, pathlib.Path] = field(default_factory=dict)

    @property
    def root(self) -> pathlib.Path:
        return self.options.project_dir

    @property
    def attempt_dir(self) -> pathlib.Path:
        return self.root / self.options.runs_dir

    def optional_allowed(self, estimated_seconds: float = 120.0) -> bool:
        now = time.perf_counter()
        stage_elapsed = 0.0 if self.stage_started_at is None else now - self.stage_started_at
        run_elapsed = 0.0 if self.run_started_at is None else now - self.run_started_at
        return (stage_elapsed + float(estimated_seconds) <= self.options.max_stage_minutes * 60.0
                and run_elapsed + float(estimated_seconds) <= self.options.max_total_hours * 3600.0)

    @property
    def runs_root(self) -> pathlib.Path:
        return self.attempt_dir

    @property
    def research_root(self) -> pathlib.Path:
        return self.root / self.options.research_dir

    def ensure_references(self) -> Mapping[str, pd.DataFrame]:
        if self.refs is None:
            self.refs = contracts.verify_split_and_admission_r10(self.root)
        return self.refs

    def ensure_cache(self) -> Mapping[str, Any]:
        if self.cache is None:
            refs = self.ensure_references()
            if self.options.cache_dir.as_posix() != "runs/NTL-R07/frozen_embeddings_v2":
                raise ValueError("The R10 cache contract is pinned to runs/NTL-R07/frozen_embeddings_v2")
            self.cache = contracts.verify_and_load_r07_cache(self.root, reference_data=refs)
            identity = self.cache["row_index_identity"]
            self.row_positions = {str(value): int(position) for position, value in enumerate(identity["id"].astype(str).tolist())}
        return self.cache

    def carrier(self, exclusion_folds: Sequence[int], *, scope: str = "outer", official_only: bool = False) -> tuple[Any, str]:
        excluded = tuple(sorted({int(value) for value in exclusion_folds}))
        key = (str(scope), excluded, bool(official_only))
        if key not in self.carrier_states:
            state, digest = contracts.fit_fold_safe_carrier(
                self.ensure_cache(), self.ensure_references(), scope=scope,
                exclusion_folds=excluded, official_only=official_only,
            )
            self.carrier_states[key] = (state, digest)
            self._persist_carrier(state, digest, scope=scope, exclusions=excluded, official_only=official_only)
        return self.carrier_states[key]

    def _persist_carrier(self, state: Any, digest: str, *, scope: str, exclusions: tuple[int, ...], official_only: bool) -> None:
        key = contracts.carrier_cache_key(scope=scope, exclusion_folds=exclusions,
                                          fit_id_sha256=state.fit_id_sha256,
                                          recipe="z296-v1-official" if official_only else "z296-v1")
        arrays = {name: np.asarray(value) for name, value in contracts._carrier_parameter_arrays(state).items()}
        arrays.update({
            "carrier_digest_bytes": np.frombuffer(bytes.fromhex(digest), dtype=np.uint8),
            "fit_id_digest_bytes": np.frombuffer(bytes.fromhex(state.fit_id_sha256), dtype=np.uint8),
            "fit_prompt_digest_bytes": np.frombuffer(bytes.fromhex(state.fit_prompt_sha256), dtype=np.uint8),
            "prep_seed": np.asarray([state.prep_seed], dtype=np.int64),
            "exclusion_folds": np.asarray(exclusions, dtype=np.int64),
            "scope_code": np.asarray([1 if scope == "outer" else 2], dtype=np.int64),
            "official_only": np.asarray([1 if official_only else 0], dtype=np.int64),
        })
        for name, value in arrays.items():
            array = np.asarray(value)
            if (array.dtype.hasobject or not np.issubdtype(array.dtype, np.number)
                    or not np.isfinite(array).all()):
                raise ValueError(f"Carrier archive array {name} must be finite and numeric")
        path = self.attempt_dir / "carriers" / f"{key}.npz"
        _preflight_output_path(path, self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        _preflight_output_path(path, self.root)
        relative_path = contracts.to_project_relative_posix(path, project_root=self.root)

        def existing_matches() -> bool:
            safe = _validate_path(path, self.root, must_exist=True)
            expected = dict(arrays)
            expected["scope_tag"] = np.asarray(contracts.SCOPE_TAG)
            expected["submission_clearance"] = np.asarray(contracts.SUBMISSION_CLEARANCE)
            with np.load(safe, allow_pickle=False) as archive:
                if set(archive.files) != set(expected):
                    return False
                return all(np.array_equal(np.asarray(archive[name]), np.asarray(value))
                           for name, value in expected.items())

        if path.is_file():
            if not existing_matches():
                raise FileExistsError(f"An immutable carrier archive already differs at {path.name}")
        else:
            try:
                contracts.write_immutable_npz(relative_path, arrays, project_root=self.root)
            except FileExistsError:
                if not existing_matches():
                    raise FileExistsError(f"An immutable carrier archive already differs at {path.name}")
        if path not in self.carrier_paths:
            self.carrier_paths.append(path)

    def transform_ids(self, state: Any, row_ids: Sequence[Any]) -> np.ndarray:
        identifiers = tuple(str(value) for value in row_ids)
        cache_key = (str(state.carrier_sha256), identifiers)
        if cache_key in self.carrier_feature_cache:
            return self.carrier_feature_cache[cache_key]
        cache = self.ensure_cache()
        positions = np.asarray([self.row_positions[value] for value in identifiers], dtype=np.int64)
        block = {name: np.asarray(cache["arrays"][name])[positions] for name in contracts.BACKBONE_ORDER}
        values = np.asarray(state.transform(block, dtype=np.float64), dtype=np.float64)
        values.setflags(write=False)
        self.carrier_feature_cache[cache_key] = values
        return values

    def fit_rows(self, exclusion_folds: Sequence[int]) -> pd.DataFrame:
        refs = self.ensure_references()
        excluded = {int(value) for value in exclusion_folds}
        official = refs["dev"].loc[~refs["dev"]["fold"].astype(int).isin(excluded)].copy()
        official = _stable_rows(official)
        external = [_stable_rows(refs[name].copy()) for name in ("p1", "p2")]
        return pd.concat([official, *external], ignore_index=True, sort=False)

    def oof_path(self, model: str, seed: int, fold: int) -> pathlib.Path:
        return self.runs_root / "oof" / model / f"seed-{int(seed)}" / f"fold-{int(fold)}.parquet"

    def save_oof(self, model: str, seed: int, probabilities: Any, *, extras: Mapping[str, Any] | None = None) -> list[pathlib.Path]:
        refs = self.ensure_references()
        dev = _stable_rows(refs["dev"].copy())
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.shape != (len(dev), 18) or not np.isfinite(probs).all() or (probs <= 0).any():
            raise ValueError("R10 OOF output must be finite, positive, and aligned to 900 Dev rows")
        sums = probs.sum(axis=1, dtype=np.float64)
        if not np.allclose(sums, 1.0, atol=1e-10, rtol=0.0):
            raise ValueError("R10 OOF output must already be row-normalized")
        frame = pd.DataFrame({
            "id": dev["id"].astype(str),
            "prompt_id": dev["prompt_id"].astype(str),
            "fold": dev["fold"].astype(int),
            "label": dev["label"].astype(str),
            "model": str(model),
            "seed": int(seed),
        })
        if "codepoint_length" in dev:
            frame["codepoint_length"] = pd.to_numeric(dev["codepoint_length"], errors="raise").astype(np.int64)
        for index, label in enumerate(contracts.CANONICAL_LABELS):
            frame[f"prob_{label}"] = probs[:, index]
            frame[f"p_{index:02d}"] = probs[:, index]
        if extras:
            for name, values in extras.items():
                array = np.asarray(values)
                if array.shape[0] != len(frame):
                    raise ValueError(f"OOF extra field {name} is not row-aligned")
                if array.ndim == 1:
                    frame[str(name)] = array
                elif array.ndim == 2:
                    for column in range(array.shape[1]):
                        frame[f"{name}_{column}"] = array[:, column]
                else:
                    raise ValueError("OOF extra fields must be one or two dimensional")
        frame["scope_tag"] = contracts.SCOPE_TAG
        frame["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
        paths: list[pathlib.Path] = []
        for fold in range(5):
            part = frame.loc[frame["fold"].astype(int).eq(fold)].reset_index(drop=True)
            path = self.oof_path(model, seed, fold)
            _write_dataframe_immutable(path, part, project_root=self.root)
            paths.append(path)
        return paths

    def read_oof(self, model: str, seed: int = PRIMARY_SEED) -> pd.DataFrame:
        paths = [self.oof_path(model, seed, fold) for fold in range(5)]
        frames = []
        for path in paths:
            candidates = [path, *(prior / "oof" / model / f"seed-{int(seed)}" / path.name for prior in self.prior_attempt_roots)]
            safe = None
            for candidate in candidates:
                try:
                    candidate_safe = _validate_path(candidate, self.root, must_exist=False)
                    relative = contracts.to_project_relative_posix(candidate_safe, project_root=self.root)
                    if candidate != path and relative not in self.inherited_oof_paths:
                        continue
                    if not candidate_safe.is_file():
                        continue
                    safe = _validate_path(candidate_safe, self.root, must_exist=True)
                    break
                except ValueError as exc:
                    if "Artifact path does not exist" in str(exc):
                        continue
                    raise
            if safe is None:
                raise FileNotFoundError(f"No verified R10 OOF fold exists for {model} seed {seed}")
            frames.append(pd.read_parquet(safe))
        return pd.concat(frames, ignore_index=True)

    def p0(self, ids: Sequence[Any]) -> np.ndarray:
        frame = self.read_oof("r08_Row10_B8", PRIMARY_SEED).set_index("id", drop=False)
        aligned = frame.loc[[str(value) for value in ids]].reset_index(drop=True)
        return _frame_probabilities(aligned)

    def write_diagnostic(self, name: str, payload: Any) -> pathlib.Path:
        path = self.runs_root / "diagnostics" / f"{name}.json"
        _write_immutable(path, _json_bytes(payload), project_root=self.root)
        return path


def _save_carrier_fit_audit(context: RunContext, state: Any, carrier_sha256: str, scope: str, exclusions: Sequence[int]) -> dict[str, Any]:
    return {
        "scope": str(scope),
        "exclusion_folds": [int(value) for value in exclusions],
        "carrier_sha256": str(carrier_sha256),
        "fit_id_sha256": str(state.fit_id_sha256),
        "fit_prompt_sha256": str(state.fit_prompt_sha256),
        "prep_seed": int(state.prep_seed),
        "fit_transform_rows": "official-excluding-folds plus P1; P2 transform-only",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }


def _canonical_labels(values: Sequence[Any]) -> np.ndarray:
    return np.asarray([str(value) for value in values], dtype=object)


def _write_track_replay(context: RunContext) -> Sequence[pathlib.Path]:
    refs = context.ensure_references()
    replay = contracts.load_archived_anchor_replay(context.root)
    dev = _stable_rows(refs["dev"].copy())
    source_ids = np.asarray(replay["dev_ids"], dtype=object)
    lookup = {str(value): index for index, value in enumerate(source_ids.tolist())}
    positions = np.asarray([lookup[str(value)] for value in dev["id"]], dtype=np.int64)
    b8 = np.asarray(replay["b8_members"], dtype=np.float64)[:, positions, :]
    q_c = np.asarray(replay["q_C"], dtype=np.float64)[positions]
    q_n = np.asarray(replay["q_N"], dtype=np.float64)[positions]
    row06 = np.asarray(replay["Row06_B8"], dtype=np.float64)[positions]
    from whatsllm.experiments.r08.factorial import logpool_probs
    anchors = {
        "ref_7g": logpool_probs([*b8[:7]], eps=1e-12),
        "ref_B8": logpool_probs([*b8], eps=1e-12),
        "ref_C9": logpool_probs([*b8, q_c], eps=1e-12),
        "r08_Row10_B8": logpool_probs([*b8, q_n], eps=1e-12),
        "r08_Row06_B8": row06,
    }
    context.replay = {**replay, "dev_ids": dev["id"].astype(str).to_numpy(),
                      "b8_members": b8, "q_C": q_c, "q_N": q_n, "Row06_B8": row06}
    context.anchor_p0 = anchors["r08_Row10_B8"]
    paths: list[pathlib.Path] = []
    for model, values in anchors.items():
        paths.extend(context.save_oof(model, PRIMARY_SEED, values))
    replay_summary = {
        "status": replay["status"],
        "member_sha256": replay["member_sha256"],
        "r08_sha256": replay["r08_sha256"],
        "metrics": replay["metrics"],
        "ids_sha256": _id_hash(dev["id"].astype(str).tolist()),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    paths.append(context.write_diagnostic("replay_diagnostics", replay_summary))
    return paths


def _write_fixed_fusion(context: RunContext) -> Sequence[pathlib.Path]:
    if context.replay is None:
        replay = contracts.load_archived_anchor_replay(context.root)
        dev = _stable_rows(context.ensure_references()["dev"].copy())
        order = {str(value): index for index, value in enumerate(replay["dev_ids"])}
        indices = np.asarray([order[str(value)] for value in dev["id"]], dtype=np.int64)
        context.replay = {**replay, "dev_ids": dev["id"].astype(str).to_numpy(),
                          "b8_members": np.asarray(replay["b8_members"])[..., :][..., :][:, indices, :],
                          "q_C": np.asarray(replay["q_C"])[indices], "q_N": np.asarray(replay["q_N"])[indices]}
    dev = _stable_rows(context.ensure_references()["dev"].copy())
    replay = context.replay
    result = track_f_fusion.build_deduplicated_anchor_pools(
        replay,
        labels=dev["label"].astype(str).tolist(),
        label_ids=dev["id"].astype(str).tolist(),
    )
    paths = []
    for name in ("F01", "F02"):
        model = "R10-F01" if name == "F01" else "R10-F02"
        paths.extend(context.save_oof(model, PRIMARY_SEED, result[name]))
    paths.append(context.write_diagnostic("track_f_fixed_diagnostics", result["diagnostics"]))
    return paths


def _outer_d2(context: RunContext, fold: int) -> tuple[Any, ...]:
    training = context.fit_rows((fold,))
    state, digest = context.carrier((fold,), scope="outer")
    z_train = context.transform_ids(state, training["id"].astype(str).tolist())
    dev = _stable_rows(context.ensure_references()["dev"].copy())
    validation = dev.loc[dev["fold"].astype(int).eq(int(fold))].reset_index(drop=True)
    z_val = context.transform_ids(state, validation["id"].astype(str).tolist())
    return training, validation, state, digest, z_train, z_val


def _h_outputs_for_member(fit: Any, model: Any, z_val: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    probabilities, router, conditionals = track_h_experts._one_model_prediction(model, fit.arm, fit.partition, z_val)
    conditional = track_h_experts.blend_conditionals(anchor, conditionals, fit.partition, alpha=0.5)
    return probabilities, conditional, router


def _write_track_h(context: RunContext) -> Sequence[pathlib.Path]:
    diagnostics: dict[str, Any] = {"folds": {}, "carrier_fits": [], "scope_tag": contracts.SCOPE_TAG,
                                  "submission_clearance": contracts.SUBMISSION_CLEARANCE}
    accum: dict[tuple[str, int], np.ndarray] = {}
    routers: dict[tuple[str, int], np.ndarray] = {}
    estimands: dict[tuple[str, int], str] = {}
    child_seed_metadata: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    skipped_optional: list[str] = []
    run_joint = "R10-H_joint" in track_h_experts.ARM_IDS and context.optional_allowed(3000.0)
    if "R10-H_joint" in track_h_experts.ARM_IDS and not run_joint:
        skipped_optional.append("R10-H_joint")
    for fold in range(5):
        training, validation, state, digest, z_train, z_val = _outer_d2(context, fold)
        p0 = context.p0(validation["id"].astype(str).tolist())
        y_train = _canonical_labels(training["label"].tolist())
        sources = _canonical_labels(training["source_group"].tolist())
        fold_outputs: dict[str, Any] = {}
        requested_arms = [arm for arm in track_h_experts.ARM_IDS if arm != "R10-H_joint" or run_joint]
        for arm in requested_arms:
            fit = track_h_experts.fit_h_arm(z_train, y_train, sources, arm,
                                            exclusion_folds=(fold,), scope="outer")
            standalone_members: list[np.ndarray] = []
            conditional_members: list[np.ndarray] = []
            router_members: list[np.ndarray] = []
            group_conditionals: list[dict[str, np.ndarray]] = []
            all_dev = _stable_rows(context.ensure_references()["dev"].copy())
            dev_positions = {str(value): position for position, value in enumerate(all_dev["id"].astype(str))}
            target_positions = np.asarray([dev_positions[str(value)] for value in validation["id"].astype(str)], dtype=np.int64)
            for member_index, base_seed in enumerate(track_h_experts.SEEDS):
                standalone, router, conditionals = track_h_experts._one_model_prediction(
                    fit.members[member_index], fit.arm, fit.partition, z_val
                )
                conditional = track_h_experts.blend_conditionals(p0, conditionals, fit.partition, alpha=0.5)
                standalone_members.append(standalone)
                conditional_members.append(conditional)
                router_members.append(router)
                group_conditionals.append(conditionals)
                if int(base_seed) in context.options.seeds:
                    for output_name, values in ((arm, standalone), (f"{arm}_cond_seed_child", conditional)):
                        key = (output_name, int(base_seed))
                        accum.setdefault(key, np.zeros((900, 18), dtype=np.float64))[target_positions] = values
                        if output_name.endswith("_seed_child"):
                            estimands[key] = "single_seed_conditional_child"
                            effective_seed = int(fit.seeds[member_index])
                            if effective_seed != int(base_seed) + 10 * int(fold):
                                raise AssertionError("Track H effective seed disagrees with its frozen outer-fold adjustment")
                            metadata = child_seed_metadata.setdefault(key, {
                                "base_seed": np.zeros(900, dtype=np.int64),
                                "effective_seed": np.zeros(900, dtype=np.int64),
                                "seed_fold_invariant": np.zeros(900, dtype=np.bool_),
                            })
                            metadata["base_seed"][target_positions] = int(base_seed)
                            metadata["effective_seed"][target_positions] = effective_seed
                        if router.ndim == 2 and router.shape[1] == 3:
                            routers.setdefault(key, np.zeros((900, 3), dtype=np.float64))[target_positions] = router
            ensemble_probs = np.mean(standalone_members, axis=0, dtype=np.float64)
            mean_conditionals, ensemble_cond = _average_before_blend_conditionals(
                p0, group_conditionals, fit.partition, alpha=0.5
            )
            ensemble_router = np.mean(router_members, axis=0, dtype=np.float64)
            mean_key = (f"{arm}_2seed_mean", PRIMARY_SEED)
            accum.setdefault(mean_key, np.zeros((900, 18), dtype=np.float64))[target_positions] = ensemble_probs
            conditional_mean_key = (f"{arm}_cond", PRIMARY_SEED)
            accum.setdefault(conditional_mean_key, np.zeros((900, 18), dtype=np.float64))[target_positions] = ensemble_cond
            estimands[conditional_mean_key] = "two_seed_average_conditionals_then_single_blend_alpha_0_5"
            if ensemble_router.ndim == 2 and ensemble_router.shape[1] == 3:
                routers.setdefault(conditional_mean_key, np.zeros((900, 3), dtype=np.float64))[target_positions] = ensemble_router
            fit_artifacts = dict(fit.fit_artifacts)
            fit_artifacts["seed_weights_sha256"] = [
                {
                    "seed": int(effective_seed),
                    "base_seed": int(base_seed),
                    "effective_seed": int(effective_seed),
                    "fold_invariant": False,
                    "sha256": str(digest_value),
                }
                for base_seed, effective_seed, digest_value in zip(
                    track_h_experts.SEEDS, fit.seeds, fit.seed_sha256, strict=True
                )
            ]
            fold_outputs[arm] = {"fit_artifacts": fit_artifacts,
                                 "parameter_counts": fit.parameter_counts,
                                 "metadata": fit.training_metadata,
                                 "carrier_sha256": digest}
        diagnostics["folds"][str(fold)] = fold_outputs
        diagnostics["carrier_fits"].append(_save_carrier_fit_audit(context, state, digest, "outer", (fold,)))
    paths: list[pathlib.Path] = []
    diagnostics["budget_skipped_optional_arms"] = sorted(set(skipped_optional))
    for (model, seed), values in sorted(accum.items()):
        if np.all(values == 0.0):
            raise RuntimeError(f"Track H did not fill every OOF row for {model} seed {seed}")
        extras: dict[str, Any] = {}
        if (model, seed) in routers:
            extras["router_prob"] = routers[(model, seed)]
        if (model, seed) in estimands:
            extras["estimand"] = np.full(900, estimands[(model, seed)], dtype=object)
        if (model, seed) in child_seed_metadata:
            extras.update(child_seed_metadata[(model, seed)])
        paths.extend(context.save_oof(model, seed, values, extras=extras or None))
    paths.append(context.write_diagnostic("track_h_diagnostics", diagnostics))
    return paths


def _inner_track_p_folds(context: RunContext, outer_fold: int) -> list[track_p_coupling.InnerFold]:
    refs = context.ensure_references()
    dev = _stable_rows(refs["dev"].copy())
    result: list[track_p_coupling.InnerFold] = []
    for inner_fold in range(5):
        if inner_fold == outer_fold:
            continue
        excluded = tuple(sorted((int(outer_fold), int(inner_fold))))
        state, _digest = context.carrier(excluded, scope="inner")
        inner_train = context.fit_rows(excluded)
        inner_validation = dev.loc[dev["fold"].astype(int).eq(inner_fold)].reset_index(drop=True)
        train_features = context.transform_ids(state, inner_train["id"].astype(str).tolist())
        val_features = context.transform_ids(state, inner_validation["id"].astype(str).tolist())
        result.append(track_p_coupling.InnerFold(
            train_features=train_features,
            train_labels=inner_train["label"].astype(str).tolist(),
            train_sources=inner_train["source_group"].astype(str).tolist(),
            validation_features=val_features,
            validation_labels=inner_validation["label"].astype(str).tolist(),
            validation_prompt_ids=inner_validation["prompt_id"].astype(str).tolist(),
            validation_sources=inner_validation["source_group"].astype(str).tolist(),
            outer_fold=int(outer_fold),
            target_fold=int(inner_fold),
        ))
    return result


def _write_track_p(context: RunContext) -> Sequence[pathlib.Path]:
    dev = _stable_rows(context.ensure_references()["dev"].copy())
    enable_p04 = context.optional_allowed(900.0)
    output_by_model = {name: np.zeros((900, 18), dtype=np.float64) for name in
                       ("R10-P01", "R10-P02", "R10-P02_uniform", "R10-P02_mean", "R10-P03")}
    if enable_p04:
        output_by_model["R10-P04"] = np.zeros((900, 18), dtype=np.float64)
    diagnostics: dict[str, Any] = {"folds": {}, "carrier_fits": [],
                                  "scope_tag": contracts.SCOPE_TAG,
                                  "submission_clearance": contracts.SUBMISSION_CLEARANCE}
    diagnostics["budget_skipped_optional_arms"] = []
    if not enable_p04:
        diagnostics["budget_skipped_optional_arms"].append("R10-P04")
    id_to_position = {str(value): position for position, value in enumerate(dev["id"].astype(str))}
    p02_inner_fit_cache = context.p02_inner_fit_cache
    for fold in range(5):
        training, validation, state, digest, z_train, z_val = _outer_d2(context, fold)
        p0 = context.p0(validation["id"].astype(str).tolist())
        labels = training["label"].astype(str).tolist()
        sources = training["source_group"].astype(str).tolist()
        prompt_ids = training["prompt_id"].astype(str).tolist()
        p01 = track_p_coupling.fit_p01(z_train, labels, sources, prompt_ids=prompt_ids)
        edge_logits = p01.decision_function(z_val)
        p01_probs = track_p_coupling.apply_p01(p0, p01, z_val)
        inner_folds = _inner_track_p_folds(context, fold)
        p02 = track_p_coupling.fit_p02(z_train, labels, sources, prompt_ids, inner_folds,
                                       inner_fit_cache=p02_inner_fit_cache)
        p02_outputs = p02.predict_outputs(p0, z_val)
        p03 = track_p_coupling.apply_p03(p0, edge_logits, validation["label"].astype(str).tolist())
        p04 = None
        if enable_p04:
            p04 = track_p_coupling.apply_p04(p0, edge_logits, validation["label"].astype(str).tolist())
        elif "R10-P04" not in diagnostics["budget_skipped_optional_arms"]:
            diagnostics["budget_skipped_optional_arms"].append("R10-P04")
        targets = np.asarray([id_to_position[str(value)] for value in validation["id"]], dtype=np.int64)
        output_by_model["R10-P01"][targets] = p01_probs
        for name, values in p02_outputs.items():
            output_by_model[name.replace("R10-P02", "R10-P02", 1)][targets] = values
        output_by_model["R10-P03"][targets] = p03.probabilities
        if p04 is not None:
            output_by_model["R10-P04"][targets] = p04.probabilities
        p01_coupled = track_p_coupling.couple_probabilities(p0, edge_logits, return_diagnostics=True)
        p02_coupled = track_p_coupling.couple_probabilities(p0, p02.model.decision_function(z_val), edge_weights=p02.edge_weights, return_diagnostics=True)
        pair01 = track_p_coupling.pair_diagnostics(
            p01, z_train, labels, sources, prompt_ids, z_val,
            validation["label"].astype(str).tolist(), coupled_diagnostics=p01_coupled,
        )
        pair02 = track_p_coupling.pair_diagnostics(
            p02.model, z_train, labels, sources, prompt_ids, z_val,
            validation["label"].astype(str).tolist(), coupled_diagnostics=p02_coupled,
            reliabilities=p02.reliability,
        )
        diagnostics["folds"][str(fold)] = {
            "P01": pair01,
            "P02": pair02,
            "P02_reliability_nonconstant_by_group": p02.reliability_nonconstant_by_group,
            "P02_reliability": p02.reliability,
            "P03_rerank": p03.diagnostics,
            "P04_rerank": None if p04 is None else p04.diagnostics,
            "carrier_sha256": digest,
        }
        diagnostics["carrier_fits"].append(_save_carrier_fit_audit(context, state, digest, "outer", (fold,)))
    paths: list[pathlib.Path] = []
    for model, values in output_by_model.items():
        paths.extend(context.save_oof(model, PRIMARY_SEED, values))
    diagnostics["rerank_diagnostics"] = _combine_rerank_diagnostics(diagnostics["folds"])
    diagnostics["p02_inner_fit_cache"] = {
        "fit_count": p02_inner_fit_cache.total_fits,
        "fit_counts": {f"{left},{right}": int(count) for (left, right), count in sorted(p02_inner_fit_cache.fit_counts.items())},
        "use_counts": {f"{left},{right}": int(count) for (left, right), count in sorted(p02_inner_fit_cache.use_counts.items())},
    }
    paths.append(context.write_diagnostic("track_p_diagnostics", diagnostics))
    return paths


def _combine_rerank_diagnostics(folds: Mapping[str, Any]) -> dict[str, Any]:
    entries = [value["P03_rerank"] for _fold, value in sorted(folds.items(), key=lambda item: int(item[0]))]
    total = sum(int(item["rows"]) for item in entries)
    sums = {
        "top3_oracle_coverage_count": sum(int(item["top3_oracle_coverage_count"] or 0) for item in entries),
        "active_rerank_count": sum(int(item["active_rerank_count"]) for item in entries),
        "eligible_count": sum(int(item["eligible_count"]) for item in entries),
        "out_of_set_fallback_count": sum(int(item["out_of_set_fallback_count"]) for item in entries),
        "rescues_vs_p0": sum(int(item["rescues_vs_p0"] or 0) for item in entries),
        "losses_vs_p0": sum(int(item["losses_vs_p0"] or 0) for item in entries),
    }
    return {"rows": total,
            **sums,
            "top3_oracle_coverage_rate": sums["top3_oracle_coverage_count"] / max(1, total),
            "active_rerank_fraction": sums["active_rerank_count"] / max(1, sums["eligible_count"]),
            "out_of_set_fallback_rate": sums["out_of_set_fallback_count"] / max(1, total),
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE}


def _write_track_s(context: RunContext) -> Sequence[pathlib.Path]:
    dev = _stable_rows(context.ensure_references()["dev"].copy())
    if "text" not in dev.columns:
        raise ValueError("Verified Dev frame must provide text for fold-local length bins")
    dev["_r10_codepoint_length"] = dev["text"].map(lambda value: len(str(value))).astype(np.int64)
    enable_s03 = context.optional_allowed(30.0)
    model_names = ("R10-S00", "R10-S00_cap", "R10-S01", "R10-S02", "R10-S02_full") + (("R10-S03",) if enable_s03 else ())
    outputs = {(name, seed): np.zeros((900, 18), dtype=np.float64) for seed in context.options.seeds for name in model_names}
    diagnostics: dict[str, Any] = {"folds": {}, "carrier_fits": [],
                                  "scope_tag": contracts.SCOPE_TAG,
                                  "submission_clearance": contracts.SUBMISSION_CLEARANCE}
    diagnostics["budget_skipped_optional_arms"] = [] if enable_s03 else ["R10-S03"]
    id_to_position = {str(value): position for position, value in enumerate(dev["id"].astype(str))}
    for fold in range(5):
        training, validation, state, digest, z_train, z_val = _outer_d2(context, fold)
        training = training.copy()
        validation = validation.copy()
        training["_r10_codepoint_length"] = training["text"].map(lambda value: len(str(value))).astype(np.int64)
        validation["_r10_codepoint_length"] = validation["text"].map(lambda value: len(str(value))).astype(np.int64)
        code = contracts.exclusion_code((fold,), scope="outer")
        ids = training["id"].astype(str).tolist()
        labels = training["label"].astype(str).tolist()
        sources = training["source_group"].astype(str).tolist()
        carrier_fit_ids = [
            row_id for row_id, source in zip(ids, sources, strict=True)
            if source.casefold() in {"official", "p1"}
        ]
        if _id_hash(carrier_fit_ids) != state.fit_id_sha256:
            raise ValueError("Track S carrier fit IDs do not match the fitted carrier digest")
        fold_outputs: dict[str, Any] = {}
        targets = np.asarray([id_to_position[str(value)] for value in validation["id"]], dtype=np.int64)
        length_assignment = track_s_domain.fit_outer_length_quartiles(
            training, validation, fold, length_column="_r10_codepoint_length"
        )
        diagnostics.setdefault("length_bins_by_id", {})
        diagnostics["length_bins_by_id"].update({
            str(row_id): int(quartile) for row_id, quartile in
            zip(validation["id"].astype(str), length_assignment.bins, strict=True)
        })
        for seed in context.options.seeds:
            h00_frame = _stable_rows(context.read_oof("R10-H00_linear", seed))
            h00_by_id = h00_frame.set_index("id", drop=False)
            aligned = h00_by_id.loc[validation["id"].astype(str).tolist()].reset_index(drop=True)
            probability_columns = _LABEL_COLUMNS if set(_LABEL_COLUMNS).issubset(aligned.columns) else _PROBABILITY_COLUMNS
            outputs[("R10-S00", seed)][targets] = aligned.loc[:, probability_columns].to_numpy(dtype=np.float64, copy=True)
            fold_outputs.setdefault(str(seed), {})["R10-S00"] = {
                "reuse": "R10-H00_linear", "parameter_count": track_s_domain.AFFINE_PARAMETER_COUNT,
                "fit_rows": len(training), "carrier_sha256": digest,
            }
            for arm in ("R10-S00_cap", "R10-S01", "R10-S02"):
                fit_mask = np.ones(len(training), dtype=bool)
                if arm == "R10-S02":
                    fit_mask = training["source_group"].astype(str).str.casefold().eq("official").to_numpy()
                model = track_s_domain.fit_track_s_arm(
                    z_train[fit_mask], np.asarray(labels, dtype=object)[fit_mask],
                    np.asarray(sources, dtype=object)[fit_mask], np.asarray(ids, dtype=object)[fit_mask], arm,
                    fit_code=code, seed=int(seed), carrier_fit_ids=carrier_fit_ids,
                )
                probabilities = track_s_domain.predict_track_s(model, z_val)
                outputs[(model.model_id, seed)][targets] = probabilities
                fold_outputs[str(seed)][arm] = {
                    "parameter_count": model.parameter_count, "fit_rows": len(model.fit_ids),
                    "carrier_fit_rows": len(model.carrier_fit_ids), "weighted_loss": model.weighted_loss,
                    "branch_weight_mass": model.branch_weight_mass,
                }
        # The full data-removal check has a separately fitted Official-only carrier.
        full_state, full_digest = context.carrier((fold,), scope="outer", official_only=True)
        full_train = _stable_rows(context.ensure_references()["dev"].loc[context.ensure_references()["dev"]["fold"].astype(int).ne(fold)].copy())
        full_train["_r10_codepoint_length"] = full_train["text"].map(lambda value: len(str(value))).astype(np.int64)
        full_carrier_fit_ids = full_train["id"].astype(str).tolist()
        if _id_hash(full_carrier_fit_ids) != full_state.fit_id_sha256:
            raise ValueError("Track S full carrier fit IDs do not match the fitted carrier digest")
        full_val = validation
        full_z_train = context.transform_ids(full_state, full_train["id"].astype(str).tolist())
        full_z_val = context.transform_ids(full_state, full_val["id"].astype(str).tolist())
        for seed in context.options.seeds:
            full_model = track_s_domain.fit_track_s_arm(
                full_z_train, full_train["label"].astype(str).tolist(), full_train["source_group"].astype(str).tolist(),
                full_train["id"].astype(str).tolist(), "R10-S02", fit_code=code, seed=int(seed),
                carrier_fit_ids=full_carrier_fit_ids,
            )
            full_probs = track_s_domain.predict_track_s(full_model, full_z_val)
            outputs[("R10-S02_full", seed)][targets] = full_probs
            if enable_s03:
                s03 = track_s_domain.predict_s03(outputs[("R10-S01", seed)][targets], length_assignment.bins)
                outputs[("R10-S03", seed)][targets] = s03
        diagnostics["folds"][str(fold)] = {
            "models": fold_outputs,
            "carrier_sha256": digest,
            "full_official_carrier_sha256": full_digest,
            "length_cutpoints": list(length_assignment.cutpoints),
            "length_counts": {str(index): int(np.sum(length_assignment.bins == index)) for index in range(1, 5)},
        }
        diagnostics["carrier_fits"].append(_save_carrier_fit_audit(context, state, digest, "outer", (fold,)))
        diagnostics["carrier_fits"].append(_save_carrier_fit_audit(context, full_state, full_digest, "outer", (fold,)))
    paths = []
    for (model, seed), values in outputs.items():
        paths.extend(context.save_oof(model, seed, values))
    paths.append(context.write_diagnostic("track_s_diagnostics", diagnostics))
    return paths


class _FreshSplitBase:
    def __init__(self, context: RunContext, voter: str):
        self.context = context
        self.voter = voter

    @property
    def code_sha256(self) -> str:
        relative = pathlib.Path(__file__).resolve().relative_to(pathlib.Path(__file__).resolve().parents[4]).as_posix()
        return _implementation_digests(self.context, "track_f_nested")[relative]

    def _fit_context(self, context: Mapping[str, Any]) -> tuple[int, ...]:
        return tuple(sorted(int(value) for value in context["excluded_folds"]))

    def _verify_fit_slice(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        row_ids: Sequence[str],
        prompt_ids: Sequence[str],
        context: Mapping[str, Any],
    ) -> None:
        excluded = set(self._fit_context(context))
        dev = _stable_rows(self.context.ensure_references()["dev"].copy())
        permitted = dev.loc[~dev["fold"].astype(int).isin(excluded)].reset_index(drop=True)
        expected_ids = permitted["id"].astype(str).tolist()
        if list(map(str, row_ids)) != expected_ids:
            raise ValueError("F03 fit callback row IDs do not equal its permitted Dev folds")
        if list(map(str, prompt_ids)) != permitted["prompt_id"].astype(str).tolist():
            raise ValueError("F03 fit callback prompt IDs do not match its permitted Dev rows")
        supplied = np.asarray(train_labels)
        expected = np.asarray([contracts.LABEL_TO_INDEX[str(value)] for value in permitted["label"]], dtype=np.int64)
        if supplied.shape != expected.shape:
            raise ValueError("F03 fit callback labels do not align with permitted Dev rows")
        if np.issubdtype(supplied.dtype, np.integer):
            equal = np.array_equal(supplied.astype(np.int64), expected)
        else:
            equal = np.array_equal(np.asarray([contracts.LABEL_TO_INDEX[str(value)] for value in supplied]), expected)
        if not equal:
            raise ValueError("F03 fit callback labels are not the permitted train-only labels")
        matrix = np.asarray(train_features)
        if matrix.ndim != 2 or matrix.shape[0] != len(expected_ids) or not np.isfinite(matrix).all():
            raise ValueError("F03 fit callback features must align with its train-only IDs")

    def _verify_prediction_slice(
        self,
        row_ids: Sequence[str],
        prompt_ids: Sequence[str],
        context: Mapping[str, Any],
    ) -> None:
        target_fold = int(context["target_fold"])
        dev = _stable_rows(self.context.ensure_references()["dev"].copy())
        targets = dev.loc[dev["fold"].astype(int).eq(target_fold)].reset_index(drop=True)
        if list(map(str, row_ids)) != targets["id"].astype(str).tolist():
            raise ValueError("F03 predict callback rows do not equal the declared held-out fold")
        if list(map(str, prompt_ids)) != targets["prompt_id"].astype(str).tolist():
            raise ValueError("F03 predict callback prompts do not match the declared held-out fold")

    def _d2_split(self, exclusions: Sequence[int]) -> tuple[pd.DataFrame, Any, str, np.ndarray]:
        state, digest = self.context.carrier(exclusions, scope=str("outer" if len(exclusions) == 1 else "inner"))
        rows = self.context.fit_rows(exclusions).loc[:, ["id", "prompt_id", "fold", "label", "source_group"]]
        features = self.context.transform_ids(state, rows["id"].astype(str).tolist())
        return rows, state, digest, features

    def _full_carrier_feature_matrix(self) -> np.ndarray:
        # Stable row locators are passed through Track F's fit/predict boundary.
        return np.arange(900, dtype=np.float64).reshape(-1, 1)

    def _all_cache_rows(self) -> pd.DataFrame:
        refs = self.context.ensure_references()
        columns = ["id", "prompt_id", "fold", "label", "source_group"]
        all_rows = pd.concat([refs[name].loc[:, columns] for name in ("dev", "p1", "p2")], ignore_index=True, sort=False)
        all_rows = all_rows.drop_duplicates("id", keep="first").set_index("id", drop=False)
        identity = self.context.ensure_cache()["row_index_identity"]
        ordered = all_rows.loc[identity["id"].astype(str).tolist()].reset_index(drop=True).copy()
        if "prompt_key" not in ordered:
            ordered["prompt_key"] = ordered["prompt_id"].astype(str)
        ordered["model"] = ordered["label"].astype(str)
        return ordered

    def _d2_ids(self, excluded: Sequence[int]) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]]:
        rows = self.context.fit_rows(excluded).loc[:, ["id", "prompt_id", "fold", "label", "source_group"]]
        official = tuple(rows.loc[rows["source_group"].astype(str).str.casefold().eq("official"), "id"].astype(str))
        by_source = {
            source: tuple(rows.loc[rows["source_group"].astype(str).str.casefold().eq(source), "id"].astype(str))
            for source in ("p1", "p2")
        }
        return official, (*by_source["p1"], *by_source["p2"]), by_source


class _FreshRow10Fitter(_FreshSplitBase):
    def fit(self, train_features: np.ndarray, train_labels: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> track_f_fusion.SplitFitArtifact:
        import torch
        from whatsllm.experiments.r08 import bounded as r08_bounded
        from whatsllm.experiments.r08 import mixer as r08_mixer
        from unittest.mock import patch
        self._verify_fit_slice(train_features, train_labels, row_ids, prompt_ids, context)
        excluded = self._fit_context(context)
        rows = self._all_cache_rows()
        cache = self.context.ensure_cache()
        identity = cache["row_index_identity"]["id"].astype(str).tolist()
        positions = {row_id: index for index, row_id in enumerate(identity)}
        raw = {name: np.asarray(cache["arrays"][name]) for name in contracts.BACKBONE_ORDER}
        official = np.flatnonzero(rows["source_group"].astype(str).str.casefold().eq("official").to_numpy()
                                  & ~rows["fold"].astype(int).isin(excluded).to_numpy())
        excluded_idx = np.flatnonzero(rows["source_group"].astype(str).str.casefold().eq("official").to_numpy()
                                      & rows["fold"].astype(int).isin(excluded).to_numpy())
        p1 = np.flatnonzero(rows["source_group"].astype(str).str.casefold().eq("p1").to_numpy())
        p2 = np.flatnonzero(rows["source_group"].astype(str).str.casefold().eq("p2").to_numpy())
        # Each roster is already in cache order; the extra row is a train-only
        # duplicate used only to satisfy the frozen mixer's validation API.
        train_ids = [str(rows.iloc[index]["id"]) for index in official]
        official_indices = np.asarray([positions[value] for value in train_ids], dtype=np.int64)
        excluded_indices = np.asarray([positions[str(rows.iloc[index]["id"])] for index in excluded_idx], dtype=np.int64)
        p1_indices = np.asarray([positions[str(rows.iloc[index]["id"])] for index in p1], dtype=np.int64)
        p2_indices = np.asarray([positions[str(rows.iloc[index]["id"])] for index in p2], dtype=np.int64)
        fit_rows = rows.copy()
        fit_rows.loc[excluded_idx, "label"] = contracts.CANONICAL_LABELS[0]
        fit_rows.loc[excluded_idx, "model"] = contracts.CANONICAL_LABELS[0]
        fit_rows.loc[excluded_idx, "prompt_key"] = "excluded-fold"
        fit_rows.loc[excluded_idx, "prompt_id"] = "excluded-fold"
        train_labels_all = [str(value) for value in fit_rows["label"]]
        train_prompts_all = [str(value) for value in fit_rows["prompt_key"]]
        train_sources_all = [str(value).casefold() for value in fit_rows["source_group"]]
        pools = np.asarray(train_sources_all, dtype=object)
        local_train = np.concatenate((official_indices, p1_indices, p2_indices))
        local_pools = np.asarray(rows["source_group"], dtype=object)[local_train]
        local_official = np.flatnonzero(np.asarray([str(value).casefold() == "official" for value in local_pools]))
        local_p1 = np.flatnonzero(np.asarray([str(value).casefold() == "p1" for value in local_pools]))
        # The excluded fold is a zero-feature, zero-label internal validation row.
        # Its original labels and features are revealed only to predict() later.
        validation_index = int(excluded_indices[0])
        with _masked_fit_features(raw, excluded_indices):
            nap_carrier = r08_mixer.fit_mixer_carrier(
                raw, official_indices, p1_indices, p2_indices=p2_indices,
                excluded_fold_indices=excluded_indices, row_pools=np.asarray(rows["source_group"], dtype=object),
                prep_seed=20261207 + int(context["fit_code"]),
            )
            atoms = r08_mixer.transform_mixer_atoms(nap_carrier, raw, local_train)
            uniform_carrier = r08_mixer.compose_uniform_carrier(atoms).astype(np.float64)
            scatter = r08_bounded.fit_bounded_scatter(
                uniform_carrier,
                np.asarray(rows["label"], dtype=object)[local_train],
                np.asarray(rows["prompt_key"], dtype=object)[local_train],
                local_pools,
                official_train_indices=local_official,
                p1_indices=local_p1,
            )
            operator = r08_bounded.BoundedLinearOperatorTorch(
                r08_bounded.fit_bounded_operator(scatter, arm="10", head_seed=20261207 + 10 * int(context["fit_code"]))
            ).to("cpu")
            with patch.object(r08_mixer, "fit_mixer_carrier", return_value=nap_carrier):
                fitted = r08_mixer.fit_predict_mixer_split(
                    raw, train_labels_all, train_prompts_all, train_sources_all,
                    official_train_indices=official_indices, p1_indices=p1_indices, p2_indices=p2_indices,
                    validation_indices=[validation_index], excluded_fold_indices=excluded_indices,
                    row_pools=pools, backbones=contracts.BACKBONE_ORDER, representation="all_depths_diffs",
                    gate_mode="uniform", prep_seed=20261207 + int(context["fit_code"]),
                    head_seed=20261207 + 10 * int(context["fit_code"]),
                    mask_seed=20261207 + 10 * int(context["fit_code"]), epochs=45, batch_size=144,
                    learning_rate=0.0015, weight_decay=0.02, atom_dropout=0.10, device="cpu", operator_fn=operator,
                )
        model = fitted["model"]
        state = fitted["carrier"]
        model_parameters = [np.ascontiguousarray(value.detach().cpu().numpy()) for value in model.state_dict().values()]
        operator_parameters = [np.ascontiguousarray(value.detach().cpu().numpy()) for value in operator.state_dict().values()]
        model_hash = hashlib.sha256(b"".join(value.tobytes() for value in (*model_parameters, *operator_parameters))).hexdigest()
        carrier_hasher = hashlib.sha256(b"r08-row10-uniform-carrier-v1\0")
        carrier_hasher.update(str(state.prep_seed).encode("ascii"))
        carrier_hasher.update("\n".join(str(rows.iloc[int(index)]["id"]) for index in state.fit_row_indices).encode("utf-8"))
        for backbone in state.backbones:
            fitted_backbone = state.per_backbone[backbone]
            carrier_hasher.update(backbone.encode("utf-8"))
            for value in (fitted_backbone.scaler.mean_, fitted_backbone.scaler.scale_,
                          fitted_backbone.pca.mean_, fitted_backbone.pca.components_):
                carrier_hasher.update(np.ascontiguousarray(value).tobytes())
            for key, scaler in sorted(fitted_backbone.diff_scalers.items()):
                carrier_hasher.update(np.asarray(key, dtype=np.int64).tobytes())
                carrier_hasher.update(np.ascontiguousarray(scaler.mean_).tobytes())
                carrier_hasher.update(np.ascontiguousarray(scaler.scale_).tobytes())
        carrier_digest = carrier_hasher.hexdigest()
        config_hash = _sha256_json({"recipe": "R08_Row10_uniform_1024_whole_soft_nap", "epochs": 45,
                                    "fit_code": int(context["fit_code"]), "prep_seed": 20261207 + int(context["fit_code"]),
                                    "head_seed": 20261207 + 10 * int(context["fit_code"]), "dropout": 0.10})
        self._model_state = (model, state, operator, carrier_digest)
        official_ids, external_ids, external_by_source = self._d2_ids(excluded)
        return track_f_fusion.SplitFitArtifact(
            model=self._model_state,
            model_sha256=model_hash,
            fitter_code_sha256=self.code_sha256,
            config_sha256=config_hash,
            carrier_sha256=carrier_digest,
            fit_ids=official_ids,
            external_fit_ids=external_ids,
            external_fit_ids_by_source=external_by_source,
        )

    def predict(self, artifact: track_f_fusion.SplitFitArtifact, target_features: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> np.ndarray:
        import torch
        from whatsllm.experiments.r08 import mixer as r08_mixer
        self._verify_prediction_slice(row_ids, prompt_ids, context)
        model, state, operator, _digest = artifact.model
        positions = np.asarray([self.context.row_positions[str(value)] for value in row_ids], dtype=np.int64)
        arrays = self.context.ensure_cache()["arrays"]
        target_raw = {name: np.asarray(arrays[name])[positions] for name in contracts.BACKBONE_ORDER}
        atoms = r08_mixer.transform_mixer_atoms(state, target_raw, np.arange(len(positions), dtype=np.int64))
        tensors = r08_mixer._to_tensors(atoms, torch.device("cpu"))
        model.eval()
        with torch.inference_mode():
            logits, _embedding = model(tensors, operator_fn=operator)
            if not torch.isfinite(logits).all():
                raise ValueError("fresh_R08_Row10_standalone produced nonfinite logits")
            probabilities = torch.softmax(logits.to(dtype=torch.float64), dim=-1).cpu().numpy()
            return _ensure_fp64_unit_probs(
                probabilities, name="fresh_R08_Row10_standalone prediction"
            )


class _FreshC02Fitter(_FreshSplitBase):
    def fit(self, train_features: np.ndarray, train_labels: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> track_f_fusion.SplitFitArtifact:
        from whatsllm.experiments.r09 import track_c_generative as r09_track_c
        self._verify_fit_slice(train_features, train_labels, row_ids, prompt_ids, context)
        excluded = self._fit_context(context)
        rows = self._all_cache_rows()
        cache = self.context.ensure_cache()
        raw = {name: np.asarray(cache["arrays"][name]) for name in contracts.BACKBONE_ORDER}
        source = rows["source_group"].astype(str).str.casefold()
        official = np.flatnonzero(source.eq("official").to_numpy() & ~rows["fold"].astype(int).isin(excluded).to_numpy())
        excluded_idx = np.flatnonzero(source.eq("official").to_numpy() & rows["fold"].astype(int).isin(excluded).to_numpy())
        p1 = np.flatnonzero(source.eq("p1").to_numpy())
        p2 = np.flatnonzero(source.eq("p2").to_numpy())
        prep_seed = 20261207 + int(context["fit_code"])
        rows = rows.copy()
        rows.loc[excluded_idx, "label"] = contracts.CANONICAL_LABELS[0]
        rows.loc[excluded_idx, "model"] = contracts.CANONICAL_LABELS[0]
        rows.loc[excluded_idx, "prompt_key"] = "excluded-fold"
        rows.loc[excluded_idx, "prompt_id"] = "excluded-fold"
        with _masked_fit_features(raw, excluded_idx):
            projection = r09_track_c.fit_track_c_projection(
                raw, rows, official_train_indices=official, p1_indices=p1, p2_indices=p2,
                excluded_fold_indices=excluded_idx, d=48, prep_seed=prep_seed,
            )
        complete = np.concatenate((projection.official_train_indices, projection.p1_indices)).astype(np.int64)
        mean_rows = np.concatenate((projection.official_train_indices, projection.p1_indices, projection.p2_indices)).astype(np.int64)
        moments = r09_track_c.estimate_random_effects_moments(
            projection.projected, rows, complete_row_indices=complete, p2_indices=projection.p2_indices,
            mean_row_indices=mean_rows,
        )
        model = r09_track_c.fit_track_c_model(moments, config="R09-C02", seed=prep_seed)
        carrier_digest = r09_track_c._carrier_parameter_sha256(projection)
        parameter_hash = hashlib.sha256(
            np.ascontiguousarray(moments.class_means, dtype=np.float64).tobytes()
            + np.ascontiguousarray(moments.P, dtype=np.float64).tobytes()
            + np.ascontiguousarray(moments.W_star, dtype=np.float64).tobytes()
            + np.ascontiguousarray(moments.sigma_c02, dtype=np.float64).tobytes()
            + np.ascontiguousarray(model.covariances, dtype=np.float64).tobytes()
            + carrier_digest.encode("ascii")
        ).hexdigest()
        config_hash = _sha256_json({"recipe": "R09-C02", "dimension": 48, "fit_code": int(context["fit_code"]),
                                    "prep_seed": prep_seed, "p2_diagonal_update": True})
        artifact_model = (model, projection, carrier_digest)
        official_ids, external_ids, external_by_source = self._d2_ids(excluded)
        return track_f_fusion.SplitFitArtifact(
            model=artifact_model,
            model_sha256=parameter_hash,
            fitter_code_sha256=self.code_sha256,
            config_sha256=config_hash,
            carrier_sha256=carrier_digest,
            fit_ids=official_ids,
            external_fit_ids=external_ids,
            external_fit_ids_by_source=external_by_source,
        )

    def predict(self, artifact: track_f_fusion.SplitFitArtifact, target_features: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> np.ndarray:
        from whatsllm.experiments.r09 import track_c_generative as r09_track_c
        self._verify_prediction_slice(row_ids, prompt_ids, context)
        model, projection, _digest = artifact.model
        positions = np.asarray([self.context.row_positions[str(value)] for value in row_ids], dtype=np.int64)
        arrays = self.context.ensure_cache()["arrays"]
        subset = {name: np.asarray(arrays[name])[positions] for name in contracts.BACKBONE_ORDER}
        uniform_carrier = r09_track_c._uniform_carrier_fp64(projection.carrier, subset)
        projected = projection.pca.transform(uniform_carrier)
        probabilities = r09_track_c.predict_track_c_model(model, projected)["R09-C02"][1]
        return _ensure_fp64_unit_probs(probabilities, name="fresh_C02_standalone prediction")


class _FreshH02Fitter(_FreshSplitBase):
    def fit(self, train_features: np.ndarray, train_labels: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> track_f_fusion.SplitFitArtifact:
        from unittest.mock import patch
        self._verify_fit_slice(train_features, train_labels, row_ids, prompt_ids, context)
        excluded = self._fit_context(context)
        rows, state, digest, z_train = self._d2_split(excluded)
        y_train = rows["label"].astype(str).tolist()
        sources = rows["source_group"].astype(str).tolist()
        fit_holder: dict[str, Any] = {}
        original_fit_h_arm = track_h_experts.fit_h_arm

        def capture_fit(*args: Any, **kwargs: Any) -> Any:
            fitted = original_fit_h_arm(*args, **kwargs)
            fit_holder["fit"] = fitted
            return fitted

        probe_id = str(rows["id"].iloc[0])
        with patch.object(track_h_experts, "fit_h_arm", side_effect=capture_fit):
            track_h_experts.fit_predict_h02_split(
                z_train, z_train[:1], y_train, sources,
                train_ids=rows["id"].astype(str).tolist(), val_ids=[probe_id],
                exclusion_folds=excluded, scope=str(context["scope"]), carrier_sha256=digest,
            )
        fit = fit_holder["fit"]
        config_hash = _sha256_json({"recipe": "R10-H02", "scope": context["scope"],
                                    "excluded_folds": list(excluded), "carrier_sha256": digest})
        seed_hashes = tuple(str(item["sha256"]) for item in fit.fit_artifacts["seed_weights_sha256"])
        official_ids, external_ids, external_by_source = self._d2_ids(excluded)
        return track_f_fusion.SplitFitArtifact(
            model={"fit": fit, "rows": rows, "state": state, "z_train": z_train,
                   "labels": y_train, "sources": sources, "carrier_sha256": digest,
                   "cache": {}},
            model_sha256=fit.fit_sha256,
            fitter_code_sha256=self.code_sha256,
            config_sha256=config_hash,
            carrier_sha256=digest,
            seed_child_sha256=seed_hashes,
            seed_child_seeds=tuple(track_h_experts.SEEDS),
            fit_ids=official_ids,
            external_fit_ids=external_ids,
            external_fit_ids_by_source=external_by_source,
        )

    def predict(self, artifact: track_f_fusion.SplitFitArtifact, target_features: np.ndarray, *, row_ids: Sequence[str], prompt_ids: Sequence[str], context: Mapping[str, Any]) -> np.ndarray:
        import torch
        self._verify_prediction_slice(row_ids, prompt_ids, context)
        model_data = artifact.model
        excluded = tuple(sorted(int(value) for value in context["excluded_folds"]))
        cache = model_data["cache"]
        cache_key = (excluded, str(context["scope"]))
        if cache_key not in cache:
            dev = _stable_rows(self.context.ensure_references()["dev"].copy())
            targets = dev.loc[dev["fold"].astype(int).isin(excluded)].copy()
            targets = _stable_rows(targets)
            z_val = self.context.transform_ids(model_data["state"], targets["id"].astype(str).tolist())
            fit = model_data["fit"]
            output: dict[str, np.ndarray] = {}
            for member in fit.members:
                member_input = torch.as_tensor(z_val, dtype=torch.float64, device="cpu")
                with torch.inference_mode():
                    if isinstance(member, (track_h_experts._FlatMLP, track_h_experts._FlatLinear)):
                        flat_logits = member(member_input)
                        logits_to_check = (flat_logits,)
                    else:
                        router_logits, local_logits, _hidden, _auxiliary = member.forward_details(member_input)
                        logits_to_check = (router_logits, *local_logits)
                    if any(not torch.isfinite(logits).all() for logits in logits_to_check):
                        raise ValueError("fresh_H02_standalone produced nonfinite logits")

                if isinstance(member, (track_h_experts._FlatMLP, track_h_experts._FlatLinear)):
                    probabilities = track_h_experts._softmax(flat_logits.detach().cpu().numpy())
                    router_probabilities = contracts.aggregate_probabilities(
                        probabilities, contracts.GROUP_INDICES
                    )
                    conditional_probabilities: dict[str, np.ndarray] = {}
                    for name, indices in fit.partition:
                        index = np.asarray(indices, dtype=np.int64)
                        local = probabilities[:, index]
                        conditional_probabilities[name] = local / local.sum(axis=1, keepdims=True)
                else:
                    router_probabilities = track_h_experts._softmax(router_logits.detach().cpu().numpy())
                    probabilities = np.zeros((len(z_val), len(contracts.CANONICAL_LABELS)), dtype=np.float64)
                    conditional_probabilities = {}
                    for part_index, (name, indices) in enumerate(fit.partition):
                        local = track_h_experts._softmax(local_logits[part_index].detach().cpu().numpy())
                        index = np.asarray(indices, dtype=np.int64)
                        conditional_probabilities[name] = local
                        probabilities[:, index] = router_probabilities[:, part_index : part_index + 1] * local

                simplex_arrays = (router_probabilities, *conditional_probabilities.values())
                if any(
                    not np.isfinite(values).all()
                    or (values < 0.0).any()
                    or not np.allclose(values.sum(axis=1, dtype=np.float64), 1.0, atol=1e-12, rtol=0.0)
                    for values in simplex_arrays
                ):
                    raise FloatingPointError("fresh_H02_standalone emitted invalid router or conditional probabilities")
                output[str(len(output))] = _ensure_fp64_unit_probs(
                    probabilities, name="fresh_H02 member prediction"
                )
            averaged = np.mean(list(output.values()), axis=0, dtype=np.float64)
            cache[cache_key] = {str(row_id): averaged[index]
                                for index, row_id in enumerate(targets["id"].astype(str).tolist())}
        probabilities = np.asarray([cache[cache_key][str(row_id)] for row_id in row_ids], dtype=np.float64)
        return _ensure_fp64_unit_probs(probabilities, name="fresh_H02_standalone prediction")


def build_f03_fitters(context: RunContext) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return fit-only split fitters and frozen raw features for Track F."""
    refs = context.ensure_references()
    dev = _stable_rows(refs["dev"].copy())
    cache = context.ensure_cache()
    if not context.row_positions:
        identity = cache["row_index_identity"]
        context.row_positions = {str(value): int(position) for position, value in enumerate(identity["id"].astype(str).tolist())}
    positions = np.asarray([context.row_positions[str(value)] for value in dev["id"].astype(str)], dtype=np.int64)
    # Track F's immutable panel hashes the training subset of an archived raw
    # feature matrix; each voter then fits and applies its own exclusion-safe
    # carrier from all four verified backbones inside its split callback.
    features = np.asarray(cache["arrays"][contracts.BACKBONE_ORDER[0]][positions], dtype=np.float64)
    fitters = {
        track_f_fusion.VOTERS[0]: _FreshRow10Fitter(context, track_f_fusion.VOTERS[0]),
        track_f_fusion.VOTERS[1]: _FreshC02Fitter(context, track_f_fusion.VOTERS[1]),
        track_f_fusion.VOTERS[2]: _FreshH02Fitter(context, track_f_fusion.VOTERS[2]),
    }
    return {voter: features for voter in track_f_fusion.VOTERS}, fitters


def _write_track_f_nested(context: RunContext) -> Sequence[pathlib.Path]:
    refs = context.ensure_references()
    dev = _stable_rows(refs["dev"].copy())
    labels = dev["label"].astype(str).tolist()
    folds = dev["fold"].astype(int).to_numpy()
    ids = dev["id"].astype(str).tolist()
    prompts = dev["prompt_id"].astype(str).tolist()
    context.replay = context.replay or contracts.load_archived_anchor_replay(context.root)
    if context.anchor_p0 is None:
        context.anchor_p0 = _frame_probabilities(context.read_oof("r08_Row10_B8", PRIMARY_SEED).sort_values("id", kind="stable"))
    feature_sets, fitters = build_f03_fitters(context)
    result = track_f_fusion.run_fresh_nested_panel(
        features_by_voter=feature_sets,
        labels=labels,
        folds=folds,
        row_ids=ids,
        prompt_ids=prompts,
        reference_p0_probabilities=context.anchor_p0,
        reference_p0_ids=ids,
        fitters=fitters,
    )
    dag = result["provenance_dag"].to_dict()
    dag_payload = json.dumps(dag, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    verified_dag = track_f_fusion.ProvenanceDAG.from_json(dag_payload)
    track_f_fusion.verify_r10_provenance_dag(
        verified_dag,
        logits_by_node=result["logits_payloads"],
        prompt_ids_by_row_id=dict(zip(ids, prompts, strict=True)),
        labels_by_row_id=dict(zip(ids, labels, strict=True)),
    )
    outputs = result["readouts"]
    paths: list[pathlib.Path] = []
    name_map = {
        track_f_fusion.READOUT_FIXED: "R10-F03_fixed",
        track_f_fusion.READOUT_B0: "R10-F03_B0",
        track_f_fusion.READOUT_JOINT: "R10-F03",
    }
    for readout, frame in result["oof_frames"].items():
        if readout not in name_map:
            continue
        canonical = name_map[readout]
        probabilities = _frame_probabilities(frame)
        paths.extend(context.save_oof(canonical, PRIMARY_SEED, probabilities))
    # The DAG file is JSON-only; logits and model arrays remain outside it.
    paths.append(context.write_diagnostic("track_f_nested_dag", {
        "provenance_dag": dag,
        "fit_count": result["fit_count"],
        "directed_slice_count": result["directed_slice_count"],
        "provenance_verification": result["provenance_verification"],
        "calibrations": result.get("fold_calibrations", []),
        "per_fold_metrics": result.get("per_fold_metrics", {}),
        "complementarity_gate": result["complementarity_gate"],
        "p0_comparison_only": result["p0_comparison_only"],
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }))
    return paths


def _run_eval(context: RunContext) -> Sequence[pathlib.Path]:
    result = evaluate.run_evaluation(
        context.root,
        runs_dir=context.options.runs_dir,
        research_dir=context.options.research_dir,
        registry_path=context.options.registry_path,
    )
    return [context.research_root / name for name in result["outputs"]]


def _run_bench(context: RunContext) -> Sequence[pathlib.Path]:
    carrier_started = time.perf_counter()
    training = context.fit_rows((0,))
    outer_state, outer_hash = context.carrier((0,), scope="outer")
    z_train = context.transform_ids(outer_state, training["id"].astype(str).tolist())
    carrier_seconds = time.perf_counter() - carrier_started
    pair_started = time.perf_counter()
    pair_model = track_p_coupling.fit_p01(
        z_train, training["label"].astype(str).tolist(),
        training["source_group"].astype(str).tolist(),
        prompt_ids=training["prompt_id"].astype(str).tolist(),
    )
    pair_seconds = time.perf_counter() - pair_started
    pair_state, pair_hash = context.carrier((0, 1), scope="inner")
    payload = {
        "outer_carrier_sha256": outer_hash,
        "pair_carrier_sha256": pair_hash,
        "outer_fit_id_sha256": outer_state.fit_id_sha256,
        "pair_fit_id_sha256": pair_state.fit_id_sha256,
        "carrier_seconds": float(carrier_seconds),
        "pair_seconds": float(pair_seconds),
        "pair_parameter_count": int(pair_model.parameter_count),
        "status": "ONE_FOLD_CARRIER_AND_P01_TIMING_ONLY",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    return [context.write_diagnostic("bench_diagnostics", payload)]


STAGE_HANDLERS: Mapping[str, Callable[[RunContext], Sequence[pathlib.Path]]] = {
    "replay": _write_track_replay,
    "track_f_fixed": _write_fixed_fusion,
    "track_h": _write_track_h,
    "track_p": _write_track_p,
    "track_s": _write_track_s,
    "track_f_nested": _write_track_f_nested,
    "eval": _run_eval,
    "bench": _run_bench,
}


def _cache_digests(registry: Mapping[str, Any]) -> dict[str, str]:
    cache = registry.get("cache", {})
    result: dict[str, str] = {}
    if cache.get("row_index_sha256"):
        result["row_index.parquet"] = str(cache["row_index_sha256"])
    for name, value in cache.get("backbones", {}).items():
        if isinstance(value, Mapping) and value.get("sha256"):
            result[str(name)] = str(value["sha256"])
    return result


def _implementation_digests(context: RunContext, stage: str) -> dict[str, str]:
    source_root = pathlib.Path(__file__).resolve().parents[4]
    paths = [pathlib.Path(__file__), pathlib.Path(evaluate.__file__), pathlib.Path(contracts.__file__)]
    if stage == "track_f_fixed":
        paths.append(pathlib.Path(track_f_fusion.__file__))
    if stage in {"track_h", "track_p", "track_s", "track_f_nested"}:
        paths.extend(pathlib.Path(module.__file__) for module in (track_h_experts, track_p_coupling, track_s_domain, track_f_fusion))
    if stage == "track_f_nested":
        from whatsllm.experiments.r08 import bounded, mixer
        from whatsllm.experiments.r09 import track_c_generative
        paths.extend(pathlib.Path(module.__file__) for module in (bounded, mixer, track_c_generative))
    result: dict[str, str] = {}
    for path in sorted(set(paths), key=lambda item: item.as_posix()):
        absolute = pathlib.Path(os.path.abspath(path))
        relative = absolute.relative_to(source_root).as_posix()
        cursor = source_root
        for part in pathlib.PurePosixPath(relative).parts:
            cursor = cursor / part
            if os.lstat(cursor).st_mode & 0o170000 == 0o120000:
                raise ValueError("R10 implementation source symlinks are forbidden")
        result[relative] = _sha256_file(absolute)
    return result


def _actual_input_digests(context: RunContext, stage: str) -> dict[str, str]:
    cache_key = f"inputs:{stage}"
    if cache_key in context.binding_input_cache:
        return dict(context.binding_input_cache[cache_key])
    result: dict[str, str] = {}
    if stage in {"replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested", "eval"}:
        if "verified_split_content" not in context.binding_input_cache:
            try:
                references = contracts.verify_split_and_admission_r10(context.root)
                split_payload = b"".join(
                    frame[["id", "prompt_id", "fold", "label"]].astype(str).sort_values("id", kind="stable").to_csv(index=False).encode("utf-8")
                    for frame in (references["dev"], references["p1"], references["p2"])
                )
                context.binding_input_cache["verified_split_content"] = hashlib.sha256(split_payload).hexdigest()
            except (OSError, ValueError, KeyError, FileNotFoundError):
                context.binding_input_cache["verified_split_content"] = "UNAVAILABLE"
        result["verified_split_content"] = context.binding_input_cache["verified_split_content"]
    if stage == "replay":
        if "archive_inputs" not in context.binding_input_cache:
            archive_inputs: dict[str, str] = {}
            records: list[Mapping[str, Any]] = []
            for value in context.registry.get("archive", {}).get("members", {}).values():
                records.extend(value if isinstance(value, list) else [value])
            for record in records:
                if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
                    continue
                relative = str(record["path"])
                try:
                    safe = contracts.validate_artifact_path(relative, project_root=context.root, must_exist=True)
                    archive_inputs[relative] = hashlib.sha256(safe.read_bytes()).hexdigest()
                except (OSError, ValueError, PermissionError):
                    archive_inputs[relative] = "MISSING_OR_INVALID"
            context.binding_input_cache["archive_inputs"] = archive_inputs
        result.update(context.binding_input_cache["archive_inputs"])
    if stage in {"track_h", "track_p", "track_s", "track_f_nested"}:
        if "cache_inputs" not in context.binding_input_cache:
            cache_inputs: dict[str, str] = {}
            cache_paths = ["runs/NTL-R07/frozen_embeddings_v2/row_index.parquet"] + [
                f"runs/NTL-R07/frozen_embeddings_v2/{name}.npy" for name in contracts.BACKBONE_ORDER
            ]
            for relative in cache_paths:
                try:
                    safe = contracts.validate_artifact_path(relative, project_root=context.root, role="frozen_cache", must_exist=True)
                    cache_inputs[relative] = hashlib.sha256(safe.read_bytes()).hexdigest()
                except (OSError, ValueError, PermissionError):
                    cache_inputs[relative] = "MISSING_OR_INVALID"
            context.binding_input_cache["cache_inputs"] = cache_inputs
        result.update(context.binding_input_cache["cache_inputs"])
    context.binding_input_cache[cache_key] = dict(result)
    return result


def _stage_manifest_path(context: RunContext, stage: str) -> pathlib.Path:
    return context.runs_root / "manifests" / f"{stage}.manifest.json"


def _manifest_attempt_name(manifest_path: pathlib.Path) -> str | None:
    if manifest_path.parent.name != "manifests":
        return None
    attempt = manifest_path.parent.parent.name
    return attempt if re.fullmatch(r"run-[0-9]{3,}", attempt) else None


def _verify_manifest_inheritance(
    manifest: Mapping[str, Any], manifest_path: pathlib.Path, project_root: pathlib.Path,
    active: set[str] | None = None,
) -> bool:
    """Verify every cross-attempt output against an explicitly pinned source manifest."""
    attempt = _manifest_attempt_name(manifest_path)
    if attempt is None or manifest.get("attempt_id") != attempt:
        return False
    records = manifest.get("outputs")
    if not isinstance(records, list):
        return False
    cross_attempt: list[Mapping[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
            return False
        relative = pathlib.PurePosixPath(str(record["path"]))
        parts = relative.parts
        if (len(parts) < 4 or parts[:2] not in {("runs", "NTL-R10"), ("research", "NTL-R10")}
                or not re.fullmatch(r"run-[0-9]{3,}", parts[2])):
            return False
        if parts[2] != attempt:
            cross_attempt.append(record)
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
        source_path = contracts.validate_artifact_path(source_relative, project_root=project_root,
                                                        role="r10_output", must_exist=True)
        source_raw = source_path.read_bytes()
        if hashlib.sha256(source_raw).hexdigest() != source_digest:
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


def _find_stage_manifest(context: RunContext, stage: str) -> pathlib.Path | None:
    current = _stage_manifest_path(context, stage)
    try:
        return _validate_path(current, context.root, must_exist=True)
    except (ValueError, FileNotFoundError, PermissionError):
        pass
    for prior_root in context.prior_attempt_roots:
        candidate = prior_root / "manifests" / f"{stage}.manifest.json"
        try:
            return _validate_path(candidate, context.root, must_exist=True)
        except (ValueError, FileNotFoundError, PermissionError):
            continue
    return None


def _expected_oof_keys(stage: str, seeds: Sequence[int]) -> set[tuple[str, int, int]]:
    roster: list[tuple[str, tuple[int, ...]]] = []
    primary = (PRIMARY_SEED,)
    if stage == "replay":
        roster = [(name, primary) for name in ("ref_7g", "ref_B8", "ref_C9", "r08_Row10_B8", "r08_Row06_B8")]
    elif stage == "track_f_fixed":
        roster = [(name, primary) for name in ("R10-F01", "R10-F02")]
    elif stage == "track_h":
        for arm in ("R10-H00", "R10-H00_linear", "R10-H01", "R10-H02", "R10-H03", "R10-H04"):
            roster.extend(((arm, tuple(seeds)), (f"{arm}_cond_seed_child", tuple(seeds))))
            roster.extend(((f"{arm}_2seed_mean", primary), (f"{arm}_cond", primary)))
    elif stage == "track_p":
        roster = [(name, primary) for name in ("R10-P01", "R10-P02", "R10-P02_uniform", "R10-P02_mean", "R10-P03")]
    elif stage == "track_s":
        roster = [(name, tuple(seeds)) for name in ("R10-S00", "R10-S00_cap", "R10-S01", "R10-S02", "R10-S02_full")]
    elif stage == "track_f_nested":
        roster = [(name, primary) for name in ("R10-F03", "R10-F03_B0", "R10-F03_fixed")]
    return {(model, int(seed), fold) for model, model_seeds in roster for seed in model_seeds for fold in range(5)}


def _manifest_oof_keys(outputs: Sequence[Mapping[str, Any]]) -> set[tuple[str, int, int]]:
    keys: set[tuple[str, int, int]] = set()
    for item in outputs:
        relative = pathlib.PurePosixPath(str(item.get("path", "")))
        parts = relative.parts
        if relative.suffix != ".parquet" or "oof" not in parts:
            continue
        index = parts.index("oof")
        if len(parts) <= index + 3:
            continue
        try:
            seed = int(parts[index + 2].removeprefix("seed-"))
            fold = int(relative.stem.removeprefix("fold-"))
        except ValueError:
            continue
        keys.add((parts[index + 1], seed, fold))
    return keys


def _stage_manifest_hash(context: RunContext, stage: str) -> str | None:
    path = _find_stage_manifest(context, stage)
    if path is None:
        return None
    try:
        return _guarded_sha256(path, context.root)
    except (ValueError, FileNotFoundError, PermissionError):
        return None


def _bindings(context: RunContext, stage: str) -> dict[str, Any]:
    parents: dict[str, str] = {}
    parent_refs: dict[str, dict[str, str]] = {}
    for parent in STAGE_PARENTS[stage]:
        parent_path = context.pinned_stage_manifests.get(parent) or _find_stage_manifest(context, parent)
        if parent_path is not None:
            digest = _guarded_sha256(parent_path, context.root)
            parents[parent] = digest
            parent_refs[parent] = {
                "path": contracts.to_project_relative_posix(parent_path, project_root=context.root),
                "sha256": digest,
            }
    inputs = _actual_input_digests(context, stage)
    cache_digests = {key: value for key, value in inputs.items() if key.startswith("runs/NTL-R07/frozen_embeddings_v2/")}
    return {
        "stage_recipe": STAGE_RECIPES[stage],
        "seeds": list(context.options.seeds),
        "registry_sha256": context.registry_sha256,
        "split_sha256": contracts.R06_SPLIT_SHA256,
        "cache_digests": cache_digests if cache_digests else _cache_digests(context.registry),
        "input_sha256": inputs,
        "implementation_sha256": _implementation_digests(context, stage),
        "cache_path": contracts.to_project_relative_posix(context.options.cache_dir, project_root=context.root),
        "numerical_environment_sha256": context.numerical_environment["sha256"],
        "upstream_stage_manifest_sha256": parents,
        "upstream_stage_manifests": parent_refs,
    }


def _manifest_is_current(context: RunContext, stage: str, bindings: Mapping[str, Any]) -> bool:
    for parent in STAGE_PARENTS[stage]:
        if _stage_manifest_hash(context, parent) is None:
            return False
        if not _manifest_is_current(context, parent, _bindings(context, parent)):
            return False
    path = _stage_manifest_path(context, stage)
    try:
        safe_manifest_path = _validate_path(path, context.root, must_exist=True)
    except (ValueError, FileNotFoundError, PermissionError):
        return False
    try:
        with safe_manifest_path.open("rb") as handle:
            manifest = json.loads(handle.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if (manifest.get("status") != "COMPLETE" or manifest.get("attempt_id") != context.runs_root.name
            or manifest.get("bindings") != _native(bindings)
            or not _verify_manifest_inheritance(manifest, safe_manifest_path, context.root)):
        return False
    input_digests = bindings.get("input_sha256")
    if not isinstance(input_digests, Mapping) or any(
        str(value) in {"MISSING_OR_INVALID", "UNAVAILABLE"} for value in input_digests.values()
    ):
        return False
    if not isinstance(bindings.get("implementation_sha256"), Mapping) or not bindings.get("implementation_sha256"):
        return False
    outputs = manifest.get("outputs", [])
    if not isinstance(outputs, list) or not outputs:
        return False
    expected_diagnostic = {
        "replay": "replay_diagnostics.json",
        "track_f_fixed": "track_f_fixed_diagnostics.json",
        "track_h": "track_h_diagnostics.json",
        "track_p": "track_p_diagnostics.json",
        "track_s": "track_s_diagnostics.json",
        "track_f_nested": "track_f_nested_dag.json",
    }.get(stage)
    output_names = {pathlib.PurePosixPath(str(item.get("path", ""))).name for item in outputs if isinstance(item, Mapping)}
    if expected_diagnostic is not None and expected_diagnostic not in output_names:
        return False
    if stage in {"replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested"}:
        if not _expected_oof_keys(stage, context.options.seeds).issubset(_manifest_oof_keys(outputs)):
            return False
    for item in outputs:
        if not isinstance(item, Mapping) or not item.get("sha256"):
            return False
        relative = str(item.get("path", ""))
        try:
            candidate = contracts.validate_artifact_path(relative, project_root=context.root, role="r10_output", must_exist=True)
        except (ValueError, FileNotFoundError, PermissionError):
            return False
        if not candidate.is_file() or _guarded_sha256(candidate, context.root) != item.get("sha256"):
            return False
    return True


def _next_attempt_options(context: RunContext) -> tuple[pathlib.Path, pathlib.Path]:
    current_relative = context.options.runs_dir
    if len(current_relative.parts) != 3 or current_relative.parts[:2] != ("runs", "NTL-R10"):
        raise ValueError("A stale skip-completed run requires a canonical incrementing attempt directory")
    base = context.root / "runs" / "NTL-R10"
    attempts: list[int] = []
    if base.exists():
        for child in base.iterdir():
            if child.name.startswith("run-") and len(child.name) == 7 and child.name[4:].isdigit():
                if os.lstat(child).st_mode & 0o170000 == 0o120000:
                    raise ValueError("R10 attempt directories cannot be symlinks")
                attempts.append(int(child.name[4:]))
    attempt = max(attempts, default=-1) + 1
    run_relative = pathlib.Path("runs") / "NTL-R10" / f"run-{attempt:03d}"
    research_relative = pathlib.Path("research") / "NTL-R10" / f"run-{attempt:03d}"
    return run_relative, research_relative


def _hydrate_verified_stage_manifests(context: RunContext, prior_root: pathlib.Path) -> None:
    """Pin and reuse only prior manifests whose complete bindings still verify."""
    prior_relative = pathlib.Path(contracts.to_project_relative_posix(prior_root, project_root=context.root))
    prior_options = RunOptions(**{**context.options.__dict__, "runs_dir": prior_relative})
    prior_context = RunContext(
        options=prior_options,
        registry=context.registry,
        registry_sha256=context.registry_sha256,
        numerical_environment=context.numerical_environment,
        refs=context.refs,
        cache=context.cache,
        binding_input_cache={},
    )
    artifact_roots: list[pathlib.Path] = [prior_root]
    for stage in STAGE_ORDER[:6]:
        prior_manifest = _stage_manifest_path(prior_context, stage)
        bindings = _bindings(prior_context, stage)
        if not _manifest_is_current(prior_context, stage, bindings):
            continue
        safe_prior = _validate_path(prior_manifest, context.root, must_exist=True)
        payload = safe_prior.read_bytes()
        inherited = json.loads(payload.decode("utf-8"))
        for output in inherited.get("outputs", []):
            if not isinstance(output, Mapping) or not isinstance(output.get("path"), str):
                continue
            relative_output = str(output["path"])
            if pathlib.PurePosixPath(relative_output).suffix == ".parquet":
                context.inherited_oof_paths.add(relative_output)
            parts = pathlib.PurePosixPath(relative_output).parts
            if len(parts) >= 3 and parts[:2] == ("runs", "NTL-R10") and re.fullmatch(r"run-[0-9]{3,}", parts[2]):
                artifact_root = context.root / "runs" / "NTL-R10" / parts[2]
                if artifact_root not in artifact_roots:
                    artifact_roots.append(artifact_root)
        target = _stage_manifest_path(context, stage)
        wrapped = dict(inherited)
        wrapped["attempt_id"] = context.runs_root.name
        wrapped["inherited_from_manifest_path"] = contracts.to_project_relative_posix(safe_prior, project_root=context.root)
        wrapped["inherited_from_manifest_sha256"] = hashlib.sha256(payload).hexdigest()
        wrapped["bindings"] = _native(_bindings(context, stage))
        _write_immutable(target, _json_bytes(wrapped), project_root=context.root)
        context.pinned_stage_manifests[stage] = target
    context.prior_attempt_roots = tuple(artifact_roots)


def _row_level_oof_emitted(context: RunContext, outputs: Sequence[pathlib.Path]) -> bool:
    oof_root = (context.runs_root / "oof").resolve()
    for path in outputs:
        candidate = pathlib.Path(path).resolve()
        if candidate.suffix != ".parquet":
            continue
        try:
            candidate.relative_to(oof_root)
            return True
        except ValueError:
            continue
    return False


def _append_resource_event(context: RunContext, event: Mapping[str, Any]) -> None:
    path = context.runs_root / "resource_ledger.json"
    _preflight_output_path(path, context.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _native(dict(event))
    contracts._assert_no_home_strings(payload)
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    _validate_path(path, context.root, must_exist=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write_stage_manifest(context: RunContext, stage: str, bindings: Mapping[str, Any], outputs: Sequence[pathlib.Path], elapsed: float) -> tuple[pathlib.Path, str]:
    if not outputs:
        raise ValueError(f"R10 stage {stage} cannot publish COMPLETE without verified outputs")
    expected_diagnostic = {
        "replay": "replay_diagnostics.json",
        "track_f_fixed": "track_f_fixed_diagnostics.json",
        "track_h": "track_h_diagnostics.json",
        "track_p": "track_p_diagnostics.json",
        "track_s": "track_s_diagnostics.json",
        "track_f_nested": "track_f_nested_dag.json",
    }.get(stage)
    names = {pathlib.Path(item).name for item in outputs}
    if expected_diagnostic is not None and expected_diagnostic not in names:
        raise ValueError(f"R10 stage {stage} did not emit its required diagnostics JSON")
    if stage in {"replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested"}:
        if not any(pathlib.Path(item).suffix == ".parquet" for item in outputs):
            raise ValueError(f"R10 producer stage {stage} did not emit row-level OOF parquet artifacts")
        records_for_roster = [{"path": contracts.to_project_relative_posix(path, project_root=context.root)}
                              for path in outputs]
        if not _expected_oof_keys(stage, context.options.seeds).issubset(_manifest_oof_keys(records_for_roster)):
            raise ValueError(f"R10 stage {stage} output roster is incomplete")
    records = []
    for path in sorted({pathlib.Path(item) for item in outputs}, key=lambda item: item.as_posix()):
        _validate_path(path, context.root, must_exist=True)
        records.append({"path": contracts.to_project_relative_posix(path, project_root=context.root),
                        "sha256": _guarded_sha256(path, context.root)})
    manifest = {
        "schema_version": 1,
        "stage": stage,
        "attempt_id": context.runs_root.name,
        "status": "COMPLETE",
        "row_level_oof_emitted": _row_level_oof_emitted(context, outputs),
        "bindings": _native(bindings),
        "outputs": records,
        "elapsed_seconds": float(elapsed),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    path = _stage_manifest_path(context, stage)
    payload = _json_bytes(manifest)
    try:
        existing_path = _validate_path(path, context.root, must_exist=True)
    except (ValueError, FileNotFoundError, PermissionError):
        existing_path = None
    if existing_path is not None:
        try:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if existing.get("status") == "COMPLETE" and existing.get("bindings") == _native(bindings):
                if _manifest_is_current(context, stage, bindings):
                    return path, _guarded_sha256(path, context.root)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    _write_immutable(path, payload, project_root=context.root)
    return path, _guarded_sha256(path, context.root)


def _resolve_options(args: argparse.Namespace) -> RunOptions:
    root = pathlib.Path(args.project_dir).resolve()
    registry = pathlib.Path(args.registry) if args.registry else evaluate.default_registry_path(root)
    if not registry.is_absolute():
        registry = root / registry
    stages = _parse_stages(args.stages)
    seeds = _parse_seeds(args.seeds)
    if not 1 <= int(args.cpu_threads) <= 16:
        raise ValueError("R10 CPU thread count must be in 1..16")
    if float(args.max_stage_minutes) <= 0.0 or float(args.max_total_hours) <= 0.0:
        raise ValueError("R10 execution budgets must be positive")
    runs_dir = _relative_path(args.runs_dir)
    research_dir = _relative_path(args.research_dir)
    attempt_prefix = "run-"
    explicit_attempt = len(runs_dir.parts) == 3 and runs_dir.parts[:2] == ("runs", "NTL-R10") and runs_dir.name.startswith(attempt_prefix)
    if explicit_attempt:
        attempt_name = runs_dir.name
        if research_dir == pathlib.Path("research/NTL-R10"):
            research_dir = research_dir / attempt_name
    elif runs_dir == pathlib.Path("runs/NTL-R10"):
        base = root / runs_dir
        seen: list[int] = []
        if base.exists():
            for child in base.iterdir():
                if not child.name.startswith(attempt_prefix) or len(child.name) != 7 or not child.name[4:].isdigit():
                    continue
                if os.lstat(child).st_mode & 0o170000 == 0o120000:
                    raise ValueError("R10 attempt directories cannot be symlinks")
                seen.append(int(child.name[4:]))
        select_existing = bool(args.skip_completed) or stages == ("eval",)
        attempt_number = max(seen, default=0) if select_existing else max(seen, default=-1) + 1
        attempt_name = f"run-{attempt_number:03d}"
        runs_dir = runs_dir / attempt_name
        if research_dir == pathlib.Path("research/NTL-R10"):
            research_dir = research_dir / attempt_name
    return RunOptions(
        project_dir=root,
        cache_dir=_relative_path(args.cache_dir),
        runs_dir=runs_dir,
        research_dir=research_dir,
        registry_path=registry,
        stages=stages,
        seeds=seeds,
        cpu_threads=int(args.cpu_threads),
        preferred_gpu=int(args.preferred_gpu),
        force_cpu=bool(args.force_cpu),
        skip_completed=bool(args.skip_completed),
        max_stage_minutes=float(args.max_stage_minutes),
        max_total_hours=float(args.max_total_hours),
    )


def _relative_path(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    if path.is_absolute():
        raise ValueError("R10 CLI artifact directories must be project-relative")
    if any(part in {"..", ""} for part in pathlib.PurePosixPath(path.as_posix()).parts):
        raise ValueError("R10 CLI artifact directories cannot traverse outside the project")
    return path


def _parse_stages(value: str | Sequence[str]) -> tuple[str, ...]:
    raw = value if not isinstance(value, str) else value.split(",")
    selected = tuple(str(item).strip() for item in raw if str(item).strip())
    if not selected or len(selected) != len(set(selected)) or any(item not in STAGE_ORDER for item in selected):
        raise ValueError("Stages must be a unique comma-separated R10 stage list")
    order = {name: position for position, name in enumerate(STAGE_ORDER)}
    if tuple(sorted(selected, key=order.__getitem__)) != selected:
        raise ValueError("R10 stages must follow their canonical execution order")
    return selected


def _parse_seeds(value: str | Sequence[int]) -> tuple[int, ...]:
    raw = value if not isinstance(value, str) else value.split(",")
    seeds = tuple(int(item) for item in raw)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be unique integer values")
    if PRIMARY_SEED not in seeds:
        raise ValueError(f"R10 execution requires the frozen primary seed {PRIMARY_SEED}")
    if not set(seeds).issubset(set(track_h_experts.SEEDS)):
        raise ValueError("R10 execution seeds must match the frozen Track H member seeds")
    return seeds


def _check_execution_budget(context: RunContext, stage: str) -> None:
    now = time.perf_counter()
    stage_elapsed = 0.0 if context.stage_started_at is None else now - context.stage_started_at
    total_elapsed = 0.0 if context.run_started_at is None else now - context.run_started_at
    if stage_elapsed >= context.options.max_stage_minutes * 60.0:
        raise TimeoutError(f"R10 stage {stage} budget expired before launch")
    if total_elapsed >= context.options.max_total_hours * 3600.0:
        raise TimeoutError(f"R10 total budget expired before launching {stage}")


def run_pipeline(args: argparse.Namespace, *, stage_handlers: Mapping[str, Callable[[RunContext], Sequence[pathlib.Path]]] | None = None) -> dict[str, Any]:
    options = _resolve_options(args)
    contracts.configure_cpu_threads(options.cpu_threads)
    safe_registry = _validate_path(options.registry_path, options.project_dir, role="r10_freeze", must_exist=True)
    registry_payload = safe_registry.read_bytes()
    registry = json.loads(registry_payload.decode("utf-8"))
    environment = _capture_numerical_environment(options.cpu_threads)
    context = RunContext(
        options=options,
        registry=registry,
        registry_sha256=hashlib.sha256(registry_payload).hexdigest(),
        numerical_environment=environment,
        stage_handlers=stage_handlers,
    )
    prior_root = context.runs_root
    if options.skip_completed:
        stale_requested_stage = any(
            not _manifest_is_current(context, stage, _bindings(context, stage))
            for stage in options.stages
        )
        if stale_requested_stage:
            run_relative, research_relative = _next_attempt_options(context)
            context.options.runs_dir = run_relative
            context.options.research_dir = research_relative
            _hydrate_verified_stage_manifests(context, prior_root)
    selected_handlers = dict(STAGE_HANDLERS)
    if stage_handlers is not None:
        selected_handlers.update(stage_handlers)
    total_started = time.perf_counter()
    context.run_started_at = total_started
    results: dict[str, Any] = {"stages": [], "scope_tag": contracts.SCOPE_TAG,
                                "submission_clearance": contracts.SUBMISSION_CLEARANCE}
    _append_resource_event(context, {"event": "run_started",
                                     "stages": list(options.stages),
                                     "seeds": list(options.seeds),
                                     "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                     "scope_tag": contracts.SCOPE_TAG,
                                     "submission_clearance": contracts.SUBMISSION_CLEARANCE})
    for stage in options.stages:
        stage_started = time.perf_counter()
        context.stage_started_at = stage_started
        binding = _bindings(context, stage)
        manifest_path = _stage_manifest_path(context, stage)
        relative_manifest = contracts.to_project_relative_posix(manifest_path, project_root=context.root)
        if options.skip_completed and _manifest_is_current(context, stage, binding):
            safe_manifest = _validate_path(manifest_path, context.root, must_exist=True)
            with safe_manifest.open("rb") as handle:
                prior_manifest = json.loads(handle.read().decode("utf-8"))
            _append_resource_event(context, {"event": "stage_skipped", "stage": stage,
                                             "manifest_path": relative_manifest,
                                             "manifest_sha256": _stage_manifest_hash(context, stage),
                                             "row_level_oof_emitted": bool(prior_manifest.get("row_level_oof_emitted", False)),
                                             "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                             "scope_tag": contracts.SCOPE_TAG,
                                             "submission_clearance": contracts.SUBMISSION_CLEARANCE})
            results["stages"].append({"stage": stage, "status": "SKIPPED_COMPLETE",
                                       "row_level_oof_emitted": bool(prior_manifest.get("row_level_oof_emitted", False))})
            continue
        _append_resource_event(context, {"event": "stage_started", "stage": stage,
                                         "manifest_path": relative_manifest,
                                         "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                         "scope_tag": contracts.SCOPE_TAG,
                                         "submission_clearance": contracts.SUBMISSION_CLEARANCE})
        try:
            if stage != "bench":
                _check_execution_budget(context, stage)
            carrier_count_before = len(context.carrier_paths)
            outputs = list(selected_handlers[stage](context))
            outputs.extend(context.carrier_paths[carrier_count_before:])
            elapsed = time.perf_counter() - stage_started
            if elapsed > options.max_stage_minutes * 60.0:
                raise TimeoutError(f"R10 stage {stage} exceeded its stage budget")
            if time.perf_counter() - total_started > options.max_total_hours * 3600.0:
                raise TimeoutError("R10 total execution budget was exceeded")
            manifest, digest = _write_stage_manifest(context, stage, binding, outputs, elapsed)
            context.pinned_stage_manifests.pop(stage, None)
            row_level_oof_emitted = _row_level_oof_emitted(context, outputs)
            relative_outputs = [contracts.to_project_relative_posix(path, project_root=context.root)
                                for path in outputs]
            _append_resource_event(context, {"event": "stage_completed", "stage": stage,
                                             "manifest_path": contracts.to_project_relative_posix(manifest, project_root=context.root),
                                             "manifest_sha256": digest,
                                             "output_paths": relative_outputs,
                                             "row_level_oof_emitted": row_level_oof_emitted,
                                             "elapsed_seconds": float(elapsed),
                                             "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                             "scope_tag": contracts.SCOPE_TAG,
                                             "submission_clearance": contracts.SUBMISSION_CLEARANCE})
            results["stages"].append({"stage": stage, "status": "COMPLETE", "manifest_sha256": digest,
                                      "outputs": relative_outputs, "elapsed_seconds": float(elapsed),
                                      "row_level_oof_emitted": row_level_oof_emitted})
        except Exception as exc:
            elapsed = time.perf_counter() - stage_started
            _append_resource_event(context, {"event": "stage_failed", "stage": stage,
                                             "error_type": type(exc).__name__, "elapsed_seconds": float(elapsed),
                                             "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                             "scope_tag": contracts.SCOPE_TAG,
                                             "submission_clearance": contracts.SUBMISSION_CLEARANCE})
            raise
    results["elapsed_seconds"] = float(time.perf_counter() - total_started)
    _append_resource_event(context, {"event": "run_completed",
                                     "elapsed_seconds": results["elapsed_seconds"],
                                     "timestamp_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                                     "scope_tag": contracts.SCOPE_TAG,
                                     "submission_clearance": contracts.SUBMISSION_CLEARANCE})
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run staged, CPU-first NTL-R10 experiment stages")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--cache-dir", default="runs/NTL-R07/frozen_embeddings_v2")
    parser.add_argument("--runs-dir", default="runs/NTL-R10")
    parser.add_argument("--research-dir", default="research/NTL-R10")
    parser.add_argument("--registry", default="research/NTL-R10/EXPERIMENT_REGISTRY.json")
    parser.add_argument("--stages", default="replay,track_f_fixed,track_h,track_p,track_s,track_f_nested,eval")
    parser.add_argument("--seeds", default="20261207,20261208")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--preferred-gpu", type=int, default=0)
    parser.add_argument("--force-cpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--max-stage-minutes", type=float, default=90.0)
    parser.add_argument("--max-total-hours", type=float, default=8.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
