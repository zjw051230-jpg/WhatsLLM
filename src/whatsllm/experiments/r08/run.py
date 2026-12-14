"""Staged NTL-R08 pipeline runner.

Production fitting is intended for the authorized remote worker only. The
``--synthetic`` path is a deterministic, offline smoke harness and never reads
the official split or frozen feature cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import threading
import time
from collections import defaultdict
from typing import Any, Mapping, Sequence

# This module must cap CPU libraries before NumPy (and later torch) initialize
# when the caller has already requested a CPU-only run.
if "--force-cpu" in sys.argv:
    for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_thread_env] = "16"

import numpy as np
import pandas as pd

from whatsllm.experiments.r08 import bounded, contracts, evaluate, factorial, mixer, nested

STAGE_ORDER = ("replay", "f0", "f1_f2", "n", "g", "eval")
_F0_IDS = (
    "r08_01_f0_raw_ce", "r08_02_f0_raw_supcon",
    "r08_03_f0_whitened_ce", "r08_04_f0_whitened_supcon",
)
_F1F2_CONFIGS = (
    ("r08_05_f1_l100_uniform", contracts.BACKBONE_ORDER, "l100_only", "uniform"),
    ("r08_06_f1_f2_no14b_learned", contracts.BACKBONE_ORDER[:3], "all_depths_diffs", "learned"),
    ("r08_07_f1_encoders_learned", contracts.BACKBONE_ORDER[:2], "all_depths_diffs", "learned"),
    ("r08_08_f2_uniform_n_raw", contracts.BACKBONE_ORDER, "all_depths_diffs", "uniform"),
    ("r08_09_f2_learned", contracts.BACKBONE_ORDER, "all_depths_diffs", "learned"),
)
_N_IDS = {
    "08": "r08_08_f2_uniform_n_raw",
    "10": "r08_10_n_whole_soft_nap",
    "11": "r08_11_n_matched_random",
    "12": "r08_12_n_discriminative_dual",
}
_PROMPT_SCHEMA_VERSION = "canonical_prompt_id_v1"


class _FitBudgetStop(InterruptedError):
    """Internal safe-boundary stop used to leave the current fit incomplete."""


class _PerFitTimer:
    """Track elapsed time for one base fit, independent of its stage batch."""

    def __init__(self) -> None:
        self.started_at: float | None = None
        self.last_elapsed_seconds = 0.0

    def begin(self, now: float | None = None) -> None:
        self.started_at = time.perf_counter() if now is None else float(now)

    def elapsed(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        current = time.perf_counter() if now is None else float(now)
        return max(0.0, current - self.started_at)

    def finish(self, now: float | None = None) -> float:
        self.last_elapsed_seconds = self.elapsed(now)
        self.started_at = None
        return self.last_elapsed_seconds


class _F0BoundaryMonitor:
    """Adapt F0's monitor-only API to contention and deadline callbacks."""

    def __init__(self, check: Any, stop_check: Any, begin_fit: Any, finish_fit: Any) -> None:
        self.gpu_id = 4
        self._check = check
        self._stop_check = stop_check
        self._begin_fit = begin_fit
        self._finish_fit = finish_fit
        self._fit_active = False

    def check_if_due(self, *, force: bool = False) -> None:
        self._check()
        if self._stop_check():
            raise _FitBudgetStop("F0 fit stopped at a budget boundary")

    def fit_boundary(self) -> None:
        if self._fit_active:
            self._finish_fit()
            self._fit_active = False
        else:
            self._begin_fit()
            self._fit_active = True
        self.check_if_due(force=True)

    def check(self, *, force: bool = False) -> None:
        self.check_if_due(force=force)


def _resume_bindings(
    *, cache_digests: Mapping[str, Any], registry_sha: str,
) -> dict[str, Any]:
    return {
        "cache_audit_sha256": contracts.F3_DIAGNOSTICS_SHA256,
        "cache_digests": dict(cache_digests),
        "split_sha256": contracts.R06_SPLIT_SHA256,
        "registry_sha256": str(registry_sha),
        "prompt_schema_version": _PROMPT_SCHEMA_VERSION,
    }


def _select_device_profile(
    *, preferred_gpu: int, cpu_threads: int, force_cpu: bool = False,
) -> tuple[str, str, int | None, int, Mapping[str, Any]]:
    selection = contracts.select_authorized_device(
        preferred_gpu=int(preferred_gpu), fallback_cpu_threads=int(cpu_threads),
        allow_cuda=not force_cpu,
    )
    device = str(selection["device"])
    physical_gpu_raw = selection.get("physical_gpu")
    physical_gpu = None if physical_gpu_raw is None else int(physical_gpu_raw)
    backend = f"cuda:{physical_gpu}" if device.startswith("cuda") and physical_gpu is not None else "cpu"
    return (
        device, backend, physical_gpu, int(selection.get("cpu_threads", cpu_threads)),
        selection.get("threadpool_limit_state", {}),
    )


def _recipe_signature(
    *, config_id: str, seed: int, epochs: int, svd_dim: int, backend: str,
) -> dict[str, Any]:
    return {
        "config_id": str(config_id), "seed": int(seed), "epochs": int(epochs),
        "svd_dim": int(svd_dim), "backend": str(backend),
        "prompt_schema_version": _PROMPT_SCHEMA_VERSION,
    }


def _pack_payload(value: Any, arrays: dict[str, np.ndarray], prefix: str = "payload") -> Any:
    """Pack nested numeric model state into NPZ arrays plus JSON structure."""
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("outer reuse payload cannot contain object arrays")
        key = f"{prefix}_{len(arrays):06d}"
        arrays[key] = np.asarray(value)
        return {"__array__": key}
    if isinstance(value, Mapping):
        return {str(key): _pack_payload(child, arrays, f"{prefix}_{key}") for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return {"__sequence__": [_pack_payload(child, arrays, f"{prefix}_{index}") for index, child in enumerate(value)], "kind": "tuple" if isinstance(value, tuple) else "list"}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported outer reuse payload value: {type(value).__name__}")


def _unpack_payload(value: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    if isinstance(value, Mapping):
        if "__array__" in value:
            return np.asarray(arrays[str(value["__array__"])])
        if "__sequence__" in value:
            items = [_unpack_payload(child, arrays) for child in value["__sequence__"]]
            return tuple(items) if value.get("kind") == "tuple" else items
        return {str(key): _unpack_payload(child, arrays) for key, child in value.items()}
    return value


def _outer_reuse_paths(
    root: pathlib.Path, runs_dir: pathlib.Path, *, attempt: int, voter: str, fold: int,
) -> tuple[pathlib.Path, pathlib.Path]:
    relative_runs = runs_dir.resolve().relative_to(root.resolve())
    base = root / relative_runs / f"attempt-{attempt:02d}" / "reuse_outer" / voter / f"fold-{fold}"
    return base.with_suffix(".npz"), base.with_suffix(".manifest.json")


def _save_outer_reuse_bundle(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    *,
    attempt: int,
    voter: str,
    fold: int,
    bundle: Mapping[str, Any],
    bindings: Mapping[str, Any],
    backend: str,
    epochs: int,
    svd_dim: int,
) -> None:
    """Persist validated numeric Row 06/12 outer reuse state."""
    result = bundle["result"]
    logits = np.asarray(bundle["logits"])
    probabilities = np.asarray(bundle["probabilities"], dtype=np.float64)
    validation_indices = np.asarray(bundle["validation_indices"], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {
        "logits": logits,
        "probabilities": probabilities,
        "validation_indices": validation_indices,
    }
    payload_tree = _pack_payload(nested._model_payload(voter, result), arrays)
    npz_path, manifest_path = _outer_reuse_paths(
        root, runs_dir, attempt=attempt, voter=voter, fold=fold,
    )
    digest = contracts.write_atomic_npz(npz_path, arrays, "r08_fit_npz", project_root=root)
    manifest = {
        "schema_version": "ntl_r08_outer_reuse_manifest_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        **dict(bindings),
        "recipe_signature": _recipe_signature(
            config_id=voter, seed=20261207, epochs=epochs, svd_dim=svd_dim,
            backend=backend,
        ),
        "backend": str(backend),
        "voter": voter,
        "fold": int(fold),
        "payload_tree": payload_tree,
        "fit_node": bundle["fit_node"],
        "prediction_node": bundle["prediction_node"],
        "logits_sha256": nested.canonical_logits_sha256(logits),
        "artifacts": [{
            "name": "outer_reuse_npz", "path": npz_path.relative_to(root).as_posix(),
            "role": "r08_fit_npz", "sha256": digest,
        }],
    }
    contracts.write_atomic_json(manifest_path, manifest, "r08_manifest_json", project_root=root)


def _load_outer_reuse_bundle(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    *,
    attempt: int,
    voter: str,
    fold: int,
    bindings: Mapping[str, Any],
    expected_backend: str,
    epochs: int,
    svd_dim: int,
) -> dict[str, Any] | None:
    npz_path, manifest_path = _outer_reuse_paths(
        root, runs_dir, attempt=attempt, voter=voter, fold=fold,
    )
    if not npz_path.exists() or not manifest_path.exists():
        return None
    manifest = contracts.load_validated_json(manifest_path, "r08_manifest_json", project_root=root)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != "ntl_r08_outer_reuse_manifest_v1"
        or manifest.get("voter") != voter or int(manifest.get("fold", -1)) != int(fold)
        or manifest.get("backend") != expected_backend
        or any(manifest.get(key) != value for key, value in bindings.items())
        or manifest.get("recipe_signature") != _recipe_signature(
            config_id=voter, seed=20261207, epochs=epochs, svd_dim=svd_dim,
            backend=expected_backend,
        )
    ):
        return None
    entries = contracts.validate_manifest_entries(
        manifest, project_root=root, role_map={"default": "r08_fit_npz", "outer_reuse_npz": "r08_fit_npz"},
    )
    records = manifest.get("artifacts", [])
    digest = next((item.get("sha256") for item in records if isinstance(item, Mapping) and item.get("name") == "outer_reuse_npz"), None)
    if len(entries) != 1 or entries[0] != npz_path.resolve(strict=True) or not digest:
        raise ValueError("outer reuse manifest does not bind its expected NPZ")
    arrays = contracts.load_validated_npz(
        entries[0], "r08_fit_npz", project_root=root, expected_sha256=str(digest), allow_pickle=False,
    )
    logits = arrays["logits"]
    if nested.canonical_logits_sha256(logits) != manifest.get("logits_sha256"):
        raise ValueError("outer reuse canonical logits digest mismatch")
    result = {
        "_nested_fit_payload": _unpack_payload(manifest.get("payload_tree"), arrays),
        "logits": logits,
        "probabilities": arrays["probabilities"],
        "validation_indices": arrays["validation_indices"],
    }
    return {
        "result": result, "logits": logits, "probabilities": arrays["probabilities"],
        "validation_indices": arrays["validation_indices"],
        "fit_node": manifest["fit_node"], "prediction_node": manifest["prediction_node"],
        "attempt": int(attempt), "backend": str(expected_backend),
    }


def _attach_outer_provenance(
    bundle: Mapping[str, Any],
    *, voter: str, fold: int, fit_indices: np.ndarray, val: np.ndarray,
    fit_folds: Sequence[int], row_ids: np.ndarray, prompt_keys: np.ndarray,
) -> dict[str, Any]:
    result = bundle["result"]
    schedule = nested.nested_seed_schedule(20261207, fold)
    dag = nested.ProvenanceDAG()
    fit_node = nested._add_fit_node(
        dag, voter, result, scope="outer_fit", excluded=[fold], fits=fit_folds,
        target=None, fit_indices=fit_indices, ids=row_ids, prompts=prompt_keys,
        seed_schedule=schedule, metadata={"outer_fold": fold, "fit_rows": len(fit_indices)},
    )
    logits = np.asarray(bundle["logits"])
    # Use the canonical nested FP64 digest explicitly while persisting the
    # provenance node; this is intentionally independent of source FP32 dtype.
    logits_digest = nested.canonical_logits_sha256(logits)
    prediction_node = nested._add_prediction_node(
        dag, voter, scope="outer_prediction", excluded=[fold], fits=fit_folds,
        target=fold, outer=fold, fit_node=fit_node, fit_indices=fit_indices,
        pred_indices=val, ids=row_ids, prompts=prompt_keys, logits=logits,
        probabilities=np.asarray(bundle["probabilities"]),
        seed=schedule["preprocessing"], metadata={"outer_fold": fold},
    )
    if prediction_node.get("metadata", {}).get("logits_sha256") != logits_digest:
        raise AssertionError("outer reuse logits digest differs from nested canonical FP64 digest")
    return {**dict(bundle), "fit_node": fit_node, "prediction_node": prediction_node}


class _ContentionWatcher:
    """Poll an authorized GPU without sending signals or touching other jobs."""

    def __init__(self, monitor: contracts.ContentionMonitor | None, interval: float = 60.0) -> None:
        self.monitor = monitor
        self.interval = float(interval)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.monitor is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._poll, name="r08-contention-watch", daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.monitor.check()
            except BaseException as exc:  # propagated at a safe fit boundary
                self._error = exc
                self._stop.set()

    def check(self) -> None:
        if self._error is not None:
            raise self._error
        if self.monitor is not None:
            self.monitor.check()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _project_path(root: pathlib.Path, path: str | pathlib.Path) -> pathlib.Path:
    candidate = pathlib.Path(path).expanduser()
    return candidate if candidate.is_absolute() else root / candidate


def _existing_attempt_numbers(runs_dir: pathlib.Path) -> list[int]:
    values: list[int] = []
    if runs_dir.exists():
        for path in runs_dir.glob("attempt-*"):
            if path.is_dir() and path.name.removeprefix("attempt-").isdigit():
                values.append(int(path.name.removeprefix("attempt-")))
    return sorted(set(values))


def _next_attempt_pair(runs_dir: pathlib.Path) -> int:
    occupied = set(_existing_attempt_numbers(runs_dir))
    for candidate in range(1000):
        if candidate not in occupied and candidate + 1 not in occupied:
            return candidate
    raise RuntimeError("could not find a fresh R08 attempt and retry directory")


def _stage_list(value: str | Sequence[str]) -> tuple[str, ...]:
    raw = value.split(",") if isinstance(value, str) else list(value)
    stages = tuple(item.strip() for item in raw if str(item).strip())
    if not stages or len(stages) != len(set(stages)) or any(item not in STAGE_ORDER for item in stages):
        raise ValueError(f"stages must be a unique subset of {','.join(STAGE_ORDER)}")
    positions = [STAGE_ORDER.index(item) for item in stages]
    if positions != sorted(positions):
        raise ValueError("stages must follow the frozen order replay,f0,f1_f2,n,g,eval")
    return stages


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.platform()}
    from importlib import metadata
    for name in ("numpy", "pandas", "scikit-learn", "torch", "pyarrow", "scipy"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def _canonical_ids(frame: pd.DataFrame) -> pd.Series:
    if "id" not in frame:
        raise ValueError("frozen row index is missing id")
    return frame["id"].astype(str)


def _column(frame: pd.DataFrame, options: Sequence[str], *, description: str) -> str:
    for option in options:
        if option in frame.columns:
            return option
    raise ValueError(f"frozen row index is missing {description}; expected one of {tuple(options)}")


def _save_oof_fold(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    name: str,
    frame: pd.DataFrame,
    *,
    attempt: int,
    seed: int,
    fold: int,
    backend: str = "UNKNOWN",
    heldout_geometry: Mapping[str, Any] | None = None,
    bindings: Mapping[str, Any] | None = None,
    epochs: int = 45,
    svd_dim: int = 320,
) -> pathlib.Path:
    relative_runs = runs_dir.resolve().relative_to(root.resolve())
    base = pathlib.Path(relative_runs) / f"attempt-{attempt:02d}" / "oof" / name / f"seed-{seed}" / f"fold-{fold}.parquet"
    output_path = root / base
    digest = contracts.write_atomic_parquet(output_path, frame, "r08_oof_parquet", project_root=root)
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = {
        "schema_version": "ntl_r08_fit_oof_manifest_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "config_id": name,
        "seed": int(seed),
        "fold": int(fold),
        "backend": str(backend),
        **dict(bindings or {}),
        "recipe_signature": _recipe_signature(
            config_id=name, seed=seed, epochs=epochs, svd_dim=svd_dim, backend=backend,
        ),
        "heldout_geometry": dict(heldout_geometry or {}),
        "artifacts": [{"name": "oof", "path": output_path.relative_to(root).as_posix(), "role": "r08_oof_parquet", "sha256": digest}],
    }
    contracts.write_atomic_json(manifest_path, manifest, "r08_manifest_json", project_root=root)
    return output_path


def _load_verified_oof_fold(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    name: str,
    *,
    attempt: int,
    seed: int,
    fold: int,
    bindings: Mapping[str, Any] | None = None,
    expected_backend: str | None = None,
    epochs: int = 45,
    svd_dim: int = 320,
) -> pd.DataFrame | None:
    try:
        relative_runs = runs_dir.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError("runs_dir must remain under the project runs tree")
    path = root / relative_runs / f"attempt-{attempt:02d}" / "oof" / name / f"seed-{seed}" / f"fold-{fold}.parquet"
    manifest_path = path.with_suffix(".manifest.json")
    if not path.exists() or not manifest_path.exists():
        return None
    manifest = contracts.load_validated_json(manifest_path, "r08_manifest_json", project_root=root)
    if (
        manifest.get("schema_version") != "ntl_r08_fit_oof_manifest_v1"
        or manifest.get("config_id") != name
        or int(manifest.get("seed", -1)) != int(seed)
        or int(manifest.get("fold", -1)) != int(fold)
    ):
        raise ValueError(f"completed artifact manifest does not match requested fit: {manifest_path}")
    backend = str(manifest.get("backend", "UNKNOWN"))
    if (
        any(manifest.get(key) != value for key, value in (bindings or {}).items())
        or manifest.get("recipe_signature") != _recipe_signature(
            config_id=name, seed=seed, epochs=epochs, svd_dim=svd_dim, backend=backend,
        )
        or (expected_backend is not None and backend != str(expected_backend))
    ):
        return None
    validated_entries = contracts.validate_manifest_entries(
        manifest,
        project_root=root,
        role_map={"default": "r08_oof_parquet", "oof": "r08_oof_parquet"},
    )
    expected = next((record.get("sha256") for record in manifest.get("artifacts", []) if isinstance(record, Mapping) and record.get("name") == "oof"), None)
    if len(validated_entries) != 1 or not expected:
        raise ValueError(f"completed artifact manifest is malformed: {manifest_path}")
    if validated_entries[0] != path.resolve(strict=True):
        raise ValueError(f"completed artifact manifest points to an unexpected OOF path: {manifest_path}")
    frame = contracts.load_validated_parquet(validated_entries[0], "r08_oof_parquet", project_root=root, expected_sha256=str(expected))
    frame.attrs["backend"] = backend
    if 0 <= int(fold) < 5:
        frame.attrs["backend_by_fold"] = {str(fold): backend}
    geometry = manifest.get("heldout_geometry")
    if isinstance(geometry, Mapping) and geometry:
        frame.attrs["heldout_geometry"] = dict(geometry)
    return frame


def _write_nested_stage_manifest(
    root: pathlib.Path,
    output_dir: pathlib.Path,
    result: Mapping[str, Any],
    *,
    backend: str,
    bindings: Mapping[str, Any] | None = None,
    epochs: int = 45,
    svd_dim: int = 320,
) -> None:
    artifacts: list[dict[str, str]] = []
    for rule, path_value in result.get("oof_paths", {}).items():
        path = pathlib.Path(path_value)
        validated = contracts.validate_artifact_path(path, "r08_oof_parquet", project_root=root)
        artifacts.append({
            "name": f"oof:{rule}", "path": validated.relative_to(root).as_posix(),
            "role": "r08_oof_parquet",
            "sha256": contracts.sha256_file(validated, "r08_oof_parquet", project_root=root),
        })
    for name in ("provenance_dag.json", "calibration_summary.json"):
        path = output_dir / name
        validated = contracts.validate_artifact_path(path, "r08_report_json", project_root=root)
        artifacts.append({
            "name": name, "path": validated.relative_to(root).as_posix(),
            "role": "r08_report_json",
            "sha256": contracts.sha256_file(validated, "r08_report_json", project_root=root),
        })
    contracts.write_atomic_json(
        output_dir / "stage_manifest.json",
        {
            "schema_version": "ntl_r08_nested_stage_manifest_v1",
            "backend": str(backend),
            **dict(bindings or {}),
            "recipe_signature": _recipe_signature(
                config_id="G_nested_panel", seed=20261207, epochs=epochs,
                svd_dim=svd_dim, backend=backend,
            ),
            "artifacts": artifacts,
        },
        "r08_manifest_json", project_root=root,
    )


def _load_verified_nested_stage(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    *,
    attempt: int,
    fold_ids: Mapping[int, Sequence[str]],
    bindings: Mapping[str, Any] | None = None,
    expected_backend: str | None = None,
    epochs: int = 45,
    svd_dim: int = 320,
) -> dict[str, Any] | None:
    try:
        relative_runs = runs_dir.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("runs_dir must remain under project root") from exc
    output_dir = root / relative_runs / f"attempt-{attempt:02d}" / "G"
    manifest_path = output_dir / "stage_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = contracts.load_validated_json(manifest_path, "r08_manifest_json", project_root=root)
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != "ntl_r08_nested_stage_manifest_v1":
        raise ValueError(f"invalid Track G stage manifest: {manifest_path}")
    backend = str(manifest.get("backend", "UNKNOWN"))
    if (
        any(manifest.get(key) != value for key, value in (bindings or {}).items())
        or manifest.get("recipe_signature") != _recipe_signature(
            config_id="G_nested_panel", seed=20261207, epochs=epochs,
            svd_dim=svd_dim, backend=backend,
        )
        or (expected_backend is not None and backend != str(expected_backend))
    ):
        return None
    paths = contracts.validate_manifest_entries(manifest, project_root=root, role_map={})
    records = manifest.get("artifacts")
    if not isinstance(records, Sequence) or len(records) != len(paths):
        raise ValueError("Track G manifest artifact records do not align")
    loaded: dict[str, Any] = {}
    for record, path in zip(records, paths, strict=True):
        if not isinstance(record, Mapping) or not isinstance(record.get("sha256"), str):
            raise ValueError("Track G artifact record has no SHA-256")
        role = str(record.get("role"))
        name = str(record.get("name"))
        if role == "r08_oof_parquet":
            loaded[name] = contracts.load_validated_parquet(
                path, role, project_root=root, expected_sha256=str(record["sha256"])
            )
        elif role == "r08_report_json":
            loaded[name] = contracts.load_validated_json(
                path, role, project_root=root, expected_sha256=str(record["sha256"])
            )
        else:
            raise ValueError(f"unexpected Track G artifact role: {role}")
    oof = {rule: loaded.get(f"oof:{rule}") for rule in nested.POOLING_RULES}
    if any(not isinstance(frame, pd.DataFrame) for frame in oof.values()):
        raise ValueError("Track G verified manifest is missing one or more OOF tables")
    for frame in oof.values():
        frame.attrs["backend"] = backend
        frame.attrs["backend_by_fold"] = {str(fold): backend for fold in range(5)}
    dag = loaded.get("provenance_dag.json")
    calibration = loaded.get("calibration_summary.json")
    if not isinstance(dag, Mapping) or not isinstance(calibration, Mapping):
        raise ValueError("Track G verified manifest is missing provenance or calibration")
    c2_outer = loaded.get("oof:C2_outer")
    if not isinstance(c2_outer, pd.DataFrame):
        raise ValueError("Track G verified manifest is missing C2_outer OOF")
    c2_outer.attrs["backend"] = backend
    c2_outer.attrs["backend_by_fold"] = {str(fold): backend for fold in range(5)}
    nested.verify_nested_provenance_dag(dag, fold_ids)
    return {
        "oof": oof,
        "c2_outer": c2_outer,
        "provenance_dag": dag,
        "calibration": calibration.get("folds", {}),
        "fit_counts": calibration.get("fit_counts", {}),
        "backend": backend,
        "status": "SHA256_VERIFIED_AND_PROVENANCE_VERIFIED",
    }


def _oof_frame(
    row_index: pd.DataFrame,
    probabilities: np.ndarray,
    indices: Sequence[int] | np.ndarray,
    *,
    fold: int,
    seed: int,
) -> pd.DataFrame:
    idx = np.asarray(indices, dtype=np.int64)
    if probabilities.shape != (len(idx), 18) or not np.isfinite(probabilities).all():
        raise ValueError("fitted probabilities do not align to validation indices")
    ids = _canonical_ids(row_index).to_numpy()
    # prompt_key remains namespaced for fitting/scatter. OOF identity is the
    # canonical, unprefixed prompt_id attached by the validated cache loader.
    prompt_col = _column(row_index, ("prompt_id",), description="canonical prompt_id")
    label_col = _column(row_index, ("label", "model", "y_true"), description="canonical label")
    out = pd.DataFrame({
        "id": ids[idx],
        "prompt_id": row_index.iloc[idx][prompt_col].astype(str).to_numpy(),
        "fold": np.full(len(idx), int(fold), dtype=np.int64),
        "y_true": row_index.iloc[idx][label_col].astype(str).to_numpy(),
        "seed": np.full(len(idx), int(seed), dtype=np.int64),
    })
    for class_index in range(18):
        out[f"prob_{class_index}"] = np.asarray(probabilities[:, class_index], dtype=np.float64)
    return out


def _combine_frames(frames: Sequence[pd.DataFrame], *, expected_n: int) -> pd.DataFrame:
    if not frames:
        raise ValueError("no complete OOF fold artifacts to combine")
    out = pd.concat(frames, ignore_index=True)
    duplicates = out.loc[out["id"].astype(str).duplicated(keep=False), "id"].astype(str).unique().tolist()
    if len(out) != expected_n or duplicates:
        membership = {
            str(value): [index for index, frame in enumerate(frames) if str(value) in set(frame["id"].astype(str))]
            for value in duplicates[:5]
        }
        frame_info = [
            {"rows": len(frame), "folds": sorted(pd.to_numeric(frame["fold"], errors="coerce").dropna().astype(int).unique().tolist()) if "fold" in frame else None,
             "first_id": str(frame["id"].iloc[0]) if len(frame) else None}
            for frame in frames
        ]
        raise ValueError(f"combined OOF is incomplete or duplicated: {len(out)} != {expected_n}; duplicate_ids={membership}; frames={frame_info}")
    return out


def _find_verified_oof_fold(
    root: pathlib.Path, runs_dir: pathlib.Path, name: str, *, seed: int, fold: int,
    bindings: Mapping[str, Any], epochs: int, svd_dim: int,
    expected_backend: str | None = None,
) -> pd.DataFrame | None:
    for attempt in reversed(_existing_attempt_numbers(runs_dir)):
        frame = _load_verified_oof_fold(
            root, runs_dir, name, attempt=attempt, seed=seed, fold=fold,
            bindings=bindings, expected_backend=expected_backend,
            epochs=epochs, svd_dim=svd_dim,
        )
        if frame is not None:
            return frame
    return None


def _verified_discovered_oof_inventory_sha256(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    *,
    bindings: Mapping[str, Any],
    epochs: int,
    svd_dim: int,
    fold_ids: Mapping[int, Sequence[str]],
) -> str:
    """Digest every discovered, fully validated OOF and its diagnostics."""
    allowed_ids = set(_F0_IDS) | {item[0] for item in _F1F2_CONFIGS} | set(_N_IDS.values())
    allowed_ids.update(nested.POOLING_RULES)
    allowed_ids.add("C2_outer")
    oof_pairs: list[tuple[str, str]] = []
    diagnostic_pairs: list[tuple[str, str]] = []
    for attempt in _existing_attempt_numbers(runs_dir):
        attempt_dir = runs_dir / f"attempt-{attempt:02d}"
        for manifest_path in sorted(attempt_dir.rglob("*.manifest.json")):
            # Every manifest read uses the Sol #5 validated role/path loader.
            manifest = contracts.load_validated_json(
                manifest_path, "r08_manifest_json", project_root=root,
            )
            if not isinstance(manifest, Mapping) or manifest.get("schema_version") != "ntl_r08_fit_oof_manifest_v1":
                continue
            name = str(manifest.get("config_id", ""))
            if name not in allowed_ids:
                continue
            seed = int(manifest.get("seed", -1))
            fold = int(manifest.get("fold", -1))
            frame = _load_verified_oof_fold(
                root, runs_dir, name, attempt=attempt, seed=seed, fold=fold,
                bindings=bindings, expected_backend=None, epochs=epochs, svd_dim=svd_dim,
            )
            if frame is None:
                continue
            artifacts = manifest.get("artifacts", [])
            oof_digest = next((
                str(item["sha256"]) for item in artifacts
                if isinstance(item, Mapping) and item.get("name") == "oof"
            ), None)
            if not oof_digest:
                raise ValueError(f"verified OOF manifest is missing its digest: {manifest_path}")
            oof_pairs.append((f"{name}@seed-{seed}/fold-{fold}", oof_digest))
            geometry = manifest.get("heldout_geometry")
            if isinstance(geometry, Mapping) and geometry:
                canonical = json.dumps(
                    evaluate._json_safe(geometry), sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False,
                ).encode("utf-8")
                diagnostic_pairs.append((
                    f"geometry:{name}@seed-{seed}/fold-{fold}",
                    hashlib.sha256(canonical).hexdigest(),
                ))

        g_result = _load_verified_nested_stage(
            root, runs_dir, attempt=attempt, fold_ids=fold_ids,
            bindings=bindings, expected_backend=None, epochs=epochs, svd_dim=svd_dim,
        )
        if g_result is None:
            continue
        stage_manifest_path = attempt_dir / "G" / "stage_manifest.json"
        stage_manifest = contracts.load_validated_json(
            stage_manifest_path, "r08_manifest_json", project_root=root,
        )
        for artifact in stage_manifest.get("artifacts", []):
            if not isinstance(artifact, Mapping):
                continue
            artifact_name = str(artifact.get("name", ""))
            digest = str(artifact.get("sha256", ""))
            if artifact_name.startswith("oof:"):
                predictor_id = artifact_name[len("oof:"):]
                oof_pairs.append((f"{predictor_id}@attempt-{attempt:02d}", digest))
            elif artifact_name == "provenance_dag.json":
                diagnostic_pairs.append((f"provenance_dag@attempt-{attempt:02d}", digest))
    payload = {
        "oof": sorted(oof_pairs),
        "diagnostics": sorted(diagnostic_pairs),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _try_reuse_aggregate_report(
    root: pathlib.Path,
    runs_dir: pathlib.Path,
    research_dir: pathlib.Path,
    *,
    bindings: Mapping[str, Any],
    epochs: int,
    svd_dim: int,
    evaluation_inventory_sha256: str,
) -> dict[str, Any] | None:
    manifest_path = runs_dir / "run_manifest.json"
    report_path = research_dir / "report.json"
    if not manifest_path.exists() or not report_path.exists():
        return None
    manifest = contracts.load_validated_json(manifest_path, "r08_manifest_json", project_root=root)
    backend = str(manifest.get("backend", "UNKNOWN")) if isinstance(manifest, Mapping) else "UNKNOWN"
    if (
        not isinstance(manifest, Mapping)
        or any(manifest.get(key) != value for key, value in bindings.items())
        or manifest.get("recipe_signature") != _recipe_signature(
            config_id="pipeline", seed=20261207, epochs=epochs,
            svd_dim=svd_dim, backend=backend,
        )
        or manifest.get("evaluation_cache_signature") != {
            "evaluator_version": "r08_eval_v2_int_tie_scope",
            "verified_oof_inventory_sha256": str(evaluation_inventory_sha256),
        }
    ):
        return None
    digests = manifest.get("sha256")
    names = ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json", "report.json")
    if not isinstance(digests, Mapping) or any(not isinstance(digests.get(name), str) for name in names):
        return None
    for name in names:
        path = research_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digests[name]:
            return None
    report = contracts.load_validated_json(
        report_path, "r08_report_json", project_root=root, expected_sha256=str(digests["report.json"]),
    )
    return {
        "status": str(manifest.get("status", "COMPLETE")),
        "report": report,
        "file_sha256": {name: str(digests[name]) for name in names},
        "reused_verified_aggregates": True,
    }


def _synthetic_probabilities(labels: np.ndarray, *, key: int, error_rate: int = 3) -> np.ndarray:
    n = len(labels)
    predictions = labels.copy()
    offsets = (np.arange(n) * 7 + int(key) * 13) % 19
    wrong = offsets < int(error_rate)
    predictions[wrong] = (labels[wrong] + 1 + (int(key) % 5)) % 18
    p = np.full((n, 18), 0.02 / 17.0, dtype=np.float64)
    p[np.arange(n), predictions] = 0.98
    return p / p.sum(axis=1, keepdims=True)


def _synthetic_pipeline(
    *,
    project_root: pathlib.Path,
    runs_dir: pathlib.Path,
    research_dir: pathlib.Path,
    stages: tuple[str, ...],
    registry: Mapping[str, Any] | tuple[Mapping[str, Any], str] | None,
) -> dict[str, Any]:
    if registry is None and not (project_root / contracts.DEFAULT_REGISTRY_PATH).exists():
        # A temp output root can still run the local smoke test against this
        # source tree's pinned registry/memo/diagnostics; no data/cache is read.
        source_root = pathlib.Path(__file__).resolve().parents[4]
        registry = contracts.load_frozen_registry(project_root=source_root)
    frozen, registry_sha = evaluate._registry_payload(project_root, registry)
    n_prompts = 5
    n_rows = n_prompts * 18
    labels = np.tile(np.arange(18, dtype=np.int64), n_prompts)
    prompt_idx = np.repeat(np.arange(n_prompts), 18)
    folds = np.repeat(np.arange(n_prompts), 18).astype(np.int64)
    reference = pd.DataFrame({
        "id": [f"synthetic-{p:02d}-{c:02d}" for p in range(n_prompts) for c in range(18)],
        "prompt_id": [f"synthetic-prompt-{p:02d}" for p in prompt_idx],
        "fold": folds,
        "y_true": [contracts.LABELS[index] for index in labels],
    })
    predictors: dict[str, Any] = {}
    for index, ref_id in enumerate(("ref_7g", "ref_B8", "ref_C9")):
        frame = reference.copy()
        p = _synthetic_probabilities(labels, key=index + 1, error_rate=3 + (index % 2))
        for klass in range(18):
            frame[f"prob_{klass}"] = p[:, klass]
        predictors[ref_id] = frame
    b8_voters = [_synthetic_probabilities(labels, key=10 + index, error_rate=2 + index % 4) for index in range(8)]
    configs = frozen["frozen_base_configs"]
    synthetic_key = 30
    for config in configs:
        config_id = str(config["config_id"])
        if len(config.get("seeds", [])) > 1:
            for seed in config["seeds"]:
                p = _synthetic_probabilities(labels, key=synthetic_key + int(seed) % 11, error_rate=2 + synthetic_key % 5)
                frame = reference.copy()
                frame["seed"] = int(seed)
                for klass in range(18):
                    frame[f"prob_{klass}"] = p[:, klass]
                predictors[f"{config_id}@seed-{int(seed)}"] = frame
        else:
            p = _synthetic_probabilities(labels, key=synthetic_key, error_rate=2 + synthetic_key % 5)
            frame = reference.copy()
            for klass in range(18):
                frame[f"prob_{klass}"] = p[:, klass]
            predictors[config_id] = frame
        synthetic_key += 1
    for g_name, key in (("G_equal_raw", 71), ("G_equal_temp", 72), ("G_reliability_gated", 73), ("C2_outer", 74)):
        p = _synthetic_probabilities(labels, key=key, error_rate=2 + key % 5)
        frame = reference.copy()
        for klass in range(18):
            frame[f"prob_{klass}"] = p[:, klass]
        predictors[g_name] = frame
    geometry = {
        "r08_12_n_discriminative_dual": {
            "prompt_trace_ratio": 0.88,
            "between_class_trace_ratio": 0.93,
            "synthetic": True,
        }
    }
    replay = {
        "status": "SYNTHETIC_REPLAY",
        "metrics": {},
        "probabilities": {},
        "b8_voters": b8_voters,
        "parity": {"status": "SYNTHETIC_FIXTURE"},
    }
    report = evaluate.evaluate_r08_run(
        predictors,
        project_root=project_root,
        output_dir=research_dir,
        registry=(frozen, registry_sha),
        reference=reference,
        expected_n=n_rows,
        archived_replay=replay,
        b8_voter_probs=b8_voters,
        geometry=geometry,
        fresh_row04_parity={"status": "SYNTHETIC_FIXTURE"},
        g_calibration={"status": "SYNTHETIC_FIXTURE"},
        provenance_dag_status="SYNTHETIC_FIXTURE",
        backend_log=[{"backend": "synthetic", "device": "cpu", "training": False}],
        elapsed_seconds=0.0,
        run_manifest_path=runs_dir / "run_manifest.json",
    )
    runs_dir.mkdir(parents=True, exist_ok=True)
    synthetic_manifest = {
        "schema_version": "ntl_r08_run_manifest_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "synthetic_only": True,
        "stages": list(stages),
        "registry_sha256": registry_sha,
        "file_sha256": {
            name: digest for name, digest in report.get("file_sha256", {}).items()
            if name != "run_manifest.json"
        },
        "package_versions": _package_versions(),
        "backend_log": [{"backend": "synthetic", "device": "cpu", "training": False}],
        "timing_seconds": {"total": report["report"].get("elapsed_seconds", 0.0)},
    }
    evaluate._atomic_json(runs_dir / "run_manifest.json", synthetic_manifest)
    return report


def _production_pipeline(
    *,
    project_root: pathlib.Path,
    cache_dir: pathlib.Path,
    runs_dir: pathlib.Path,
    research_dir: pathlib.Path,
    stages: tuple[str, ...],
    preferred_gpu: int,
    cpu_threads: int,
    force_cpu: bool,
    epochs: int,
    svd_dim: int,
    max_fitting_hours: float,
    max_total_hours: float,
    max_fit_minutes: float,
    skip_completed: bool,
) -> dict[str, Any]:
    if epochs != 45:
        raise ValueError("--epochs may be overridden only with --synthetic")
    if cpu_threads < 1 or cpu_threads > 16:
        raise ValueError("cpu-threads must be in 1..16 under the R08 safety contract")
    if platform.system() == "Darwin" and any(stage in stages for stage in ("f0", "f1_f2", "n", "g")):
        raise RuntimeError("NTL-R08 fitting is forbidden on the local Mac; use the authorized remote worker")
    start_time = time.perf_counter()
    wall_budget = float(max_total_hours) * 3600.0
    fit_budget = float(max_fitting_hours) * 3600.0
    if min(wall_budget, fit_budget, float(max_fit_minutes) * 60.0) <= 0:
        raise ValueError("compute budgets must be positive")
    frozen, registry_sha = evaluate._registry_payload(project_root, None)
    datasets = contracts.verify_split_and_admission(project_root)
    cache_audit = contracts.load_f3_cache_audit(project_root=project_root)
    cache = contracts.verify_and_load_frozen_cache(
        cache_dir,
        project_root=project_root,
        expected_audit=cache_audit,
        reference_data=datasets,
        verify_sha256=True,
    )
    row_index = cache["row_index"].copy()
    raw_by_backbone = cache["arrays"]
    id_series = _canonical_ids(row_index)
    if id_series.duplicated().any():
        raise ValueError("frozen cache row_index contains duplicate IDs")
    root_path = project_root.resolve()
    runs_dir = runs_dir.resolve()
    research_dir = research_dir.resolve()
    try:
        runs_dir.relative_to(root_path / "runs" / "NTL-R08")
        research_dir.relative_to(root_path / "research" / "NTL-R08")
    except ValueError as exc:
        raise ValueError("runs-dir and research-dir must remain under their R08 allowlisted roots") from exc
    runs_dir.mkdir(parents=True, exist_ok=True)
    research_dir.mkdir(parents=True, exist_ok=True)
    resume_bindings = _resume_bindings(cache_digests=cache.get("sha256", {}), registry_sha=registry_sha)

    primary_attempt = _next_attempt_pair(runs_dir)

    preflight_log: list[dict[str, Any]] = []
    if force_cpu or stages == ("eval",):
        device, backend, physical_gpu, torch_threads, threadpool_state = _select_device_profile(
            preferred_gpu=preferred_gpu, cpu_threads=cpu_threads, force_cpu=True,
        )
        monitor = None
        preflight_log.append({"stage": "preflight", "threadpool_limit_state": threadpool_state})
    else:
        device, backend, physical_gpu, torch_threads, threadpool_state = _select_device_profile(
            preferred_gpu=preferred_gpu, cpu_threads=cpu_threads, force_cpu=False,
        )
        monitor = contracts.ContentionMonitor(gpu_id=int(preferred_gpu), interval_seconds=60.0) if device.startswith("cuda") else None
        if monitor is not None:
            try:
                monitor.check()
            except contracts.ComputeContentionError as exc:
                preflight_log.append({"stage": "preflight", "status": "GPU_CONTENTION_CPU_FALLBACK", "error": str(exc)})
                device = "cpu"
                monitor = None
                device, backend, physical_gpu, torch_threads, threadpool_state = _select_device_profile(
                    preferred_gpu=preferred_gpu, cpu_threads=cpu_threads, force_cpu=True,
                )
    watcher = _ContentionWatcher(monitor, 60.0)
    watcher.start()
    backend_log: list[dict[str, Any]] = [*preflight_log, {"backend": backend, "device": device, "physical_gpu": physical_gpu if not force_cpu else None, "preferred_gpu": preferred_gpu, "cpu_threads": torch_threads, "threadpool_limit_state": threadpool_state, "stage": "preflight"}]
    fitting_seconds = 0.0
    active_attempt = primary_attempt
    fit_limit_exceeded = False
    fit_timer = _PerFitTimer()

    def begin_base_fit() -> None:
        fit_timer.begin()

    def finish_base_fit() -> float:
        nonlocal fit_limit_exceeded
        elapsed = fit_timer.finish()
        if elapsed >= float(max_fit_minutes) * 60.0:
            fit_limit_exceeded = True
        return elapsed

    def guarded_fit(name: str, operation, *, per_fit_timer: bool = True):
        """Run one bounded unit; contention gets one isolated CPU retry."""
        nonlocal device, monitor, watcher, backend, torch_threads, threadpool_state, fitting_seconds, active_attempt, fit_limit_exceeded
        fit_started = time.perf_counter()
        if per_fit_timer:
            begin_base_fit()
        initial_device = device
        initial_attempt = active_attempt
        try:
            watcher.check()
            value = operation(device, initial_attempt)
            watcher.check()
        except Exception as exc:
            gpu_attempt_seconds = time.perf_counter() - fit_started
            if fit_timer.started_at is not None:
                finish_base_fit()
            if isinstance(exc, (InterruptedError, mixer.MixerFitStoppedError)):
                fit_limit_exceeded = True
                backend_log.append({
                    "fit": name, "status": "STOPPED_AT_SAFE_FIT_BOUNDARY",
                    "error_type": type(exc).__name__, "backend": backend,
                    "attempt": initial_attempt, "elapsed_seconds": gpu_attempt_seconds,
                })
                raise
            recoverable = isinstance(exc, contracts.ComputeContentionError) or (
                isinstance(exc, RuntimeError)
                and any(token in str(exc).casefold() for token in ("cuda", "cudnn", "launch failure", "out of memory", "device-side"))
            )
            if not recoverable or initial_device == "cpu":
                raise
            backend_log.append({
                "fit": name, "status": "GPU_CONTENTION_OR_BACKEND_ERROR",
                "error_type": type(exc).__name__, "backend": "gpu", "device": initial_device,
                "retry": 1, "retry_directory": f"attempt-{primary_attempt + 1:02d}",
            })
            watcher.close()
            monitor = None
            device, backend, _, torch_threads, threadpool_state = _select_device_profile(
                preferred_gpu=preferred_gpu, cpu_threads=cpu_threads, force_cpu=True,
            )
            watcher = _ContentionWatcher(None)
            watcher.start()
            retry_attempt = primary_attempt + 1
            if per_fit_timer:
                begin_base_fit()
            value = operation(device, retry_attempt)
            watcher.check()
            active_attempt = retry_attempt
            elapsed_fit = time.perf_counter() - fit_started
            fitting_seconds += elapsed_fit
            per_fit_elapsed = finish_base_fit() if per_fit_timer else fit_timer.last_elapsed_seconds
            backend_log.append({
                "fit": name, "status": "RETRIED_COMPLETE", "backend": "cpu", "device": "cpu",
                "attempt": retry_attempt, "retry": 1, "elapsed_seconds": elapsed_fit,
                "base_fit_seconds": per_fit_elapsed,
                "failed_gpu_attempt_seconds": gpu_attempt_seconds,
                "max_fit_minutes_exceeded": per_fit_timer and per_fit_elapsed >= float(max_fit_minutes) * 60.0,
            })
            return value, retry_attempt, elapsed_fit, backend
        elapsed_fit = time.perf_counter() - fit_started
        fitting_seconds += elapsed_fit
        per_fit_elapsed = finish_base_fit() if per_fit_timer else fit_timer.last_elapsed_seconds
        backend_log.append({
            "fit": name, "status": "COMPLETE", "backend": backend, "device": device,
            "attempt": initial_attempt, "elapsed_seconds": elapsed_fit,
            "base_fit_seconds": per_fit_elapsed,
            "max_fit_minutes_exceeded": per_fit_timer and per_fit_elapsed >= float(max_fit_minutes) * 60.0,
        })
        return value, initial_attempt, elapsed_fit, backend

    def fit_budget_stop_requested() -> bool:
        return (
            fit_limit_exceeded
            or fitting_seconds >= fit_budget
            or time.perf_counter() - start_time >= wall_budget
            or (fit_timer.started_at is not None and fit_timer.elapsed() >= float(max_fit_minutes) * 60.0)
        )

    sub_fit_timer_owned = False

    def stop_check(boundary: str | None = None) -> bool:
        nonlocal fit_limit_exceeded, sub_fit_timer_owned
        watcher.check()
        if boundary:
            starts_fit = (
                boundary in {"carrier_fit:start", "bounded_scatter_fit:start"}
                or (boundary.startswith("arm_") and boundary.endswith("_fit:start"))
            )
            ends_fit = (
                boundary in {"carrier_fit:complete", "bounded_operator_fit:complete"}
                or (boundary.startswith("arm_") and boundary.endswith("_fit:complete"))
            )
            if starts_fit and fit_timer.started_at is None:
                begin_base_fit()
                sub_fit_timer_owned = True
            elif ends_fit and sub_fit_timer_owned and fit_timer.started_at is not None:
                finish_base_fit()
                sub_fit_timer_owned = False
        should_stop = fit_budget_stop_requested()
        if should_stop:
            fit_limit_exceeded = True
        return should_stop

    predictors: dict[str, Any] = {}
    archived_replay: Mapping[str, Any] | None = None
    geometry: dict[str, Any] = {}
    g_result: Mapping[str, Any] | None = None
    dag_count: int | None = None
    stage_elapsed: dict[str, float] = {}
    f0_parity: Mapping[str, Any] = {"status": "NOT_RUN"}
    outer_reuse: dict[int, dict[str, Any]] = defaultdict(dict)
    fold_col = _column(row_index, ("r06_dev_fold", "fold", "dev_fold"), description="R06 fold")
    label_col = _column(row_index, ("label", "model", "y_true"), description="canonical label")
    prompt_col = _column(row_index, ("prompt_key", "prompt_id"), description="prompt key")
    source_col = _column(row_index, ("source_group", "source", "pool"), description="source pool")
    folds = pd.to_numeric(row_index[fold_col], errors="raise").to_numpy(dtype=np.int64)
    pools = row_index[source_col].astype(str).str.casefold().to_numpy(dtype=object)
    official = np.flatnonzero(pools == "official").astype(np.int64)
    p1 = np.flatnonzero(pools == "p1").astype(np.int64)
    p2 = np.flatnonzero(pools == "p2").astype(np.int64)
    if len(official) != 900 or len(p1) != 2466 or len(p2) != 767:
        raise ValueError("frozen row pools do not match the registered 900/2466/767 split")
    dev = datasets["dev"].copy()
    if "model" not in dev and "label" in dev:
        dev["model"] = dev["label"].astype(str)
    if "fold" not in dev and "r06_dev_fold" in dev:
        dev["fold"] = dev["r06_dev_fold"].astype(int)
    raw_row_ids = id_series.to_numpy(dtype=object)
    prompt_keys = row_index[prompt_col].astype(str).to_numpy(dtype=object)
    labels = row_index[label_col].astype(str).to_numpy(dtype=object)
    source_groups = row_index[source_col].astype(str).to_numpy(dtype=object)
    row_pools = pools
    texts_by_id: dict[str, str] = {}
    for frame in datasets.values():
        if "text" in frame.columns and "id" in frame.columns:
            texts_by_id.update(dict(zip(frame["id"].astype(str), frame["text"].astype(str), strict=True)))
    texts = np.asarray([texts_by_id.get(str(value), "") for value in raw_row_ids], dtype=object)

    if stages == ("eval",):
        # Standalone evaluation consumes only SHA-verified completed outputs.
        # It never silently refits missing stages.
        for config_id in _F0_IDS:
            for seed in (20261207, 20261208):
                predictor_name = f"{config_id}@seed-{seed}"
                loaded = _find_verified_oof_fold(
                    root_path, runs_dir, config_id, seed=seed, fold=5,
                    bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
                )
                predictors[predictor_name] = loaded if loaded is not None else {
                    "status": "INCOMPLETE", "reason": "no matching verified F0 OOF manifest",
                }
        for config_id, *_ in _F1F2_CONFIGS:
            frames = [
                _find_verified_oof_fold(
                    root_path, runs_dir, config_id, seed=20261207, fold=fold,
                    bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
                ) for fold in range(5)
            ]
            if all(isinstance(frame, pd.DataFrame) for frame in frames):
                combined = _combine_frames(frames, expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                combined.attrs["backend_by_fold"] = {str(fold): str(frame.attrs.get("backend", "UNKNOWN")) for fold, frame in enumerate(frames)}
                if len(set(combined.attrs["backend_by_fold"].values())) == 1:
                    combined.attrs["backend"] = next(iter(combined.attrs["backend_by_fold"].values()))
                predictors[config_id] = combined
            else:
                predictors[config_id] = {"status": "INCOMPLETE", "reason": "one or more verified F1/F2 fold OOFs are missing"}
        for arm in ("10", "11", "12"):
            config_id = _N_IDS[arm]
            frames = [
                _find_verified_oof_fold(
                    root_path, runs_dir, config_id, seed=20261207, fold=fold,
                    bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
                ) for fold in range(5)
            ]
            if all(isinstance(frame, pd.DataFrame) for frame in frames):
                combined = _combine_frames(frames, expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                combined.attrs["backend_by_fold"] = {str(fold): str(frame.attrs.get("backend", "UNKNOWN")) for fold, frame in enumerate(frames)}
                if len(set(combined.attrs["backend_by_fold"].values())) == 1:
                    combined.attrs["backend"] = next(iter(combined.attrs["backend_by_fold"].values()))
                predictors[config_id] = combined
                geometry[config_id] = [dict(frame.attrs.get("heldout_geometry", {})) for frame in frames]
            else:
                predictors[config_id] = {"status": "INCOMPLETE", "reason": "one or more verified N fold OOFs are missing"}
        outer_fold_ids = {
            fold: raw_row_ids[(pools == "official") & (folds == fold)].astype(str).tolist()
            for fold in range(5)
        }
        for completed_attempt in reversed(_existing_attempt_numbers(runs_dir)):
            g_result = _load_verified_nested_stage(
                root_path, runs_dir, attempt=completed_attempt, fold_ids=outer_fold_ids,
                bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
            )
            if g_result is not None:
                break
        if g_result is not None:
            for rule, frame in g_result["oof"].items():
                predictors[rule] = frame
            if isinstance(g_result.get("c2_outer"), pd.DataFrame):
                predictors["C2_outer"] = g_result["c2_outer"]
            dag_value = g_result.get("provenance_dag")
            dag_count = len(dag_value.get("nodes", [])) if isinstance(dag_value, Mapping) else None
            backend_log.append({"stage": "g", "status": "SKIPPED_SHA256_AND_DAG_VERIFIED"})
        else:
            for name in (*nested.POOLING_RULES, "C2_outer"):
                predictors[name] = {"status": "INCOMPLETE", "reason": "no matching verified Track G stage manifest"}
        backend_log.append({"stage": "eval", "status": "DISCOVERED_VERIFIED_ARTIFACTS", "device": "cpu"})

    try:
        for stage in stages:
            if stage != "eval" and time.perf_counter() - start_time > wall_budget:
                backend_log.append({"stage": stage, "status": "NOT_STARTED_TOTAL_BUDGET", "missing_stage": stage})
                break
            if stage in {"f0", "f1_f2", "n", "g"} and fit_limit_exceeded:
                backend_log.append({"stage": stage, "status": "NOT_STARTED_MAX_FIT_MINUTES", "missing_stage": stage})
                break
            if stage in {"f0", "f1_f2", "n", "g"} and fitting_seconds >= fit_budget:
                backend_log.append({"stage": stage, "status": "NOT_STARTED_FITTING_BUDGET", "missing_stage": stage})
                break
            stage_start = time.perf_counter()
            if stage == "replay":
                watcher.check()
                archived_replay = factorial.verify_archived_r07_replay(project_root)
                backend_log.append({"stage": stage, "status": archived_replay.get("status"), "device": "cpu"})
            elif stage == "f0":
                cached_f0: dict[tuple[str, int], pd.DataFrame] = {}
                if skip_completed:
                    for cell_id in _F0_IDS:
                        for seed in (20261207, 20261208):
                            cached = None
                            for completed_attempt in _existing_attempt_numbers(runs_dir):
                                cached = _load_verified_oof_fold(
                                    root_path, runs_dir, cell_id, attempt=completed_attempt,
                                    seed=seed, fold=5,
                                    bindings=resume_bindings, expected_backend=backend,
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                                if cached is not None:
                                    break
                            if cached is not None:
                                cached_f0[(cell_id, seed)] = cached
                f0: dict[str, Any] | None = {"cells": {}, "elapsed_seconds": 0.0}
                f0_attempts: dict[int, int] = {}
                f0_backends: dict[int, str] = {}
                missing_f0_seeds = [seed for seed in (20261207, 20261208) if any((cell, seed) not in cached_f0 for cell in _F0_IDS)]
                if not missing_f0_seeds:
                    backend_log.append({"stage": stage, "status": "SKIPPED_SHA256_VERIFIED", "artifact_count": len(cached_f0)})
                else:
                    for seed_value in missing_f0_seeds:
                        seed = int(seed_value)
                        def fit_f0(active_device: str, attempt: int):
                            f0_monitor = _F0BoundaryMonitor(
                                watcher.check, stop_check, begin_base_fit, finish_base_fit,
                            )
                            return factorial.run_f0_factorial(
                                dev, datasets["p1"], datasets["p2"], row_index, raw_by_backbone,
                                project_root=project_root, seeds=(seed,), epochs=epochs,
                                output_dir=runs_dir / f"attempt-{attempt:02d}" / "f0" / f"seed-{seed}",
                                device=active_device, contention_monitor=f0_monitor,
                            )
                        try:
                            seed_result, seed_attempt, seed_elapsed, seed_backend = guarded_fit(
                                f"f0_seed-{seed}", fit_f0, per_fit_timer=False,
                            )
                        except InterruptedError:
                            break
                        for cell_id in _F0_IDS:
                            f0["cells"].setdefault(cell_id, {"seed_results": {}})["seed_results"][seed] = seed_result["cells"][cell_id]["seed_results"][seed]
                        f0["elapsed_seconds"] += float(seed_result.get("elapsed_seconds", seed_elapsed))
                        f0_attempts[seed] = seed_attempt
                        f0_backends[seed] = seed_backend
                if f0 is not None and not f0["cells"]:
                    f0 = None
                for cell_id in _F0_IDS:
                    for seed in (20261207, 20261208):
                        if (cell_id, seed) in cached_f0:
                            oof = cached_f0[(cell_id, seed)].copy()
                        elif f0 is not None and seed in f0["cells"].get(cell_id, {}).get("seed_results", {}):
                            oof = f0["cells"][cell_id]["seed_results"][seed]["oof"].copy()
                            oof.attrs["backend"] = f0_backends[seed]
                            _save_oof_fold(root_path, runs_dir, cell_id, oof, attempt=f0_attempts[seed], seed=seed, fold=5, backend=f0_backends[seed], bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim)
                        else:
                            predictors[f"{cell_id}@seed-{seed}"] = {"status": "INCOMPLETE", "reason": "F0 stopped before producing this seed"}
                            continue
                        oof["seed"] = int(seed)
                        predictors[f"{cell_id}@seed-{seed}"] = oof
                if archived_replay is None:
                    archived_replay = factorial.verify_archived_r07_replay(project_root)
                fresh = (
                    cached_f0[(_F0_IDS[3], 20261207)]
                    if (_F0_IDS[3], 20261207) in cached_f0
                    else f0["cells"][_F0_IDS[3]]["seed_results"][20261207]["oof"]
                    if f0 is not None and 20261207 in f0["cells"].get(_F0_IDS[3], {}).get("seed_results", {}) else None
                )
                f0_parity = (
                    factorial.evaluate_fresh_row04_parity(
                        fresh, archived_replay["archived_a2_oof"], archived_replay["b8_voters"]
                    ) if fresh is not None else {"status": "INCOMPLETE", "reason": "Row 04 seed 20261207 was not fitted"}
                )
                if f0 is not None:
                    backend_log.append({"stage": stage, "status": "COMPLETE", "backend_by_seed": f0_backends, "device": device, "elapsed_seconds": f0["elapsed_seconds"]})
            elif stage == "f1_f2":
                for config_index, (config_id, backbones, representation, gate_mode) in enumerate(_F1F2_CONFIGS):
                    if fit_budget_stop_requested():
                        for remaining_id, *_ in _F1F2_CONFIGS[config_index:]:
                            predictors.setdefault(remaining_id, {"status": "INCOMPLETE", "reason": "compute budget reached"})
                        break
                    fold_frames: list[pd.DataFrame] = []
                    fold_backends: dict[str, str] = {}
                    for fold in range(5):
                        if fit_budget_stop_requested():
                            break
                        val = np.flatnonzero((pools == "official") & (folds == fold)).astype(np.int64)
                        fit_official = np.flatnonzero((pools == "official") & (folds != fold)).astype(np.int64)
                        fold_path = None
                        if skip_completed:
                            for completed_attempt in _existing_attempt_numbers(runs_dir):
                                fold_path = _load_verified_oof_fold(
                                    root_path, runs_dir, config_id, attempt=completed_attempt,
                                    seed=20261207, fold=fold,
                                    bindings=resume_bindings, expected_backend=backend,
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                                if fold_path is not None:
                                    break
                        if fold_path is None:
                            def fit_mixer(active_device: str, attempt: int):
                                return mixer.fit_predict_mixer_split(
                                    raw_by_backbone, labels, prompt_keys, source_groups,
                                    official_train_indices=fit_official, p1_indices=p1, p2_indices=p2,
                                    validation_indices=val, excluded_fold_indices=val,
                                    row_pools=row_pools, backbones=backbones, representation=representation,
                                    gate_mode=gate_mode, prep_seed=20261207 + fold,
                                    head_seed=20261207 + 10 * fold, mask_seed=20261207 + 10 * fold,
                                    epochs=epochs, device=active_device,
                                    artifact_dir=runs_dir / f"attempt-{attempt:02d}" / "fits" / config_id / f"fold-{fold}",
                                    project_root=root_path, fold=fold,
                                    contention_monitor=monitor if active_device.startswith("cuda") else None,
                                    stop_check=stop_check,
                                )
                            try:
                                result, fit_attempt, _, fit_backend = guarded_fit(f"{config_id}/fold-{fold}", fit_mixer)
                            except (InterruptedError, mixer.MixerFitStoppedError):
                                result = None
                                fold_path = None
                                break
                            if result is None:
                                break
                            fold_frame = _oof_frame(row_index, result["probabilities"], result["validation_indices"], fold=fold, seed=20261207)
                            fold_frame.attrs["backend"] = fit_backend
                            fold_frame.attrs["backend_by_fold"] = {str(fold): fit_backend}
                            _save_oof_fold(root_path, runs_dir, config_id, fold_frame, attempt=fit_attempt, seed=20261207, fold=fold, backend=fit_backend, bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim)
                            fold_path = fold_frame
                            if config_id == "r08_06_f1_f2_no14b_learned":
                                reuse_bundle = _attach_outer_provenance(
                                    {"result": result, "logits": result["logits"], "probabilities": result["probabilities"], "validation_indices": val, "attempt": fit_attempt, "backend": fit_backend},
                                    voter=nested.VOTERS[1], fold=fold,
                                    fit_indices=np.concatenate((fit_official, p1, p2)).astype(np.int64),
                                    val=val,
                                    fit_folds=sorted(set(int(value) for value in folds[np.concatenate((fit_official, p1, p2))] if value >= 0)),
                                    row_ids=raw_row_ids, prompt_keys=prompt_keys,
                                )
                                outer_reuse[fold][nested.VOTERS[1]] = reuse_bundle
                                _save_outer_reuse_bundle(
                                    root_path, runs_dir, attempt=fit_attempt,
                                    voter=nested.VOTERS[1], fold=fold, bundle=reuse_bundle,
                                    bindings=resume_bindings, backend=fit_backend,
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                        fold_frame = fold_path
                        fit_backend = str(fold_frame.attrs.get("backend", "UNKNOWN"))
                        if config_id == "r08_06_f1_f2_no14b_learned" and skip_completed:
                            for completed_attempt in _existing_attempt_numbers(runs_dir):
                                bundle = _load_outer_reuse_bundle(
                                    root_path, runs_dir, attempt=completed_attempt, voter=nested.VOTERS[1],
                                    fold=fold, bindings=resume_bindings, expected_backend=backend,
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                                if bundle is not None:
                                    outer_reuse[fold][nested.VOTERS[1]] = bundle
                                    break
                        fold_backends[str(fold)] = fit_backend
                        fold_frames.append(fold_frame)
                    if len(fold_frames) != 5:
                        predictors[config_id] = {"status": "INCOMPLETE", "reason": "fitting budget interrupted the fold set"}
                        for remaining_id, *_ in _F1F2_CONFIGS[config_index + 1:]:
                            predictors.setdefault(remaining_id, {"status": "INCOMPLETE", "reason": "compute budget reached"})
                        break
                    combined = _combine_frames(fold_frames, expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                    combined.attrs["backend_by_fold"] = fold_backends
                    if len(set(fold_backends.values())) == 1:
                        combined.attrs["backend"] = next(iter(fold_backends.values()))
                    predictors[config_id] = combined
                backend_log.append({"stage": stage, "status": "STOPPED_AT_SAFE_FIT_BOUNDARY" if fit_budget_stop_requested() else "COMPLETE", "device": device})
            elif stage == "n":
                row08_id = _N_IDS["08"]
                if not isinstance(predictors.get(row08_id), pd.DataFrame):
                    row08_folds: list[pd.DataFrame] = []
                    for fold in range(5):
                        cached_row08 = None
                        for completed_attempt in _existing_attempt_numbers(runs_dir):
                            cached_row08 = _load_verified_oof_fold(
                                root_path, runs_dir, row08_id, attempt=completed_attempt,
                                seed=20261207, fold=fold,
                                bindings=resume_bindings, expected_backend=backend,
                                epochs=epochs, svd_dim=svd_dim,
                            )
                            if cached_row08 is not None:
                                break
                        if cached_row08 is None:
                            row08_folds = []
                            break
                        row08_folds.append(cached_row08)
                    if len(row08_folds) == 5:
                        row08_base = _combine_frames(row08_folds, expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                        row08_base.attrs["backend_by_fold"] = {
                            str(fold): str(frame.attrs.get("backend", "UNKNOWN"))
                            for fold, frame in enumerate(row08_folds)
                        }
                        if len(set(row08_base.attrs["backend_by_fold"].values())) == 1:
                            row08_base.attrs["backend"] = next(iter(row08_base.attrs["backend_by_fold"].values()))
                        predictors[row08_id] = row08_base
                    else:
                        predictors[row08_id] = {
                            "status": "INCOMPLETE",
                            "reason": "N requires the complete, verified Row 08 identity baseline",
                        }
                n_backends: dict[str, dict[str, str]] = {arm: {} for arm in ("08", "10", "11", "12")}
                for fold in range(5):
                    if fit_budget_stop_requested():
                        break
                    val = np.flatnonzero((pools == "official") & (folds == fold)).astype(np.int64)
                    fit_official = np.flatnonzero((pools == "official") & (folds != fold)).astype(np.int64)
                    cached_arms: dict[str, pd.DataFrame] = {}
                    if skip_completed:
                        for arm in ("10", "11", "12"):
                            for completed_attempt in _existing_attempt_numbers(runs_dir):
                                frame = _load_verified_oof_fold(
                                    root_path, runs_dir, _N_IDS[arm], attempt=completed_attempt,
                                    seed=20261207, fold=fold,
                                    bindings=resume_bindings, expected_backend=backend,
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                                if frame is not None:
                                    cached_arms[arm] = frame
                                    break
                    missing_arms = [arm for arm in ("10", "11", "12") if arm not in cached_arms]
                    matrix = None
                    n_attempt = 0
                    if missing_arms:
                        def fit_n(active_device: str, attempt: int):
                            return bounded.run_track_n_matrix(
                                raw_by_backbone, labels, prompt_keys, source_groups,
                                official_train_indices=fit_official, p1_indices=p1, p2_indices=p2,
                                validation_indices=val, excluded_fold_indices=val, row_pools=row_pools,
                                arms=tuple(missing_arms), seed=20261207, fold=fold,
                                epochs=epochs, device=active_device,
                                artifact_dir=runs_dir / f"attempt-{attempt:02d}" / "fits" / "n" / f"fold-{fold}",
                                project_root=root_path,
                                contention_monitor=monitor if active_device.startswith("cuda") else None,
                                stop_check=stop_check,
                            )
                        try:
                            matrix, n_attempt, _, fit_backend = guarded_fit(
                                f"N/fold-{fold}:{','.join(missing_arms)}", fit_n,
                                per_fit_timer=False,
                            )
                        except InterruptedError:
                            matrix = None
                            break
                    else:
                        fit_backend = "UNKNOWN"
                        backend_log.append({"stage": "n", "fold": fold, "status": "SKIPPED_SHA256_VERIFIED", "artifact_count": 3})
                    if missing_arms and matrix is None:
                        break
                    for arm in ("08", "10", "11", "12"):
                        if arm == "08":
                            baseline = predictors.get(row08_id)
                            if isinstance(baseline, pd.DataFrame):
                                fold_mask = pd.to_numeric(baseline["fold"], errors="raise").astype(int) == fold
                                baseline_fold = baseline.loc[fold_mask]
                                if len(baseline_fold) != len(val):
                                    predictors[row08_id] = {"status": "INCOMPLETE", "reason": "Row 08 identity baseline is missing a complete held-out fold"}
                                    n_backends[arm][str(fold)] = "UNKNOWN"
                                else:
                                    fold_profile = baseline.attrs.get("backend_by_fold", {})
                                    n_backends[arm][str(fold)] = str(
                                        fold_profile.get(str(fold), baseline.attrs.get("backend", "UNKNOWN"))
                                        if isinstance(fold_profile, Mapping) else baseline.attrs.get("backend", "UNKNOWN")
                                    )
                            else:
                                n_backends[arm][str(fold)] = "UNKNOWN"
                            continue
                        if arm in cached_arms:
                            frame = cached_arms[arm]
                            fit_backend_arm = str(frame.attrs.get("backend", "UNKNOWN"))
                            predictors.setdefault(_N_IDS[arm], []).append(frame)
                            n_backends[arm][str(fold)] = fit_backend_arm
                            cached_geometry = frame.attrs.get("heldout_geometry")
                            if isinstance(cached_geometry, Mapping) and cached_geometry:
                                geometry.setdefault(_N_IDS[arm], []).append(dict(cached_geometry))
                            if arm == "12" and skip_completed:
                                for completed_attempt in _existing_attempt_numbers(runs_dir):
                                    bundle = _load_outer_reuse_bundle(
                                        root_path, runs_dir, attempt=completed_attempt,
                                        voter=nested.VOTERS[2], fold=fold,
                                        bindings=resume_bindings, expected_backend=backend,
                                        epochs=epochs, svd_dim=svd_dim,
                                    )
                                    if bundle is not None:
                                        outer_reuse[fold][nested.VOTERS[2]] = bundle
                                        break
                            continue
                        result = matrix["arms"][arm]
                        frame = _oof_frame(row_index, result["probabilities"], result["validation_indices"], fold=fold, seed=20261207)
                        frame.attrs["backend"] = fit_backend
                        frame.attrs["backend_by_fold"] = {str(fold): fit_backend}
                        arm_geometry = dict(matrix["heldout_geometry"].get(arm, {}))
                        frame.attrs["heldout_geometry"] = arm_geometry
                        predictors.setdefault(_N_IDS[arm], []).append(frame)
                        _save_oof_fold(
                            root_path, runs_dir, _N_IDS[arm], frame, attempt=n_attempt,
                            seed=20261207, fold=fold, backend=fit_backend,
                            heldout_geometry=arm_geometry,
                            bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
                        )
                        n_backends[arm][str(fold)] = fit_backend
                        if arm_geometry:
                            geometry.setdefault(_N_IDS[arm], []).append(arm_geometry)
                        backend_log.append({"fit": f"{_N_IDS[arm]}/fold-{fold}", "status": "COMPLETE", "backend": fit_backend, "device": device, "attempt": n_attempt})
                        if arm == "12":
                            fit_indices = np.concatenate((fit_official, p1, p2)).astype(np.int64)
                            reuse_bundle = _attach_outer_provenance(
                                {"result": result, "logits": result["logits"], "probabilities": result["probabilities"], "validation_indices": val, "attempt": n_attempt, "backend": fit_backend},
                                voter=nested.VOTERS[2], fold=fold, fit_indices=fit_indices,
                                val=val,
                                fit_folds=sorted(set(int(value) for value in folds[fit_indices] if value >= 0)),
                                row_ids=raw_row_ids, prompt_keys=prompt_keys,
                            )
                            outer_reuse[fold][nested.VOTERS[2]] = reuse_bundle
                            _save_outer_reuse_bundle(
                                root_path, runs_dir, attempt=n_attempt, voter=nested.VOTERS[2],
                                fold=fold, bundle=reuse_bundle, bindings=resume_bindings,
                                backend=fit_backend, epochs=epochs, svd_dim=svd_dim,
                            )
                for arm in ("08", "10", "11", "12"):
                    config_id = _N_IDS[arm]
                    if arm == "08":
                        continue
                    if len(predictors.get(config_id, [])) != 5:
                        predictors[config_id] = {"status": "INCOMPLETE", "reason": "compute budget interrupted the fold set"}
                        continue
                    combined = _combine_frames(predictors[config_id], expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                    combined.attrs["backend_by_fold"] = n_backends[arm]
                    if len(set(n_backends[arm].values())) == 1:
                        combined.attrs["backend"] = next(iter(n_backends[arm].values()))
                    predictors[config_id] = combined
                backend_log.append({"stage": stage, "status": "STOPPED_AT_SAFE_FIT_BOUNDARY" if fit_budget_stop_requested() else "COMPLETE", "device": device})
            elif stage == "g":
                used_attempt: int | None = None
                reuse_bundles: dict[int, dict[str, Any]] = defaultdict(dict)
                outer_fold_ids = {
                    fold: raw_row_ids[(pools == "official") & (folds == fold)].astype(str).tolist()
                    for fold in range(5)
                }
                if skip_completed:
                    for completed_attempt in _existing_attempt_numbers(runs_dir):
                        g_result = _load_verified_nested_stage(
                            root_path, runs_dir, attempt=completed_attempt,
                            fold_ids=outer_fold_ids,
                            bindings=resume_bindings, expected_backend=backend,
                            epochs=epochs, svd_dim=svd_dim,
                        )
                        if g_result is not None:
                            backend_log.append({"stage": stage, "status": "SKIPPED_SHA256_AND_DAG_VERIFIED", "attempt": completed_attempt})
                            break
                if g_result is None:
                    for fold in range(5):
                        fit_indices = np.concatenate((np.flatnonzero((pools == "official") & (folds != fold)), p1, p2)).astype(np.int64)
                        val = np.flatnonzero((pools == "official") & (folds == fold)).astype(np.int64)
                        fit_folds = sorted(set(int(value) for value in folds[fit_indices] if value >= 0))
                        for voter in (nested.VOTERS[1], nested.VOTERS[2]):
                            bundle = outer_reuse.get(fold, {}).get(voter)
                            if bundle is None:
                                for completed_attempt in _existing_attempt_numbers(runs_dir):
                                    bundle = _load_outer_reuse_bundle(
                                        root_path, runs_dir, attempt=completed_attempt, voter=voter,
                                        fold=fold, bindings=resume_bindings,
                                        expected_backend=backend, epochs=epochs, svd_dim=svd_dim,
                                    )
                                    if bundle is not None:
                                        break
                            if bundle is None:
                                continue
                            if "fit_node" not in bundle or "prediction_node" not in bundle:
                                bundle = _attach_outer_provenance(
                                    bundle, voter=voter, fold=fold, fit_indices=fit_indices,
                                    val=val, fit_folds=fit_folds, row_ids=raw_row_ids,
                                    prompt_keys=prompt_keys,
                                )
                                _save_outer_reuse_bundle(
                                    root_path, runs_dir, attempt=int(bundle.get("attempt", primary_attempt)),
                                    voter=voter, fold=fold, bundle=bundle,
                                    bindings=resume_bindings, backend=str(bundle.get("backend", backend)),
                                    epochs=epochs, svd_dim=svd_dim,
                                )
                            reuse_bundles[fold][voter] = bundle
                    attempt_g = primary_attempt
                    def fit_g(active_device: str, attempt: int):
                        original_fit_voter = nested._fit_voter

                        def timed_fit_voter(*args, **kwargs):
                            begin_base_fit()
                            try:
                                return original_fit_voter(*args, **kwargs)
                            finally:
                                finish_base_fit()

                        nested._fit_voter = timed_fit_voter
                        try:
                            return nested.run_track_g_nested(
                                raw_by_backbone, texts, labels, prompt_keys, source_groups, row_pools, folds,
                                raw_row_ids, prompt_ids=row_index["prompt_id"].astype(str).to_numpy(dtype=object),
                                p1_indices=p1, p2_indices=p2, reuse_outer_fits=reuse_bundles,
                                seed=20261207, svd_dim=svd_dim, epochs=epochs, device=active_device,
                                output_dir=runs_dir / f"attempt-{attempt:02d}" / "G",
                                project_root=root_path,
                                contention_monitor=monitor if active_device.startswith("cuda") else None,
                                stop_check=stop_check,
                            )
                        finally:
                            nested._fit_voter = original_fit_voter
                    try:
                        g_result, used_attempt, _, g_backend = guarded_fit(
                            "G_nested_panel", fit_g, per_fit_timer=False,
                        )
                    except InterruptedError:
                        g_result = None
                        backend_log.append({"stage": stage, "status": "INCOMPLETE_BUDGET_STOP"})
                else:
                    g_backend = backend
                    dag_value = g_result.get("provenance_dag")
                    dag_count = len(dag_value.get("nodes", [])) if isinstance(dag_value, Mapping) else None
                if g_result is not None:
                    for rule, frame in g_result["oof"].items():
                        predictors[rule] = frame.copy()
                        predictors[rule].attrs["backend"] = g_backend
                        predictors[rule].attrs["backend_by_fold"] = {str(fold): g_backend for fold in range(5)}
                    c2_combined = g_result.get("c2_outer")
                    if not isinstance(c2_combined, pd.DataFrame):
                        c2_frames = []
                        for fold in range(5):
                            c2_bundle = g_result.get("outer_fit_artifacts", {}).get(fold, {}).get("C2")
                            if isinstance(c2_bundle, Mapping):
                                c2_result = c2_bundle.get("result", {})
                                c2_frames.append(_oof_frame(
                                    row_index, np.asarray(c2_bundle.get("probabilities", c2_result.get("probabilities"))),
                                    c2_bundle.get("validation_indices", c2_result.get("validation_indices")),
                                    fold=fold, seed=20261207,
                                ))
                        if len(c2_frames) == 5:
                            c2_combined = _combine_frames(c2_frames, expected_n=900).sort_values("id", kind="stable").reset_index(drop=True)
                            c2_combined.attrs["backend"] = g_backend
                            c2_combined.attrs["backend_by_fold"] = {str(fold): g_backend for fold in range(5)}
                            c2_path = runs_dir / f"attempt-{used_attempt:02d}" / "G" / "C2_outer.parquet"
                            c2_digest = contracts.write_atomic_parquet(c2_path, c2_combined, "r08_oof_parquet", project_root=root_path)
                            g_result["c2_outer"] = c2_combined
                            g_result.setdefault("oof_paths", {})["C2_outer"] = str(c2_path)
                        else:
                            c2_combined = None
                    if isinstance(c2_combined, pd.DataFrame):
                        c2_combined.attrs["backend"] = g_backend
                        c2_combined.attrs["backend_by_fold"] = {str(fold): g_backend for fold in range(5)}
                        predictors["C2_outer"] = c2_combined
                    if used_attempt is not None:
                        _write_nested_stage_manifest(
                            root_path, runs_dir / f"attempt-{used_attempt:02d}" / "G", g_result,
                            backend=g_backend, bindings=resume_bindings, epochs=epochs, svd_dim=svd_dim,
                        )
                    dag_value = g_result.get("provenance_dag")
                    dag_count = len(dag_value.nodes) if hasattr(dag_value, "nodes") else len(dag_value.get("nodes", [])) if isinstance(dag_value, Mapping) else None
                    backend_log.append({"stage": stage, "status": "COMPLETE", "backend": g_backend, "device": device, "fit_counts": g_result.get("fit_counts", {})})
            elif stage == "eval":
                watcher.check()
                if archived_replay is None:
                    archived_replay = factorial.verify_archived_r07_replay(project_root)
                row04 = predictors.get(f"{_F0_IDS[3]}@seed-20261207")
                if f0_parity.get("status") == "NOT_RUN" and isinstance(row04, pd.DataFrame):
                    f0_parity = factorial.evaluate_fresh_row04_parity(
                        row04, archived_replay["archived_a2_oof"], archived_replay["b8_voters"]
                    )
                evaluation_inventory_sha256 = _verified_discovered_oof_inventory_sha256(
                    root_path, runs_dir, bindings=resume_bindings,
                    epochs=epochs, svd_dim=svd_dim,
                    fold_ids={
                        fold: raw_row_ids[(pools == "official") & (folds == fold)].astype(str).tolist()
                        for fold in range(5)
                    },
                )
                reusable = _try_reuse_aggregate_report(
                    root_path, runs_dir, research_dir, bindings=resume_bindings,
                    epochs=epochs, svd_dim=svd_dim,
                    evaluation_inventory_sha256=evaluation_inventory_sha256,
                ) if (skip_completed or stages == ("eval",)) else None
                if reusable is not None:
                    evaluation_result = reusable
                    backend_log.append({"stage": stage, "status": "SKIPPED_SHA256_AND_RECIPE_VERIFIED", "device": device})
                else:
                    evaluation_result = evaluate.evaluate_r08_run(
                        predictors, project_root=root_path, output_dir=research_dir,
                        registry=(frozen, registry_sha), reference=dev, expected_n=900,
                        archived_replay=archived_replay,
                        b8_voter_probs=archived_replay.get("b8_voters"), geometry=geometry,
                        fresh_row04_parity=f0_parity,
                        g_calibration=(g_result or {}).get("calibration", {}),
                        provenance_dag_status=(
                            {"status": g_result.get("status", "VERIFIED"), "node_count": dag_count}
                            if g_result is not None else "NOT_RUN"
                        ),
                        cache_digests=cache.get("sha256", {}), backend_log=backend_log,
                        elapsed_seconds=time.perf_counter() - start_time,
                        run_manifest_path=runs_dir / "run_manifest.json",
                    )
                    manifest = {
                        "schema_version": "ntl_r08_run_manifest_v1",
                        "scope_tag": contracts.SCOPE_TAG,
                        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                        **resume_bindings,
                        "evaluation_cache_signature": {
                            "evaluator_version": "r08_eval_v2_int_tie_scope",
                            "verified_oof_inventory_sha256": evaluation_inventory_sha256,
                        },
                        "recipe_signature": _recipe_signature(
                            config_id="pipeline", seed=20261207, epochs=epochs,
                            svd_dim=svd_dim, backend=backend,
                        ),
                        "registry_sha256": registry_sha,
                        "backend": backend,
                        "stages": list(stages),
                        "package_versions": _package_versions(),
                        "device": device,
                        "backend_log": backend_log,
                        "timing_seconds": {**stage_elapsed, "total": time.perf_counter() - start_time},
                        "cache_digests": cache.get("sha256", {}),
                        "sha256": {
                            name: hashlib.sha256((research_dir / name).read_bytes()).hexdigest()
                            for name in ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json", "report.json")
                        },
                    }
                    evaluate._atomic_json(runs_dir / "run_manifest.json", manifest)
                    backend_log.append({"stage": stage, "status": "COMPLETE", "device": device})
            stage_elapsed[stage] = time.perf_counter() - stage_start
            if time.perf_counter() - start_time > wall_budget:
                backend_log.append({"stage": stage, "status": "BUDGET_EXHAUSTED_AFTER_COMPLETED_STAGE", "budget": "total"})
            if stage in {"f0", "f1_f2", "n", "g"} and fitting_seconds >= fit_budget:
                backend_log.append({"stage": stage, "status": "BUDGET_EXHAUSTED_AFTER_COMPLETED_STAGE", "budget": "fitting"})

        if "eval" in stages and "evaluation_result" not in locals():
            # Bounded stop rules still produce a machine-readable aggregate
            # report; absent fits remain INCOMPLETE and make no OOF claims.
            if archived_replay is None:
                archived_replay = factorial.verify_archived_r07_replay(project_root)
            evaluation_result = evaluate.evaluate_r08_run(
                predictors, project_root=root_path, output_dir=research_dir,
                registry=(frozen, registry_sha), reference=dev, expected_n=900,
                archived_replay=archived_replay,
                b8_voter_probs=archived_replay.get("b8_voters"), geometry=geometry,
                fresh_row04_parity=f0_parity,
                g_calibration=(g_result or {}).get("calibration", {}),
                provenance_dag_status=(
                    {"status": "VERIFIED", "node_count": dag_count}
                    if g_result is not None else "NOT_RUN"
                ),
                cache_digests=cache.get("sha256", {}), backend_log=backend_log,
                elapsed_seconds=time.perf_counter() - start_time,
                run_manifest_path=runs_dir / "run_manifest.json",
            )
            manifest = {
                "schema_version": "ntl_r08_run_manifest_v1",
                "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                **resume_bindings,
                "evaluation_cache_signature": {
                    "evaluator_version": "r08_eval_v2_int_tie_scope",
                    "verified_oof_inventory_sha256": _verified_discovered_oof_inventory_sha256(
                        root_path, runs_dir, bindings=resume_bindings,
                        epochs=epochs, svd_dim=svd_dim,
                        fold_ids={
                            fold: raw_row_ids[(pools == "official") & (folds == fold)].astype(str).tolist()
                            for fold in range(5)
                        },
                    ),
                },
                "recipe_signature": _recipe_signature(
                    config_id="pipeline", seed=20261207, epochs=epochs,
                    svd_dim=svd_dim, backend=backend,
                ),
                "registry_sha256": registry_sha,
                "backend": backend,
                "stages": list(stages),
                "completed_stages": list(stage_elapsed),
                "status": "PARTIAL_BUDGET_STOP",
                "package_versions": _package_versions(),
                "device": device,
                "backend_log": backend_log,
                "timing_seconds": {**stage_elapsed, "total": time.perf_counter() - start_time, "fitting": fitting_seconds},
                "cache_digests": cache.get("sha256", {}),
                "sha256": {
                    name: hashlib.sha256((research_dir / name).read_bytes()).hexdigest()
                    for name in ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json", "report.json")
                },
            }
            evaluate._atomic_json(runs_dir / "run_manifest.json", manifest)
    finally:
        watcher.close()
    if "evaluation_result" not in locals():
        return {
            "status": "INCOMPLETE",
            "completed_stages": list(stage_elapsed),
            "missing_stages": [stage for stage in stages if stage not in stage_elapsed],
            "backend_log": backend_log,
            "elapsed_seconds": time.perf_counter() - start_time,
        }
    return evaluation_result


def run_pipeline(
    *,
    project_dir: str | pathlib.Path = ".",
    cache_dir: str | pathlib.Path = "runs/NTL-R07/frozen_embeddings_v2",
    runs_dir: str | pathlib.Path = "runs/NTL-R08",
    research_dir: str | pathlib.Path = "research/NTL-R08",
    stages: str | Sequence[str] = STAGE_ORDER,
    preferred_gpu: int = 4,
    cpu_threads: int = 16,
    force_cpu: bool = False,
    epochs: int = 45,
    svd_dim: int = 320,
    max_fitting_hours: float = 6.0,
    max_total_hours: float = 8.0,
    max_fit_minutes: float = 20.0,
    skip_completed: bool = False,
    synthetic: bool = False,
    registry: Mapping[str, Any] | tuple[Mapping[str, Any], str] | None = None,
) -> dict[str, Any]:
    selected_stages = _stage_list(stages)
    root = pathlib.Path(project_dir).expanduser().resolve()
    runs_path = _project_path(root, runs_dir)
    research_path = _project_path(root, research_dir)
    if synthetic:
        if not force_cpu:
            raise ValueError("--synthetic requires --force-cpu")
        if epochs < 1 or svd_dim < 1:
            raise ValueError("synthetic epochs and svd-dim must be positive")
        return _synthetic_pipeline(
            project_root=root, runs_dir=runs_path, research_dir=research_path,
            stages=selected_stages, registry=registry,
        )
    cache_path = _project_path(root, cache_dir)
    return _production_pipeline(
        project_root=root, cache_dir=cache_path, runs_dir=runs_path, research_dir=research_path,
        stages=selected_stages, preferred_gpu=preferred_gpu, cpu_threads=cpu_threads,
        force_cpu=force_cpu, epochs=epochs, svd_dim=svd_dim,
        max_fitting_hours=max_fitting_hours, max_total_hours=max_total_hours,
        max_fit_minutes=max_fit_minutes, skip_completed=skip_completed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen NTL-R08 staged pipeline")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--cache-dir", default="runs/NTL-R07/frozen_embeddings_v2")
    parser.add_argument("--runs-dir", default="runs/NTL-R08")
    parser.add_argument("--research-dir", default="research/NTL-R08")
    parser.add_argument("--stages", default=",".join(STAGE_ORDER))
    parser.add_argument("--preferred-gpu", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--svd-dim", type=int, default=320)
    parser.add_argument("--max-fitting-hours", type=float, default=6.0)
    parser.add_argument("--max-total-hours", type=float, default=8.0)
    parser.add_argument("--max-fit-minutes", type=float, default=20.0)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="offline synthetic smoke path; never loads data or trains models")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_pipeline(
            project_dir=args.project_dir, cache_dir=args.cache_dir, runs_dir=args.runs_dir,
            research_dir=args.research_dir, stages=args.stages, preferred_gpu=args.preferred_gpu,
            cpu_threads=args.cpu_threads, force_cpu=args.force_cpu, epochs=args.epochs,
            svd_dim=args.svd_dim, max_fitting_hours=args.max_fitting_hours,
            max_total_hours=args.max_total_hours, max_fit_minutes=args.max_fit_minutes,
            skip_completed=args.skip_completed, synthetic=args.synthetic,
        )
    except Exception as exc:
        print(f"NTL-R08 runner failed safely: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result.get("status", "COMPLETE"), "completed_stages": result.get("completed_stages", list(_stage_list(args.stages)))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

