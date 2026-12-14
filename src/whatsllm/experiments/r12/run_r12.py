"""Fail-closed NTL-R12 CLI and resumable local artifact coordinator."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.schema import CANONICAL_LABELS

from .contracts import (
    FOLDS,
    MODEL_TO_INDEX,
    R12ContractError,
    a400_response_rows,
    build_source_row_weights,
    cuda_device_for_physical_gpu,
    gpu_zero_foreign_preflight,
    load_a400_snapshot,
    load_dev50_projection,
    official_external_row_weights,
    read_json,
    require_isolated_remote_worker,
    safe_json_write,
    safe_numeric_npz_read,
    safe_numeric_npz_write,
    safe_safetensors_write,
    safe_safetensors_read,
    sha256_bytes,
    sha256_file,
    split_external_prompt_clusters,
    validate_a400_snapshot,
    verify_a400_runtime_bindings,
    verify_dev50_dataframe,
    verify_execution_approval,
    verify_model_file_digests,
    verify_scientific_registry,
)
from .evaluate import (
    arithmetic_blend,
    arithmetic_seed_mean,
    bidirectional_hard_flows,
    bootstrap_draws,
    error_taxonomy,
    log_loss,
    paired_prompt_bootstrap,
    per_prompt_hit_deltas,
    predictions,
    row_metrics,
    switch_taxonomy,
)
from .fista_head import fit_fista_head
from .observer_features import (
    extract_passage_features,
    load_frozen_observer,
    make_sign_projections,
    projected_vocabulary_vectors,
)

os.environ.setdefault("COPYFILE_DISABLE", "1")

DEFAULT_GPU = 0


def _project_root(value: str | None) -> Path:
    if value is not None:
        root = Path(value).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[4]
    if not (root / "research" / "NTL-R12" / "EXPERIMENT_REGISTRY.json").is_file():
        raise R12ContractError("project root does not contain the signed R12 registry")
    return root


@contextlib.contextmanager
def _run_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise R12ContractError("run lock cannot be a symlink")
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise R12ContractError("another R12 process holds this run lock") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class RunState:
    """A hash-verified, atomic, idempotent state file for one run namespace."""

    def __init__(self, root: Path, run_dir: Path, *, contract: Mapping[str, Any]) -> None:
        self.root = root
        self.run_dir = run_dir
        self.path = run_dir / "STATE.json"
        self.lock_path = run_dir / ".RUNNING.lock"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.run_dir.is_symlink() or self.path.is_symlink():
            raise R12ContractError("run directory or state file is a symlink")
        if self.path.exists():
            value = read_json(self.path)
            if not isinstance(value, dict) or value.get("contract") != dict(contract):
                raise R12ContractError("existing R12 state is bound to different inputs")
            self.value = value
            self._verify_recorded_artifacts()
        else:
            unexpected = [item.name for item in self.run_dir.iterdir() if item.name != self.lock_path.name]
            if unexpected:
                raise R12ContractError("run directory has artifacts but no matching checkpoint state")
            self.value = {
                "schema_version": 1,
                "experiment_id": "NTL-R12",
                "scope_tag": "LOCAL_RESEARCH_ONLY",
                "submission_clearance": "NOT_SUBMISSION_CLEARED",
                "status": "RUNNING",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "contract": dict(contract),
                "completed_steps": {},
            }
            self.commit()

    def _verify_recorded_artifacts(self) -> None:
        for key, record in self.value.get("completed_steps", {}).items():
            if not isinstance(record, dict):
                raise R12ContractError(f"malformed R12 state record: {key}")
            for item in record.get("artifacts", []):
                rel = Path(item["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise R12ContractError("STATE.json contains a non-relative artifact path")
                path = self.root / rel
                if path.is_symlink() or not path.is_file() or sha256_file(path) != item.get("sha256"):
                    raise R12ContractError(f"completed artifact failed hash check: {key}")

    def commit(self) -> None:
        self.value["updated_utc"] = datetime.now(timezone.utc).isoformat()
        safe_json_write(self.path, self.value, replace=self.path.exists())

    def is_done(self, key: str) -> bool:
        return key in self.value["completed_steps"]

    def mark_done(self, key: str, artifacts: Sequence[Path], *, metrics: Mapping[str, Any] | None = None) -> None:
        rows = []
        for artifact in artifacts:
            if artifact.is_symlink() or not artifact.is_file():
                raise R12ContractError(f"cannot checkpoint missing or symlinked artifact: {artifact.name}")
            rel = artifact.resolve().relative_to(self.root.resolve()).as_posix()
            rows.append({"path": rel, "sha256": sha256_file(artifact)})
        self.value["completed_steps"][key] = {"artifacts": rows, "metrics": dict(metrics or {})}
        self.commit()


def _run_dir(root: Path, run_name: str) -> Path:
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise R12ContractError("run name must be a single safe directory name")
    return root / "reproduction" / "runs" / "NTL-R12" / run_name


def _evidence_file(root: Path, value: str | None, *, name: str) -> Path:
    if not value:
        raise R12ContractError(f"missing R12 evidence file: {name}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    target_root = root / "reproduction" / "runs" / "NTL-R12" / "evidence"
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(target_root.resolve(strict=True))
    except (ValueError, FileNotFoundError) as exc:
        raise R12ContractError(f"{name} must be an existing file under the R12 evidence directory") from exc
    if path.is_symlink() or not resolved.is_file():
        raise R12ContractError(f"{name} is absent or symlinked")
    return resolved


def _json_line(value: Mapping[str, Any]) -> None:
    print(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))


def check_a400(root: Path, *, snapshot_path: str | None = None) -> dict[str, Any]:
    verify_scientific_registry(root)
    dev50 = load_dev50_projection(root)
    frame, digest, _source = load_a400_snapshot(root, path=snapshot_path)
    validation = validate_a400_snapshot(frame, dev50=dev50, snapshot_sha256=digest)
    return {
        "experiment_id": "NTL-R12",
        "scope_tag": "LOCAL_RESEARCH_ONLY",
        "submission_clearance": "NOT_SUBMISSION_CLEARED",
        "status": validation.status,
        "coverage_status": validation.status,
        "execution_admitted": False,
        "layout": validation.layout,
        "unique_prompts": validation.unique_prompt_count,
        "complete_prompts": validation.complete_prompt_count,
        "normalized_cells": validation.normalized_cells,
        "snapshot_sha256": digest,
        "per_model_gaps": dict(validation.per_model_gaps),
        "missing_models_needed_rows": validation.missing_models_needed_rows,
        "dev50_prompt_overlap": validation.prompt_overlap_count,
        "dev50_prompt_hash_overlap": validation.prompt_hash_overlap_count,
        "dev50_prompt_text_overlap": validation.prompt_text_overlap_count,
        "dev50_response_overlap": validation.response_overlap_count,
    }


def _bundle_digest(files: Mapping[str, str]) -> str:
    payload = json.dumps(dict(sorted(files.items())), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_execution_lock_models(
    root: Path,
    lock_path: str,
    registry: Mapping[str, Any],
    deberta_files: Mapping[str, str],
    observer_files: Mapping[str, str],
) -> None:
    lock = read_json(lock_path)
    if not isinstance(lock, dict):
        raise R12ContractError("execution lock must be a JSON object")
    revisions = lock.get("model_revisions", {})
    if revisions.get("deberta") != registry["D"]["revision"] or revisions.get("observer") != registry["reader"]["model"]:
        raise R12ContractError("execution lock does not bind the frozen model revisions")
    bundles = lock.get("safe_model_bundle_sha256", {})
    if bundles.get("deberta") != _bundle_digest(deberta_files) or bundles.get("observer") != _bundle_digest(observer_files):
        raise R12ContractError("execution lock does not bind the verified safe model files")


def _approved_prompt_index(manifest_path: str) -> tuple[list[str], dict[str, str]]:
    manifest = read_json(manifest_path)
    index = manifest.get("approved_prompt_index") if isinstance(manifest, dict) else None
    if not isinstance(index, list) or len(index) != 400:
        raise R12ContractError("A400 manifest must bind the ordered 400-prompt source index")
    prompt_ids: list[str] = []
    hashes: dict[str, str] = {}
    for row in index:
        if not isinstance(row, dict):
            raise R12ContractError("approved prompt index entries must be objects")
        prompt_id = str(row.get("canonical_prompt_id", ""))
        exact_hash = str(row.get("exact_prompt_sha256", ""))
        if not prompt_id or len(exact_hash) != 64 or any(char not in "0123456789abcdef" for char in exact_hash):
            raise R12ContractError("approved prompt index contains an invalid ID or digest")
        prompt_ids.append(prompt_id)
        hashes[prompt_id] = exact_hash
    if len(set(prompt_ids)) != 400 or len(hashes) != 400:
        raise R12ContractError("approved prompt index must contain 400 unique prompts")
    return prompt_ids, hashes


def _state_contract(
    registry: Mapping[str, Any], *, snapshot_sha: str, runtime_digests: Mapping[str, str],
    model_digests: Mapping[str, Any], mode: str,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "scientific_config_sha256": registry["scientific_config_sha256"],
        "dev50_projection_sha256": registry["dev50_projection_sha256"],
        "r06_split_sha256": registry["r06_split_sha256"],
        "a400_snapshot_sha256": snapshot_sha,
        "runtime_evidence_sha256": dict(runtime_digests),
        "safe_model_bundles": dict(model_digests),
        "canonical_labels_sha256": hashlib.sha256(
            json.dumps(list(CANONICAL_LABELS), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _make_all_observer_features(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str,
) -> dict[str, np.ndarray]:
    projections = make_sign_projections(int(model.get_output_embeddings().weight.shape[1]))
    vocab_vectors = projected_vocabulary_vectors(model.get_output_embeddings().weight, projections.a)
    matrices = {arm: np.empty((len(texts), 363), dtype=np.float64) for arm in ("R", "P", "C", "S", "Z")}
    for index, text in enumerate(texts):
        features = extract_passage_features(
            model,
            tokenizer,
            text,
            projections=projections,
            device=device,
            vocab_vectors=vocab_vectors,
            bos_token_id=int(tokenizer.bos_token_id),
            eos_token_id=int(tokenizer.eos_token_id),
        )
        for arm in matrices:
            matrices[arm][index] = features.arms[arm]
    return matrices


def _save_feature_cache(path: Path, matrices: Mapping[str, np.ndarray], lengths: np.ndarray, valid: np.ndarray) -> str:
    arrays: dict[str, Any] = {name: values for name, values in matrices.items()}
    arrays["body_lengths"] = lengths.astype(np.int64)
    arrays["valid_positions"] = valid.astype(np.int64)
    return safe_numeric_npz_write(path, **arrays)


def _feature_cache_read(path: Path, expected_rows: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    arrays = safe_numeric_npz_read(path)
    expected = {"R", "P", "C", "S", "Z", "body_lengths", "valid_positions"}
    if set(arrays) != expected or any(arrays[arm].shape != (expected_rows, 363) for arm in ("R", "P", "C", "S", "Z")):
        raise R12ContractError("R12 feature cache is malformed")
    return {arm: arrays[arm] for arm in ("R", "P", "C", "S", "Z")}, arrays["body_lengths"], arrays["valid_positions"]


def _official_rows(dev50: pd.DataFrame) -> pd.DataFrame:
    labels = dev50["model"].map(MODEL_TO_INDEX)
    result = pd.DataFrame({
        "prompt_id": dev50["prompt_id"].astype(str).to_numpy(),
        "label": labels.to_numpy(dtype=np.int64),
        "text": dev50["text"].astype(str).to_numpy(),
        "source": np.full(len(dev50), "official", dtype=object),
        "fold": dev50["r06_dev_fold"].to_numpy(dtype=np.int64),
    })
    if result["label"].isna().any():
        raise R12ContractError("Dev50 contains a non-canonical class")
    return result


def _write_prediction(path: Path, row_indices: np.ndarray, probabilities: np.ndarray) -> str:
    return safe_numeric_npz_write(
        path,
        row_indices=np.asarray(row_indices, dtype=np.int64),
        probabilities=np.asarray(probabilities, dtype=np.float64),
    )


def _read_prediction(path: Path, *, expected_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    arrays = safe_numeric_npz_read(path)
    if set(arrays) != {"row_indices", "probabilities"} or arrays["probabilities"].ndim != 2 or arrays["probabilities"].shape[1] != 18:
        raise R12ContractError("per-fit prediction archive is malformed")
    if arrays["row_indices"].shape != (len(arrays["probabilities"]),):
        raise R12ContractError("per-fit row indices do not align")
    if expected_rows is not None and len(arrays["row_indices"]) != expected_rows:
        raise R12ContractError("per-fit prediction has the wrong number of rows")
    probability = arrays["probabilities"]
    if not np.isfinite(probability).all() or np.any(probability < 0) or not np.allclose(probability.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise R12ContractError("per-fit probability output is invalid")
    return arrays["row_indices"].astype(np.int64), probability


def _load_or_make_main_features(
    *,
    root: Path,
    run_dir: Path,
    state: RunState,
    passages: Sequence[str],
    device: str,
    observer_dir: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    artifact = run_dir / "shared_observer_features.npz"
    key = "shared_observer_features"
    if state.is_done(key):
        return _feature_cache_read(artifact, len(passages))
    if artifact.exists():
        matrices, lengths, valid = _feature_cache_read(artifact, len(passages))
        state.mark_done(key, [artifact], metrics={"rows": len(passages), "feature_dim": 363, "recovered": True})
        return matrices, lengths, valid
    import torch

    model, tokenizer, _ = load_frozen_observer(observer_dir, project_root=root)
    model.to(torch.device(device)).eval()
    projections = make_sign_projections(int(model.get_output_embeddings().weight.shape[1]))
    vocab_vectors = projected_vocabulary_vectors(model.get_output_embeddings().weight, projections.a)
    matrices = {arm: np.empty((len(passages), 363), dtype=np.float64) for arm in ("R", "P", "C", "S", "Z")}
    lengths = np.empty(len(passages), dtype=np.int64)
    valid = np.empty(len(passages), dtype=np.int64)
    for index, text in enumerate(passages):
        features = extract_passage_features(
            model, tokenizer, text, projections=projections, device=device, vocab_vectors=vocab_vectors,
            bos_token_id=int(tokenizer.bos_token_id), eos_token_id=int(tokenizer.eos_token_id),
        )
        lengths[index] = features.body_length
        valid[index] = features.valid_positions
        for arm in matrices:
            matrices[arm][index] = features.arms[arm]
    model.to("cpu")
    del model, tokenizer, vocab_vectors, projections
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _save_feature_cache(artifact, matrices, lengths, valid)
    state.mark_done(key, [artifact], metrics={"rows": len(passages), "feature_dim": 363})
    return matrices, lengths, valid


def _fit_d_step(
    *,
    root: Path,
    run_dir: Path,
    state: RunState,
    fold: int,
    seed: int,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    weights: np.ndarray,
    model_dir: str,
    device: str,
    gpu_id: int,
    preflight: Any,
) -> np.ndarray:
    from .train_d import save_d_checkpoint, train_deberta

    stem = f"D_fold_{fold}_seed_{seed}"
    checkpoint = run_dir / f"{stem}.safetensors"
    metadata = run_dir / f"{stem}.json"
    prediction_path = run_dir / f"{stem}_validation.npz"
    key = f"D/fold-{fold}/seed-{seed}"
    if state.is_done(key):
        indices, probability = _read_prediction(prediction_path, expected_rows=len(validation_frame))
        if not np.array_equal(indices, validation_frame["row_index"].to_numpy(dtype=np.int64)):
            raise R12ContractError("resumed D predictions have a different validation order")
        return probability
    existing = [path.exists() for path in (checkpoint, metadata, prediction_path)]
    if any(existing):
        if not all(existing):
            raise R12ContractError("partial uncheckpointed DeBERTa fit artifacts exist")
        meta = read_json(metadata)
        if (
            not isinstance(meta, dict)
            or meta.get("fold") != fold
            or meta.get("seed") != seed
            or meta.get("weights_sha256") != sha256_file(checkpoint)
            or meta.get("updates") != 2 * int(np.ceil(len(train_frame) / 16))
            or meta.get("total_updates") != 2 * int(np.ceil(len(train_frame) / 16))
        ):
            raise R12ContractError("uncheckpointed DeBERTa recovery metadata is invalid")
        recovered_indices, recovered_probability = _read_prediction(prediction_path, expected_rows=len(validation_frame))
        expected_indices = validation_frame["row_index"].to_numpy(dtype=np.int64)
        if not np.array_equal(recovered_indices, expected_indices):
            raise R12ContractError("uncheckpointed DeBERTa recovery row order differs")
        state.mark_done(key, [checkpoint, metadata, prediction_path], metrics={"updates": meta.get("updates"), "recovered": True})
        return recovered_probability
    result = train_deberta(
        train_frame["text"].astype(str).tolist(),
        train_frame["label"].to_numpy(dtype=np.int64),
        weights,
        model_dir=model_dir,
        seed=seed,
        device=device,
        gpu_id=gpu_id,
        project_root=root,
        preflight=preflight,
    )
    save_d_checkpoint(
        checkpoint,
        result.model,
        metadata,
        metadata={
            "experiment_id": "NTL-R12",
            "fold": fold,
            "seed": seed,
            "updates": result.updates,
            "total_updates": result.total_updates,
            "mean_training_loss": result.mean_training_loss,
        },
    )
    from .train_d import predict_deberta

    probs = predict_deberta(result.model, result.tokenizer, validation_frame["text"].astype(str).tolist(), device=device)
    _write_prediction(prediction_path, validation_frame["row_index"].to_numpy(dtype=np.int64), probs)
    state.mark_done(key, [checkpoint, metadata, prediction_path], metrics={"updates": result.updates})
    try:
        import torch

        del result
        torch.cuda.empty_cache()
    except Exception:
        pass
    return probs


def _fit_m_step(
    *,
    run_dir: Path,
    state: RunState,
    fold: int,
    arm: str,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    from .fista_head import fit_fista_head

    stem = f"M_{arm}_fold_{fold}"
    tensor_path = run_dir / f"{stem}.safetensors"
    metadata_path = run_dir / f"{stem}.json"
    prediction_path = run_dir / f"{stem}_validation.npz"
    key = f"M/{arm}/fold-{fold}"
    if state.is_done(key):
        indices, probability = _read_prediction(prediction_path, expected_rows=len(validation_indices))
        if not np.array_equal(indices, validation_indices):
            raise R12ContractError("resumed observer predictions have a different validation order")
        return probability
    existing = [path.exists() for path in (tensor_path, metadata_path, prediction_path)]
    if any(existing):
        if not all(existing):
            raise R12ContractError("partial uncheckpointed observer fit artifacts exist")
        meta = read_json(metadata_path)
        if not isinstance(meta, dict) or meta.get("arm") != arm or meta.get("fold") != fold:
            raise R12ContractError("uncheckpointed observer metadata is invalid")
        safe_safetensors_read(tensor_path)
        recovered_indices, recovered_probability = _read_prediction(prediction_path, expected_rows=len(validation_indices))
        if not np.array_equal(recovered_indices, validation_indices):
            raise R12ContractError("uncheckpointed observer recovery row order differs")
        state.mark_done(
            key,
            [tensor_path, metadata_path, prediction_path],
            metrics={"gradient_norm": meta.get("gradient_norm"), "nonconverged": meta.get("nonconverged"), "recovered": True},
        )
        return recovered_probability
    fit = fit_fista_head(features[train_indices], labels[train_indices], weights)
    safe_safetensors_write(
        tensor_path,
        B=fit.B,
        mean=fit.standardizer.mean,
        scale=fit.standardizer.scale,
        zero_variance=fit.standardizer.zero_variance.astype(np.uint8),
    )
    safe_json_write(
        metadata_path,
        {
            "experiment_id": "NTL-R12",
            "arm": arm,
            "fold": fold,
            "objective": fit.objective,
            "gradient_norm": fit.gradient_norm,
            "nonconverged": fit.nonconverged,
            "iterations": fit.iterations,
            "lipschitz": fit.lipschitz,
            "scope_tag": "LOCAL_RESEARCH_ONLY",
            "submission_clearance": "NOT_SUBMISSION_CLEARED",
        },
    )
    probability = fit.probabilities(features[validation_indices])
    _write_prediction(prediction_path, validation_indices, probability)
    state.mark_done(
        key,
        [tensor_path, metadata_path, prediction_path],
        metrics={"gradient_norm": fit.gradient_norm, "nonconverged": fit.nonconverged},
    )
    return probability


def _assemble_oof(
    *,
    run_dir: Path,
    state: RunState,
    official: pd.DataFrame,
    d_by_seed: Mapping[int, Mapping[int, np.ndarray]],
    m_by_arm: Mapping[str, Mapping[int, np.ndarray]],
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    rows = len(official)
    d_oof: dict[int, np.ndarray] = {}
    for seed, by_fold in d_by_seed.items():
        out = np.full((rows, 18), np.nan, dtype=np.float64)
        for fold, values in by_fold.items():
            indices = official.loc[official["fold"].eq(fold), "row_index"].to_numpy(dtype=np.int64)
            if values.shape != (len(indices), 18):
                raise R12ContractError("DeBERTa fold predictions do not fill the frozen OOF rows")
            out[indices] = values
        if not np.isfinite(out).all():
            raise R12ContractError("DeBERTa OOF has missing rows")
        d_oof[int(seed)] = out
    m_oof: dict[str, np.ndarray] = {}
    for arm, by_fold in m_by_arm.items():
        out = np.full((rows, 18), np.nan, dtype=np.float64)
        for fold, values in by_fold.items():
            indices = official.loc[official["fold"].eq(fold), "row_index"].to_numpy(dtype=np.int64)
            if values.shape != (len(indices), 18):
                raise R12ContractError("observer fold predictions do not fill the frozen OOF rows")
            out[indices] = values
        if not np.isfinite(out).all():
            raise R12ContractError("observer OOF has missing rows")
        m_oof[arm] = out
    for seed, values in d_oof.items():
        path = run_dir / f"D_seed_{seed}_OOF.npz"
        key = f"OOF/D/seed-{seed}"
        if state.is_done(key):
            row_ids, _probability = _read_prediction(path, expected_rows=rows)
            if not np.array_equal(row_ids, np.arange(rows, dtype=np.int64)):
                raise R12ContractError("resumed D OOF row order differs")
        elif path.exists():
            row_ids, _probability = _read_prediction(path, expected_rows=rows)
            if not np.array_equal(row_ids, np.arange(rows, dtype=np.int64)):
                raise R12ContractError("recovered D OOF row order differs")
            state.mark_done(key, [path], metrics={"rows": rows, "recovered": True})
        else:
            _write_prediction(path, np.arange(rows, dtype=np.int64), values)
            state.mark_done(key, [path], metrics={"rows": rows})
    for arm, values in m_oof.items():
        path = run_dir / f"M_{arm}_OOF.npz"
        key = f"OOF/M/{arm}"
        if state.is_done(key):
            row_ids, _probability = _read_prediction(path, expected_rows=rows)
            if not np.array_equal(row_ids, np.arange(rows, dtype=np.int64)):
                raise R12ContractError("resumed observer OOF row order differs")
        elif path.exists():
            row_ids, _probability = _read_prediction(path, expected_rows=rows)
            if not np.array_equal(row_ids, np.arange(rows, dtype=np.int64)):
                raise R12ContractError("recovered observer OOF row order differs")
            state.mark_done(key, [path], metrics={"rows": rows, "recovered": True})
        else:
            _write_prediction(path, np.arange(rows, dtype=np.int64), values)
            state.mark_done(key, [path], metrics={"rows": rows})
    return d_oof, m_oof


def run_main(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    registry = verify_scientific_registry(root)
    status = check_a400(root, snapshot_path=args.snapshot)
    if status["status"] != "READY_A400":
        return {**status, "mode": "run-main", "next": "wait for all 400 complete A400 prompts"}
    manifest_file = _evidence_file(root, args.admission_manifest, name="A400 admission manifest")
    folds_file = _evidence_file(root, args.source_folds, name="source folds")
    lock_file = _evidence_file(root, args.execution_lock, name="execution lock")
    approval_file = _evidence_file(root, args.execution_approval, name="execution approval")
    verify_execution_approval(approval_file, scope="run-main")
    frame, snapshot_sha, snapshot_file = load_a400_snapshot(root, path=args.snapshot)
    dev50 = load_dev50_projection(root)
    coverage = validate_a400_snapshot(frame, dev50=dev50, snapshot_sha256=snapshot_sha)
    if coverage.status != "READY_A400":
        raise R12ContractError("A400 coverage changed after its initial check")
    runtime_digests = verify_a400_runtime_bindings(
        registry=registry,
        manifest_path=manifest_file,
        snapshot_path=snapshot_file,
        source_folds_path=folds_file,
        execution_lock_path=lock_file,
    )
    approved_ids, approved_hashes = _approved_prompt_index(str(manifest_file))
    coverage = validate_a400_snapshot(
        frame,
        dev50=dev50,
        expected_prompt_ids=approved_ids,
        expected_prompt_hashes=approved_hashes,
        snapshot_sha256=snapshot_sha,
    )
    if coverage.status != "READY_A400":
        raise R12ContractError("A400 snapshot does not match its approved ordered prompt index")
    deberta_files = verify_model_file_digests(args.deberta_dir, registry["D"]["safe_file_sha256"])
    observer_files = verify_model_file_digests(args.observer_dir, registry["reader"]["safe_file_sha256"])
    _verify_execution_lock_models(root, str(lock_file), registry, deberta_files, observer_files)
    if platform.system() == "Darwin":
        raise R12ContractError("local Mac model training is forbidden")
    require_isolated_remote_worker(root)
    preflight = gpu_zero_foreign_preflight(args.gpu_id)
    gpu_device = cuda_device_for_physical_gpu(args.gpu_id)
    run_dir = _run_dir(root, args.run_name)
    contract = _state_contract(
        registry,
        snapshot_sha=snapshot_sha,
        runtime_digests=runtime_digests,
        model_digests={"D": _bundle_digest(deberta_files), "reader": _bundle_digest(observer_files)},
        mode="run-main",
    )
    with _run_lock(run_dir / ".RUNNING.lock"):
        state = RunState(root, run_dir, contract=contract)
        official = _official_rows(dev50)
        official["row_index"] = np.arange(len(official), dtype=np.int64)
        external = a400_response_rows(frame)
        external["fold"] = -1
        external["row_index"] = np.arange(len(official), len(official) + len(external), dtype=np.int64)
        all_rows = pd.concat((official, external), ignore_index=True)
        if len(all_rows) != 8100:
            raise R12ContractError("main run must align exactly 900 Dev50 and 7,200 A400 rows")
        passages = all_rows["text"].astype(str).tolist()
        feature_matrices, body_lengths, valid_positions = _load_or_make_main_features(
            root=root,
            run_dir=run_dir,
            state=state,
            passages=passages,
            device=gpu_device,
            observer_dir=args.observer_dir,
        )
        labels = all_rows["label"].to_numpy(dtype=np.int64)
        sources = all_rows["source"].astype(str).to_numpy()
        all_rows["source"] = sources
        d_by_seed: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in (20261207, 20261208)}
        m_by_arm: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in ("R", "P", "C", "S", "Z")}
        for fold in FOLDS:
            validation = official.loc[official["fold"].eq(fold)].copy()
            train_mask = (all_rows["source"].eq("external")) | (all_rows["source"].eq("official") & all_rows["fold"].ne(fold))
            train = all_rows.loc[train_mask].copy()
            official_count = int(train["source"].eq("official").sum())
            external_count = int(train["source"].eq("external").sum())
            if (official_count, external_count) != (720, 7200):
                raise R12ContractError("main fold source counts differ from the signed 720/7200 contract")
            weights = build_source_row_weights(train["source"].astype(str).tolist())
            for seed in (20261207, 20261208):
                d_by_seed[seed][fold] = _fit_d_step(
                    root=root,
                    run_dir=run_dir,
                    state=state,
                    fold=fold,
                    seed=seed,
                    train_frame=train,
                    validation_frame=validation,
                    weights=weights,
                    model_dir=args.deberta_dir,
                    device=gpu_device,
                    gpu_id=args.gpu_id,
                    preflight=preflight,
                )
            train_indices = train["row_index"].to_numpy(dtype=np.int64)
            validation_indices = validation["row_index"].to_numpy(dtype=np.int64)
            for arm in ("R", "P", "C", "S", "Z"):
                m_by_arm[arm][fold] = _fit_m_step(
                    run_dir=run_dir,
                    state=state,
                    fold=fold,
                    arm=arm,
                    train_indices=train_indices,
                    validation_indices=validation_indices,
                    features=feature_matrices[arm],
                    labels=labels,
                    weights=weights,
                )
        d_oof, m_oof = _assemble_oof(
            run_dir=run_dir,
            state=state,
            official=official,
            d_by_seed=d_by_seed,
            m_by_arm=m_by_arm,
        )
        prompt_names = sorted(official["prompt_id"].astype(str).unique().tolist())
        prompt_code = {prompt: index for index, prompt in enumerate(prompt_names)}
        report = _evaluate_main(official, d_oof, m_oof, prompt_code, state)
        report_path = run_dir / "REPORT.json"
        if state.is_done("aggregate_evaluation"):
            previous = read_json(report_path)
            state.value["status"] = "COMPLETE"
            state.value["finished_utc"] = state.value.get("finished_utc", datetime.now(timezone.utc).isoformat())
            state.commit()
            return previous
        if report_path.exists():
            previous = read_json(report_path)
            if previous != report:
                raise R12ContractError("uncheckpointed aggregate report differs from recomputed evaluation")
        else:
            safe_json_write(report_path, report)
        state.mark_done("aggregate_evaluation", [report_path], metrics={"decision": report["decision"]})
        state.value["status"] = "COMPLETE"
        state.value["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state.value["feature_diagnostics"] = {
            "rows": int(len(body_lengths)),
            "mean_body_length": float(np.mean(body_lengths)),
            "valid_position_fraction": float(valid_positions.sum() / max(1, body_lengths.sum())),
        }
        state.commit()
        return report


def _evaluate_main(
    official: pd.DataFrame,
    d_oof: Mapping[int, np.ndarray],
    m_oof: Mapping[str, np.ndarray],
    _prompt_codes: Mapping[str, int],
    state: RunState,
) -> dict[str, Any]:
    from .evaluate import evaluate_r12

    prompts = official["prompt_id"].astype(str).tolist()
    folds = official["fold"].to_numpy(dtype=np.int64)
    labels = official["label"].to_numpy(dtype=np.int64)
    indices = official["row_index"].to_numpy(dtype=np.int64)
    nonconverged = 0
    for record in state.value["completed_steps"].values():
        if isinstance(record.get("metrics"), dict) and record["metrics"].get("nonconverged"):
            nonconverged += 1
    report = evaluate_r12(
        row_ids=indices,
        prompt_ids=prompts,
        fold_ids=folds,
        labels=labels,
        d_probabilities_by_seed=d_oof,
        observer_probabilities=m_oof,
        nonconverged_fits=nonconverged,
    )
    report["evaluation_status"] = "NONCONVERGED" if nonconverged else "VALID"
    return report


def run_smoke(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    if not args.execution_approval:
        raise R12ContractError("smoke mode requires separate one-step execution approval")
    approval_file = _evidence_file(root, args.execution_approval, name="smoke execution approval")
    verify_execution_approval(approval_file, scope="smoke-fold0-train-only")
    if platform.system() == "Darwin":
        raise R12ContractError("local Mac model training is forbidden")
    require_isolated_remote_worker(root)
    registry = verify_scientific_registry(root)
    train_only = __import__("whatsllm.experiments.r12.contracts", fromlist=["load_dev50_train_fold"]).load_dev50_train_fold(0, root)
    if len(train_only) != 720 or train_only["r06_dev_fold"].astype(int).eq(0).any():
        raise R12ContractError("fold-0 smoke input must contain only 720 training rows")
    if not args.deberta_dir:
        raise R12ContractError("smoke mode requires a verified local DeBERTa cache")
    verify_model_file_digests(args.deberta_dir, registry["D"]["safe_file_sha256"])
    preflight = gpu_zero_foreign_preflight(args.gpu_id)
    gpu_device = cuda_device_for_physical_gpu(args.gpu_id)
    from .train_d import train_deberta

    frame = train_only.iloc[:16]
    labels = frame["model"].map(MODEL_TO_INDEX).to_numpy(dtype=np.int64)
    weights = np.full(16, 1 / 16, dtype=np.float64)
    result = train_deberta(
        frame["text"].astype(str).tolist(), labels, weights,
        model_dir=args.deberta_dir, seed=20261207, device=gpu_device,
        gpu_id=args.gpu_id, project_root=root, max_updates=1, preflight=preflight,
    )
    return {
        "experiment_id": "NTL-R12",
        "mode": "smoke",
        "status": "SMOKE_COMPLETE",
        "scope_tag": "LOCAL_RESEARCH_ONLY",
        "submission_clearance": "NOT_SUBMISSION_CLEARED",
        "training_rows": len(frame),
        "heldout_rows_read": 0,
        "updates": result.updates,
        "loss": result.mean_training_loss,
        "gpu_id": result.preflight.gpu_id,
    }


def _load_generic_observer(
    model_dir: str,
    manifest_path: str,
    *,
    expected_model: str,
) -> tuple[Any, Any, dict[str, str]]:
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("model") != expected_model:
        raise R12ContractError("observer asset manifest does not name the requested model")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise R12ContractError("observer asset manifest has no file digests")
    if not any(str(name).endswith(".safetensors") for name in files):
        raise R12ContractError("observer asset manifest must pin safetensors weights")
    observed = verify_model_file_digests(model_dir, files)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
    except Exception as exc:
        raise R12ContractError("cannot load the manifest-pinned local observer") from exc
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise R12ContractError("observer tokenizer lacks explicit BOS/EOS IDs")
    return model, tokenizer, observed


def run_dev50_pilot(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    if not all((args.execution_approval, args.observer_dir, args.observer_1_7b_dir, args.observer_1_7b_manifest)):
        raise R12ContractError("Dev50 pilot requires approval and both locally verified observer caches")
    approval_file = _evidence_file(root, args.execution_approval, name="Dev50 pilot approval")
    model17_manifest = _evidence_file(root, args.observer_1_7b_manifest, name="1.7B observer asset manifest")
    verify_execution_approval(approval_file, scope="dev50-pilot-E1")
    if platform.system() == "Darwin":
        raise R12ContractError("local Mac bulk feature extraction is forbidden")
    require_isolated_remote_worker(root)
    registry = verify_scientific_registry(root)
    dev50 = load_dev50_projection(root)
    preflight = gpu_zero_foreign_preflight(args.gpu_id)
    gpu_device = cuda_device_for_physical_gpu(args.gpu_id)
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for E1 feature extraction") from exc
    model360, tokenizer360, files360 = load_frozen_observer(args.observer_dir, project_root=root)
    model17, tokenizer17, files17 = _load_generic_observer(
        args.observer_1_7b_dir, str(model17_manifest), expected_model="HuggingFaceTB/SmolLM2-1.7B"
    )
    device = torch.device(gpu_device)
    all_texts = dev50["text"].astype(str).tolist()
    output_root = _run_dir(root, args.run_name + "-E1")
    output_root.mkdir(parents=True, exist_ok=True)
    if output_root.is_symlink():
        raise R12ContractError("E1 output directory cannot be a symlink")
    reader_reports: dict[str, Any] = {}
    for name, model, tokenizer in (("360M", model360, tokenizer360), ("1.7B", model17, tokenizer17)):
        model.to(device).eval()
        matrices = _make_all_observer_features(model, tokenizer, all_texts, device=gpu_device)
        feature_file = output_root / f"features_{name}.npz"
        if feature_file.exists():
            raise R12ContractError("E1 feature cache already exists; use a different run name")
        safe_numeric_npz_write(feature_file, **matrices)
        labels = dev50["model"].map(MODEL_TO_INDEX).to_numpy(dtype=np.int64)
        folds = dev50["r06_dev_fold"].to_numpy(dtype=np.int64)
        predictions_by_arm = {arm: np.full((900, 18), np.nan, dtype=np.float64) for arm in ("R", "P", "C", "S", "Z")}
        fit_records: list[dict[str, Any]] = []
        for fold in FOLDS:
            train = np.flatnonzero(folds != fold)
            validation = np.flatnonzero(folds == fold)
            weights = np.full(len(train), 1.0 / len(train), dtype=np.float64)
            for arm in predictions_by_arm:
                fit = fit_fista_head(matrices[arm][train], labels[train], weights)
                predictions_by_arm[arm][validation] = fit.probabilities(matrices[arm][validation])
                fit_records.append({"arm": arm, "fold": fold, "gradient_norm": fit.gradient_norm, "nonconverged": fit.nonconverged})
        scores = {arm: row_metrics(values, labels) for arm, values in predictions_by_arm.items()}
        fold_deltas = {}
        pred = {arm: score["predicted"] for arm, score in scores.items()}
        for arm in predictions_by_arm:
            fold_deltas[arm] = {
                str(fold): int(np.count_nonzero((pred[arm][folds == fold] == labels[folds == fold])) -
                               np.count_nonzero((pred["R"][folds == fold] == labels[folds == fold])))
                for fold in FOLDS
            }
        contrasts = {}
        for arm in ("R", "C", "S", "Z"):
            prompts, delta = per_prompt_hit_deltas(labels, dev50["prompt_id"].astype(str), pred[arm], pred["P"])
            bootstrap, digest = bootstrap_draws()
            contrasts[f"P_minus_{arm}"] = paired_prompt_bootstrap(delta, draws=bootstrap)
            contrasts[f"P_minus_{arm}"]["draw_sha256"] = digest
        reader_reports[name] = {
            "metrics": {arm: {k: v for k, v in score.items() if k not in {"predicted", "ranks", "confusion"}} for arm, score in scores.items()},
            "fold_net_hits_P_minus_R": fold_deltas["P"],
            "paired_bootstrap": contrasts,
            "nonconverged_fits": sum(int(record["nonconverged"]) for record in fit_records),
            "fits": fit_records,
        }
        model.to("cpu")
        torch.cuda.empty_cache()
    go = True
    for name in ("360M", "1.7B"):
        report = reader_reports[name]
        metrics = report["metrics"]
        go = go and report["nonconverged_fits"] == 0
        go = go and all(metrics["P"]["hits"] > metrics[arm]["hits"] for arm in ("R", "C", "S", "Z"))
        go = go and sum(int(value) > 0 for value in report["fold_net_hits_P_minus_R"].values()) >= 3
        go = go and metrics["P"]["log_loss"] <= metrics["R"]["log_loss"]
    cross_reader = {
        "P_minus_R_hit_gain_delta_1_7B_minus_360M": (
            (reader_reports["1.7B"]["metrics"]["P"]["hits"] - reader_reports["1.7B"]["metrics"]["R"]["hits"])
            - (reader_reports["360M"]["metrics"]["P"]["hits"] - reader_reports["360M"]["metrics"]["R"]["hits"])
        ),
        "P_minus_R_BA_gain_delta_1_7B_minus_360M": (
            (reader_reports["1.7B"]["metrics"]["P"]["ba18"] - reader_reports["1.7B"]["metrics"]["R"]["ba18"])
            - (reader_reports["360M"]["metrics"]["P"]["ba18"] - reader_reports["360M"]["metrics"]["R"]["ba18"])
        ),
    }
    report_out = {
        "experiment_id": "NTL-R12",
        "pilot_id": "E1",
        "status": "GO_PROPOSE_FUTURE_REPLICATION" if go else "NO_GO",
        "tag": "EXPLORATORY_DEV50_ONLY_PRE_A400",
        "scope_tag": "LOCAL_RESEARCH_ONLY",
        "submission_clearance": "NOT_SUBMISSION_CLEARED",
        "rows": 900,
        "folds": list(FOLDS),
        "readers": reader_reports,
        "cross_reader_gain_difference": cross_reader,
        "safe_model_bundle_sha256": {"360M": _bundle_digest(files360), "1.7B": _bundle_digest(files17)},
        "gpu_id": preflight.gpu_id,
        "promotes_primary": False,
    }
    report_path = output_root / "E1_REPORT.json"
    safe_json_write(report_path, report_out)
    return report_out


def run_source_check(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    """Run the independent two-arm source check using frozen cluster folds."""
    registry = verify_scientific_registry(root)
    status = check_a400(root, snapshot_path=args.snapshot)
    if status["status"] != "READY_A400":
        return {**status, "mode": "run-source-check", "next": "wait for all 400 complete A400 prompts"}
    if not all((args.deberta_dir, args.observer_dir)):
        raise R12ContractError("source check requires both local model caches")
    manifest_file = _evidence_file(root, args.admission_manifest, name="A400 admission manifest")
    folds_file = _evidence_file(root, args.source_folds, name="source folds")
    lock_file = _evidence_file(root, args.execution_lock, name="execution lock")
    approval_file = _evidence_file(root, args.execution_approval, name="source-check execution approval")
    verify_execution_approval(approval_file, scope="run-source-check")
    frame, snapshot_sha, snapshot_file = load_a400_snapshot(root, path=args.snapshot)
    dev50 = load_dev50_projection(root)
    coverage = validate_a400_snapshot(frame, dev50=dev50, snapshot_sha256=snapshot_sha)
    if coverage.status != "READY_A400":
        raise R12ContractError("A400 coverage changed after its initial source-check gate")
    runtime_digests = verify_a400_runtime_bindings(
        registry=registry,
        manifest_path=manifest_file,
        snapshot_path=snapshot_file,
        source_folds_path=folds_file,
        execution_lock_path=lock_file,
    )
    approved_ids, approved_hashes = _approved_prompt_index(str(manifest_file))
    coverage = validate_a400_snapshot(
        frame,
        dev50=dev50,
        expected_prompt_ids=approved_ids,
        expected_prompt_hashes=approved_hashes,
        snapshot_sha256=snapshot_sha,
    )
    if coverage.status != "READY_A400":
        raise R12ContractError("A400 source-check snapshot differs from its approved prompt index")
    source_folds = read_json(folds_file)
    external = a400_response_rows(frame)
    prompt_hashes = external.groupby("prompt_id", sort=False)["prompt_sha256"].first().to_dict()
    components_payload = source_folds.get("components")
    prompt_to_fold = source_folds.get("prompt_to_fold")
    seed = int(source_folds.get("seed", 20261213))
    if not isinstance(components_payload, list) or not isinstance(prompt_to_fold, dict):
        raise R12ContractError("source-fold evidence needs components and prompt_to_fold")
    components: list[list[str]] = []
    component_hashes: list[list[str]] = []
    for component in components_payload:
        if not isinstance(component, dict):
            raise R12ContractError("source fold component must be an object")
        prompt_ids = list(map(str, component.get("prompt_ids", [])))
        hashes = list(map(str, component.get("exact_prompt_sha256", [])))
        if len(prompt_ids) != len(hashes) or any(prompt_hashes.get(prompt_id) != digest for prompt_id, digest in zip(prompt_ids, hashes)):
            raise R12ContractError("source fold component hashes do not match A400 prompt identities")
        components.append(prompt_ids)
        component_hashes.append(hashes)
    calculated_map, loads = split_external_prompt_clusters(
        components, seed=seed, cluster_hashes=component_hashes
    )
    normalized_map = {str(key): int(value) for key, value in prompt_to_fold.items()}
    if calculated_map != normalized_map or set(normalized_map) != set(prompt_hashes):
        raise R12ContractError("source fold map is not the deterministic whole-cluster assignment")
    if any(value not in FOLDS for value in normalized_map.values()):
        raise R12ContractError("source fold map contains a fold outside 0..4")
    deberta_files = verify_model_file_digests(args.deberta_dir, registry["D"]["safe_file_sha256"])
    observer_files = verify_model_file_digests(args.observer_dir, registry["reader"]["safe_file_sha256"])
    _verify_execution_lock_models(root, str(lock_file), registry, deberta_files, observer_files)
    if platform.system() == "Darwin":
        raise R12ContractError("local Mac model training is forbidden")
    require_isolated_remote_worker(root)
    preflight = gpu_zero_foreign_preflight(args.gpu_id)
    gpu_device = cuda_device_for_physical_gpu(args.gpu_id)
    run_dir = _run_dir(root, args.run_name + "-source-check")
    contract = _state_contract(
        registry,
        snapshot_sha=snapshot_sha,
        runtime_digests=runtime_digests,
        model_digests={"D": _bundle_digest(deberta_files), "reader": _bundle_digest(observer_files)},
        mode="run-source-check",
    )
    with _run_lock(run_dir / ".RUNNING.lock"):
        state = RunState(root, run_dir, contract=contract)
        official = _official_rows(dev50)
        official["row_index"] = np.arange(len(official), dtype=np.int64)
        external["fold"] = external["prompt_id"].map(normalized_map).to_numpy(dtype=np.int64)
        external["row_index"] = np.arange(len(official), len(official) + len(external), dtype=np.int64)
        all_rows = pd.concat((official, external), ignore_index=True)
        passages = all_rows["text"].astype(str).tolist()
        matrices, _lengths, _valid = _load_or_make_main_features(
            root=root,
            run_dir=run_dir,
            state=state,
            passages=passages,
            device=gpu_device,
            observer_dir=args.observer_dir,
        )
        labels = all_rows["label"].to_numpy(dtype=np.int64)
        d_oof = {seed_id: np.full((len(all_rows), 18), np.nan, dtype=np.float64) for seed_id in (20261207, 20261208)}
        m_oof = {arm: np.full((len(all_rows), 18), np.nan, dtype=np.float64) for arm in ("R", "P")}
        for fold in FOLDS:
            ext_validation = external.loc[external["fold"].eq(fold)]
            official_validation = official.loc[official["fold"].eq(fold)]
            validation = pd.concat((official_validation, ext_validation), ignore_index=True)
            train_mask = (all_rows["source"].eq("official") & all_rows["fold"].ne(fold)) | (
                all_rows["source"].eq("external") & all_rows["fold"].ne(fold)
            )
            train = all_rows.loc[train_mask].copy()
            n_official = int(train["source"].eq("official").sum())
            n_external = int(train["source"].eq("external").sum())
            if n_official != 720 or n_external <= 0:
                raise R12ContractError("source-check fit has an invalid training partition")
            weights = np.where(
                train["source"].astype(str).to_numpy() == "official",
                1.0 / (3.0 * n_official),
                2.0 / (3.0 * n_external),
            ).astype(np.float64)
            if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12):
                raise R12ContractError("source-check 1:2 row weights do not sum to one")
            for seed_id in (20261207, 20261208):
                d_oof[seed_id][validation["row_index"].to_numpy(dtype=np.int64)] = _fit_d_step(
                    root=root,
                    run_dir=run_dir,
                    state=state,
                    fold=fold,
                    seed=seed_id,
                    train_frame=train,
                    validation_frame=validation,
                    weights=weights,
                    model_dir=args.deberta_dir,
                    device=gpu_device,
                    gpu_id=args.gpu_id,
                    preflight=preflight,
                )
            train_indices = train["row_index"].to_numpy(dtype=np.int64)
            validation_indices = validation["row_index"].to_numpy(dtype=np.int64)
            for arm in ("R", "P"):
                m_oof[arm][validation_indices] = _fit_m_step(
                    run_dir=run_dir,
                    state=state,
                    fold=fold,
                    arm=arm,
                    train_indices=train_indices,
                    validation_indices=validation_indices,
                    features=matrices[arm],
                    labels=labels,
                    weights=weights,
                )
        if any(not np.isfinite(array).all() for array in [*d_oof.values(), *m_oof.values()]):
            raise R12ContractError("source-check OOF predictions are incomplete")
        reports: dict[str, Any] = {}
        for domain, subset in (("official", official), ("external", external)):
            indices = subset["row_index"].to_numpy(dtype=np.int64)
            y = subset["label"].to_numpy(dtype=np.int64)
            prompts = subset["prompt_id"].astype(str).tolist()
            d_prob = {seed_id: d_oof[seed_id][indices] for seed_id in (20261207, 20261208)}
            p_seeds = [arithmetic_blend(d_prob[seed_id], m_oof["P"][indices]) for seed_id in (20261207, 20261208)]
            r_seeds = [arithmetic_blend(d_prob[seed_id], m_oof["R"][indices]) for seed_id in (20261207, 20261208)]
            p_mean = arithmetic_seed_mean(p_seeds)
            r_mean = arithmetic_seed_mean(r_seeds)
            p_metrics, r_metrics = row_metrics(p_mean, y), row_metrics(r_mean, y)
            prompt_order, prompt_delta = per_prompt_hit_deltas(y, prompts, r_metrics["predicted"], p_metrics["predicted"])
            draws, digest = bootstrap_draws(prompts_per_draw=len(prompt_order))
            paired = paired_prompt_bootstrap(prompt_delta, draws=draws)
            paired["draw_sha256"] = digest
            reports[domain] = {
                "prompts": len(prompt_order),
                "rows": int(len(y)),
                "R": {key: value for key, value in r_metrics.items() if key not in {"confusion", "predicted", "ranks"}},
                "P": {key: value for key, value in p_metrics.items() if key not in {"confusion", "predicted", "ranks"}},
                "P_minus_R": paired,
                "switches": switch_taxonomy(y, r_mean, p_mean),
                "three_tier_error_taxonomy": {
                    "R": error_taxonomy(y, r_metrics["predicted"]),
                    "P": error_taxonomy(y, p_metrics["predicted"]),
                },
                "hard_class_flows": {
                    "R": bidirectional_hard_flows(y, r_metrics["predicted"]),
                    "P": bidirectional_hard_flows(y, p_metrics["predicted"]),
                },
            }
        source_reversal = any(reports[domain]["P_minus_R"]["ci_95"][1] < 0 for domain in reports)
        nonconverged = sum(
            int(bool(record.get("metrics", {}).get("nonconverged")))
            for record in state.value["completed_steps"].values()
        )
        report = {
            "experiment_id": "NTL-R12",
            "mode": "run-source-check",
            "status": "SOURCE_REVERSAL_STOP" if source_reversal else ("SOURCE_CHECK_COMPLETE" if not nonconverged else "INCOMPLETE_OR_INVALID"),
            "scope_tag": "LOCAL_RESEARCH_ONLY",
            "submission_clearance": "NOT_SUBMISSION_CLEARED",
            "source_fold_prompt_loads": {str(key): value for key, value in loads.items()},
            "domains": reports,
            "source_reversal": source_reversal,
            "nonconverged_fits": nonconverged,
            "primary_oof_replaced": False,
            "gpu_id": preflight.gpu_id,
        }
        report_path = run_dir / "SOURCE_CHECK_REPORT.json"
        if state.is_done("source_check_report"):
            previous = read_json(report_path)
            state.value["status"] = previous["status"]
            state.value["finished_utc"] = state.value.get("finished_utc", datetime.now(timezone.utc).isoformat())
            state.commit()
            return previous
        if report_path.exists():
            previous = read_json(report_path)
            if previous != report:
                raise R12ContractError("uncheckpointed source-check report differs from recomputed metrics")
        else:
            safe_json_write(report_path, report)
        state.mark_done("source_check_report", [report_path], metrics={"source_reversal": source_reversal})
        state.value["status"] = report["status"]
        state.value["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state.commit()
        return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_r12", description="NTL-R12 fail-closed runner")
    parser.add_argument("--mode", required=True, choices=("check-a400", "dev50-pilot", "smoke", "run-main", "run-source-check"))
    parser.add_argument("--project-root")
    parser.add_argument("--snapshot")
    parser.add_argument("--gpu-id", type=int, default=DEFAULT_GPU)
    parser.add_argument("--run-name", default="main")
    parser.add_argument("--observer-dir")
    parser.add_argument("--observer-1-7b-dir")
    parser.add_argument("--observer-1-7b-manifest")
    parser.add_argument("--deberta-dir")
    parser.add_argument("--admission-manifest")
    parser.add_argument("--source-folds")
    parser.add_argument("--execution-lock")
    parser.add_argument("--execution-approval")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = _project_root(args.project_root)
        if args.mode == "check-a400":
            result = check_a400(root, snapshot_path=args.snapshot)
        elif args.mode == "smoke":
            result = run_smoke(args, root)
        elif args.mode == "dev50-pilot":
            result = run_dev50_pilot(args, root)
        elif args.mode == "run-main":
            result = run_main(args, root)
        else:
            result = run_source_check(args, root)
        _json_line(result)
        return 0
    except (R12ContractError, FileExistsError, OSError, ValueError) as exc:
        _json_line({
            "experiment_id": "NTL-R12",
            "mode": args.mode,
            "status": "BLOCKED",
            "scope_tag": "LOCAL_RESEARCH_ONLY",
            "submission_clearance": "NOT_SUBMISSION_CLEARED",
            "reason": str(exc),
        })
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
