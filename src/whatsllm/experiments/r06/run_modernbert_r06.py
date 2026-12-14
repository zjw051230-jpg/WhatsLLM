"""Paired R06 ModernBERT CE experiments on the authenticated Dev-50 split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from ...metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY, DataContractError
from .admission import P1_P2_MANIFEST_PATH, require_r06_admitted
from .run_b03_r06 import (
    SUBMISSION_STATUS,
    TRAINING_SCOPE,
    _canonical_json_sha256,
    _sha256_file,
    _write_json,
    authenticate_r06_projection,
    compute_r06_class_mass_weights,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
BASE_MODEL_DIR = PROJECT_ROOT / "runs/NTL-R04/base_models/modernbert-base"
BASE_MODEL_MANIFEST = BASE_MODEL_DIR / "download_manifest.json"
RUN_ROOT = PROJECT_ROOT / "runs/NTL-R06"
ARTIFACTS_ROOT = PROJECT_ROOT / "research/NTL-R06/artifacts"
GLOBAL_SEED = 20261207
BASE_MODEL_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
BASE_MODEL_SHA256 = "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"
MAX_LENGTH = 384
MICROBATCH = 16
GRAD_ACCUM = 2
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
BOOTSTRAP_RESAMPLES = 2000

EXPERIMENTS: tuple[dict[str, Any], ...] = (
    {
        "experiment_id": "R06_D0_modernbert_official",
        "run_role": "PRIMARY_CONTROL",
        "external_rows": 0,
        "epochs": 6,
        "official_to_external_mass_ratio": None,
    },
    {
        "experiment_id": "R06_D2_modernbert_p1p2_2to1",
        "run_role": "PRIMARY_TREATMENT_P1P2",
        "external_rows": 3233,
        "epochs": 4,
        "official_to_external_mass_ratio": 2.0,
    },
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_strings(values: Sequence[str]) -> str:
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return _sha256_file(path)


def _to_cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu")
    if isinstance(value, dict):
        return {key: _to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)
    return value


def _model_state_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state = {key: value.detach().to(device="cpu") for key, value in model.state_dict().items()}
    if any(value.device.type != "cpu" for value in state.values()):
        raise DataContractError("checkpoint state_dict must be on CPU")
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in state.values()):
        raise DataContractError("checkpoint floating state_dict tensors must be float32")
    return state


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _select_device() -> tuple[torch.device, str]:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        try:
            name = str(torch.mps.get_name())
        except Exception:
            name = "Apple Metal Performance Shaders"
        return device, name
    return torch.device("cpu"), f"CPU {platform.machine() or platform.processor() or 'unknown'}"


def _verify_base_model() -> dict[str, Any]:
    if not BASE_MODEL_DIR.is_dir() or not (BASE_MODEL_DIR / "model.safetensors").is_file():
        raise DataContractError("frozen local ModernBERT-base checkpoint is missing")
    manifest = json.loads(BASE_MODEL_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("revision") != BASE_MODEL_REVISION:
        raise DataContractError("ModernBERT-base revision does not match the frozen R04 revision")
    if manifest.get("license") != "apache-2.0":
        raise DataContractError("frozen ModernBERT-base license is not Apache-2.0")
    declared = manifest.get("files", {}).get("model.safetensors", {}).get("sha256")
    if declared != BASE_MODEL_SHA256:
        raise DataContractError("R04 ModernBERT-base manifest SHA-256 does not match the expected digest")
    actual = _sha256_file(BASE_MODEL_DIR / "model.safetensors")
    if actual != BASE_MODEL_SHA256:
        raise DataContractError("local ModernBERT-base safetensors SHA-256 mismatch")
    return {
        "revision": BASE_MODEL_REVISION,
        "model_safetensors_sha256": actual,
        "license": "apache-2.0",
        "repo_id": manifest.get("repo_id"),
    }


def _load_model_and_tokenizer(seed: int) -> tuple[torch.nn.Module, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASE_MODEL_DIR),
        num_labels=len(CANONICAL_LABELS),
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )
    model.config.id2label = {index: label for index, label in enumerate(CANONICAL_LABELS)}
    model.config.label2id = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    model.to(dtype=torch.float32)
    return model, tokenizer


def _external_frame() -> tuple[pd.DataFrame, str]:
    table = require_r06_admitted(P1_P2_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY")
    required = {"id", "text", "model"}
    if not required.issubset(table.column_names):
        raise DataContractError("admitted P1+P2 table lacks id/text/model columns")
    if any(table[name].null_count for name in ("id", "text", "model")):
        raise DataContractError("admitted P1+P2 id/text/model fields must not be null")
    external = table.select(["id", "text", "model"]).to_pandas()
    external["id"] = external["id"].astype(str)
    external["text"] = external["text"].astype(str)
    external["model"] = external["model"].astype(str)
    if len(external) != 3233 or external["id"].duplicated().any():
        raise DataContractError("admitted P1+P2 row count or IDs are invalid")
    if set(external["model"]).difference(CANONICAL_LABELS):
        raise DataContractError("admitted P1+P2 contains non-canonical labels")
    manifest_sha = _sha256_file(P1_P2_MANIFEST_PATH)
    return external, manifest_sha


def _sample_weights(
    labels: Sequence[str], external_flags: Sequence[bool], ratio: float | None
) -> tuple[np.ndarray, dict[str, Any]]:
    label_array = np.asarray(list(labels), dtype=object)
    external = np.asarray(list(external_flags), dtype=bool)
    if label_array.ndim != 1 or len(label_array) == 0 or len(external) != len(label_array):
        raise ValueError("labels and external flags must be non-empty aligned vectors")
    label_index = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    try:
        target = np.asarray([label_index[label] for label in label_array], dtype=np.int64)
    except KeyError as exc:
        raise DataContractError(f"training label is outside the canonical label order: {exc}") from exc
    counts = np.bincount(target, minlength=len(CANONICAL_LABELS))
    if np.any(counts == 0):
        raise DataContractError("an outer training fold lacks one or more canonical classes")
    if ratio is None:
        weights = len(target) / (len(CANONICAL_LABELS) * counts[target].astype(np.float64))
    else:
        weights = compute_r06_class_mass_weights(
            label_array,
            external,
            official_to_external_mass_ratio=float(ratio),
        )
    weights = np.asarray(weights, dtype=np.float64)
    weights /= float(weights.mean(dtype=np.float64))
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise DataContractError("per-sample CE weights must be positive and finite")

    target_mass = len(weights) / float(len(CANONICAL_LABELS))
    per_class: dict[str, Any] = {}
    deviations: list[float] = []
    for index, label in enumerate(CANONICAL_LABELS):
        class_mask = target == index
        official_mask = class_mask & ~external
        external_mask = class_mask & external
        official_mass = float(weights[official_mask].sum(dtype=np.float64))
        external_mass = float(weights[external_mask].sum(dtype=np.float64))
        total_mass = official_mass + external_mass
        deviations.append(abs(total_mass - target_mass))
        per_class[label] = {
            "official_rows": int(official_mask.sum()),
            "external_rows": int(external_mask.sum()),
            "official_effective_mass": official_mass,
            "external_effective_mass": external_mass,
            "total_effective_mass": total_mass,
            "target_class_mass": target_mass,
            "realized_official_to_external_mass_ratio": (
                official_mass / external_mass if external_mass > 0 else None
            ),
        }
    max_deviation = max(deviations)
    if max_deviation >= 1e-12:
        raise DataContractError(f"within-class CE mass differs from target by {max_deviation}")
    return weights, {
        "rule": (
            "equal_class_mass_official_only" if ratio is None
            else "R06_2_3_equal_class_mass_official_external_split"
        ),
        "official_to_external_mass_ratio": ratio,
        "n_training_rows": int(len(weights)),
        "target_mass_per_class": target_mass,
        "sum_of_sample_weights": float(weights.sum(dtype=np.float64)),
        "mean_sample_weight": float(weights.mean(dtype=np.float64)),
        "max_absolute_class_mass_deviation": max_deviation,
        "per_class": per_class,
    }


def _weighted_ce_loss(
    logits: torch.Tensor, targets: torch.Tensor, sample_weights: torch.Tensor
) -> torch.Tensor:
    """Per-sample CE weighted before the microbatch mean."""
    losses = F.cross_entropy(logits.float(), targets.long(), reduction="none")
    weights = sample_weights.to(device=losses.device, dtype=losses.dtype)
    if weights.shape != losses.shape:
        raise ValueError("sample_weights must align with per-sample CE values")
    return (losses * weights).mean()


def _lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    return max(0.0, float(total_steps - step) / float(decay_steps))


def _predict_logits(
    model: torch.nn.Module,
    tokenizer: Any,
    id_text: pd.DataFrame,
    *,
    device: torch.device,
    batch_size: int,
    padding: str | bool = True,
) -> np.ndarray:
    if set(id_text.columns) != {"id", "text"}:
        raise DataContractError("ModernBERT inference accepts only id and text columns")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    texts = id_text["text"].astype(str).tolist()
    result: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                padding=padding,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            batch = {
                key: value.to(device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            logits = model(**batch).logits.float()
            result.append(logits.detach().to(device="cpu").numpy().astype(np.float64))
    return np.concatenate(result, axis=0) if result else np.empty((0, len(CANONICAL_LABELS)))


def _softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(x)
    probs = exp / exp.sum(axis=1, keepdims=True)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-12):
        raise DataContractError("ModernBERT generated invalid probability rows")
    return probs


def _training_data(
    dev: pd.DataFrame,
    external: pd.DataFrame | None,
    fold: int,
    ratio: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    validation = dev.loc[dev["r06_dev_fold"] == fold, ["id", "prompt_id", "text", "model"]].copy()
    official_train = dev.loc[dev["r06_dev_fold"] != fold, ["id", "prompt_id", "text", "model"]].copy()
    if len(official_train) != 720 or len(validation) != 180:
        raise DataContractError(f"fold {fold} Dev-50 official row counts are invalid")
    if official_train["prompt_id"].nunique() != 40 or validation["prompt_id"].nunique() != 10:
        raise DataContractError(f"fold {fold} Dev-50 prompt counts are invalid")
    official_train["is_external"] = False
    pieces = [official_train]
    if ratio is not None:
        if external is None or len(external) != 3233:
            raise DataContractError("D2 requires all admitted P1+P2 rows")
        ext = external[["id", "text", "model"]].copy()
        ext["prompt_id"] = "external"
        ext["is_external"] = True
        pieces.append(ext[["id", "prompt_id", "text", "model", "is_external"]])
    train = pd.concat(pieces, ignore_index=True)
    if train["id"].duplicated().any() or set(train["id"]) & set(validation["id"]):
        raise DataContractError("training and validation IDs overlap")
    labels = train["model"].astype(str).to_numpy(dtype=object)
    flags = train["is_external"].to_numpy(dtype=bool)
    weights, mass_report = _sample_weights(labels, flags, ratio)
    return train.reset_index(drop=True), validation.reset_index(drop=True), weights, flags, mass_report


def _count_steps(n_rows: int, epochs: int) -> tuple[int, int, int]:
    microbatches = int(math.ceil(n_rows / MICROBATCH))
    steps_per_epoch = int(math.ceil(microbatches / GRAD_ACCUM))
    return microbatches, steps_per_epoch, steps_per_epoch * epochs


def _save_resume_state(
    fold_dir: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    payload = {
        "state_dict": _model_state_cpu(model),
        "optimizer_state_dict": _to_cpu_tree(optimizer.state_dict()),
        "resume_state": state,
        **provenance,
    }
    checkpoint = fold_dir / "checkpoint.pt"
    digest = _atomic_torch_save(payload, checkpoint)
    _write_json(
        fold_dir / "resume_state_manifest.json",
        {"checkpoint_sha256": digest, "checkpoint_kind": "resumable_epoch", **provenance},
    )


def _checkpoint_provenance(
    experiment: dict[str, Any],
    fold: int,
    *,
    split_sha: str,
    projection_sha: str,
    external_manifest_sha: str,
    protocol_sha: str,
    base_info: dict[str, Any],
    device: torch.device,
    device_name: str,
    train_ids_sha: str,
    validation_ids_sha: str,
) -> dict[str, Any]:
    return {
        "format_version": "r06_modernbert_checkpoint_v1",
        "experiment_id": experiment["experiment_id"],
        "fold": int(fold),
        "label_order": list(CANONICAL_LABELS),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "dev50_projection_sha256": projection_sha,
        "p1_p2_manifest_sha256": external_manifest_sha,
        "protocol_sha256": protocol_sha,
        "base_model_revision": base_info["revision"],
        "base_model_safetensors_sha256": base_info["model_safetensors_sha256"],
        "device": device.type,
        "device_name": device_name,
        "checkpoint_dtype": "float32",
        "train_ids_sha256": train_ids_sha,
        "validation_ids_sha256": validation_ids_sha,
        "max_length": MAX_LENGTH,
        "microbatch": MICROBATCH,
        "grad_accum": GRAD_ACCUM,
        "epochs": int(experiment["epochs"]),
    }


def _verify_resume_hardware(
    item: dict[str, Any], *, device: torch.device, device_name: str
) -> None:
    expected = {
        "device": device.type,
        "device_name": device_name,
        "checkpoint_dtype": "float32",
    }
    mismatches = {key: (item.get(key), value) for key, value in expected.items() if item.get(key) != value}
    if mismatches:
        raise DataContractError(f"resume hardware/dtype mismatch: {mismatches}")


def _load_final_fold(
    fold_dir: Path,
    *,
    experiment: dict[str, Any],
    provenance: dict[str, Any],
    device: torch.device,
    device_name: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    manifest_path = fold_dir / "artifact_manifest.json"
    report_path = fold_dir / "fold_report.json"
    checkpoint_path = fold_dir / "checkpoint.pt"
    predictions_path = fold_dir / "predictions.npz"
    if not all(path.is_file() for path in (manifest_path, report_path, checkpoint_path, predictions_path)):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != "r06_modernbert_artifact_v1":
        raise DataContractError("ModernBERT artifact manifest version mismatch")
    for key, value in provenance.items():
        if manifest.get(key) != value:
            raise DataContractError(f"ModernBERT artifact provenance mismatch for {key}")
    _verify_resume_hardware(manifest, device=device, device_name=device_name)
    files = manifest.get("files", {})
    for path in (checkpoint_path, predictions_path, report_path):
        metadata = files.get(path.name)
        if not isinstance(metadata, dict):
            raise DataContractError(f"artifact manifest omits {path.name}")
        if path.stat().st_size != int(metadata.get("size_bytes", -1)) or _sha256_file(path) != metadata.get("sha256"):
            raise DataContractError(f"ModernBERT artifact digest mismatch: {path.name}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key, value in provenance.items():
        if checkpoint.get(key) != value:
            raise DataContractError(f"checkpoint provenance mismatch for {key}")
    _verify_resume_hardware(checkpoint, device=device, device_name=device_name)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key, value in provenance.items():
        if report.get(key) != value:
            raise DataContractError(f"fold report provenance mismatch for {key}")
    _verify_resume_hardware(report, device=device, device_name=device_name)
    with np.load(predictions_path, allow_pickle=False) as stored:
        ids = stored["ids"].astype(str)
        logits = np.asarray(stored["logits"], dtype=np.float64)
        probabilities = np.asarray(stored["probabilities"], dtype=np.float64)
    if logits.shape != (180, len(CANONICAL_LABELS)) or probabilities.shape != logits.shape or len(ids) != 180:
        raise DataContractError("saved ModernBERT predictions have invalid shapes")
    return logits, probabilities, {"ids": ids.tolist(), "report": report, "checkpoint": checkpoint}


def _train_fold(
    experiment: dict[str, Any],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    sample_weights: np.ndarray,
    mass_report: dict[str, Any],
    *,
    fold: int,
    fold_dir: Path,
    provenance: dict[str, Any],
    device: torch.device,
    device_name: str,
    resume: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from transformers import AutoTokenizer

    fold_started = time.perf_counter()
    seed = GLOBAL_SEED + int(fold)
    model, tokenizer = _load_model_and_tokenizer(seed)
    model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    microbatches_per_epoch, optimizer_steps_per_epoch, total_optimizer_steps = _count_steps(
        len(train), int(experiment["epochs"])
    )
    warmup_steps = int(math.ceil(total_optimizer_steps * WARMUP_RATIO))
    completed_epochs = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = fold_dir / "checkpoint.pt"

    if resume and checkpoint_path.is_file():
        resume_manifest_path = fold_dir / "resume_state_manifest.json"
        if resume_manifest_path.is_file():
            resume_manifest = json.loads(resume_manifest_path.read_text(encoding="utf-8"))
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            expected_digest = resume_manifest.get("checkpoint_sha256")
            if expected_digest != _sha256_file(checkpoint_path):
                raise DataContractError("resumable checkpoint SHA-256 mismatch")
            for key, value in provenance.items():
                if checkpoint.get(key) != value or resume_manifest.get(key) != value:
                    raise DataContractError(f"resume provenance mismatch for {key}")
            _verify_resume_hardware(checkpoint, device=device, device_name=device_name)
            checkpoint_kind = resume_manifest.get("checkpoint_kind")
            if checkpoint_kind == "resumable_epoch":
                if "resume_state" not in checkpoint or "optimizer_state_dict" not in checkpoint:
                    raise DataContractError("epoch checkpoint lacks optimizer resume state")
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                resume_state = checkpoint["resume_state"]
                completed_epochs = int(resume_state["completed_epochs"])
                global_step = int(resume_state["global_step"])
                history = list(resume_state["history"])
                if not 0 <= completed_epochs <= int(experiment["epochs"]):
                    raise DataContractError("resume epoch is outside the requested schedule")
            elif checkpoint_kind == "final":
                # A crash after final checkpoint promotion but before the manifest
                # was committed is safe to recover by restarting this fold.
                print(
                    f"{experiment['experiment_id']} fold {fold}: final checkpoint has no complete artifact manifest; restarting fold",
                    flush=True,
                )
            else:
                raise DataContractError("resume sidecar has an unknown checkpoint kind")
            del checkpoint
            if completed_epochs:
                print(
                    f"{experiment['experiment_id']} fold {fold}: resumed after epoch {completed_epochs}",
                    flush=True,
                )

    target = np.asarray([CANONICAL_LABELS.index(value) for value in train["model"].astype(str)], dtype=np.int64)
    weight_tensor = torch.as_tensor(sample_weights, dtype=torch.float32, device="cpu")
    train_text = train["text"].astype(str).tolist()
    peak_mps_bytes = 0

    for epoch in range(completed_epochs, int(experiment["epochs"])):
        epoch_seed = seed + epoch
        _seed_everything(epoch_seed)
        if device.type == "mps":
            torch.mps.manual_seed(epoch_seed)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(epoch_seed)
        permutation = torch.randperm(len(train), generator=generator).tolist()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []
        optimizer_steps_this_epoch = 0
        n_microbatches = int(math.ceil(len(permutation) / MICROBATCH))
        for batch_index, start in enumerate(range(0, len(permutation), MICROBATCH)):
            indices = permutation[start : start + MICROBATCH]
            batch_text = [train_text[index] for index in indices]
            encoded = tokenizer(
                batch_text,
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            batch = {
                key: value.to(device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            y = torch.as_tensor(target[indices], dtype=torch.long, device=device)
            batch_weights = weight_tensor[indices].to(device=device, dtype=torch.float32)
            logits = model(**batch).logits.float()
            per_sample_loss = F.cross_entropy(logits, y, reduction="none")
            weighted_loss_sum = (per_sample_loss * batch_weights).sum()
            loss = weighted_loss_sum / float(len(indices))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{experiment['experiment_id']} fold {fold} produced non-finite CE")
            accum_window_start = (batch_index // GRAD_ACCUM) * GRAD_ACCUM
            accum_window_row_start = accum_window_start * MICROBATCH
            accum_window_row_end = min(len(permutation), (accum_window_start + GRAD_ACCUM) * MICROBATCH)
            accum_window_rows = accum_window_row_end - accum_window_row_start
            (weighted_loss_sum / float(accum_window_rows)).backward()
            epoch_losses.append(float(loss.detach().cpu()))
            final_microbatch = batch_index + 1 == n_microbatches
            do_step = (batch_index + 1) % GRAD_ACCUM == 0 or final_microbatch
            if do_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                lr = LEARNING_RATE * _lr_scale(global_step, total_optimizer_steps, warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                optimizer_steps_this_epoch += 1
                if device.type == "mps":
                    try:
                        peak_mps_bytes = max(peak_mps_bytes, int(torch.mps.driver_allocated_memory()))
                    except Exception:
                        pass
        if optimizer_steps_this_epoch != optimizer_steps_per_epoch:
            raise DataContractError("optimizer-step count differs from the fixed fold schedule")
        history.append(
            {
                "epoch": epoch + 1,
                "mean_weighted_ce_loss": float(np.mean(epoch_losses)),
                "optimizer_steps": optimizer_steps_this_epoch,
                "global_optimizer_step": global_step,
                "last_learning_rate": float(optimizer.param_groups[0]["lr"]),
                "shuffle_seed": epoch_seed,
            }
        )
        resume_state = {
            "completed_epochs": epoch + 1,
            "global_step": global_step,
            "history": history,
        }
        _save_resume_state(
            fold_dir,
            model=model,
            optimizer=optimizer,
            state=resume_state,
            provenance=provenance,
        )
        print(
            f"{experiment['experiment_id']} fold {fold}: epoch {epoch + 1}/{experiment['epochs']} "
            f"weighted_CE={history[-1]['mean_weighted_ce_loss']:.5f} "
            f"steps={global_step}/{total_optimizer_steps}",
            flush=True,
        )

    if global_step != total_optimizer_steps:
        raise DataContractError("final optimizer-step count differs from the planned schedule")
    validation_input = validation[["id", "text"]].copy()
    logits = _predict_logits(
        model,
        tokenizer,
        validation_input,
        device=device,
        batch_size=4,
        padding="max_length",
    )
    probabilities = _softmax64(logits)
    wall_seconds = float(time.perf_counter() - fold_started)
    prediction_ids = validation["id"].astype(str).tolist()
    npz_path = fold_dir / "predictions.npz"
    np.savez_compressed(
        npz_path,
        ids=np.asarray(prediction_ids, dtype=str),
        logits=logits.astype(np.float32),
        probabilities=probabilities.astype(np.float64),
    )
    checkpoint_payload = {
        "state_dict": _model_state_cpu(model),
        "label_order": list(CANONICAL_LABELS),
        **provenance,
        "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
    }
    checkpoint_sha = _atomic_torch_save(checkpoint_payload, checkpoint_path)
    _write_json(
        fold_dir / "resume_state_manifest.json",
        {"checkpoint_sha256": checkpoint_sha, "checkpoint_kind": "final", **provenance},
    )

    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != "darwin":
        peak_rss *= 1024
    report = {
        **provenance,
        "run_role": experiment["run_role"],
        "fit_scope": "outer_train_only",
        "feature_input_columns": ["text"],
        "inference_input_columns": ["id", "text"],
        "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
        "official_train_rows": int((~train["is_external"].to_numpy(dtype=bool)).sum()),
        "external_train_rows": int(train["is_external"].sum()),
        "total_train_rows": int(len(train)),
        "official_train_prompts": 40,
        "validation_rows": int(len(validation)),
        "validation_prompts": int(validation["prompt_id"].nunique()),
        "validation_class_support": {
            label: int((validation["model"] == label).sum()) for label in CANONICAL_LABELS
        },
        "training_class_mass": mass_report,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "max_grad_norm": MAX_GRAD_NORM,
            "microbatch": MICROBATCH,
            "grad_accum": GRAD_ACCUM,
            "effective_batch_size": MICROBATCH * GRAD_ACCUM,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "total_optimizer_steps": total_optimizer_steps,
            "step_difference_vs_d0_per_fold": (
                total_optimizer_steps - _count_steps(720, 6)[2]
                if experiment["experiment_id"] == "R06_D2_modernbert_p1p2_2to1"
                else 0
            ),
            "optimizer_step_schedule": "linear_warmup_then_linear_decay",
        },
        "epochs_completed": int(experiment["epochs"]),
        "learning_curve": history,
        "wall_seconds": wall_seconds,
        "peak_mps_memory_bytes": peak_mps_bytes if device.type == "mps" else None,
        "peak_rss_bytes": peak_rss,
        "checkpoint_sha256": checkpoint_sha,
        "predictions_sha256": _sha256_file(npz_path),
    }
    _write_json(fold_dir / "fold_report.json", report)
    manifest_files = {}
    for name in ("checkpoint.pt", "predictions.npz", "fold_report.json"):
        path = fold_dir / name
        manifest_files[name] = {"sha256": _sha256_file(path), "size_bytes": int(path.stat().st_size)}
    manifest = {
        "format_version": "r06_modernbert_artifact_v1",
        **provenance,
        "run_role": experiment["run_role"],
        "files": manifest_files,
    }
    _write_json(fold_dir / "artifact_manifest.json", manifest)
    print(
        f"{experiment['experiment_id']}: fold {fold}/4 complete on {device_name}; "
        f"train={len(train)} rows, steps={total_optimizer_steps}, wall={wall_seconds:.1f}s",
        flush=True,
    )
    del optimizer, model
    if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    return logits, probabilities, {"ids": prediction_ids, "report": report, "checkpoint": checkpoint_payload}


def _write_oof(run_dir: Path, oof: pd.DataFrame, split_sha: str) -> str:
    table = pa.Table.from_pandas(oof, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"training_scope": TRAINING_SCOPE.encode("ascii"),
            b"competition_submission_scope_status": SUBMISSION_STATUS.encode("ascii"),
            b"r06_split_sha256": split_sha.encode("ascii"),
        }
    )
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, run_dir / "oof.parquet", compression="zstd", version="2.6")
    return _sha256_file(run_dir / "oof.parquet")


def _metrics_for_arm(
    dev: pd.DataFrame,
    oof: pd.DataFrame,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    truth = dev[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
    prediction = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    probability_frame = pd.DataFrame(probabilities, columns=list(CANONICAL_LABELS))
    probability_frame.insert(0, "id", oof["id"].astype(str).to_numpy())
    core = evaluate_predictions(truth, prediction, probability_frame)
    labels = truth["model"].astype(str).to_numpy()
    one_hot = np.zeros_like(probabilities, dtype=np.float64)
    positions = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    for row_index, label in enumerate(labels):
        one_hot[row_index, positions[label]] = 1.0
    brier = float(np.mean(np.sum(np.square(probabilities - one_hot), axis=1)))
    confidence = probabilities.max(axis=1)
    correct = (np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)] == labels)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for index in range(15):
        lower, upper = float(edges[index]), float(edges[index + 1])
        selected = (confidence >= lower) & (
            (confidence < upper) if index < 14 else (confidence <= upper)
        )
        count = int(selected.sum())
        if count:
            accuracy = float(correct[selected].mean())
            mean_confidence = float(confidence[selected].mean())
            ece += count / len(confidence) * abs(accuracy - mean_confidence)
        else:
            accuracy = mean_confidence = None
        bins.append({"bin": index, "count": count, "accuracy": accuracy, "mean_confidence": mean_confidence})
    fold_ba: dict[str, float] = {}
    for fold in range(5):
        mask = oof["fold"].to_numpy(dtype=np.int64) == fold
        fold_truth = truth.loc[mask].reset_index(drop=True)
        fold_pred = prediction.loc[mask].reset_index(drop=True)
        fold_probs = probability_frame.loc[mask].reset_index(drop=True)
        fold_ba[str(fold)] = float(evaluate_predictions(fold_truth, fold_pred, fold_probs)["balanced_accuracy_18"])
    recalls = core["per_class_recall"]
    per_class = {
        label: {
            "recall": recalls[label],
            "correct_rows": int(round(float(recalls[label] or 0.0) * int((labels == label).sum()))),
            "denominator_rows": int((labels == label).sum()),
        }
        for label in CANONICAL_LABELS
    }
    return {
        "n_rows": int(len(oof)),
        "pooled_metrics": {
            "balanced_accuracy_18": core["balanced_accuracy_18"],
            "macro_f1": core["macro_f1"],
            "multi_class_log_loss": core["multi_class_log_loss"],
            "multi_class_brier_score": brier,
            "ece_15_top_label": float(ece),
        },
        "per_class": per_class,
        "per_fold_balanced_accuracy": fold_ba,
        "per_fold_balanced_accuracy_mean": float(np.mean(list(fold_ba.values()))),
        "per_fold_balanced_accuracy_std_population": float(np.std(list(fold_ba.values()), ddof=0)),
        "confusion_matrix_18": core["confusion_matrix_18"],
        "ece_15_bins": bins,
        "label_order": list(CANONICAL_LABELS),
    }


def _family_confusion(oof: pd.DataFrame) -> dict[str, Any]:
    families = sorted(set(LABEL_TO_FAMILY.values()))
    index = {family: position for position, family in enumerate(families)}
    matrix = np.zeros((len(families), len(families)), dtype=np.int64)
    for truth, predicted in zip(oof["model"].astype(str), oof["pred_model"].astype(str), strict=True):
        matrix[index[LABEL_TO_FAMILY[truth]], index[LABEL_TO_FAMILY[predicted]]] += 1
    return {"family_order": families, "confusion_matrix": matrix.tolist()}


def _build_oof(
    dev: pd.DataFrame,
    probabilities: np.ndarray,
    folds: np.ndarray,
) -> pd.DataFrame:
    output = dev[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
    output["fold"] = np.asarray(folds, dtype=np.int64)
    output["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    for index, label in enumerate(CANONICAL_LABELS):
        output[f"prob_{index:02d}"] = probabilities[:, index].astype(np.float64)
    return output


def _verify_all_fold_cold_start(
    dev: pd.DataFrame,
    arm_outputs: dict[str, dict[str, Any]],
    *,
    device: torch.device,
    device_name: str,
    split_sha: str,
) -> dict[str, Any]:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    fold_results: dict[str, Any] = {}
    max_batch_difference = 0.0
    max_vs_oof_difference = 0.0
    all_batch_labels_exact = True
    all_vs_oof_pass = True
    max_label_mismatch_rate = 0.0
    for experiment in EXPERIMENTS:
        experiment_id = experiment["experiment_id"]
        run_dir = RUN_ROOT / experiment_id
        arm = arm_outputs[experiment_id]
        for fold in range(5):
            fold_dir = run_dir / f"fold_{fold}"
            manifest = json.loads((fold_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
            _verify_resume_hardware(manifest, device=device, device_name=device_name)
            checkpoint = torch.load(fold_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
            _verify_resume_hardware(checkpoint, device=device, device_name=device_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(BASE_MODEL_DIR),
                num_labels=len(CANONICAL_LABELS),
                local_files_only=True,
                ignore_mismatched_sizes=True,
            )
            model.config.id2label = {index: label for index, label in enumerate(CANONICAL_LABELS)}
            model.config.label2id = {label: index for index, label in enumerate(CANONICAL_LABELS)}
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to(device=device, dtype=torch.float32)
            tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
            model.eval()
            validation = dev.loc[dev["r06_dev_fold"] == fold, ["id", "text"]].copy().reset_index(drop=True)
            one_logits = _predict_logits(
                model, tokenizer, validation, device=device, batch_size=1, padding="max_length"
            )
            four_logits = _predict_logits(
                model, tokenizer, validation, device=device, batch_size=4, padding="max_length"
            )
            one_probs = _softmax64(one_logits)
            four_probs = _softmax64(four_logits)
            batch_difference = float(np.max(np.abs(one_probs - four_probs)))
            mismatch_rate = float(np.mean(one_probs.argmax(axis=1) != four_probs.argmax(axis=1)))
            indices = dev.index[dev["r06_dev_fold"] == fold].to_numpy(dtype=np.int64)
            expected = arm["probabilities"][indices]
            vs_oof_difference = float(np.max(np.abs(four_probs - expected)))
            all_batch_labels_exact = all_batch_labels_exact and mismatch_rate == 0.0
            all_vs_oof_pass = all_vs_oof_pass and vs_oof_difference < 1e-4
            max_batch_difference = max(max_batch_difference, batch_difference)
            max_label_mismatch_rate = max(max_label_mismatch_rate, mismatch_rate)
            max_vs_oof_difference = max(max_vs_oof_difference, vs_oof_difference)
            fold_results[f"{experiment_id}/fold_{fold}"] = {
                "n_validation_rows": int(len(validation)),
                "1v4_max_probability_difference": batch_difference,
                "1v4_prediction_mismatch_rate": mismatch_rate,
                "reloaded_vs_oof_max_probability_difference": vs_oof_difference,
                "passed": mismatch_rate == 0.0 and vs_oof_difference < 1e-4,
            }
            print(
                f"cold-start {experiment_id} fold {fold}: label_mismatch={mismatch_rate:.3g}, "
                f"max_probability_delta={batch_difference:.3g}, "
                f"vs_oof={vs_oof_difference:.3g}",
                flush=True,
            )
            del model, tokenizer, checkpoint
            if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "device": device.type,
        "device_name": device_name,
        "input_columns": ["id", "text"],
        "folds_checked": 10,
        "1v4_comparison": "exact top-label agreement; floating-point probability delta reported separately",
        "all_1v4_exact_zero": bool(all_batch_labels_exact),
        "max_1v4_prediction_mismatch_rate": max_label_mismatch_rate,
        "max_1v4_probability_difference": max_batch_difference,
        "all_reloaded_vs_oof_below_1e-4": bool(all_vs_oof_pass),
        "max_reloaded_vs_oof_probability_difference": max_vs_oof_difference,
        "fold_results": fold_results,
        "passed": bool(all_batch_labels_exact and all_vs_oof_pass),
    }


def _save_global_outputs(
    dev: pd.DataFrame,
    arms: dict[str, dict[str, Any]],
    *,
    split_sha: str,
    projection_sha: str,
    external_manifest_sha: str,
    protocol_sha: str,
    base_info: dict[str, Any],
    device: torch.device,
    device_name: str,
    cpu_threads: int | None,
) -> dict[str, Any]:
    oofs: dict[str, pd.DataFrame] = {}
    summaries: dict[str, Any] = {}
    family: dict[str, Any] = {}
    for experiment in EXPERIMENTS:
        experiment_id = experiment["experiment_id"]
        arm = arms[experiment_id]
        oof = _build_oof(dev, arm["probabilities"], dev["r06_dev_fold"].to_numpy(dtype=np.int64))
        run_dir = RUN_ROOT / experiment_id
        run_dir.mkdir(parents=True, exist_ok=True)
        oof_sha = _write_oof(run_dir, oof, split_sha)
        metrics = _metrics_for_arm(dev, oof, arm["probabilities"])
        summaries[experiment_id] = {
            "experiment_id": experiment_id,
            "run_role": experiment["run_role"],
            "epochs": int(experiment["epochs"]),
            "external_rows": int(experiment["external_rows"]),
            "training_rows_per_fold": 720 + int(experiment["external_rows"]),
            "optimizer_steps_per_fold": int(_count_steps(720 + int(experiment["external_rows"]), int(experiment["epochs"]))[2]),
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "r06_split_sha256": split_sha,
            "dev50_projection_sha256": projection_sha,
            "protocol_sha256": protocol_sha,
            "base_model_revision": base_info["revision"],
            "base_model_safetensors_sha256": base_info["model_safetensors_sha256"],
            "device": device.type,
            "device_name": device_name,
            "checkpoint_dtype": "float32",
            "oof_sha256": oof_sha,
            "total_wall_seconds": float(sum(float(v["report"]["wall_seconds"]) for v in arm["folds"].values())),
            "fold_reports": {key: value["report"] for key, value in arm["folds"].items()},
            **metrics,
        }
        oofs[experiment_id] = oof
        family[experiment_id] = _family_confusion(oof)

    control_id = "R06_D0_modernbert_official"
    treatment_id = "R06_D2_modernbert_p1p2_2to1"
    control_pred = oofs[control_id][["id", "pred_model"]].rename(columns={"pred_model": "model"})
    treatment_pred = oofs[treatment_id][["id", "pred_model"]].rename(columns={"pred_model": "model"})
    bootstrap = {
        "control": control_id,
        "treatment": treatment_id,
        "delta_definition": "treatment_minus_control",
        "primary_metric": "balanced_accuracy_18",
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        **paired_prompt_cluster_bootstrap(
            dev[["id", "prompt_id", "model"]].copy(),
            control_pred,
            treatment_pred,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=GLOBAL_SEED,
        ),
    }
    comparison_rows = []
    for experiment_id, summary in summaries.items():
        pooled = summary["pooled_metrics"]
        comparison_rows.append(
            {
                "experiment_id": experiment_id,
                "run_role": summary["run_role"],
                "balanced_accuracy_18": pooled["balanced_accuracy_18"],
                "macro_f1": pooled["macro_f1"],
                "multi_class_log_loss": pooled["multi_class_log_loss"],
                "multi_class_brier_score": pooled["multi_class_brier_score"],
                "ece_15_top_label": pooled["ece_15_top_label"],
                "fold_ba_mean": summary["per_fold_balanced_accuracy_mean"],
                "fold_ba_std_population": summary["per_fold_balanced_accuracy_std_population"],
                "total_wall_seconds": summary["total_wall_seconds"],
                "optimizer_steps_per_fold": summary["optimizer_steps_per_fold"],
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        ARTIFACTS_ROOT / "modernbert_r06_comparison.csv", index=False, lineterminator="\n"
    )
    recall_rows = []
    for experiment_id, summary in summaries.items():
        for label in CANONICAL_LABELS:
            row = summary["per_class"][label]
            recall_rows.append(
                {
                    "experiment_id": experiment_id,
                    "model": label,
                    "recall": row["recall"],
                    "correct_rows": row["correct_rows"],
                    "denominator_rows": row["denominator_rows"],
                }
            )
    pd.DataFrame(recall_rows).to_csv(
        ARTIFACTS_ROOT / "modernbert_r06_per_class_recall.csv", index=False, lineterminator="\n"
    )
    _write_json(ARTIFACTS_ROOT / "modernbert_r06_bootstrap_pairs.json", bootstrap)
    _write_json(
        ARTIFACTS_ROOT / "modernbert_r06_family_confusion.json",
        {
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_STATUS,
            "experiments": family,
        },
    )

    cold_start = _verify_all_fold_cold_start(
        dev, arms, device=device, device_name=device_name, split_sha=split_sha
    )
    _write_json(ARTIFACTS_ROOT / "modernbert_r06_cold_start.json", cold_start)
    summary = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": split_sha,
        "dev50_projection_sha256": projection_sha,
        "p1_p2_manifest_sha256": external_manifest_sha,
        "protocol_sha256": protocol_sha,
        "base_model": base_info,
        "device": device.type,
        "device_name": device_name,
        "device_fallback_reason": (
            "torch.backends.mps.is_available() was false at run start"
            if device.type == "cpu"
            else None
        ),
        "cpu_threads": cpu_threads,
        "checkpoint_dtype": "float32",
        "n_dev_prompts": 50,
        "n_dev_rows": 900,
        "official_validation_rows_per_fold": 180,
        "official_train_rows_per_fold": 720,
        "microbatch": MICROBATCH,
        "grad_accum": GRAD_ACCUM,
        "effective_batch_size": MICROBATCH * GRAD_ACCUM,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "max_grad_norm": MAX_GRAD_NORM,
        "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
        "optimizer_step_difference_d2_minus_d0_per_fold": (
            _count_steps(3953, 4)[2] - _count_steps(720, 6)[2]
        ),
        "experiments": summaries,
        "bootstrap": bootstrap,
        "cold_start": cold_start,
    }
    _write_json(ARTIFACTS_ROOT / "modernbert_r06_summary.json", summary)
    return summary


def run_all(*, resume: bool = False) -> dict[str, Any]:
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    base_info = _verify_base_model()
    dev, split_manifest = authenticate_r06_projection()
    if dev["text"].isna().any() or dev["model"].isna().any() or (dev["text"].astype(str).str.len() == 0).any():
        raise DataContractError("authenticated Dev-50 text/model fields contain null or empty values")
    split_sha = str(split_manifest["r06_split_sha256"])
    projection_sha = str(split_manifest["dev50_projection_sha256"])
    external, external_manifest_sha = _external_frame()
    if set(external["id"]) & set(dev["id"]):
        raise DataContractError("admitted external IDs overlap Dev-50 official IDs")
    device, device_name = _select_device()
    cpu_threads = None
    if device.type == "cpu":
        cpu_threads = min(4, max(1, int(torch.get_num_threads())))
        torch.set_num_threads(cpu_threads)
    protocol = {
        "base_model_revision": BASE_MODEL_REVISION,
        "base_model_safetensors_sha256": BASE_MODEL_SHA256,
        "split_sha256": split_sha,
        "p1_p2_manifest_sha256": external_manifest_sha,
        "experiments": list(EXPERIMENTS),
        "max_length": MAX_LENGTH,
        "microbatch": MICROBATCH,
        "grad_accum": GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "max_grad_norm": MAX_GRAD_NORM,
        "global_seed": GLOBAL_SEED,
        "device": device.type,
        "device_name": device_name,
        "checkpoint_dtype": "float32",
        "cpu_threads": cpu_threads,
        "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
        "loss": "per_sample_cross_entropy_times_fixed_r06_sample_mass_weights_then_microbatch_mean",
        "shuffle": "natural_random_permutation_each_epoch",
    }
    protocol_sha = _canonical_json_sha256(protocol)
    print(
        f"R06 ModernBERT device={device.type} name={device_name}; "
        f"base={base_info['model_safetensors_sha256']}; split={split_sha}",
        flush=True,
    )
    arms: dict[str, dict[str, Any]] = {}
    for experiment in EXPERIMENTS:
        experiment_id = experiment["experiment_id"]
        run_dir = RUN_ROOT / experiment_id
        run_dir.mkdir(parents=True, exist_ok=True)
        probabilities = np.zeros((len(dev), len(CANONICAL_LABELS)), dtype=np.float64)
        logits_all = np.zeros((len(dev), len(CANONICAL_LABELS)), dtype=np.float64)
        fold_outputs: dict[str, Any] = {}
        for fold in range(5):
            train, validation, weights, _flags, mass_report = _training_data(
                dev, external if experiment["external_rows"] else None, fold,
                experiment["official_to_external_mass_ratio"],
            )
            train_ids = train["id"].astype(str).tolist()
            validation_ids = validation["id"].astype(str).tolist()
            provenance = _checkpoint_provenance(
                experiment,
                fold,
                split_sha=split_sha,
                projection_sha=projection_sha,
                external_manifest_sha=external_manifest_sha,
                protocol_sha=protocol_sha,
                base_info=base_info,
                device=device,
                device_name=device_name,
                train_ids_sha=_sha256_strings(train_ids),
                validation_ids_sha=_sha256_strings(validation_ids),
            )
            fold_dir = run_dir / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            cached = _load_final_fold(
                fold_dir,
                experiment=experiment,
                provenance=provenance,
                device=device,
                device_name=device_name,
            ) if resume else None
            if cached is not None:
                logits, probabilities_fold, cached_info = cached
                if cached_info["ids"] != validation_ids:
                    raise DataContractError("resumed prediction IDs do not match the Dev-50 validation fold")
                report = cached_info["report"]
                print(f"{experiment_id}: fold {fold}/4 already complete; verified manifest", flush=True)
            else:
                logits, probabilities_fold, cached_info = _train_fold(
                    experiment,
                    train,
                    validation,
                    weights,
                    mass_report,
                    fold=fold,
                    fold_dir=fold_dir,
                    provenance=provenance,
                    device=device,
                    device_name=device_name,
                    resume=resume,
                )
                report = cached_info["report"]
                if cached_info["ids"] != validation_ids:
                    raise DataContractError("trained predictions do not match the Dev-50 validation IDs")
            fold_indices = dev.index[dev["r06_dev_fold"] == fold].to_numpy(dtype=np.int64)
            probabilities[fold_indices] = probabilities_fold
            logits_all[fold_indices] = logits
            fold_outputs[str(fold)] = {
                "report": report,
                "ids": validation_ids,
            }
            del train, validation, weights
        if not np.isfinite(probabilities).all() or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-12
        ):
            raise DataContractError(f"{experiment_id} OOF probabilities are incomplete or invalid")
        arms[experiment_id] = {"probabilities": probabilities, "logits": logits_all, "folds": fold_outputs}
        run_probs = probabilities
        _ = run_probs
    summary = _save_global_outputs(
        dev,
        arms,
        split_sha=split_sha,
        projection_sha=projection_sha,
        external_manifest_sha=external_manifest_sha,
        protocol_sha=protocol_sha,
        base_info=base_info,
        device=device,
        device_name=device_name,
        cpu_threads=cpu_threads,
    )
    if not summary["cold_start"]["passed"]:
        raise DataContractError("ModernBERT cold-start parity contract failed")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="verify and resume epoch checkpoints or reuse complete folds",
    )
    arguments = parser.parse_args()
    print(json.dumps(run_all(resume=arguments.resume), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
