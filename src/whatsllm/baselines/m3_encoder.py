"""Fold-local ModernBERT-base classifier trainer for the R04 M3 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import log_loss

from ..schema import CANONICAL_LABELS
from .common import (
    RUNS_ROOT,
    build_and_validate_oof,
    fold_id_digests,
    load_authenticated_dev_with_folds,
    protocol_config,
)

MODEL_NAME = "M3_modernbert_base"
BASE_DIR = RUNS_ROOT / "base_models/modernbert-base"
MANIFEST_PATH = BASE_DIR / "download_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_base_model_manifest(base_dir: str | Path = BASE_DIR) -> dict[str, Any]:
    base_path = Path(base_dir).expanduser().resolve()
    if base_path != BASE_DIR.resolve():
        raise ValueError("only the verified local ModernBERT-base directory is allowed")
    manifest_path = base_path / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("license") != "apache-2.0" or manifest.get("non_competition_general_base") is not True:
        raise ValueError("base model manifest does not identify the pinned general Apache-2.0 model")
    if manifest.get("repo_id") != "answerdotai/ModernBERT-base" or manifest.get("revision") != "8949b909ec900327062f0ebf497f51aef5e6f0c8":
        raise ValueError("base model repository or revision differs from the R04 protocol")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("base model manifest has no file checksums")
    for filename in ("model.safetensors", "config.json"):
        record = files.get(filename)
        path = base_path / filename
        if not isinstance(record, dict) or not path.is_file():
            raise ValueError(f"pinned base model file is missing: {filename}")
        if path.stat().st_size != int(record["size_bytes"]) or _sha256(path) != record["sha256"]:
            raise ValueError(f"pinned base model checksum mismatch: {filename}")
    return manifest


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_tokenizer():
    from transformers import AutoTokenizer

    verify_base_model_manifest()
    return AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)


def _new_model(seed: int, device: torch.device):
    from transformers import AutoModelForSequenceClassification

    verify_base_model_manifest()
    set_deterministic_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASE_DIR),
        num_labels=len(CANONICAL_LABELS),
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )
    model.to(device=device, dtype=torch.float32)
    return model


def _encode(tokenizer: Any, texts: Sequence[str], *, max_length: int) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return {key: value.contiguous() for key, value in encoded.items()}


def _class_weights(labels: Sequence[str], device: torch.device) -> torch.Tensor:
    indices = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=int)
    counts = np.bincount(indices, minlength=18).astype(np.float64)
    weights = np.zeros(18, dtype=np.float32)
    present = counts > 0
    weights[present] = len(indices) / (18.0 * counts[present])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _cosine_scheduler(optimizer: Any, total_steps: int, warmup_ratio: float):
    warmup = int(math.ceil(total_steps * warmup_ratio))
    def scale(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        remaining = max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / remaining))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _mps_peak_bytes() -> int | None:
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            return int(torch.mps.driver_allocated_memory())
        except Exception:
            return int(torch.mps.current_allocated_memory())
    return None


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _batch_indices(n_rows: int, batch_size: int, *, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng(seed + epoch).permutation(n_rows)


def _train_steps(
    model: Any,
    tokenizer: Any,
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    seed: int,
    max_batches_per_epoch: int | None = None,
) -> list[dict[str, float]]:
    encoded = _encode(tokenizer, train_texts, max_length=max_length)
    y = torch.tensor([CANONICAL_LABELS.index(str(label)) for label in train_labels], dtype=torch.long)
    class_weights = _class_weights(train_labels, device)
    batch_count = math.ceil(len(train_texts) / batch_size)
    if max_batches_per_epoch is not None:
        batch_count = min(batch_count, max_batches_per_epoch)
    optimizer_steps_per_epoch = max(1, math.ceil(batch_count / grad_accum_steps))
    total_steps = optimizer_steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = _cosine_scheduler(optimizer, total_steps, warmup_ratio)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    history: list[dict[str, float]] = []
    global_step = 0
    model.train()
    for epoch in range(epochs):
        order = _batch_indices(len(train_texts), batch_size, seed=seed, epoch=epoch)
        batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        if max_batches_per_epoch is not None:
            batches = batches[:max_batches_per_epoch]
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for batch_index, rows in enumerate(batches):
            input_batch = {key: value[rows].to(device) for key, value in encoded.items()}
            label_batch = y[rows].to(device)
            logits = model(**input_batch).logits
            loss = loss_fn(logits.float(), label_batch) / grad_accum_steps
            if not torch.isfinite(loss):
                raise FloatingPointError("M3 smoke/full training produced a non-finite loss")
            loss.backward()
            losses.append(float(loss.detach().cpu()) * grad_accum_steps)
            should_step = ((batch_index + 1) % grad_accum_steps == 0) or (batch_index + 1 == len(batches))
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
        history.append({
            "epoch": float(epoch + 1),
            "mean_train_loss": float(np.mean(losses)) if losses else float("nan"),
            "optimizer_steps": float(global_step),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        print(
            f"M3_modernbert_base: epoch {epoch + 1}/{epochs} "
            f"mean_train_loss={history[-1]['mean_train_loss']:.4f} "
            f"lr={history[-1]['learning_rate']:.2e}",
            flush=True,
        )
    return history


def _predict_logits(model: Any, tokenizer: Any, texts: Sequence[str], *, device: torch.device,
                    max_length: int, batch_size: int = 16) -> np.ndarray:
    encoded = _encode(tokenizer, texts, max_length=max_length)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = {key: value[start:start + batch_size].to(device) for key, value in encoded.items()}
            chunks.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 18), dtype=np.float32)


def run_smoke(*, prefer_mps: bool = True) -> dict[str, Any]:
    config, protocol_hash = protocol_config()
    cfg = config["m3_lightweight_encoder"][MODEL_NAME]
    manifest = verify_base_model_manifest()
    dev_df = load_authenticated_dev_with_folds()
    train_df = dev_df.loc[dev_df["dev_fold"] != 0].sort_values("id", kind="mergesort").head(128).reset_index(drop=True)
    if len(train_df) != 128:
        raise AssertionError("fold 0 smoke requires a 128-row training-only slice")
    device = _device(prefer_mps=prefer_mps)
    seed = int(cfg["seed_base"])
    tokenizer = _load_tokenizer()
    model = _new_model(seed, device)
    tracked_names = [name for name, value in model.named_parameters() if value.requires_grad and "classifier" in name]
    if not tracked_names:
        tracked_names = [name for name, value in model.named_parameters() if value.requires_grad][-2:]
    initial_parameters = {
        name: dict(model.named_parameters())[name].detach().float().cpu().clone()
        for name in tracked_names
    }
    short_texts = train_df["text"].astype(str).tolist()
    started = time.perf_counter()
    if hasattr(torch, "mps") and device.type == "mps":
        try:
            torch.mps.reset_peak_memory_stats()
        except (AttributeError, RuntimeError):
            pass
    history = _train_steps(
        model,
        tokenizer,
        short_texts,
        train_df["model"].astype(str).tolist(),
        device=device,
        max_length=min(128, int(cfg["max_length"])),
        batch_size=int(cfg["batch_size"]),
        grad_accum_steps=2,
        epochs=1,
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
        warmup_ratio=float(cfg["warmup_ratio"]),
        max_grad_norm=float(cfg["max_grad_norm"]),
        seed=seed,
        max_batches_per_epoch=2,
    )
    elapsed = time.perf_counter() - started
    named_parameters = dict(model.named_parameters())
    weight_delta = math.sqrt(sum(
        float(torch.sum((named_parameters[name].detach().float().cpu() - before) ** 2))
        for name, before in initial_parameters.items()
    ))
    if not np.isfinite(history[0]["mean_train_loss"]) or not np.isfinite(weight_delta) or weight_delta <= 0:
        raise AssertionError("M3 smoke failed finite-loss or parameter-update checks")
    sample_texts = short_texts[:min(int(cfg["batch_size"]), len(short_texts))]
    logits_before = _predict_logits(model, tokenizer, sample_texts, device=device, max_length=128, batch_size=int(cfg["batch_size"]))
    smoke_dir = RUNS_ROOT / MODEL_NAME
    smoke_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = smoke_dir / "smoke_checkpoint.pt"
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "label_order": list(CANONICAL_LABELS),
        "max_length": 128,
        "seed": seed,
        "fold": 0,
        "train_ids_sha256": hashlib.sha256("\n".join(sorted(train_df["id"].astype(str))).encode()).hexdigest(),
    }, checkpoint_path)
    del model
    reloaded = _new_model(seed, device)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(saved["state_dict"], strict=True)
    logits_after = _predict_logits(reloaded, tokenizer, sample_texts, device=device, max_length=128, batch_size=int(cfg["batch_size"]))
    max_abs_match = float(np.max(np.abs(logits_before - logits_after)))
    if max_abs_match != 0.0:
        raise AssertionError(f"M3 checkpoint reload changed logits by {max_abs_match}")
    report = {
        "mode": "smoke",
        "model_name": MODEL_NAME,
        "device": device.type,
        "protocol_sha256": protocol_hash,
        "base_model_revision": manifest["revision"],
        "fold": 0,
        "training_rows_available": int(len(train_df)),
        "training_batches": 2,
        "training_rows_seen": int(min(2 * int(cfg["batch_size"]), len(train_df))),
        "batch_size": int(cfg["batch_size"]),
        "max_length": 128,
        "train_loss": history[0]["mean_train_loss"],
        "weight_delta_norm": weight_delta,
        "reload_max_abs_logit_diff": max_abs_match,
        "steps_per_second": float(history[0]["optimizer_steps"] / max(elapsed, 1e-9)),
        "wall_seconds": float(elapsed),
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_mps_allocated_bytes": _mps_peak_bytes() if device.type == "mps" else None,
        "checkpoint": str(checkpoint_path.relative_to(RUNS_ROOT)),
        "training_scope": "fold_0_train_only_128_row_slice",
        "outer_validation_scored": False,
    }
    (smoke_dir / "smoke_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _save_fold_predictions(
    fold_dir: Path,
    ids: Sequence[str],
    logits: np.ndarray,
    probs: np.ndarray,
    train_digest: str,
    val_digest: str,
    *,
    protocol_hash: str,
    base_model_revision: str,
    base_model_safetensors_sha256: str,
) -> None:
    np.savez_compressed(
        fold_dir / "predictions.npz",
        ids=np.asarray(ids, dtype=str),
        logits=np.asarray(logits, dtype=np.float64),
        probabilities=np.asarray(probs, dtype=np.float64),
        train_ids_sha256=train_digest,
        val_ids_sha256=val_digest,
        protocol_sha256=protocol_hash,
        base_model_revision=base_model_revision,
        base_model_safetensors_sha256=base_model_safetensors_sha256,
    )


def run_full(*, folds: Sequence[int] = (0, 1, 2, 3, 4), resume: bool = False,
             prefer_mps: bool = True) -> dict[str, Any]:
    from .artifacts import verify_m3_fold_manifest, write_m3_fold_manifest

    config, protocol_hash = protocol_config()
    cfg = config["m3_lightweight_encoder"][MODEL_NAME]
    base_manifest = verify_base_model_manifest()
    base_revision = str(base_manifest["revision"])
    base_safetensors_sha = str(base_manifest["files"]["model.safetensors"]["sha256"])
    dev_df = load_authenticated_dev_with_folds()
    device = _device(prefer_mps=prefer_mps)
    tokenizer = _load_tokenizer()
    run_dir = RUNS_ROOT / MODEL_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    probs = np.zeros((len(dev_df), 18), dtype=np.float64)
    logits_all = np.zeros_like(probs)
    fold_records: dict[str, Any] = {}
    requested_folds = sorted(set(int(item) for item in folds))
    if any(fold not in range(5) for fold in requested_folds):
        raise ValueError("fold values must be 0 through 4")
    if resume:
        for fold in range(5):
            fold_dir = run_dir / f"fold_{fold}"
            prediction_path = fold_dir / "predictions.npz"
            if not (fold_dir / "checkpoint.pt").is_file() or not prediction_path.is_file():
                continue
            fold_manifest = verify_m3_fold_manifest(fold_dir, MODEL_NAME, require_predictions=True)
            if (
                fold_manifest.get("protocol_sha256") != protocol_hash
                or fold_manifest.get("base_model_revision") != base_revision
                or fold_manifest.get("base_model_safetensors_sha256") != base_safetensors_sha
            ):
                raise ValueError(f"resume protocol or base model digest mismatch for fold {fold}")
            train_mask = dev_df["dev_fold"].to_numpy() != fold
            val_mask = ~train_mask
            ids = dev_df.loc[val_mask, "id"].astype(str).tolist()
            digests = fold_id_digests(dev_df, fold)
            if (
                fold_manifest.get("train_ids_sha256") != digests["train_ids_sha256"]
                or fold_manifest.get("val_ids_sha256") != digests["val_ids_sha256"]
            ):
                raise ValueError(f"resume manifest fold digest mismatch for fold {fold}")
            with np.load(prediction_path, allow_pickle=False) as stored:
                if str(stored["train_ids_sha256"]) != digests["train_ids_sha256"] or str(stored["val_ids_sha256"]) != digests["val_ids_sha256"]:
                    raise ValueError(f"resume provenance mismatch for fold {fold}")
                if stored["ids"].astype(str).tolist() != ids:
                    raise ValueError(f"resume prediction IDs mismatch for fold {fold}")
                indices = np.flatnonzero(val_mask)
                logits_all[indices] = stored["logits"]
                probs[indices] = stored["probabilities"]
            fold_records[str(fold)] = json.loads((fold_dir / "fold_report.json").read_text(encoding="utf-8"))
    for fold in requested_folds:
        verify_base_model_manifest()  # checksum gate before every outer fold
        train_mask = dev_df["dev_fold"].to_numpy() != fold
        val_mask = ~train_mask
        train_df = dev_df.loc[train_mask].reset_index(drop=True)
        val_df = dev_df.loc[val_mask].reset_index(drop=True)
        ids = val_df["id"].astype(str).tolist()
        digests = fold_id_digests(dev_df, fold)
        fold_dir = run_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = fold_dir / "predictions.npz"
        if resume and str(fold) in fold_records:
            continue
        seed = int(cfg["seed_base"]) + fold
        model = _new_model(seed, device)
        encoded_train_texts = train_df["text"].astype(str).tolist()
        started = time.perf_counter()
        if device.type == "mps":
            try:
                torch.mps.reset_peak_memory_stats()
            except (AttributeError, RuntimeError):
                pass
        history = _train_steps(
            model,
            tokenizer,
            encoded_train_texts,
            train_df["model"].astype(str).tolist(),
            device=device,
            max_length=int(cfg["max_length"]),
            batch_size=int(cfg["batch_size"]),
            grad_accum_steps=int(cfg["grad_accum_steps"]),
            epochs=int(cfg["epochs"]),
            learning_rate=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
            warmup_ratio=float(cfg["warmup_ratio"]),
            max_grad_norm=float(cfg["max_grad_norm"]),
            seed=seed,
        )
        elapsed = time.perf_counter() - started
        val_logits = _predict_logits(
            model,
            tokenizer,
            val_df["text"].astype(str).tolist(),
            device=device,
            max_length=int(cfg["max_length"]),
            batch_size=int(cfg["batch_size"]),
        ).astype(np.float64)
        val_probs = softmax(val_logits, axis=1)
        val_indices = np.flatnonzero(val_mask)
        logits_all[val_indices] = val_logits
        probs[val_indices] = val_probs
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "label_order": list(CANONICAL_LABELS),
            "max_length": int(cfg["max_length"]),
            "seed": seed,
            "fold": fold,
            **digests,
        }, fold_dir / "checkpoint.pt")
        _save_fold_predictions(
            fold_dir,
            ids,
            val_logits,
            val_probs,
            digests["train_ids_sha256"],
            digests["val_ids_sha256"],
            protocol_hash=protocol_hash,
            base_model_revision=base_revision,
            base_model_safetensors_sha256=base_safetensors_sha,
        )
        fold_manifest = write_m3_fold_manifest(
            fold_dir,
            protocol_sha256=protocol_hash,
            base_model_revision=base_revision,
            base_model_safetensors_sha256=base_safetensors_sha,
            train_ids_sha256=digests["train_ids_sha256"],
            val_ids_sha256=digests["val_ids_sha256"],
        )
        report = {
            "fit_scope": "train_fold_only",
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "protocol_sha256": protocol_hash,
            "base_model_revision": base_revision,
            "base_model_safetensors_sha256": base_safetensors_sha,
            "checkpoint_sha256": fold_manifest["files"]["checkpoint.pt"]["sha256"],
            **digests,
            "wall_seconds": float(elapsed),
            "peak_rss_bytes": _peak_rss_bytes(),
            "peak_mps_allocated_bytes": _mps_peak_bytes() if device.type == "mps" else None,
            "steps_per_second": float(history[-1]["optimizer_steps"] / max(elapsed, 1e-9)),
            "learning_curve": history,
            "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
        }
        (fold_dir / "learning_curve.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        (fold_dir / "fold_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        fold_records[str(fold)] = report
        del model
        if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    if set(fold_records) != {str(i) for i in range(5)}:
        return {"completed_folds": sorted(map(int, fold_records)), "assembled_oof": False}
    provenance = {"model_name": MODEL_NAME, "protocol_sha256": protocol_hash, "folds": fold_records}
    _, metrics = build_and_validate_oof(
        dev_df,
        probs,
        logits_all,
        provenance,
        model_name=MODEL_NAME,
        extra_metrics={"device": device.type, "calibration_status": "UNCALIBRATED_RAW_LOGITS"},
        save=True,
    )
    return {"completed_folds": [0, 1, 2, 3, 4], "assembled_oof": True, "metrics": metrics}


def run_dryrun_repeat() -> dict[str, Any]:
    config, _ = protocol_config()
    cfg = config["m3_lightweight_encoder"][MODEL_NAME]
    dev_df = load_authenticated_dev_with_folds()
    sample = dev_df.loc[dev_df["dev_fold"] == 0].head(32)
    checkpoint_path = RUNS_ROOT / MODEL_NAME / "fold_0/checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("fold 0 full-training checkpoint is required for dryrun_repeat")
    tokenizer = _load_tokenizer()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    output: list[np.ndarray] = []
    for _ in range(2):
        model = _new_model(int(checkpoint["seed"]), torch.device("cpu"))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        output.append(_predict_logits(
            model, tokenizer, sample["text"].astype(str).tolist(), device=torch.device("cpu"),
            max_length=int(cfg["max_length"]), batch_size=8,
        ))
        del model
    difference = float(np.max(np.abs(output[0] - output[1])))
    if difference >= 1e-5:
        raise AssertionError(f"M3 repeated inference differs by {difference}")
    report = {"max_abs_diff": difference, "tolerance": 1e-5, "n_rows": int(len(sample))}
    run_dir = RUNS_ROOT / MODEL_NAME
    (run_dir / "dryrun_repeat_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full", "dryrun_repeat"), default="smoke")
    parser.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="force CPU for constrained tests")
    args = parser.parse_args(argv)
    if args.mode == "smoke":
        result = run_smoke(prefer_mps=not args.cpu)
    elif args.mode == "full":
        result = run_full(folds=args.folds, resume=args.resume, prefer_mps=not args.cpu)
    else:
        result = run_dryrun_repeat()
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
