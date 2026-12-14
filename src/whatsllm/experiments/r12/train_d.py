"""Full-parameter DeBERTa-v3-base trainer for the registered R12 D arm."""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contracts import (
    GPUPreflight,
    R12ContractError,
    cuda_device_for_physical_gpu,
    gpu_zero_foreign_preflight,
    require_isolated_remote_worker,
    safe_json_write,
    sha256_file,
    verify_model_file_digests,
    verify_scientific_registry,
)

MAX_LENGTH = 384
DROPOUT = 0.1
LR_ENCODER = 1.5e-5
LR_HEAD = 1.0e-4
WEIGHT_DECAY = 0.01
MICRO_BATCH = 4
ACCUMULATION = 4
GRAD_CLIP = 1.0
EPOCHS = 2
WARMUP_FRACTION = 0.10
EFFECTIVE_BATCH = 16


@dataclass
class DTrainResult:
    model: Any
    tokenizer: Any
    updates: int
    total_updates: int
    mean_training_loss: float
    seed: int
    preflight: GPUPreflight


def _require_remote_cuda(device: str, gpu_id: int) -> tuple[Any, GPUPreflight]:
    if not str(device).startswith("cuda"):
        raise R12ContractError("R12 DeBERTa training is permitted only on a remote CUDA worker")
    expected_device = cuda_device_for_physical_gpu(gpu_id)
    if str(device) != expected_device:
        raise R12ContractError("logical CUDA device does not map exclusively to the preflighted physical GPU")
    report = gpu_zero_foreign_preflight(gpu_id)
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for D training") from exc
    if not torch.cuda.is_available():
        raise R12ContractError("CUDA is unavailable on the isolated worker")
    selected = torch.device(device)
    if selected.index is not None and selected.index != gpu_id:
        raise R12ContractError("CUDA device and physical GPU preflight ID differ")
    return torch, report


def load_deberta_base(
    model_dir: str | Path, *, project_root: str | Path = "."
) -> tuple[Any, Any, dict[str, str]]:
    registry = verify_scientific_registry(project_root)
    expected = registry["D"]["safe_file_sha256"]
    observed = verify_model_file_digests(model_dir, expected)
    try:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        backbone = AutoModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
    except Exception as exc:
        raise R12ContractError("cannot load the hash-pinned local DeBERTa safetensors base") from exc
    if int(getattr(backbone.config, "hidden_size", -1)) != 768:
        raise R12ContractError("DeBERTa hidden size differs from the signed 768-D contract")
    if getattr(tokenizer, "truncation_side", "right") != "right":
        raise R12ContractError("DeBERTa tokenizer must truncate from the right")
    return backbone, tokenizer, observed


def build_d_classifier(backbone: Any, *, seed: int) -> Any:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for the D classifier") from exc
    torch.manual_seed(int(seed))

    class DebertaR12Classifier(nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.backbone = base.float()
            self.dropout = nn.Dropout(DROPOUT)
            self.classifier = nn.Linear(768, 18)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            output = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            cls = output.last_hidden_state[:, 0, :]
            return self.classifier(self.dropout(cls))

    return DebertaR12Classifier(backbone)


def _tokenize_batch(tokenizer: Any, texts: Sequence[str], *, device: Any) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for token batches") from exc
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise R12ContractError("D training and scoring do not accept empty passage text")
    tokens = tokenizer(
        list(texts),
        add_special_tokens=True,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    if tokens["input_ids"].shape[1] > MAX_LENGTH:
        raise R12ContractError("DeBERTa tokenizer exceeded the frozen 384-token limit")
    return {key: value.to(device) for key, value in tokens.items() if key in {"input_ids", "attention_mask"}}


def _make_optimizer(model: Any) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for AdamW") from exc
    decay, no_decay = [], []
    for name, parameter in model.backbone.named_parameters():
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        no_decay_name = name.endswith("bias") or "layernorm" in lowered or "layer_norm" in lowered or ".norm." in lowered
        (no_decay if no_decay_name else decay).append(parameter)
    groups = [
        {"params": decay, "lr": LR_ENCODER, "base_lr": LR_ENCODER, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "lr": LR_ENCODER, "base_lr": LR_ENCODER, "weight_decay": 0.0},
        {"params": [model.classifier.weight], "lr": LR_HEAD, "base_lr": LR_HEAD, "weight_decay": WEIGHT_DECAY},
        {"params": [model.classifier.bias], "lr": LR_HEAD, "base_lr": LR_HEAD, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def _set_learning_rate(optimizer: Any, update: int, total_updates: int) -> None:
    warmup = max(1, math.ceil(WARMUP_FRACTION * total_updates))
    if update <= warmup:
        multiplier = update / warmup
    else:
        multiplier = max(0.0, (total_updates - update) / max(1, total_updates - warmup))
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * multiplier


def train_deberta(
    texts: Sequence[str],
    labels: Sequence[int],
    row_weights: Sequence[float],
    *,
    model_dir: str | Path,
    seed: int,
    device: str = "cuda:0",
    gpu_id: int = 0,
    project_root: str | Path = ".",
    max_updates: int | None = None,
    preflight: GPUPreflight | None = None,
) -> DTrainResult:
    """Train for two epochs with N*w_i and fixed denominator 16."""
    if platform.system() == "Darwin":
        raise R12ContractError("local Mac model training is forbidden")
    require_isolated_remote_worker(project_root)
    if str(device) != cuda_device_for_physical_gpu(gpu_id):
        raise R12ContractError("CUDA device does not map exclusively to the selected physical GPU")
    if preflight is None:
        torch, preflight = _require_remote_cuda(device, gpu_id)
    else:
        if preflight.gpu_id != gpu_id or not preflight.checked or preflight.foreign_compute_processes != 0:
            raise R12ContractError("a matching live zero-foreign GPU preflight is required")
        try:
            import torch
        except ImportError as exc:
            raise R12ContractError("PyTorch is required for D training") from exc
        if not torch.cuda.is_available():
            raise R12ContractError("CUDA is unavailable on the isolated worker")
    texts = list(texts)
    y = np.asarray(labels, dtype=np.int64)
    weights = np.asarray(row_weights, dtype=np.float64)
    n = len(texts)
    if n <= 0 or y.shape != (n,) or weights.shape != (n,):
        raise R12ContractError("D training rows, labels, and weights do not align")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise R12ContractError("D study input contains an empty passage")
    if np.any(y < 0) or np.any(y >= 18) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise R12ContractError("D labels or source weights are invalid")
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise R12ContractError("D source weights must sum to one")
    if max_updates is not None and max_updates <= 0:
        raise R12ContractError("smoke max_updates must be positive")
    backbone, tokenizer, _verified = load_deberta_base(model_dir, project_root=project_root)
    model = build_d_classifier(backbone, seed=seed)
    target_device = torch.device(device)
    if target_device.index is None:
        target_device = torch.device("cuda", gpu_id)
    model.to(target_device).train()
    optimizer = _make_optimizer(model)
    updates_per_epoch = math.ceil(n / EFFECTIVE_BATCH)
    total_updates = EPOCHS * updates_per_epoch
    if max_updates is not None:
        total_updates = min(total_updates, max_updates)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    update = 0
    accumulated_microbatches = 0
    optimizer.zero_grad(set_to_none=True)
    loss_values: list[float] = []
    stop = False
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for offset in range(0, n, MICRO_BATCH):
            indices = order[offset : offset + MICRO_BATCH]
            batch = _tokenize_batch(tokenizer, [texts[int(index)] for index in indices], device=target_device)
            target = torch.as_tensor(y[indices], dtype=torch.long, device=target_device)
            multipliers = torch.as_tensor(n * weights[indices], dtype=torch.float32, device=target_device)
            logits = model(batch["input_ids"], batch["attention_mask"])
            per_row = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            loss = torch.sum(multipliers * per_row) / EFFECTIVE_BATCH
            loss.backward()
            loss_values.append(float(loss.detach().item()))
            accumulated_microbatches += 1
            end_of_epoch = offset + MICRO_BATCH >= n
            if accumulated_microbatches == ACCUMULATION or end_of_epoch:
                update += 1
                _set_learning_rate(optimizer, update, total_updates)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_microbatches = 0
                if max_updates is not None and update >= max_updates:
                    stop = True
                    break
        if stop:
            break
    if update != total_updates:
        raise R12ContractError("D optimizer update count differs from its deterministic plan")
    return DTrainResult(
        model=model,
        tokenizer=tokenizer,
        updates=update,
        total_updates=total_updates,
        mean_training_loss=float(np.mean(loss_values, dtype=np.float64)),
        seed=int(seed),
        preflight=preflight,
    )


def predict_deberta(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str = "cuda:0",
    batch_size: int = 4,
) -> np.ndarray:
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for D predictions") from exc
    if batch_size <= 0:
        raise R12ContractError("D prediction batch size must be positive")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise R12ContractError("D scoring input contains an empty passage")
    model.eval()
    device_object = torch.device(device)
    results: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = _tokenize_batch(tokenizer, texts[start : start + batch_size], device=device_object)
            logits = model(batch["input_ids"], batch["attention_mask"]).double()
            results.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not results:
        return np.empty((0, 18), dtype=np.float64)
    probabilities = np.concatenate(results, axis=0)
    if probabilities.shape != (len(texts), 18) or not np.isfinite(probabilities).all():
        raise R12ContractError("D predictions have an invalid shape or non-finite values")
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def save_d_checkpoint(path: str | Path, model: Any, metadata_path: str | Path, *, metadata: dict[str, Any]) -> dict[str, str]:
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise R12ContractError("safetensors is required to store D checkpoints") from exc
    tensor_path = Path(path)
    tensor_path.parent.mkdir(parents=True, exist_ok=True)
    if tensor_path.exists():
        raise FileExistsError(tensor_path)
    state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    save_file(state, str(tensor_path))
    tensor_digest = sha256_file(tensor_path)
    payload = dict(metadata)
    payload.update({"weights_sha256": tensor_digest, "format": "safetensors", "scope_tag": "LOCAL_RESEARCH_ONLY"})
    metadata_digest = safe_json_write(metadata_path, payload)
    return {"weights_sha256": tensor_digest, "metadata_sha256": metadata_digest}


def load_d_checkpoint(path: str | Path, model: Any, *, expected_sha256: str) -> Any:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise R12ContractError("safetensors is required to load D checkpoints") from exc
    if sha256_file(path) != expected_sha256:
        raise R12ContractError("D checkpoint digest mismatch")
    state = load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True)
    return model
