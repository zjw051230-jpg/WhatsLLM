"""Local-only DeBERTa-v3-large encoder, R11 pooling, and exact LoRA targets."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from whatsllm.experiments.r11.contracts import N_LABELS, R11ContractError, verify_backbone_bundle
from whatsllm.experiments.r11.contracts import validate_single_passage_inputs

HIDDEN_SIZE = 1024
POOLED_SIZE = 2048
LORA_RANK = 8
LORA_ALPHA = 16
LORA_BLOCKS = tuple(range(12, 24))
MAX_TOKENS = 512
HEAD_PARAMETER_COUNT = POOLED_SIZE * N_LABELS + N_LABELS
LORA_PARAMETER_COUNT = 24 * 2 * HIDDEN_SIZE * LORA_RANK


class LoRALinear(nn.Module):
    """Frozen affine projection plus a pure-PyTorch rank-8 update."""

    def __init__(self, base_layer: nn.Linear, rank: int = LORA_RANK, alpha: float = LORA_ALPHA):
        super().__init__()
        if not isinstance(base_layer, nn.Linear) or rank <= 0 or alpha <= 0:
            raise TypeError("R11 LoRA targets must be linear layers with positive rank/alpha")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank, dtype=torch.float32))
        self.enabled = True
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, value: Tensor) -> Tensor:
        base = self.base_layer(value)
        if not self.enabled:
            return base
        update = F.linear(F.linear(value.float(), self.lora_A), self.lora_B) * self.scale
        return (base.float() + update).to(dtype=base.dtype)

    @torch.no_grad()
    def zero_step_identity_error(self, value: Tensor) -> float:
        if torch.count_nonzero(self.lora_B).item() != 0:
            raise R11ContractError("LoRA identity check requires the zero-step B=0 initialization")
        actual = self(value)
        expected = self.base_layer(value)
        return float((actual.float() - expected.float()).abs().max().item())


def _layer_number(name: str) -> int | None:
    found = re.search(r"(?:^|\.)(?:layer|layers|h)\.(\d+)(?:\.|$)", name)
    return int(found.group(1)) if found else None


def disable_backbone_dropout(backbone: nn.Module) -> None:
    """Disable PyTorch and DeBERTa StableDropout variants, failing closed."""
    for module in backbone.modules():
        class_name = module.__class__.__name__.casefold()
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        elif "dropout" in class_name:
            changed = False
            for attribute in ("drop_prob", "dropout_prob", "probability", "p"):
                if hasattr(module, attribute):
                    setattr(module, attribute, 0.0)
                    changed = True
            if not changed:
                raise R11ContractError("Unknown backbone dropout module cannot be disabled safely")


def find_r11_lora_targets(backbone: nn.Module) -> tuple[str, ...]:
    """Return only q/v projections in blocks 12 through 23; fail closed."""
    found: dict[int, dict[str, str]] = {block: {} for block in LORA_BLOCKS}
    for name, module in backbone.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        block = _layer_number(name)
        leaf = name.rsplit(".", 1)[-1]
        if block in found and leaf in {"query_proj", "value_proj"} and "attention" in name.lower():
            if module.in_features != HIDDEN_SIZE or module.out_features != HIDDEN_SIZE:
                raise R11ContractError("R11 q/v projections must each have shape 1024 by 1024")
            if leaf in found[block]:
                raise R11ContractError("Duplicate query/value projection in an R11 block")
            found[block][leaf] = name
    if any(set(targets) != {"query_proj", "value_proj"} for targets in found.values()):
        raise R11ContractError("Backbone must expose exactly query/value projections in blocks 12..23")
    paths = tuple(found[block][leaf] for block in LORA_BLOCKS for leaf in ("query_proj", "value_proj"))
    if len(paths) != 24:
        raise R11ContractError("R11 LoRA target count must be exactly 24")
    return paths


def inject_r11_lora(backbone: nn.Module) -> tuple[str, ...]:
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    paths = find_r11_lora_targets(backbone)
    for name in paths:
        parent_name, _, leaf = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf)))
    disable_backbone_dropout(backbone)
    trainable = sum(parameter.numel() for parameter in backbone.parameters() if parameter.requires_grad)
    if trainable != LORA_PARAMETER_COUNT:
        raise R11ContractError(f"R11 LoRA parameter count is {trainable}, expected {LORA_PARAMETER_COUNT}")
    return paths


def _attended_non_special_mask(
    attention_mask: Tensor, special_tokens_mask: Tensor | None
) -> Tensor:
    attended = attention_mask.to(dtype=torch.bool)
    if special_tokens_mask is not None:
        if special_tokens_mask.shape != attention_mask.shape:
            raise ValueError("Special-token mask must align with attention mask")
        return attended & ~special_tokens_mask.to(device=attended.device, dtype=torch.bool)
    # The local tokenizer always emits special_tokens_mask. This conservative
    # fallback excludes the first and last attended tokens for direct API users.
    mask = attended.clone()
    for row in range(mask.shape[0]):
        positions = torch.nonzero(mask[row], as_tuple=False).flatten()
        if positions.numel():
            mask[row, positions[0]] = False
            mask[row, positions[-1]] = False
    return mask


def pool_final_hidden(
    hidden: Tensor,
    attention_mask: Tensor,
    special_tokens_mask: Tensor | None = None,
) -> Tensor:
    """FP32 non-padding/non-special mean plus population std, 2048-D."""
    if hidden.ndim != 3 or hidden.shape[-1] != HIDDEN_SIZE:
        raise ValueError("Final hidden state must have shape (batch, tokens, 1024)")
    if attention_mask.shape != hidden.shape[:2]:
        raise ValueError("Attention mask must align with final hidden states")
    valid = _attended_non_special_mask(attention_mask, special_tokens_mask)
    weights = valid.unsqueeze(-1).to(dtype=torch.float32)
    values = hidden.float()
    count = weights.sum(dim=1).clamp_min(1.0)
    mean = (values * weights).sum(dim=1) / count
    variance = (((values - mean[:, None, :]) ** 2) * weights).sum(dim=1) / count
    std = torch.sqrt(variance.clamp_min(0.0) + 1e-6)
    empty = ~valid.any(dim=1)
    if empty.any():
        mean = torch.where(empty[:, None], values[:, 0], mean)
        std = torch.where(empty[:, None], torch.zeros_like(std), std)
    return torch.cat((mean, std), dim=-1)


@dataclass(frozen=True)
class TokenizedBatch:
    input_ids: Tensor
    attention_mask: Tensor
    special_tokens_mask: Tensor
    truncation_rate: float


def tokenize_texts(tokenizer: Any, texts: Sequence[str], *, max_tokens: int = MAX_TOKENS) -> TokenizedBatch:
    if max_tokens != MAX_TOKENS:
        raise R11ContractError("R11 right-truncation length is fixed at 512 tokens")
    if not texts or any(not isinstance(text, str) for text in texts):
        raise ValueError("Tokenization requires a nonempty sequence of passage strings")
    lengths = [len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]) for text in texts]
    tokenizer.truncation_side = "right"
    encoded = tokenizer(
        list(texts), padding=True, truncation=True, max_length=MAX_TOKENS,
        return_tensors="pt", return_special_tokens_mask=True,
    )
    truncation_rate = float(np.mean(np.asarray(lengths) > MAX_TOKENS))
    return TokenizedBatch(
        encoded["input_ids"], encoded["attention_mask"], encoded["special_tokens_mask"], truncation_rate
    )


class DebertaAttributionModel(nn.Module):
    """R11 encoder and shared attribution head, optionally with top-block LoRA."""

    def __init__(
        self,
        backbone: nn.Module | None = None,
        *,
        model_dir: str | Path | None = None,
        tokenizer: Any | None = None,
        use_lora: bool = False,
        verify_backbone: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        if backbone is None:
            if model_dir is None:
                model_dir = Path.home() / "文档" / "WLLM" / "models" / "deberta-v3-large"
            if verify_backbone:
                verify_backbone_bundle(model_dir)
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("transformers is required to load the cached R11 backbone") from exc
            self.tokenizer = self.tokenizer or AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True, use_fast=True
            )
            backbone = AutoModel.from_pretrained(
                str(model_dir), local_files_only=True, use_safetensors=bool(list(Path(model_dir).glob("*.safetensors")))
            )
        config = getattr(backbone, "config", None)
        if getattr(config, "hidden_size", HIDDEN_SIZE) != HIDDEN_SIZE:
            raise R11ContractError("R11 requires DeBERTa-v3-large hidden size 1024")
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        disable_backbone_dropout(self.backbone)
        self.lora_targets = inject_r11_lora(self.backbone) if use_lora else ()
        self.head_norm = nn.LayerNorm(POOLED_SIZE, elementwise_affine=False, dtype=torch.float32)
        self.head_dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(POOLED_SIZE, N_LABELS, dtype=torch.float32)
        self.truncation_rate = 0.0
        self.empty_pool_rows = 0

    def train(self, mode: bool = True):
        super().train(mode)
        # The frozen encoder (including adapters' base path) always runs in eval
        # mode; gradients still flow through the enabled low-rank matrices.
        self.backbone.eval()
        return self

    def encode_texts(self, texts: Sequence[str]) -> TokenizedBatch:
        if self.tokenizer is None:
            raise R11ContractError("No local tokenizer is attached to this model")
        batch = tokenize_texts(self.tokenizer, texts)
        self.truncation_rate = batch.truncation_rate
        return batch

    def forward_details(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        special_tokens_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        valid = _attended_non_special_mask(attention_mask, special_tokens_mask)
        self.empty_pool_rows += int((~valid.any(dim=1)).sum().item())
        pooled = pool_final_hidden(hidden, attention_mask, special_tokens_mask)
        pre_dropout = self.head_norm(pooled.float())
        logits = self.classifier(self.head_dropout(pre_dropout))
        return logits.float(), pooled, pre_dropout

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        special_tokens_mask: Tensor | None = None,
        *,
        return_features: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        result = self.forward_details(input_ids, attention_mask, special_tokens_mask)
        return result if return_features else result[0]

    def lora_identity_error(self, input_ids: Tensor, attention_mask: Tensor) -> float:
        if not self.lora_targets:
            raise R11ContractError("Identity check requires injected LoRA adapters")
        adapters = [module for module in self.backbone.modules() if isinstance(module, LoRALinear)]
        if any(torch.count_nonzero(module.lora_B).item() != 0 for module in adapters):
            raise R11ContractError("Zero-step identity check requires every LoRA B matrix to be zero")
        was_training = self.training
        self.eval()
        with torch.no_grad():
            adapted = self.forward_details(input_ids, attention_mask)
            for module in adapters:
                module.enabled = False
            try:
                frozen = self.forward_details(input_ids, attention_mask)
            finally:
                for module in adapters:
                    module.enabled = True
                self.train(was_training)
        return max(float((left.float() - right.float()).abs().max().item()) for left, right in zip(adapted, frozen))


@dataclass(frozen=True)
class CenteredPCA:
    mean: np.ndarray
    components: np.ndarray

    def transform_reconstruct(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        return ((x - self.mean) @ self.components.T) @ self.components + self.mean


def fit_centered_pca(features: np.ndarray, *, components: int = 296) -> CenteredPCA:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != POOLED_SIZE or not 1 <= components <= min(x.shape):
        raise ValueError("C296 requires a 2-D fit matrix with 2048 features")
    mean = x.mean(axis=0)
    _, _, right = np.linalg.svd(x - mean, full_matrices=False)
    return CenteredPCA(mean, right[:components].copy())


@torch.no_grad()
def extract_frozen_features(
    model: DebertaAttributionModel,
    batches: Sequence[TokenizedBatch],
    *,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """One frozen encoder pass returns 2048-D pools and pre-dropout head features."""
    model.to(device).eval()
    pools: list[np.ndarray] = []
    features: list[np.ndarray] = []
    for batch in batches:
        logits, pooled, normalized = model.forward_details(
            batch.input_ids.to(device), batch.attention_mask.to(device), batch.special_tokens_mask.to(device)
        )
        del logits
        pools.append(pooled.cpu().numpy().astype(np.float32))
        features.append(normalized.cpu().numpy().astype(np.float32))
    if not pools:
        raise ValueError("Frozen extraction received no batches")
    return np.concatenate(pools), np.concatenate(features)


def head_parameter_count(model: DebertaAttributionModel) -> int:
    return sum(parameter.numel() for parameter in model.classifier.parameters())


def lora_parameter_count(model: DebertaAttributionModel) -> int:
    return sum(parameter.numel() for parameter in model.backbone.parameters() if parameter.requires_grad)


@torch.no_grad()
def predict_single_passage(
    model: DebertaAttributionModel,
    passage: Any,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Return logits/probabilities for one verbatim passage without metadata."""
    validate_single_passage_inputs(passage)
    text = next(iter(passage.values())) if isinstance(passage, Mapping) else passage
    was_training = model.training
    model.to(device).eval()
    try:
        batch = model.encode_texts([str(text)])
        logits = model(
            batch.input_ids.to(device), batch.attention_mask.to(device), batch.special_tokens_mask.to(device)
        )
        assert torch.is_tensor(logits)
        probabilities = torch.softmax(logits.float(), dim=-1)
        return logits.float(), probabilities
    finally:
        model.train(was_training)
