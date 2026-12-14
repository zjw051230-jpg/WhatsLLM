"""R07-SR: end-to-end prompt-centered conditional sibling residuals.

This module contains the model, objective, grouped sampler, exact two-pass gradient
cache, safe checkpoint handling, and the remote-GPU runner for Astra-1 Order 3.
It intentionally never reads the official competition train.csv or any holdout data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from whatsllm.experiments.r07.common import (
    FAMILY_MEMBERS,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    scope_metadata,
    verify_r06_split_and_load_datasets,
)


DEFAULT_SEED = 20261207
MAX_LENGTH = 384
LORA_RANK = 8
LORA_ALPHA = 16
LORA_SCALE = LORA_ALPHA / LORA_RANK
TARGET_SUFFIXES = {
    "deberta": frozenset(("query_proj", "value_proj")),
    "qwen3": frozenset(("q_proj", "v_proj")),
}
MULTI_CLASS_FAMILIES = tuple(
    family for family, members in FAMILY_MEMBERS.items() if len(members) > 1
)
FAMILY_CLASS_INDICES: dict[str, tuple[int, ...]] = {
    family: tuple(LABEL_TO_IDX[label] for label in members)
    for family, members in FAMILY_MEMBERS.items()
}


def apply_sibling_residual(z: Tensor, residual: Tensor) -> tuple[Tensor, Tensor]:
    """Return mass-preserving logits ``ell`` and raw conditional coordinates ``u``.

    The operation is performed in FP32 even when the frozen backbone runs in BF16.
    Singleton-family residuals are ignored by construction.
    """
    if z.shape != residual.shape or z.shape[-1] != NUM_CLASSES:
        raise ValueError(f"Expected matching [..., {NUM_CLASSES}] tensors")
    # Production logits stay FP32. Explicit FP64 inputs are retained so audits can
    # measure the algebraic identity independently of FP32 rounding.
    compute_dtype = torch.float64 if z.dtype == torch.float64 or residual.dtype == torch.float64 else torch.float32
    z_work = z.to(dtype=compute_dtype)
    r_work = residual.to(dtype=compute_dtype)
    u = z_work.clone()
    for family in MULTI_CLASS_FAMILIES:
        idx = torch.as_tensor(FAMILY_CLASS_INDICES[family], device=z.device)
        u[..., idx] = z_work[..., idx] + 0.5 * torch.tanh(r_work[..., idx])
    ell = mass_preserving_logits_from_u(z_work, u)
    return ell, u


def mass_preserving_logits_from_u(z: Tensor, u: Tensor) -> Tensor:
    """Build the flat-family-mass-preserving logits from flat ``z`` and ``u``."""
    if z.shape != u.shape or z.shape[-1] != NUM_CLASSES:
        raise ValueError(f"Expected matching [..., {NUM_CLASSES}] tensors")
    compute_dtype = torch.float64 if z.dtype == torch.float64 or u.dtype == torch.float64 else torch.float32
    z_work, u_work = z.to(dtype=compute_dtype), u.to(dtype=compute_dtype)
    ell = z_work.clone()
    for family, idx_tuple in FAMILY_CLASS_INDICES.items():
        if len(idx_tuple) == 1:
            continue
        idx = torch.as_tensor(idx_tuple, device=z.device)
        family_z = z_work.index_select(-1, idx)
        family_u = u_work.index_select(-1, idx)
        family_z_norm = torch.logsumexp(family_z, dim=-1, keepdim=True)
        family_u_norm = torch.logsumexp(family_u, dim=-1, keepdim=True)
        family_ell = family_u + (family_z_norm - family_u_norm)
        ell[..., idx] = family_ell
    return ell


def mass_preserving_logits(z: Tensor, residual: Tensor) -> Tensor:
    """Public convenience API returning only ``ell``."""
    return apply_sibling_residual(z, residual)[0]


class LoRALinear(nn.Module):
    """Frozen linear module plus pure-PyTorch FP32 LoRA weights."""

    def __init__(self, base_layer: nn.Linear, rank: int = LORA_RANK, alpha: float = LORA_ALPHA):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRA targets must be ordinary torch.nn.Linear modules")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base = self.base_layer(x)
        low_rank = F.linear(x.float(), self.lora_A)
        delta = F.linear(low_rank, self.lora_B) * self.scale
        return (base.float() + delta).to(dtype=base.dtype)


def _layer_id_from_path(path: str) -> int | None:
    match = re.search(r"(?:^|\.)(?:layer|layers|h)\.(\d+)(?:\.|$)", path)
    return int(match.group(1)) if match else None


def find_lora_targets(backbone: nn.Module, backbone_kind: str) -> list[str]:
    """Find q/v projections in the top eight attention blocks; fail closed."""
    kind = backbone_kind.lower()
    suffixes = TARGET_SUFFIXES.get(kind)
    if suffixes is None:
        raise ValueError(f"Unsupported backbone kind: {backbone_kind}")
    candidates: list[tuple[int, str]] = []
    for path, module in backbone.named_modules():
        if not path or not isinstance(module, nn.Linear):
            continue
        leaf = path.rsplit(".", 1)[-1]
        path_low = path.lower()
        if leaf not in suffixes or not any(token in path_low for token in ("attention", "attn")):
            continue
        layer_id = _layer_id_from_path(path)
        if layer_id is not None:
            candidates.append((layer_id, path))

    layer_ids = sorted({layer_id for layer_id, _ in candidates})[-8:]
    selected = sorted(path for layer_id, path in candidates if layer_id in layer_ids)
    counts: dict[int, set[str]] = {layer_id: set() for layer_id in layer_ids}
    for layer_id, path in candidates:
        if layer_id in counts:
            counts[layer_id].add(path.rsplit(".", 1)[-1])
    if len(layer_ids) < 8 or any(names != set(suffixes) for names in counts.values()) or len(selected) < 16:
        detail = {layer_id: sorted(names) for layer_id, names in counts.items()}
        raise RuntimeError(
            f"Expected query/value projections in eight attention blocks (>=16 targets); got {detail}"
        )
    if len(selected) != 16:
        raise RuntimeError(f"Expected exactly 16 top-block q/v targets; found {len(selected)}")
    return selected


def inject_lora(
    backbone: nn.Module,
    backbone_kind: str,
    *,
    rank: int = LORA_RANK,
    alpha: float = LORA_ALPHA,
) -> tuple[str, ...]:
    """Inject rank-8 FP32 LoRA in the verified top-eight attention q/v modules."""
    targets = find_lora_targets(backbone, backbone_kind)
    for path in targets:
        parent_path, _, leaf = path.rpartition(".")
        parent = backbone.get_submodule(parent_path) if parent_path else backbone
        target = getattr(parent, leaf)
        setattr(parent, leaf, LoRALinear(target, rank=rank, alpha=alpha))
    return tuple(targets)


class SiblingClassifierHead(nn.Module):
    """FP32 pooled LayerNorm, flat logits, and zero-initialized family residuals."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(2 * hidden_size, dtype=torch.float32)
        self.flat = nn.Linear(2 * hidden_size, NUM_CLASSES, dtype=torch.float32)
        self.sibling_heads = nn.ModuleDict(
            {
                family: nn.Linear(2 * hidden_size, len(FAMILY_CLASS_INDICES[family]), dtype=torch.float32)
                for family in MULTI_CLASS_FAMILIES
            }
        )
        for head in self.sibling_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, pooled: Tensor) -> tuple[Tensor, Tensor]:
        features = self.norm(pooled.float())
        z = self.flat(features)
        residual = torch.zeros_like(z)
        for family, head in self.sibling_heads.items():
            idx = torch.as_tensor(FAMILY_CLASS_INDICES[family], device=z.device)
            residual = residual.index_copy(1, idx, head(features))
        return z, residual


class AstraSiblingModel(nn.Module):
    """Frozen transformer, top-block LoRA, and the mass-preserving classifier."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        backbone_kind: str = "deberta",
        lora_targets: Sequence[str] | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.backbone_kind = backbone_kind.lower()
        self.is_causal = self.backbone_kind == "qwen3"
        self.lora_targets = tuple(lora_targets or ())
        self.head = SiblingClassifierHead(hidden_size)
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad_("lora_A" in name or "lora_B" in name)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        **extra_inputs: Tensor,
    ) -> tuple[Tensor, Tensor]:
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if "token_type_ids" in extra_inputs:
            kwargs["token_type_ids"] = extra_inputs["token_type_ids"]
        output = self.backbone(**kwargs)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            states = getattr(output, "hidden_states", None)
            if not states:
                raise RuntimeError("Backbone did not return last_hidden_state or hidden_states")
            hidden = states[-1]
        visible = attention_mask.to(dtype=torch.bool)
        denom = visible.sum(dim=1, keepdim=True).clamp_min(1).to(hidden.dtype)
        mean = (hidden * visible.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denom
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        if self.is_causal:
            terminal = positions.masked_fill(~visible, -1).max(dim=1).values.clamp_min(0)
        else:
            terminal = positions.masked_fill(~visible, input_ids.shape[1]).min(dim=1).values
            terminal = terminal.clamp_max(input_ids.shape[1] - 1)
        selected = hidden[torch.arange(hidden.shape[0], device=hidden.device), terminal]
        pooled = torch.cat((mean.float(), selected.float()), dim=-1)
        z, residual = self.head(pooled)
        _, u = apply_sibling_residual(z, residual)
        return z, u


def load_local_backbone(
    backbone_name: str,
    model_path: str | pathlib.Path,
    *,
    device: torch.device,
) -> tuple[nn.Module, Any, str, int]:
    """Load only cached HF weights, with the specified trust and precision policy."""
    try:
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only on remote runner
        raise RuntimeError("transformers is required for the GPU runner") from exc
    kind = "qwen3" if "qwen" in backbone_name.lower() else "deberta"
    path = str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer must expose a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    loader = AutoModelForCausalLM if kind == "qwen3" else AutoModel
    backbone = loader.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
    )
    backbone.to(device)
    config = getattr(backbone, "config", None)
    hidden_size = int(getattr(config, "hidden_size", getattr(config, "d_model", 0)))
    if hidden_size < 1:
        raise RuntimeError("Could not determine backbone hidden size")
    return backbone, tokenizer, kind, hidden_size


@dataclass(frozen=True)
class PromptGroup:
    key: str
    source_group: str
    row_indices: tuple[int, ...]
    class_indices: tuple[int, ...]
    availability_pattern: tuple[str, ...]


@dataclass(frozen=True)
class OptimizerUpdate:
    """Two true prompt slots plus the corresponding arm-specific PC-CFE groups."""

    group_keys: tuple[str, ...]
    absolute_row_groups: tuple[tuple[int, ...], ...]
    conditional_row_groups: tuple[tuple[int, ...], ...]


def _row_group_metadata(frame: pd.DataFrame) -> tuple[list[str], list[str], list[int]]:
    required = {"prompt_key", "source_group", "model"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Training rows are missing columns: {sorted(missing)}")
    prompt_keys = frame["prompt_key"].astype(str).tolist()
    sources = frame["source_group"].astype(str).tolist()
    labels = frame["model"].astype(str).tolist()
    unknown = sorted(set(labels) - set(LABEL_TO_IDX))
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    return prompt_keys, sources, [LABEL_TO_IDX[label] for label in labels]


def build_prompt_groups(
    frame: pd.DataFrame,
    *,
    arm: str = "matched",
    seed: int = DEFAULT_SEED,
) -> tuple[list[PromptGroup], list[PromptGroup], list[dict[str, Any]]]:
    """Build true groups and optionally deranged PC-CFE groups.

    Shuffling is performed independently for every class inside each
    ``(source_group, availability_pattern)`` stratum. Group sizes and class support
    therefore remain fixed, while every movable row changes prompt membership.
    """
    if arm not in ("matched", "shuffled"):
        raise ValueError("arm must be 'matched' or 'shuffled'")
    prompt_keys, sources, class_ids = _row_group_metadata(frame)
    true_indices: dict[str, list[int]] = {}
    source_by_key: dict[str, str] = {}
    classes_by_key: dict[str, set[int]] = {}
    for index, (key, source, class_idx) in enumerate(zip(prompt_keys, sources, class_ids)):
        if key in source_by_key and source_by_key[key] != source:
            raise ValueError(f"Prompt {key} spans source groups")
        if class_idx in classes_by_key.setdefault(key, set()):
            raise ValueError(f"Duplicate class row in prompt {key}: {LABELS[class_idx]}")
        source_by_key[key] = source
        classes_by_key[key].add(class_idx)
        true_indices.setdefault(key, []).append(index)

    def make_groups(mapping: Mapping[str, Sequence[int]]) -> list[PromptGroup]:
        groups: list[PromptGroup] = []
        for key in sorted(mapping):
            row_ids = tuple(sorted(mapping[key], key=lambda i: class_ids[i]))
            classes = tuple(class_ids[i] for i in row_ids)
            groups.append(
                PromptGroup(
                    key=key,
                    source_group=source_by_key[key],
                    row_indices=row_ids,
                    class_indices=classes,
                    availability_pattern=tuple(LABELS[c] for c in classes),
                )
            )
        return groups

    true_groups = make_groups(true_indices)
    if arm == "matched":
        return true_groups, true_groups, []

    strata: dict[tuple[str, tuple[int, ...]], list[str]] = {}
    for key in sorted(true_indices):
        signature = (source_by_key[key], tuple(sorted(classes_by_key[key])))
        strata.setdefault(signature, []).append(key)
    shuffled_indices: dict[str, list[int]] = {key: [] for key in true_indices}
    immovable: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for (source, pattern), group_keys in sorted(strata.items(), key=lambda item: item[0]):
        if len(group_keys) < 2:
            immovable.append(
                {
                    "source_group": source,
                    "availability_pattern": [LABELS[c] for c in pattern],
                    "group_keys": list(group_keys),
                    "reason": "stratum_size_below_two",
                }
            )
            for key in group_keys:
                shuffled_indices[key].extend(true_indices[key])
            continue
        for class_idx in pattern:
            source_rows = {
                key: next(i for i in true_indices[key] if class_ids[i] == class_idx)
                for key in group_keys
            }
            shuffled_keys = list(group_keys)
            for _ in range(1000):
                rng.shuffle(shuffled_keys)
                if all(shuffled_keys[position] != key for position, key in enumerate(group_keys)):
                    break
            else:  # pragma: no cover - derangement always exists for n >= 2
                shuffled_keys = group_keys[1:] + group_keys[:1]
            for target_key, source_key in zip(group_keys, shuffled_keys):
                shuffled_indices[target_key].append(source_rows[source_key])

    shuffled_groups = make_groups(shuffled_indices)
    return true_groups, shuffled_groups, immovable


def build_optimizer_update_schedule(
    true_groups: Sequence[PromptGroup],
    pc_groups: Sequence[PromptGroup],
    *,
    seed: int,
    absolute_eligible: Sequence[bool] | None = None,
    groups_per_update: int = 2,
) -> list[OptimizerUpdate]:
    """Pair identical true-group CE slots with each arm's PC-CFE membership.

    The update order is derived only from the true groups and seed. The shuffled
    arm can therefore alter PC-CFE row membership without changing which complete
    CE rows are seen in any optimizer update or their order within a prompt.
    """
    if groups_per_update < 1:
        raise ValueError("groups_per_update must be positive")
    true_by_key = {group.key: group for group in true_groups}
    pc_by_key = {group.key: group for group in pc_groups}
    if len(true_by_key) != len(true_groups) or len(pc_by_key) != len(pc_groups):
        raise ValueError("Prompt group keys must be unique")
    if set(true_by_key) != set(pc_by_key):
        raise ValueError("True and PC-CFE groups must have identical prompt slots")
    for key, true_group in true_by_key.items():
        pc_group = pc_by_key[key]
        if (
            true_group.source_group != pc_group.source_group
            or true_group.class_indices != pc_group.class_indices
            or len(true_group.row_indices) != len(pc_group.row_indices)
        ):
            raise ValueError(f"PC-CFE group {key} changed source, size, or supported classes")

    eligible = None if absolute_eligible is None else np.asarray(absolute_eligible, dtype=bool)
    if eligible is not None and eligible.ndim != 1:
        raise ValueError("absolute_eligible must be a one-dimensional row mask")
    order = list(true_by_key)
    random.Random(seed).shuffle(order)
    updates: list[OptimizerUpdate] = []
    for start in range(0, len(order), groups_per_update):
        keys = tuple(order[start : start + groups_per_update])
        absolute_row_groups: list[tuple[int, ...]] = []
        conditional_row_groups: list[tuple[int, ...]] = []
        for key in keys:
            true_rows = true_by_key[key].row_indices
            if eligible is None:
                absolute_rows = tuple(true_rows)
            else:
                if true_rows and max(true_rows) >= len(eligible):
                    raise ValueError("absolute_eligible mask is shorter than a prompt row index")
                absolute_rows = tuple(row for row in true_rows if eligible[row])
            absolute_row_groups.append(absolute_rows)
            conditional_row_groups.append(tuple(pc_by_key[key].row_indices))
        updates.append(
            OptimizerUpdate(
                group_keys=keys,
                absolute_row_groups=tuple(absolute_row_groups),
                conditional_row_groups=tuple(conditional_row_groups),
            )
        )
    return updates


def compute_equal_class_d2_weights(
    labels: Sequence[str | int],
    source_groups: Sequence[str],
    *,
    eligible: Sequence[bool] | None = None,
    official_to_external_ratio: float = 2.0,
) -> np.ndarray:
    """Globally normalized equal-class weights with a 2:1 official/external split."""
    if len(labels) != len(source_groups):
        raise ValueError("labels and source_groups must have equal length")
    n = len(labels)
    keep = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if keep.shape != (n,):
        raise ValueError("eligible mask has wrong shape")
    label_ids = np.asarray(
        [LABEL_TO_IDX[label] if isinstance(label, str) else int(label) for label in labels],
        dtype=np.int64,
    )
    weights = np.zeros(n, dtype=np.float64)
    if not bool(keep.any()):
        return weights
    selected = np.flatnonzero(keep)
    selected_labels = [LABELS[index] for index in label_ids[selected]]
    selected_sources = np.asarray(source_groups, dtype=object)[selected].astype(str).tolist()
    d2_weights = compute_d2_class_weights(
        selected_labels,
        selected_sources,
        official_to_external_ratio=official_to_external_ratio,
    )
    weights[selected] = d2_weights / d2_weights.sum()
    return weights


def pc_cfe_loss(
    u: Tensor,
    labels: Tensor,
    group_class_indices: Sequence[int] | Tensor,
    row_weights: Tensor | None = None,
) -> Tensor:
    """Conditional CE over only the classes present in a prompt group.

    Coordinates are gathered from unnormalized ``u`` before centering. No absent
    class coordinate is read, so its direct logit gradient is exactly zero.
    """
    if u.ndim != 2 or u.shape[1] != NUM_CLASSES:
        raise ValueError(f"u must have shape [rows, {NUM_CLASSES}]")
    if len(labels) != u.shape[0]:
        raise ValueError("labels must have one item per row")
    class_idx = torch.as_tensor(group_class_indices, dtype=torch.long, device=u.device)
    if class_idx.numel() == 0 or class_idx.unique().numel() != class_idx.numel():
        raise ValueError("group_class_indices must be a non-empty unique class set")
    selected = u.index_select(1, class_idx)
    centered = selected - selected.mean(dim=0, keepdim=True)
    local_lookup = torch.full((NUM_CLASSES,), -1, dtype=torch.long, device=u.device)
    local_lookup[class_idx] = torch.arange(class_idx.numel(), device=u.device)
    targets = local_lookup[labels.to(dtype=torch.long, device=u.device)]
    if torch.any(targets < 0):
        raise ValueError("A group label is absent from its own supported class set")
    per_row = F.cross_entropy(centered, targets, reduction="none")
    if row_weights is None:
        return per_row.mean()
    if row_weights.shape != per_row.shape:
        raise ValueError("row_weights must have one value per group row")
    return torch.sum(per_row * row_weights.to(device=u.device, dtype=per_row.dtype))


def absolute_complete_ce_loss(
    z: Tensor,
    u: Tensor,
    labels: Tensor,
    row_weights: Tensor,
) -> Tensor:
    """The complete-prompt CE share, excluding every zero-weight/non-complete row."""
    if z.shape != u.shape or z.ndim != 2 or z.shape[1] != NUM_CLASSES:
        raise ValueError(f"z and u must have matching [rows, {NUM_CLASSES}] shape")
    if labels.shape != (z.shape[0],) or row_weights.shape != (z.shape[0],):
        raise ValueError("labels and row_weights must have one value per complete-CE row")
    weights = row_weights.to(device=z.device, dtype=torch.float32)
    active = weights > 0
    if not bool(active.any()):
        return z.sum() * 0.0
    z_active = z[active].float()
    u_active = u[active].float()
    labels_active = labels.to(device=z.device, dtype=torch.long)[active]
    weights_active = weights[active]
    ell = mass_preserving_logits_from_u(z_active, u_active)
    flat_ce = F.cross_entropy(z_active, labels_active, reduction="none")
    sibling_ce = F.cross_entropy(ell, labels_active, reduction="none")
    complete_ce = torch.sum(weights_active * (0.5 * flat_ce + 0.5 * sibling_ce))
    return 0.5 * complete_ce


def group_training_loss(
    z: Tensor,
    u: Tensor,
    labels: Tensor,
    group_class_indices: Sequence[int] | Tensor,
    *,
    absolute_row_weights: Tensor | None = None,
    conditional_row_weights: Tensor | None = None,
) -> Tensor:
    """One prompt's contribution to the equal-share complete CE + PC-CFE objective."""
    if z.shape != u.shape or z.ndim != 2 or z.shape[1] != NUM_CLASSES:
        raise ValueError(f"z and u must have matching [rows, {NUM_CLASSES}] shape")
    labels = labels.to(dtype=torch.long, device=z.device)
    ell = mass_preserving_logits_from_u(z, u)
    abs_loss = z.sum() * 0.0
    if absolute_row_weights is not None:
        abs_w = absolute_row_weights.to(device=z.device, dtype=torch.float32)
        if abs_w.shape != (len(labels),):
            raise ValueError("absolute_row_weights must have one value per group row")
        if torch.any(abs_w != 0):
            z_ce = F.cross_entropy(z.float(), labels, reduction="none")
            ell_ce = F.cross_entropy(ell, labels, reduction="none")
            abs_loss = 0.5 * torch.sum(abs_w * (0.5 * z_ce + 0.5 * ell_ce))
    pc_loss = pc_cfe_loss(u, labels, group_class_indices, conditional_row_weights)
    return abs_loss + 0.5 * pc_loss


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        active_device = torch.cuda.current_device()
        state["cuda_device"] = active_device
        state["cuda"] = torch.cuda.get_rng_state(active_device)
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device=state["cuda_device"])


def _seed_torch_active(seed: int) -> None:
    """Seed CPU and the process's current CUDA device without touching other GPUs."""
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def _default_forward(model: nn.Module, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    output = model(**batch)
    if not isinstance(output, (tuple, list)) or len(output) != 2:
        raise TypeError("Astra model forward must return (z, u)")
    return output[0], output[1]


def two_pass_group_backward(
    model: nn.Module,
    microbatches: Sequence[Mapping[str, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    forward_fn: Callable[[nn.Module, Mapping[str, Tensor]], tuple[Tensor, Tensor]] = _default_forward,
    gradient_scale: float = 1.0,
) -> float:
    """Exact two-pass group gradient cache with per-microbatch RNG replay.

    Pass one stores only detached logits and RNG states. Pass two replays each
    microbatch from its captured state and backpropagates cached ``dL/dz`` and
    ``dL/du``. Existing parameter gradients are accumulated, allowing two groups
    to contribute before one optimizer step.
    """
    if not microbatches:
        raise ValueError("A prompt group must contain at least one microbatch")
    rng_states: list[dict[str, Any]] = []
    z_chunks: list[Tensor] = []
    u_chunks: list[Tensor] = []
    with torch.no_grad():
        for batch in microbatches:
            rng_states.append(_capture_rng_state())
            z, u = forward_fn(model, batch)
            z_chunks.append(z.detach())
            u_chunks.append(u.detach())
    z_leaf = torch.cat(z_chunks, dim=0).detach().requires_grad_(True)
    u_leaf = torch.cat(u_chunks, dim=0).detach().requires_grad_(True)
    loss = loss_fn(z_leaf, u_leaf)
    grad_z, grad_u = torch.autograd.grad(
        loss * float(gradient_scale),
        (z_leaf, u_leaf),
        allow_unused=True,
    )
    if grad_z is None:
        grad_z = torch.zeros_like(z_leaf)
    if grad_u is None:
        grad_u = torch.zeros_like(u_leaf)
    if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(grad_z).all()) or not bool(torch.isfinite(grad_u).all()):
        raise FloatingPointError("Non-finite loss or cached logit gradient")
    offset = 0
    for batch, z_detached, rng_state in zip(microbatches, z_chunks, rng_states):
        _restore_rng_state(rng_state)
        z, u = forward_fn(model, batch)
        width = z_detached.shape[0]
        torch.autograd.backward(
            (z, u),
            (grad_z[offset : offset + width], grad_u[offset : offset + width]),
        )
        offset += width
    return float(loss.detach().cpu().item())


def full_group_autograd_backward(
    model: nn.Module,
    microbatches: Sequence[Mapping[str, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    forward_fn: Callable[[nn.Module, Mapping[str, Tensor]], tuple[Tensor, Tensor]] = _default_forward,
) -> float:
    """Reference single-objective autograd retaining every group's microbatch graph."""
    chunks_z: list[Tensor] = []
    chunks_u: list[Tensor] = []
    for batch in microbatches:
        z, u = forward_fn(model, batch)
        chunks_z.append(z)
        chunks_u.append(u)
    loss = loss_fn(torch.cat(chunks_z, dim=0), torch.cat(chunks_u, dim=0))
    loss.backward()
    return float(loss.detach().cpu().item())


def verify_two_pass_gradient_parity(
    model: nn.Module,
    microbatches: Sequence[Mapping[str, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    forward_fn: Callable[[nn.Module, Mapping[str, Tensor]], tuple[Tensor, Tensor]] = _default_forward,
    seed: int = DEFAULT_SEED,
    tolerance: float = 1e-5,
) -> dict[str, float]:
    """Compare full-group and cached parameter gradients, including active dropout."""
    initial_rng = _capture_rng_state()
    model.zero_grad(set_to_none=True)
    _seed_torch_active(seed)
    start = _capture_rng_state()
    full_group_autograd_backward(model, microbatches, loss_fn, forward_fn=forward_fn)
    full_grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }
    model.zero_grad(set_to_none=True)
    _restore_rng_state(start)
    two_pass_group_backward(model, microbatches, loss_fn, forward_fn=forward_fn)
    cached_grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }
    _restore_rng_state(initial_rng)
    if full_grads.keys() != cached_grads.keys():
        raise AssertionError("Full and cached gradient parameter sets differ")
    maximum = 0.0
    for name in full_grads:
        difference = (full_grads[name] - cached_grads[name]).abs().max().item()
        maximum = max(maximum, float(difference))
    if not math.isfinite(maximum) or maximum > tolerance:
        raise AssertionError(f"Two-pass gradient mismatch {maximum:.3g} > {tolerance:.3g}")
    model.zero_grad(set_to_none=True)
    return {"max_abs_gradient_diff": maximum, "tolerance": tolerance}


def _tokenize_texts(texts: Sequence[str], tokenizer: Any, max_length: int = MAX_LENGTH) -> list[list[int]]:
    token_rows: list[list[int]] = []
    for text in texts:
        encoded = tokenizer(
            str(text),
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=True,
        )
        ids = list(encoded["input_ids"])
        if not ids:
            ids = [int(tokenizer.eos_token_id or tokenizer.pad_token_id or 0)]
        token_rows.append(ids)
    return token_rows


def _collate_rows(row_indices: Sequence[int], token_rows: Sequence[Sequence[int]], pad_id: int, device: torch.device) -> dict[str, Tensor]:
    width = max(len(token_rows[index]) for index in row_indices)
    ids = torch.full((len(row_indices), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, index in enumerate(row_indices):
        values = torch.as_tensor(token_rows[index], dtype=torch.long)
        ids[row, : len(values)] = values
        mask[row, : len(values)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def _row_indices_microbatches(
    row_indices: Sequence[int],
    token_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    microbatch_size: int,
) -> tuple[list[dict[str, Tensor]], tuple[int, ...]]:
    if not row_indices:
        raise ValueError("Cannot build microbatches for an empty row set")
    if len(set(row_indices)) != len(row_indices):
        raise ValueError("A cached forward row set must not contain duplicates")
    order = tuple(sorted(row_indices, key=lambda i: (len(token_rows[i]), i)))
    batches = [
        _collate_rows(order[start : start + microbatch_size], token_rows, pad_id, device)
        for start in range(0, len(order), microbatch_size)
    ]
    return batches, order


def _group_microbatches(
    group: PromptGroup,
    token_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    microbatch_size: int,
) -> tuple[list[dict[str, Tensor]], tuple[int, ...]]:
    return _row_indices_microbatches(
        group.row_indices,
        token_rows,
        pad_id=pad_id,
        device=device,
        microbatch_size=microbatch_size,
    )


def _rng_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    _seed_torch_active(seed)


def trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def save_adapter_head(model: nn.Module, path: pathlib.Path) -> None:
    """Write only trainable adapter/head tensors in safetensors format."""
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(trainable_state_dict(model), str(path), metadata={"format": "r07-astra-sibling-adapter-v1"})


def load_adapter_head(model: nn.Module, path: pathlib.Path) -> None:
    """Safely load and shape-check adapter/head tensors without pickle."""
    from safetensors.torch import load_file

    saved = load_file(str(path), device="cpu")
    expected = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(saved) != set(expected):
        raise ValueError(
            f"Checkpoint parameter mismatch; missing={sorted(set(expected)-set(saved))}, "
            f"extra={sorted(set(saved)-set(expected))}"
        )
    with torch.no_grad():
        for name, parameter in expected.items():
            tensor = saved[name]
            if tuple(tensor.shape) != tuple(parameter.shape):
                raise ValueError(f"Checkpoint shape mismatch for {name}")
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))


def _single_passage_outputs(
    model: nn.Module,
    token_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate each passage independently; return z, ell and residual-off probs."""
    model.eval()
    z_rows: list[np.ndarray] = []
    ell_rows: list[np.ndarray] = []
    flat_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for index in range(len(token_rows)):
            batch = _collate_rows((index,), token_rows, pad_id, device)
            z, u = model(**batch)
            ell = mass_preserving_logits_from_u(z, u)
            z_np = z[0].float().cpu().numpy().astype(np.float64)
            ell_np = ell[0].float().cpu().numpy().astype(np.float64)
            z_rows.append(z_np)
            ell_rows.append(ell_np)
            flat_rows.append(torch.softmax(z[0].float(), dim=-1).cpu().numpy().astype(np.float64))
    return np.stack(z_rows), np.stack(ell_rows), np.stack(flat_rows)


def predict_single_passages(
    model: nn.Module,
    token_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    use_sibling_residual: bool = True,
) -> np.ndarray:
    """Replay one passage at a time with either residual-on or flat residual-off."""
    z, ell, flat = _single_passage_outputs(model, token_rows, pad_id=pad_id, device=device)
    if use_sibling_residual:
        shifted = ell - ell.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / exps.sum(axis=1, keepdims=True)
    return flat


def _margin_rows(
    frame: pd.DataFrame,
    z: np.ndarray,
    ell: np.ndarray,
    fold: int,
    epoch: int,
    stage: str,
) -> pd.DataFrame:
    labels = np.asarray([LABEL_TO_IDX[str(label)] for label in frame["model"]], dtype=np.int64)
    def margins(logits: np.ndarray) -> np.ndarray:
        true = logits[np.arange(len(labels)), labels]
        masked = logits.copy()
        masked[np.arange(len(labels)), labels] = -np.inf
        return true - masked.max(axis=1)
    return pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "fold": fold,
            "epoch": epoch,
            "stage": stage,
            "z_margin": margins(z),
            "ell_margin": margins(ell),
        }
    )


def _margin_summary(margins: pd.DataFrame) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for column in ("z_margin", "ell_margin"):
        values = margins[column].to_numpy(dtype=np.float64)
        summary[column] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p10": float(np.quantile(values, 0.10)),
            "p90": float(np.quantile(values, 0.90)),
        }
    return summary


def _weight_audit(frame: pd.DataFrame, weights: np.ndarray) -> dict[str, Any]:
    """Record realized objective mass by source and class for a fit."""
    labels = frame["model"].astype(str).to_numpy()
    sources = frame["source_group"].astype(str).to_numpy()
    per_class: dict[str, Any] = {}
    unique_sources = sorted(set(sources.tolist()))
    for label in LABELS:
        mask = labels == label
        mass_by_source = {
            source: float(weights[mask & (sources == source)].sum())
            for source in unique_sources
        }
        total = float(weights[mask].sum())
        external_mass = sum(value for source, value in mass_by_source.items() if source != "official")
        per_class[label] = {
            "total_mass": total,
            "source_mass": mass_by_source,
            "official_to_external_ratio": (
                mass_by_source.get("official", 0.0) / external_mass if external_mass > 0 else None
            ),
        }
    return {
        "total_mass": float(weights.sum()),
        "source_mass": {
            source: float(weights[sources == source].sum()) for source in unique_sources
        },
        "per_class": per_class,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


def _write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_admission_provenance(
    root: pathlib.Path,
    datasets: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify admitted P1/P2 source files and record row-local text digests.

    This function only hashes the curated Dev-50, P1, and P2 assets named below;
    it never opens the protected official train file or any holdout/Lockbox asset.
    """
    manifest_path = root / "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
        raise ValueError("P1/P2 admission manifest is not admitted for local research")
    if manifest.get("no_submission_authorized") is not True:
        raise ValueError("P1/P2 admission manifest has an unexpected submission scope")
    artifacts = {str(item.get("name")): item for item in manifest.get("artifacts", [])}
    expected = {
        "p1": ("P1", "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"),
        "p2": ("P2", "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet"),
    }
    data_sources: dict[str, Any] = {}
    all_ids: set[str] = set()
    text_hashes_by_source: dict[str, set[str]] = {}
    for source, (artifact_name, relative_path) in expected.items():
        artifact = artifacts.get(artifact_name)
        if artifact is None or artifact.get("path", artifact.get("source_path")) != relative_path:
            raise ValueError(f"Admission manifest path mismatch for {artifact_name}")
        path = root / relative_path
        expected_sha = str(artifact.get("sha256", artifact.get("source_sha256", "")))
        actual_sha = _sha256(path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"Curated {artifact_name} SHA-256 mismatch")
        frame = datasets[source]
        if len(frame) != int(artifact.get("admitted_rows", artifact.get("source_rows", -1))):
            raise ValueError(f"Curated {artifact_name} row count differs from its admission manifest")
        source_ids = frame["id"].astype(str).tolist()
        if len(source_ids) != len(set(source_ids)):
            raise ValueError(f"Duplicate row IDs in admitted {artifact_name} data")
        collision = all_ids.intersection(source_ids)
        if collision:
            raise ValueError(f"Duplicate row IDs across R07 sources: {len(collision)}")
        all_ids.update(source_ids)
        row_digests = {
            row_id: hashlib.sha256(str(text).encode("utf-8")).hexdigest()
            for row_id, text in zip(source_ids, frame["text"].astype(str).tolist())
        }
        text_hashes = set(row_digests.values())
        text_hashes_by_source[source] = text_hashes
        aggregate = hashlib.sha256(
            "\n".join(f"{row_id}\t{row_digests[row_id]}" for row_id in sorted(row_digests)).encode("utf-8")
        ).hexdigest()
        data_sources[source] = {
            "path": relative_path,
            "file_sha256": actual_sha,
            "rows": len(frame),
            "unique_row_ids": len(set(source_ids)),
            "unique_text_hashes": len(text_hashes),
            "text_sha256_aggregate": aggregate,
        }

    p2_artifact = artifacts["P2"]
    p2_summary = root / str(p2_artifact.get("row_audit_summary_path", ""))
    p2_summary_expected = str(p2_artifact.get("row_audit_summary_sha256", ""))
    if p2_summary_expected and _sha256(p2_summary) != p2_summary_expected:
        raise ValueError("P2 row-audit summary SHA-256 mismatch")

    dev_path = root / "data/curated/NTL-R06/r06_dev50_projection.parquet"
    dev = datasets["dev"]
    dev_ids = dev["id"].astype(str).tolist()
    if len(dev_ids) != len(set(dev_ids)) or all_ids.intersection(dev_ids):
        raise ValueError("Duplicate row IDs in Dev-50 or across admitted sources")
    dev_row_digests = {
        row_id: hashlib.sha256(str(text).encode("utf-8")).hexdigest()
        for row_id, text in zip(dev_ids, dev["text"].astype(str).tolist())
    }
    dev_text_hashes = set(dev_row_digests.values())
    data_sources["dev"] = {
        "path": "data/curated/NTL-R06/r06_dev50_projection.parquet",
        "file_sha256": _sha256(dev_path),
        "rows": len(dev),
        "unique_row_ids": len(set(dev_ids)),
        "unique_text_hashes": len(dev_text_hashes),
        "text_sha256_aggregate": hashlib.sha256(
            "\n".join(f"{row_id}\t{dev_row_digests[row_id]}" for row_id in sorted(dev_row_digests)).encode("utf-8")
        ).hexdigest(),
    }
    overlap_counts = {
        "p1_p2": len(text_hashes_by_source["p1"] & text_hashes_by_source["p2"])
    }
    # Include Dev in the row-text duplicate audit after external data validation.
    overlap_counts["p1_dev"] = len(text_hashes_by_source["p1"] & dev_text_hashes)
    overlap_counts["p2_dev"] = len(text_hashes_by_source["p2"] & dev_text_hashes)
    return {
        "admission_manifest_sha256": _sha256(manifest_path),
        "admission_status": manifest["admission_status"],
        "sources": data_sources,
        "duplicate_row_id_count": 0,
        "cross_source_text_hash_overlap_counts": overlap_counts,
    }


def _new_run_directory(name: str) -> pathlib.Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    path = pathlib.Path("runs/NTL-R07/astra1") / name / f"run-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _make_optimizer(model: AstraSiblingModel) -> torch.optim.AdamW:
    adapter_params = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ("lora_A" in name or "lora_B" in name)
    ]
    head_params = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    return torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": 1e-4, "lr_scale": 1.0},
            {"params": head_params, "lr": 3e-4, "lr_scale": 3.0},
        ],
        weight_decay=0.01,
    )


def _stage_lr_factor(step: int, total_steps: int, warmup_fraction: float = 0.10) -> float:
    if total_steps <= 0:
        return 0.0
    warmup = max(1, int(math.ceil(total_steps * warmup_fraction)))
    if step <= warmup:
        return step / warmup
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup))


def _complete_rows(frame: pd.DataFrame, groups: Sequence[PromptGroup]) -> np.ndarray:
    mask = np.zeros(len(frame), dtype=bool)
    for group in groups:
        if group.source_group in ("official", "p1") and len(group.class_indices) == NUM_CLASSES:
            mask[np.asarray(group.row_indices, dtype=np.int64)] = True
    return mask


def _absolute_objective_closure(
    frame: pd.DataFrame,
    row_order: Sequence[int],
    abs_weights: np.ndarray,
) -> Callable[[Tensor, Tensor], Tensor]:
    labels_np = np.asarray(
        [LABEL_TO_IDX[str(frame.iloc[index]["model"])] for index in row_order], dtype=np.int64
    )
    abs_np = abs_weights[np.asarray(row_order, dtype=np.int64)]

    def objective(z: Tensor, u: Tensor) -> Tensor:
        labels = torch.as_tensor(labels_np, dtype=torch.long, device=z.device)
        abs_w = torch.as_tensor(abs_np, dtype=torch.float32, device=z.device)
        return absolute_complete_ce_loss(z, u, labels, abs_w)

    return objective


def _pc_objective_closure(
    frame: pd.DataFrame,
    row_order: Sequence[int],
    pc_weights: np.ndarray,
) -> Callable[[Tensor, Tensor], Tensor]:
    labels_np = np.asarray(
        [LABEL_TO_IDX[str(frame.iloc[index]["model"])] for index in row_order], dtype=np.int64
    )
    pc_np = pc_weights[np.asarray(row_order, dtype=np.int64)]
    classes = tuple(sorted(set(labels_np.tolist())))

    def objective(_z: Tensor, u: Tensor) -> Tensor:
        labels = torch.as_tensor(labels_np, dtype=torch.long, device=u.device)
        weights = torch.as_tensor(pc_np, dtype=torch.float32, device=u.device)
        return 0.5 * pc_cfe_loss(u, labels, classes, weights)

    return objective


def _group_rng_seed(base_seed: int, stage: str, epoch: int, update: int, key: str, term: str) -> int:
    payload = f"{base_seed}|{stage}|{epoch}|{update}|{key}|{term}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def _process_group_update(
    model: AstraSiblingModel,
    optimizer: torch.optim.Optimizer,
    frame: pd.DataFrame,
    true_groups: Sequence[PromptGroup],
    pc_groups: Sequence[PromptGroup],
    update: OptimizerUpdate,
    token_rows: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    microbatch_size: int,
    abs_weights: np.ndarray,
    pc_weights: np.ndarray,
    global_scale: float,
    rng_seed: int,
    epoch: int,
    update_number: int,
    stage_name: str,
) -> dict[str, Any]:
    optimizer.zero_grad(set_to_none=True)
    true_by_key = {group.key: group for group in true_groups}
    pc_by_key = {group.key: group for group in pc_groups}
    absolute_losses: list[float] = []
    pc_losses: list[float] = []

    # Absolute CE always uses true prompt rows. Each group gets the same sorted
    # microbatches and deterministic dropout seed in matched and shuffled arms.
    for key, row_indices in zip(update.group_keys, update.absolute_row_groups):
        if not row_indices:
            continue
        batches, row_order = _row_indices_microbatches(
            row_indices,
            token_rows,
            pad_id=pad_id,
            device=device,
            microbatch_size=microbatch_size,
        )
        if not set(row_order).issubset(true_by_key[key].row_indices):
            raise ValueError(f"Absolute CE rows escaped true prompt group {key}")
        objective = _absolute_objective_closure(frame, row_order, abs_weights)
        _seed_torch_active(_group_rng_seed(rng_seed, stage_name, epoch, update_number, key, "absolute"))
        absolute_losses.append(
            two_pass_group_backward(
                model,
                batches,
                objective,
                gradient_scale=global_scale,
            )
        )

    # PC-CFE alone uses the arm-specific group membership. The global class/source
    # weights remain unchanged and are never renormalized within a prompt.
    for key, row_indices in zip(update.group_keys, update.conditional_row_groups):
        group = pc_by_key[key]
        if tuple(row_indices) != group.row_indices:
            raise ValueError(f"PC-CFE rows do not match scheduled group {key}")
        batches, row_order = _row_indices_microbatches(
            row_indices,
            token_rows,
            pad_id=pad_id,
            device=device,
            microbatch_size=microbatch_size,
        )
        objective = _pc_objective_closure(frame, row_order, pc_weights)
        _seed_torch_active(_group_rng_seed(rng_seed, stage_name, epoch, update_number, key, "pc_cfe"))
        pc_losses.append(
            two_pass_group_backward(
                model,
                batches,
                objective,
                gradient_scale=global_scale,
            )
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()) for parameter in trainable):
        raise FloatingPointError("Non-finite adapter/head gradient")
    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return {
        "absolute_loss_sum": float(sum(absolute_losses)),
        "pc_cfe_loss_sum": float(sum(pc_losses)),
        "group_loss_sum": float(sum(absolute_losses) + sum(pc_losses)),
        "absolute_group_count": len(absolute_losses),
        "pc_cfe_group_count": len(pc_losses),
    }


def _epoch_margin_snapshot(
    model: AstraSiblingModel,
    frame: pd.DataFrame,
    token_rows: Sequence[Sequence[int]],
    *,
    tokenizer: Any,
    device: torch.device,
    fold: int,
    epoch: int,
    stage: str,
) -> pd.DataFrame:
    z, ell, _ = _single_passage_outputs(
        model,
        token_rows,
        pad_id=int(tokenizer.pad_token_id),
        device=device,
    )
    return _margin_rows(frame, z, ell, fold, epoch, stage)


def _run_stage(
    model: AstraSiblingModel,
    optimizer: torch.optim.Optimizer,
    frame: pd.DataFrame,
    true_groups: Sequence[PromptGroup],
    pc_groups: Sequence[PromptGroup],
    token_rows: Sequence[Sequence[int]],
    *,
    tokenizer: Any,
    device: torch.device,
    microbatch_size: int,
    epochs: int,
    base_lr_multiplier: float = 1.0,
    max_updates: int | None = None,
    fold: int = -1,
    stage_name: str = "full",
    margin_epochs: Iterable[int] = (),
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    if not true_groups or not pc_groups:
        raise ValueError("Cannot train an empty prompt group collection")
    if len(true_groups) != len(pc_groups):
        raise ValueError("True and PC-CFE group collections must have equal size")
    frame_reset = frame.reset_index(drop=True)
    complete_mask = _complete_rows(frame_reset, true_groups)
    labels = frame_reset["model"].astype(str).tolist()
    sources = frame_reset["source_group"].astype(str).tolist()
    abs_weights = compute_equal_class_d2_weights(labels, sources, eligible=complete_mask)
    pc_weights = compute_equal_class_d2_weights(labels, sources)
    steps_per_epoch = math.ceil(len(true_groups) / 2)
    total_steps = epochs * steps_per_epoch
    if max_updates is not None:
        total_steps = min(total_steps, max_updates)
    history: list[dict[str, Any]] = []
    margin_frames: list[pd.DataFrame] = []
    completed = 0
    model.train()
    margin_epoch_set = set(margin_epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        updates = build_optimizer_update_schedule(
            true_groups,
            pc_groups,
            seed=DEFAULT_SEED + epoch + fold,
            absolute_eligible=abs_weights > 0,
            groups_per_update=2,
        )
        epoch_groups = 0
        for update in updates:
            if max_updates is not None and completed >= max_updates:
                break
            completed += 1
            factor = _stage_lr_factor(completed, total_steps)
            # Explicitly preserve the two base rates, scaled by stage and linear schedule.
            optimizer.param_groups[0]["lr"] = 1e-4 * base_lr_multiplier * factor
            optimizer.param_groups[1]["lr"] = 3e-4 * base_lr_multiplier * factor
            update_losses = _process_group_update(
                model,
                optimizer,
                frame_reset,
                true_groups,
                pc_groups,
                update,
                token_rows,
                pad_id=int(tokenizer.pad_token_id),
                device=device,
                microbatch_size=microbatch_size,
                abs_weights=abs_weights,
                pc_weights=pc_weights,
                global_scale=len(true_groups) / len(update.group_keys),
                rng_seed=DEFAULT_SEED + fold,
                epoch=epoch,
                update_number=completed,
                stage_name=stage_name,
            )
            epoch_groups += len(update.group_keys)
            history.append(
                {
                    "stage": stage_name,
                    "epoch": epoch,
                    "optimizer_update": completed,
                    "groups_in_update": len(update.group_keys),
                    "true_group_keys": list(update.group_keys),
                    "absolute_ce_rows": sum(len(rows) for rows in update.absolute_row_groups),
                    "pc_cfe_rows": sum(len(rows) for rows in update.conditional_row_groups),
                    "lr_adapter": optimizer.param_groups[0]["lr"],
                    "lr_head": optimizer.param_groups[1]["lr"],
                    **update_losses,
                }
            )
        if epoch in margin_epoch_set and epoch_groups:
            margin_frames.append(
                _epoch_margin_snapshot(
                    model,
                    frame_reset,
                    token_rows,
                    tokenizer=tokenizer,
                    device=device,
                    fold=fold,
                    epoch=epoch,
                    stage=stage_name,
                )
            )
        if max_updates is not None and completed >= max_updates:
            break
    return history, margin_frames


def _build_model(
    backbone_name: str,
    model_path: str,
    *,
    device: torch.device,
) -> tuple[AstraSiblingModel, Any, tuple[str, ...]]:
    backbone, tokenizer, kind, hidden_size = load_local_backbone(backbone_name, model_path, device=device)
    targets = inject_lora(backbone, kind, rank=LORA_RANK, alpha=LORA_ALPHA)
    model = AstraSiblingModel(backbone, hidden_size, backbone_kind=kind, lora_targets=targets).to(device)
    return model, tokenizer, targets


def _cold_reload_model(
    backbone_name: str,
    model_path: str,
    checkpoint: pathlib.Path,
    *,
    device: torch.device,
) -> tuple[AstraSiblingModel, Any, tuple[str, ...]]:
    model, tokenizer, targets = _build_model(backbone_name, model_path, device=device)
    load_adapter_head(model, checkpoint)
    model.eval()
    return model, tokenizer, targets


def _validate_cold_reload_parity(
    model: AstraSiblingModel,
    tokenizer: Any,
    frame: pd.DataFrame,
    token_rows: Sequence[Sequence[int]],
    *,
    backbone_name: str,
    model_path: str,
    checkpoint: pathlib.Path,
    device: torch.device,
) -> dict[str, Any]:
    base_on = predict_single_passages(
        model, token_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=True
    )
    base_off = predict_single_passages(
        model, token_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=False
    )
    repeat_on = predict_single_passages(
        model, token_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=True
    )
    repeat_off = predict_single_passages(
        model, token_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=False
    )
    # Repeat and order replay are passage-local; evaluate reversed order one passage at a time.
    reversed_rows = list(reversed(token_rows))
    reverse_on = predict_single_passages(
        model, reversed_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=True
    )[::-1]
    reverse_off = predict_single_passages(
        model, reversed_rows, pad_id=int(tokenizer.pad_token_id), device=device, use_sibling_residual=False
    )[::-1]
    reloaded, reload_tokenizer, _ = _cold_reload_model(
        backbone_name, model_path, checkpoint, device=device
    )
    reload_on = predict_single_passages(
        reloaded,
        token_rows,
        pad_id=int(reload_tokenizer.pad_token_id),
        device=device,
        use_sibling_residual=True,
    )
    reload_off = predict_single_passages(
        reloaded,
        token_rows,
        pad_id=int(reload_tokenizer.pad_token_id),
        device=device,
        use_sibling_residual=False,
    )
    maximum = max(
        float(np.max(np.abs(base_on - repeat_on))),
        float(np.max(np.abs(base_off - repeat_off))),
        float(np.max(np.abs(base_on - reverse_on))),
        float(np.max(np.abs(base_off - reverse_off))),
        float(np.max(np.abs(base_on - reload_on))),
        float(np.max(np.abs(base_off - reload_off))),
    )
    mismatches = int(np.count_nonzero(base_on.argmax(axis=1) != reload_on.argmax(axis=1)))
    mismatches += int(np.count_nonzero(base_off.argmax(axis=1) != reload_off.argmax(axis=1)))
    mismatches += int(np.count_nonzero(base_on.argmax(axis=1) != repeat_on.argmax(axis=1)))
    mismatches += int(np.count_nonzero(base_off.argmax(axis=1) != repeat_off.argmax(axis=1)))
    mismatches += int(np.count_nonzero(base_on.argmax(axis=1) != reverse_on.argmax(axis=1)))
    mismatches += int(np.count_nonzero(base_off.argmax(axis=1) != reverse_off.argmax(axis=1)))
    result = {
        "max_abs_diff": maximum,
        "argmax_mismatches": mismatches,
        "rows": len(frame),
        "passed": maximum <= 1e-4 and mismatches == 0,
    }
    if not result["passed"]:
        raise AssertionError(f"Cold reload/order parity failed: {result}")
    return result


def _prediction_frame(frame: pd.DataFrame, probabilities: np.ndarray, *, prefix: str = "prob_") -> pd.DataFrame:
    output = pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "model": frame["model"].astype(str).to_numpy(),
            "fold": frame["r06_dev_fold"].astype(int).to_numpy() if "r06_dev_fold" in frame else -1,
        }
    )
    for class_idx, label in enumerate(LABELS):
        output[f"{prefix}{label}"] = probabilities[:, class_idx]
    return output


def _probability_columns(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    return frame[[f"{prefix}{label}" for label in LABELS]].to_numpy(dtype=np.float64)


def _write_manifest(run_dir: pathlib.Path, config: Mapping[str, Any]) -> pathlib.Path:
    this_file = pathlib.Path(__file__)
    files = sorted(
        path for path in run_dir.iterdir() if path.is_file() and path.name != "artifact_manifest.json"
    )
    manifest = {
        "schema": "r07-astra-sibling-adapter-artifacts-v1",
        "files": {path.name: _sha256(path) for path in files},
        "code_sha256": _sha256(this_file),
        "config": dict(config),
        "classes": list(LABELS),
        **scope_metadata(),
    }
    target = run_dir / "artifact_manifest.json"
    _write_json(target, manifest)
    return target


def _fit_single_fold(args: argparse.Namespace, fold: int) -> pathlib.Path:
    if not torch.cuda.is_available():
        raise RuntimeError("R07-SR pilot/training is GPU-only; local CPU training is forbidden")
    device = torch.device("cuda")
    _rng_seed(DEFAULT_SEED + fold)
    datasets = verify_r06_split_and_load_datasets(pathlib.Path("."))
    data_provenance = _verify_admission_provenance(pathlib.Path("."), datasets)
    train_frame, val_frame = build_outer_fold_splits(
        datasets["dev"], datasets["p1"], datasets["p2"], fold, include_p1=True, include_p2=True
    )
    train_frame = train_frame.reset_index(drop=True)
    val_frame = val_frame.reset_index(drop=True)
    true_groups, pc_groups, immovable = build_prompt_groups(
        train_frame, arm=args.arm, seed=DEFAULT_SEED + fold
    )
    model, tokenizer, targets = _build_model(args.backbone, args.model_path, device=device)
    train_tokens = _tokenize_texts(train_frame["text"].astype(str).tolist(), tokenizer, MAX_LENGTH)
    val_tokens = _tokenize_texts(val_frame["text"].astype(str).tolist(), tokenizer, MAX_LENGTH)
    run_dir = _new_run_directory(f"{args.backbone}/fold-{fold}/{args.arm}")
    config = {
        "backbone": args.backbone,
        "model_path": args.model_path,
        "fold": fold,
        "arm": args.arm,
        "seed": DEFAULT_SEED + fold,
        "max_length": MAX_LENGTH,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_scale": LORA_SCALE,
        "lora_targets": list(targets),
        "microbatch_size": args.microbatch_size,
        "full_passes": 4,
        "official_refinement_passes": 1,
    }
    optimizer = _make_optimizer(model)
    complete_mask = _complete_rows(train_frame, true_groups)
    abs_weights = compute_equal_class_d2_weights(
        train_frame["model"].astype(str).tolist(),
        train_frame["source_group"].astype(str).tolist(),
        eligible=complete_mask,
    )
    pc_weights = compute_equal_class_d2_weights(
        train_frame["model"].astype(str).tolist(), train_frame["source_group"].astype(str).tolist()
    )
    abs_weight_audit = _weight_audit(train_frame, abs_weights)
    pc_weight_audit = _weight_audit(train_frame, pc_weights)
    full_history: list[dict[str, Any]] = []
    margin_frames: list[pd.DataFrame] = []
    history, snapshots = _run_stage(
        model,
        optimizer,
        train_frame,
        true_groups,
        pc_groups,
        train_tokens,
        tokenizer=tokenizer,
        device=device,
        microbatch_size=args.microbatch_size,
        epochs=4,
        base_lr_multiplier=1.0,
        fold=fold,
        stage_name="full",
        margin_epochs=(1, 2, 4),
    )
    full_history.extend(history)
    margin_frames.extend(snapshots)
    pre_checkpoint = run_dir / "adapter_head_pre_refine.safetensors"
    save_adapter_head(model, pre_checkpoint)
    pre_z, pre_ell, pre_flat = _single_passage_outputs(
        model, val_tokens, pad_id=int(tokenizer.pad_token_id), device=device
    )
    pre_on = _softmax_np(pre_ell)

    official_mask = train_frame["source_group"].astype(str).to_numpy() == "official"
    official_frame = train_frame.loc[official_mask].reset_index(drop=True)
    official_true_groups, official_pc_groups, official_immovable = build_prompt_groups(
        official_frame, arm=args.arm, seed=DEFAULT_SEED + fold + 10_000
    )
    official_tokens = [train_tokens[index] for index in np.flatnonzero(official_mask)]
    official_refinement_weights = compute_equal_class_d2_weights(
        official_frame["model"].astype(str).tolist(), official_frame["source_group"].astype(str).tolist()
    )
    # Group row indices are local to official_frame; the parallel token list is local too.
    refinement_history, refinement_margins = _run_stage(
        model,
        optimizer,
        official_frame,
        official_true_groups,
        official_pc_groups,
        official_tokens,
        tokenizer=tokenizer,
        device=device,
        microbatch_size=args.microbatch_size,
        epochs=1,
        base_lr_multiplier=0.2,
        fold=fold,
        stage_name="official_refinement",
        margin_epochs=(1,),
    )
    full_history.extend(refinement_history)
    margin_frames.extend(refinement_margins)
    final_checkpoint = run_dir / "adapter_head.safetensors"
    save_adapter_head(model, final_checkpoint)
    final_z, final_ell, final_flat = _single_passage_outputs(
        model, val_tokens, pad_id=int(tokenizer.pad_token_id), device=device
    )
    final_on = _softmax_np(final_ell)

    parity = _validate_cold_reload_parity(
        model,
        tokenizer,
        val_frame,
        val_tokens,
        backbone_name=args.backbone,
        model_path=args.model_path,
        checkpoint=final_checkpoint,
        device=device,
    )
    on_frame = _prediction_frame(val_frame, final_on)
    off_frame = _prediction_frame(val_frame, final_flat)
    on_pre = _prediction_frame(val_frame, pre_on, prefix="pre_refine_prob_")
    off_pre = _prediction_frame(val_frame, pre_flat, prefix="pre_refine_prob_")
    on_frame = on_frame.merge(on_pre.drop(columns=["model", "fold"]), on="id", validate="one_to_one")
    off_frame = off_frame.merge(off_pre.drop(columns=["model", "fold"]), on="id", validate="one_to_one")
    on_frame.to_parquet(run_dir / "oof_residual_on.parquet", index=False)
    off_frame.to_parquet(run_dir / "oof_residual_off.parquet", index=False)
    pre_frame = _prediction_frame(val_frame, pre_on, prefix="residual_on_prob_")
    pre_off = _prediction_frame(val_frame, pre_flat, prefix="residual_off_prob_")
    pre_frame = pre_frame.merge(pre_off.drop(columns=["model", "fold"]), on="id", validate="one_to_one")
    pre_frame.to_parquet(run_dir / "oof_pre_refine.parquet", index=False)
    if margin_frames:
        pd.concat(margin_frames, ignore_index=True).to_parquet(run_dir / "training_margins.parquet", index=False)
    metrics = {
        "fold": fold,
        "arm": args.arm,
        "config": config,
        "input_provenance": data_provenance,
        "group_counts": {
            "true_groups": len(true_groups),
            "pc_groups": len(pc_groups),
            "immovable_strata": immovable,
            "official_refinement_immovable_strata": official_immovable,
        },
        "objective_weight_audit": {
            "complete_prompt_ce": abs_weight_audit,
            "pc_cfe": pc_weight_audit,
            "official_refinement": _weight_audit(official_frame, official_refinement_weights),
            "weights_are_global_across_fit": True,
        },
        "token_exposures": {
            "rows_per_full_pass": len(train_frame),
            "tokens_per_full_pass": int(sum(map(len, train_tokens))),
            "full_pass_count": 4,
            "rows_full_stage": 4 * len(train_frame),
            "tokens_full_stage": 4 * int(sum(map(len, train_tokens))),
            "official_refinement_rows": len(official_frame),
            "official_refinement_tokens": int(sum(map(len, official_tokens))),
            "total_rows": 4 * len(train_frame) + len(official_frame),
            "total_tokens": 4 * int(sum(map(len, train_tokens))) + int(sum(map(len, official_tokens))),
        },
        "training_history": full_history,
        "training_margin_summaries": [
            {
                "epoch": int(group["epoch"].iloc[0]),
                "stage": str(group["stage"].iloc[0]),
                "summary": _margin_summary(group),
            }
            for _, group in pd.concat(margin_frames, ignore_index=True).groupby(["stage", "epoch"])
        ] if margin_frames else [],
        "residual_on_pre_refine": evaluate_oof_probabilities(val_frame, pre_on, name="pre_refine_residual_on"),
        "residual_off_pre_refine": evaluate_oof_probabilities(val_frame, pre_flat, name="pre_refine_residual_off"),
        "residual_on_post_refine": evaluate_oof_probabilities(val_frame, final_on, name="post_refine_residual_on"),
        "residual_off_post_refine": evaluate_oof_probabilities(val_frame, final_flat, name="post_refine_residual_off"),
        "cold_reload_single_passage_parity": parity,
        "family_mass_audit_max_abs_fp64": _family_mass_audit(final_z, final_ell),
        "optimizer_steps": len(full_history),
        **scope_metadata(),
    }
    _write_json(run_dir / "fold_metrics.json", metrics)
    _write_json(run_dir / "run_config.json", config)
    _write_manifest(run_dir, config)
    return run_dir


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _family_mass_audit(z: np.ndarray, ell: np.ndarray) -> float:
    z64 = torch.as_tensor(z, dtype=torch.float64)
    ell64 = torch.as_tensor(ell, dtype=torch.float64)
    pz = torch.softmax(z64, dim=-1)
    pell = torch.softmax(ell64, dim=-1)
    maximum = 0.0
    for indices in FAMILY_CLASS_INDICES.values():
        idx = torch.as_tensor(indices, dtype=torch.long)
        delta = (pz.index_select(1, idx).sum(1) - pell.index_select(1, idx).sum(1)).abs().max().item()
        maximum = max(maximum, float(delta))
    return maximum


def _select_length_strata(
    token_rows: Sequence[Sequence[int]],
    count: int = 32,
) -> list[int]:
    lengths = np.asarray([len(row) for row in token_rows], dtype=np.int64)
    quantiles = np.linspace(0.0, 1.0, count)
    selected: list[int] = []
    for q in quantiles:
        target = float(np.quantile(lengths, q))
        candidate = int(np.argmin(np.abs(lengths - target)))
        if candidate not in selected:
            selected.append(candidate)
    if len(selected) < count:
        for index in np.argsort(lengths):
            if int(index) not in selected:
                selected.append(int(index))
            if len(selected) == count:
                break
    return selected[:count]


def _run_pilot(args: argparse.Namespace) -> pathlib.Path:
    if not torch.cuda.is_available():
        raise RuntimeError("Astra-SR pilot is GPU-only; local CPU training is forbidden")
    device = torch.device("cuda")
    _rng_seed(DEFAULT_SEED)
    datasets = verify_r06_split_and_load_datasets(pathlib.Path("."))
    data_provenance = _verify_admission_provenance(pathlib.Path("."), datasets)
    p1 = datasets["p1"].reset_index(drop=True)
    groups_true, groups_pc, immovable = build_prompt_groups(p1, arm=args.arm, seed=DEFAULT_SEED)
    model, tokenizer, targets = _build_model(args.backbone, args.model_path, device=device)
    token_rows = _tokenize_texts(p1["text"].astype(str).tolist(), tokenizer, MAX_LENGTH)
    run_dir = _new_run_directory(f"{args.backbone}/pilot/{args.arm}")
    selected = _select_length_strata(token_rows, 32)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    timing_start = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for index in selected:
            batch = _collate_rows((index,), token_rows, int(tokenizer.pad_token_id), device)
            model(**batch)
    torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - timing_start
    model.train()

    first_group = max(
        groups_pc,
        key=lambda group: max(len(token_rows[index]) for index in group.row_indices),
    )
    complete_mask = _complete_rows(p1, groups_true)
    labels = p1["model"].astype(str).tolist()
    sources = p1["source_group"].astype(str).tolist()
    abs_weights = compute_equal_class_d2_weights(labels, sources, eligible=complete_mask)
    pc_weights = compute_equal_class_d2_weights(labels, sources)
    true_by_key = {group.key: group for group in groups_true}
    parity_true_group = true_by_key[first_group.key]
    absolute_rows = tuple(row for row in parity_true_group.row_indices if abs_weights[row] > 0)
    if not absolute_rows:
        parity_true_group = next(
            group for group in groups_true if any(abs_weights[row] > 0 for row in group.row_indices)
        )
        absolute_rows = tuple(row for row in parity_true_group.row_indices if abs_weights[row] > 0)
    abs_batches, abs_order = _row_indices_microbatches(
        absolute_rows,
        token_rows,
        pad_id=int(tokenizer.pad_token_id),
        device=device,
        microbatch_size=args.microbatch_size,
    )
    pc_batches, pc_order = _group_microbatches(
        first_group,
        token_rows,
        pad_id=int(tokenizer.pad_token_id),
        device=device,
        microbatch_size=args.microbatch_size,
    )
    parity = {
        "absolute_complete_ce": verify_two_pass_gradient_parity(
            model,
            abs_batches,
            _absolute_objective_closure(p1, abs_order, abs_weights),
            seed=DEFAULT_SEED + 17,
        ),
        "pc_cfe": verify_two_pass_gradient_parity(
            model,
            pc_batches,
            _pc_objective_closure(p1, pc_order, pc_weights),
            seed=DEFAULT_SEED + 18,
        ),
    }
    optimizer = _make_optimizer(model)
    adapter_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" in name
    }
    update_start = time.perf_counter()
    history, _ = _run_stage(
        model,
        optimizer,
        p1,
        groups_true,
        groups_pc,
        token_rows,
        tokenizer=tokenizer,
        device=device,
        microbatch_size=args.microbatch_size,
        epochs=max(1, math.ceil(8 / math.ceil(len(groups_pc) / 2))),
        max_updates=8,
        fold=-1,
        stage_name="p1_pilot",
    )
    torch.cuda.synchronize(device)
    update_seconds = time.perf_counter() - update_start
    peak_bytes = int(torch.cuda.max_memory_reserved(device))
    peak_gib = peak_bytes / (1024**3)
    displacement = max(
        (parameter.detach() - adapter_before[name]).abs().max().item()
        for name, parameter in model.named_parameters()
        if name in adapter_before
    )
    finite_gradients = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    losses = [row["group_loss_sum"] for row in history]
    pilot_checks = {
        "length_strata_rows": len(selected),
        "length_min": min(len(token_rows[index]) for index in selected),
        "length_median": int(np.median([len(token_rows[index]) for index in selected])),
        "length_max": max(len(token_rows[index]) for index in selected),
        "gradient_parity_group_key": first_group.key,
        "gradient_parity_group_rows": len(first_group.row_indices),
        "gradient_parity_group_max_tokens": max(len(token_rows[index]) for index in first_group.row_indices),
        "32_length_strata_forward_seconds": inference_seconds,
        "eight_grouped_updates_seconds": update_seconds,
        "peak_reserved_gib": peak_gib,
        "peak_reserved_limit_gib": 42.0,
        "gradient_cache_parity": parity,
        "finite_gradients": finite_gradients,
        "adapter_max_abs_displacement": float(displacement),
        "training_loss_first": float(losses[0]) if losses else None,
        "training_loss_last": float(losses[-1]) if losses else None,
        "training_updates": len(history),
        "immovable_strata": immovable,
    }
    _write_json(
        run_dir / "pilot_metrics.json",
        {
            "config": vars(args),
            "checks": pilot_checks,
            "training_history": history,
            "input_provenance": data_provenance,
            **scope_metadata(),
        },
    )
    if peak_gib > 42.0 or not finite_gradients or displacement <= 0.0:
        _write_manifest(run_dir, vars(args))
        raise RuntimeError(f"P1 resource/mechanism pilot failed its gate: {pilot_checks}")
    if args.p1_mechanism_pilot:
        _run_p1_mechanism_pilot(args, p1, tokenizer, run_dir, device)
    _write_manifest(run_dir, vars(args))
    return run_dir


def _run_p1_mechanism_pilot(
    args: argparse.Namespace,
    p1: pd.DataFrame,
    tokenizer: Any,
    parent_run_dir: pathlib.Path,
    device: torch.device,
) -> None:
    """Fit remaining P1 prompts and score a deterministic 20-prompt held-out set."""
    rng = np.random.default_rng(DEFAULT_SEED)
    prompt_keys = sorted(p1["prompt_key"].astype(str).unique())
    if len(prompt_keys) < 21:
        raise ValueError("P1 mechanism pilot requires at least 21 P1 prompts")
    heldout = set(rng.choice(prompt_keys, size=20, replace=False).tolist())
    train = p1[~p1["prompt_key"].astype(str).isin(heldout)].reset_index(drop=True)
    validation = p1[p1["prompt_key"].astype(str).isin(heldout)].reset_index(drop=True)
    _rng_seed(DEFAULT_SEED)
    model, model_tokenizer, lora_targets = _build_model(args.backbone, args.model_path, device=device)
    train_tokens = _tokenize_texts(train["text"].astype(str).tolist(), model_tokenizer, MAX_LENGTH)
    val_tokens = _tokenize_texts(validation["text"].astype(str).tolist(), model_tokenizer, MAX_LENGTH)
    true_groups, pc_groups, immovable = build_prompt_groups(train, arm=args.arm, seed=DEFAULT_SEED + 1)
    optimizer = _make_optimizer(model)
    history, _ = _run_stage(
        model,
        optimizer,
        train,
        true_groups,
        pc_groups,
        train_tokens,
        tokenizer=model_tokenizer,
        device=device,
        microbatch_size=args.microbatch_size,
        epochs=4,
        fold=-1,
        stage_name="p1_mechanism_fit",
    )
    # P1 training rows provide the low-rate final refinement, with no held-out rows.
    refine_true_groups, refine_groups, refine_immovable = build_prompt_groups(
        train, arm=args.arm, seed=DEFAULT_SEED + 10_001
    )
    refine_history, _ = _run_stage(
        model,
        optimizer,
        train,
        refine_true_groups,
        refine_groups,
        train_tokens,
        tokenizer=model_tokenizer,
        device=device,
        microbatch_size=args.microbatch_size,
        epochs=1,
        base_lr_multiplier=0.2,
        fold=-1,
        stage_name="p1_mechanism_refinement",
    )
    z, ell, flat = _single_passage_outputs(
        model, val_tokens, pad_id=int(model_tokenizer.pad_token_id), device=device
    )
    on = _softmax_np(ell)
    predictions_on = on.argmax(axis=1)
    predictions_off = flat.argmax(axis=1)
    target_ids = np.asarray([LABEL_TO_IDX[str(label)] for label in validation["model"]])
    result = {
        "heldout_prompt_keys": sorted(heldout),
        "heldout_prompts": len(heldout),
        "heldout_rows": len(validation),
        "residual_on_hits": int(np.sum(predictions_on == target_ids)),
        "residual_off_hits": int(np.sum(predictions_off == target_ids)),
        "incremental_hits": int(np.sum(predictions_on == target_ids) - np.sum(predictions_off == target_ids)),
        "family_mass_audit_max_abs_fp64": _family_mass_audit(z, ell),
        "immovable_strata": immovable,
        "refinement_immovable_strata": refine_immovable,
        "fit_updates": len(history),
        "refinement_updates": len(refine_history),
        "threshold_hits": 4,
        "mechanism_gate_passed": int(np.sum(predictions_on == target_ids) - np.sum(predictions_off == target_ids)) >= 4,
        "lora_targets": list(lora_targets),
    }
    _write_json(parent_run_dir / "p1_mechanism_pilot.json", result)
    frame = _prediction_frame(validation, on, prefix="residual_on_prob_")
    off_frame = _prediction_frame(validation, flat, prefix="residual_off_prob_")
    frame = frame.merge(off_frame.drop(columns=["model", "fold"]), on="id", validate="one_to_one")
    frame.to_parquet(parent_run_dir / "p1_mechanism_pilot_oof.parquet", index=False)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "train-fold", "train-all"), required=True)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--arm", choices=("matched", "shuffled"), default="matched")
    parser.add_argument(
        "--backbone",
        choices=("deberta-v3-large", "qwen3-8b-base"),
        default="deberta-v3-large",
    )
    parser.add_argument("--model-path", required=True, help="Cached local HF model directory")
    parser.add_argument("--microbatch-size", type=int, default=6)
    parser.add_argument("--p1-mechanism-pilot", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.microbatch_size < 1:
        raise SystemExit("--microbatch-size must be positive")
    if args.mode == "pilot":
        output = _run_pilot(args)
        print(output)
        return 0
    if args.p1_mechanism_pilot:
        raise SystemExit("--p1-mechanism-pilot is available only with --mode pilot")
    folds = range(5) if args.mode == "train-all" else (args.fold,)
    if args.mode == "train-fold" and args.fold is None:
        raise SystemExit("--fold is required for --mode train-fold")
    for fold in folds:
        output = _fit_single_fold(args, int(fold))
        print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover - remote execution entry point
    raise SystemExit(main())
