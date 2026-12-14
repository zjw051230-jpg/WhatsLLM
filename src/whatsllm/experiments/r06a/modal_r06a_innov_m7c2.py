"""Offline-safe Modal runner for R06A Innovation M7C-2 and its MLE control.

Local Python execution is intentionally limited to --dry-run-manifest. Model
loading, GPU work, Modal calls, and artifact production happen only in the
explicit Modal functions below.
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from whatsllm.experiments.r06a.m7c1_shared_trunk import SharedTrunkValueAdapter


APP_NAME = "whatsllm-r06a-innov-m7c2-l40s"
VOLUME_NAME = "whatsllm-r06-cache"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
BASE_MODEL = "Qwen/Qwen3-1.7B-Base"
MODEL_PATH = "/vol/models/qwen3-1.7b-base"
PROJECT_ROOT = Path(__file__).resolve().parents[4]

UPLOAD_RELATIVE_PATHS = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
)
CODE_DIRECTORY = "src/whatsllm"
UPLOAD_IGNORE = (
    "**/__pycache__/**", "**/*.pyc", "**/*.pt", "**/*.parquet", "**/*.csv",
    "**/*.npz", "**/*prompt_bank*", "**/*holdout*", "**/*lockbox*",
    "**/*train.csv*", "**/*secret*", "**/*.env", "**/.env", "**/*.modal.toml",
    "**/*modal.toml*",
    "**/*remote_gpu*",
)
IGNORED_SOURCE_SUFFIXES = {".pyc", ".pt", ".parquet", ".csv", ".npz"}
FORBIDDEN_FILENAME_MARKERS = (
    "train.csv", "holdout", "lockbox", "remote_gpu", ".modal.toml",
    ".env", "secret", "prompt_bank",
)

DISCRIM_RUN_RELATIVE = "runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s"
MLE_RUN_RELATIVE = "runs/NTL-R06A/M7C2_mle_control_127tok_l40s"
ARTIFACT_RELATIVE = "research/NTL-R06A/artifacts"

TAU = 0.05
ANCHOR_LAMBDA = 0.05
BETA_FAMILY = 0.01
BETA_CONTRAST = 0.04
RANK = 4
ALPHA = 4.0
SEQUENCE_LENGTH = 128
CONTENT_TOKENS = 127
POSITION_TILE = 32
CONDITION_GROUP = 3
PHYSICAL_BATCH = 8
GRAD_ACCUM = 4
EFFECTIVE_BATCH = PHYSICAL_BATCH * GRAD_ACCUM
EPOCHS = 1
BASE_LR = 1e-3
WARMUP_UPDATES = 7
GRAD_CLIP_NORM = 1.0
EXPECTED_SPLIT_ROWS = 900
EXPECTED_SPLIT_PROMPTS = 50
MAX_GPU_BYTES = 36_000_000_000
L40S_USD_PER_HOUR = 1.99
BILLING_RESERVE_MULTIPLIER = 1.15

MODAL_FUNCTION_OPTIONS: dict[str, dict[str, Any]] = {
    "cache_qwen3_1p7b_if_needed": {"cpu": 2.0, "memory": 8192, "timeout": 600},
    "run_m7c2_l40s": {"gpu": "L40S", "cpu": 4.0, "memory": 32768, "timeout": 2700},
    "run_m7c2_mle_control_l40s": {"gpu": "L40S", "cpu": 4.0, "memory": 32768, "timeout": 2700},
    "finalize_m7c2_cpu": {"cpu": 4.0, "memory": 8192, "timeout": 600},
}
for _options in MODAL_FUNCTION_OPTIONS.values():
    _options.update({
        "single_use_containers": True,
        "min_containers": 0,
        "scaledown_window": 2,
        "max_containers": 1,
    })


def _project_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _forbidden_filename(name: str) -> bool:
    folded = name.casefold()
    return any(marker in folded for marker in FORBIDDEN_FILENAME_MARKERS)


def _forbidden_path(path: Path) -> bool:
    return any(_forbidden_filename(part) for part in path.parts)


def _filtered_source_files(source_root: Path) -> list[Path]:
    root = PROJECT_ROOT.resolve()
    files: list[Path] = []
    for child in sorted(source_root.rglob("*")):
        if child.is_dir() or "__pycache__" in child.parts:
            continue
        resolved = child.resolve(strict=False)
        relative = resolved.relative_to(root)
        if relative.parts[:2] != ("src", "whatsllm"):
            raise ValueError("source symlink escapes the filtered src/whatsllm upload root")
        if child.suffix.casefold() in IGNORED_SOURCE_SUFFIXES or _forbidden_path(relative):
            continue
        files.append(resolved)
    return files


def validate_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Validate precisely six approved data files plus filtered src/whatsllm."""
    root = PROJECT_ROOT.resolve()
    allowed = {Path(value) for value in UPLOAD_RELATIVE_PATHS}
    included: set[Path] = set()
    normalized: list[Path] = []
    for supplied in paths:
        candidate = Path(supplied)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"upload path escapes the project root: {supplied}") from exc
        if _forbidden_path(relative):
            raise ValueError(f"forbidden filename in upload list: {relative.as_posix()}")
        if relative in allowed:
            if not candidate.is_file():
                raise FileNotFoundError(f"approved input is missing: {relative.as_posix()}")
            included.add(relative)
            normalized.append(candidate)
        elif relative == Path(CODE_DIRECTORY):
            if not candidate.is_dir():
                raise FileNotFoundError("filtered src/whatsllm source directory is missing")
            normalized.extend(_filtered_source_files(candidate))
        elif relative.parts[:2] == ("src", "whatsllm"):
            if not candidate.is_file():
                raise FileNotFoundError(f"source upload is not a file: {relative.as_posix()}")
            if "__pycache__" not in relative.parts and candidate.suffix.casefold() not in IGNORED_SOURCE_SUFFIXES:
                normalized.append(candidate)
        else:
            raise ValueError(f"unapproved upload path: {relative.as_posix()}")
    if included != allowed:
        missing = sorted(path.as_posix() for path in allowed - included)
        raise ValueError(f"upload must include all six approved data inputs; missing={missing}")
    for path in normalized:
        relative = path.resolve(strict=False).relative_to(root)
        if _forbidden_path(relative):
            raise ValueError(f"forbidden filename would be uploaded: {relative.as_posix()}")

    import pyarrow.parquet as pq

    projection = root / UPLOAD_RELATIVE_PATHS[0]
    table = pq.read_table(projection, columns=["id", "prompt_id"])
    metadata = pq.read_metadata(projection).metadata or {}
    split_sha = metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict")
    prompts = set(map(str, table["prompt_id"].to_pylist()))
    if table.num_rows != EXPECTED_SPLIT_ROWS or len(prompts) != EXPECTED_SPLIT_PROMPTS:
        raise ValueError("Dev-50 projection must contain exactly 900 rows and 50 prompts")
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("Dev-50 projection r06_split_sha256 differs from the frozen digest")
    split_path = root / UPLOAD_RELATIVE_PATHS[4]
    if _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise ValueError("r06_split_assignments.csv SHA-256 differs from the frozen digest")
    return sorted(set(normalized))


def _build_upload_path_list() -> list[Path]:
    return [_project_path(value) for value in UPLOAD_RELATIVE_PATHS] + [PROJECT_ROOT / CODE_DIRECTORY]


def dry_run_manifest() -> dict[str, Any]:
    return {
        "format": "r06a_innov_m7c2_modal_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        "model": {"repo_id": BASE_MODEL, "volume_path": MODEL_PATH},
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "approved_data_uploads": list(UPLOAD_RELATIVE_PATHS),
        "filtered_code_upload": CODE_DIRECTORY,
        "code_upload_ignored": list(UPLOAD_IGNORE),
        "architecture": {
            "layers": 28, "hidden_size": 2048, "v_proj_out_features": 1024,
            "vocab_size": 151936, "rank": RANK, "alpha": ALPHA,
            "trainable_parameters": 81920,
        },
        "sequence": {"content_tokens": CONTENT_TOKENS, "length": SEQUENCE_LENGTH},
        "optimizer": {
            "name": "AdamW", "lr": BASE_LR, "weight_decay": 0.0,
            "warmup_updates": WARMUP_UPDATES, "updates_per_fold": 124,
            "physical_batch": PHYSICAL_BATCH, "grad_accum": GRAD_ACCUM,
            "effective_batch": EFFECTIVE_BATCH, "epochs": EPOCHS,
        },
        "class_mass_weights": {
            "precision": "FP64",
            "official_to_external": "2:1 per class",
            "external_source_multipliers": {"P1": 1.0, "P2": 1.0},
            "sum": "N training passages",
        },
        "functions": MODAL_FUNCTION_OPTIONS,
        "no_local_modal_run": True,
        "no_local_model_load_or_training": True,
        "lockbox_access": False,
        "pickle_artifacts": False,
    }


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("direct Python execution supports only --dry-run-manifest")
    validated = validate_upload_whitelist(_build_upload_path_list())
    manifest = dry_run_manifest()
    manifest["validated_upload_file_count"] = len(validated)
    manifest["validated_upload_bytes"] = int(sum(path.stat().st_size for path in validated))
    print(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False))
    return 0


def _call_capture_trunk(executor: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    if hasattr(executor, "capture_trunk"):
        captured = executor.capture_trunk(input_ids, attention_mask)
    else:
        captured = executor._shared_hidden_and_kwargs(input_ids, attention_mask)
    if not isinstance(captured, (tuple, list)) or len(captured) != 3:
        raise TypeError("executor capture must return hidden states, positional args, and keyword args")
    hidden, args, kwargs = captured
    if not torch.is_tensor(hidden) or hidden.ndim != 3:
        raise ValueError("captured trunk hidden states must have shape batch x sequence x hidden")
    return hidden.detach(), args, kwargs


def _call_final(
    executor: Any,
    hidden: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    conditions: int | Sequence[int] | torch.Tensor,
    *,
    mode: str,
) -> torch.Tensor:
    if hasattr(executor, "run_final"):
        output = executor.run_final(hidden, args, kwargs, conditions, mode=mode)
    else:
        output = executor._run_final(hidden, args, kwargs, conditions, mode=mode)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not torch.is_tensor(output) or output.ndim != 3:
        raise ValueError("final executor output must have shape batch x sequence x hidden")
    return output


def _repeat_batch_argument(value: Any, batch_size: int, repeats: int) -> Any:
    """Repeat batch-shaped cached attention/rotary arguments with row order intact."""
    if torch.is_tensor(value):
        if value.ndim and value.shape[0] == batch_size:
            return value.repeat_interleave(repeats, dim=0)
        return value
    if isinstance(value, tuple):
        return tuple(_repeat_batch_argument(item, batch_size, repeats) for item in value)
    if isinstance(value, list):
        return [_repeat_batch_argument(item, batch_size, repeats) for item in value]
    if isinstance(value, dict):
        return {key: _repeat_batch_argument(item, batch_size, repeats) for key, item in value.items()}
    return value


def _call_final_condition_group(
    executor: Any,
    hidden: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    conditions: Sequence[int],
    *,
    mode: str,
) -> torch.Tensor:
    batch_size = hidden.shape[0]
    repeated_hidden = hidden.repeat_interleave(len(conditions), dim=0)
    repeated_args = _repeat_batch_argument(args, batch_size, len(conditions))
    repeated_kwargs = _repeat_batch_argument(kwargs, batch_size, len(conditions))
    condition_rows = torch.as_tensor(conditions, dtype=torch.long, device=hidden.device).repeat(batch_size)
    return _call_final(
        executor, repeated_hidden, repeated_args, repeated_kwargs, condition_rows, mode=mode,
    )


def _lm_head_parts(executor: Any, lm_head: Any | None):
    head = lm_head if lm_head is not None else executor.model.lm_head
    if not hasattr(head, "weight"):
        raise TypeError("M7C-2 streamed projection requires an lm_head with a weight matrix")
    weight = head.weight
    bias = getattr(head, "bias", None)
    return weight, bias


def _score_final_hidden(
    hidden: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    token_counts: torch.Tensor,
    lm_weight: torch.Tensor,
    lm_bias: torch.Tensor | None,
    *,
    need_gradient: bool,
    position_tile_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, target_positions = target_ids.shape
    hidden_size = hidden.shape[-1]
    score_sum = torch.zeros(batch, dtype=torch.float32, device=hidden.device)
    token_gradient = (
        torch.zeros(batch, target_positions, hidden_size, dtype=torch.float32, device=hidden.device)
        if need_gradient else None
    )
    for start in range(0, target_positions, position_tile_size):
        end = min(start + position_tile_size, target_positions)
        states = hidden[:, start:end, :].to(dtype=lm_weight.dtype)
        bias_arg = None if lm_bias is None else lm_bias.to(dtype=lm_weight.dtype)
        logits = F.linear(states, lm_weight, bias_arg).to(dtype=torch.float32)
        targets = target_ids[:, start:end]
        mask = target_mask[:, start:end]
        target_logits = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        log_prob = target_logits - torch.logsumexp(logits, dim=-1)
        score_sum += (log_prob * mask.to(dtype=torch.float32)).sum(dim=1)
        if need_gradient:
            probabilities = torch.softmax(logits, dim=-1)
            expected_weight = torch.matmul(probabilities.to(dtype=lm_weight.dtype), lm_weight).to(dtype=torch.float32)
            target_weight = lm_weight[targets].to(dtype=torch.float32)
            local_gradient = (target_weight - expected_weight) / token_counts[:, None, None]
            local_gradient = local_gradient * mask.unsqueeze(-1).to(dtype=torch.float32)
            token_gradient[:, start:end, :] = local_gradient
            del probabilities, expected_weight, target_weight, local_gradient
        del logits, states, bias_arg, target_logits, log_prob
    return score_sum / token_counts, token_gradient


def streamed_m7c2_step_or_loss(
    executor: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
    row_weights: Sequence[float] | torch.Tensor,
    update_passage_count: int,
    *,
    lm_head: Any | None = None,
    objective: str = "discriminative",
    backward: bool = True,
    tau: float = TAU,
    anchor_lambda: float = ANCHOR_LAMBDA,
    condition_group_size: int = CONDITION_GROUP,
    position_tile_size: int = POSITION_TILE,
) -> dict[str, torch.Tensor]:
    """Score conditions with one shared trunk pass and inject exact score grads.

    The executor may be the Qwen3 shared-trunk executor or any compatible tiny
    causal model executor exposing capture_trunk/_shared_hidden_and_kwargs and
    run_final/_run_final. The MLE mode scores and replays only each row's true
    condition. This routine accumulates gradients but never steps an optimizer.
    """
    if objective not in {"discriminative", "mle"}:
        raise ValueError("objective must be 'discriminative' or 'mle'")
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must be aligned rank-2 tensors")
    if update_passage_count < 1 or condition_group_size < 1 or position_tile_size < 1:
        raise ValueError("update count, condition group, and position tile must be positive")
    batch, sequence_length = input_ids.shape
    if sequence_length < 2:
        raise ValueError("each causal input needs a context position and at least one target position")
    device = input_ids.device
    condition_labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    weights = torch.as_tensor(row_weights, dtype=torch.float32, device=device)
    if condition_labels.shape != (batch,) or weights.shape != (batch,):
        raise ValueError("labels and row weights must have one value per passage")
    if torch.any(condition_labels < 0) or torch.any(condition_labels >= len(CANONICAL_LABELS)):
        raise ValueError("condition label lies outside the canonical 18-label range")
    if torch.any(weights < 0) or not torch.isfinite(weights).all():
        raise ValueError("row weights must be finite and non-negative")
    target_ids = input_ids[:, 1:].to(dtype=torch.long)
    target_mask = attention_mask[:, 1:].to(dtype=torch.bool)
    token_counts = target_mask.sum(dim=1).to(dtype=torch.float32)
    if torch.any(token_counts < 1):
        raise ValueError("every passage must have at least one scored content token")
    lm_weight, lm_bias = _lm_head_parts(executor, lm_head)
    scores = torch.zeros(batch, len(CANONICAL_LABELS), dtype=torch.float32, device=device)
    need_gradient = bool(backward)

    with torch.no_grad():
        trunk_hidden, trunk_args, trunk_kwargs = _call_capture_trunk(executor, input_ids, attention_mask)
        if trunk_hidden.shape[0] != batch or trunk_hidden.shape[1] != sequence_length:
            raise ValueError("captured trunk shape does not match the input token window")
        if objective == "discriminative":
            score_gradients = (
                torch.zeros(batch, len(CANONICAL_LABELS), sequence_length - 1, trunk_hidden.shape[-1],
                            dtype=torch.float32, device=device)
                if need_gradient else None
            )
            for group_start in range(0, len(CANONICAL_LABELS), condition_group_size):
                group_end = min(group_start + condition_group_size, len(CANONICAL_LABELS))
                conditions = list(range(group_start, group_end))
                final_hidden = _call_final_condition_group(
                    executor, trunk_hidden, trunk_args, trunk_kwargs, conditions, mode="full",
                )
                group_size = len(conditions)
                expanded_target_ids = target_ids.repeat_interleave(group_size, dim=0)
                expanded_target_mask = target_mask.repeat_interleave(group_size, dim=0)
                expanded_counts = token_counts.repeat_interleave(group_size, dim=0)
                sequence_scores, group_gradients = _score_final_hidden(
                    final_hidden[:, :-1, :], expanded_target_ids, expanded_target_mask, expanded_counts,
                    lm_weight, lm_bias, need_gradient=need_gradient,
                    position_tile_size=position_tile_size,
                )
                scores[:, group_start:group_end] = sequence_scores.reshape(batch, group_size)
                if need_gradient:
                    score_gradients[:, group_start:group_end] = group_gradients.reshape(
                        batch, group_size, sequence_length - 1, trunk_hidden.shape[-1]
                    )
                del final_hidden, expanded_target_ids, expanded_target_mask, expanded_counts
                del sequence_scores, group_gradients
        else:
            final_hidden = _call_final(
                executor, trunk_hidden, trunk_args, trunk_kwargs, condition_labels, mode="full"
            )
            sequence_score, score_gradient = _score_final_hidden(
                final_hidden[:, :-1, :], target_ids, target_mask, token_counts,
                lm_weight, lm_bias, need_gradient=need_gradient,
                position_tile_size=position_tile_size,
            )
            row_indices = torch.arange(batch, device=device)
            scores[row_indices, condition_labels] = sequence_score
            score_gradients = score_gradient if need_gradient else None
            del final_hidden, sequence_score

    row_scale = weights / float(update_passage_count)
    row_indices = torch.arange(batch, device=device)
    if objective == "discriminative":
        centered = scores - scores.mean(dim=1, keepdim=True)
        scaled = centered / float(tau)
        class_probability = torch.softmax(scaled, dim=1)
        ce_rows = -F.log_softmax(scaled, dim=1)[row_indices, condition_labels]
        anchor_rows = -float(anchor_lambda) * scores[row_indices, condition_labels]
        loss = torch.sum(row_scale * (ce_rows + anchor_rows))
        if need_gradient:
            one_hot = F.one_hot(condition_labels, num_classes=len(CANONICAL_LABELS)).to(torch.float32)
            score_derivative = (
                (class_probability - one_hot) / float(tau) - float(anchor_lambda) * one_hot
            ) * row_scale[:, None]
        else:
            score_derivative = None
        ce_loss = torch.sum(row_scale * ce_rows)
        anchor_loss = torch.sum(row_scale * anchor_rows)
    else:
        selected_scores = scores[row_indices, condition_labels]
        loss = torch.sum(-row_scale * selected_scores)
        score_derivative = None
        if need_gradient:
            selected_derivative = -row_scale
        else:
            selected_derivative = None
        ce_loss = loss
        anchor_loss = torch.zeros((), dtype=torch.float32, device=device)

    if need_gradient:
        if objective == "discriminative":
            for group_start in range(0, len(CANONICAL_LABELS), condition_group_size):
                group_end = min(group_start + condition_group_size, len(CANONICAL_LABELS))
                conditions = list(range(group_start, group_end))
                final_hidden = _call_final_condition_group(
                    executor, trunk_hidden, trunk_args, trunk_kwargs, conditions, mode="full",
                )
                group_gradients = (
                    score_derivative[:, group_start:group_end, None, None]
                    * score_gradients[:, group_start:group_end]
                )
                injected = group_gradients.reshape(
                    batch * len(conditions), sequence_length - 1, trunk_hidden.shape[-1]
                )
                final_hidden[:, :-1, :].backward(injected)
                del final_hidden, group_gradients, injected
        else:
            final_hidden = _call_final(
                executor, trunk_hidden, trunk_args, trunk_kwargs, condition_labels, mode="full"
            )
            selected_gradients = score_gradients
            injected = selected_derivative[:, None, None] * selected_gradients
            final_hidden[:, :-1, :].backward(injected)
            del final_hidden, selected_gradients, injected
    result = {
        "scores": scores.detach(),
        "loss": loss.detach(),
        "ce_loss": ce_loss.detach(),
        "anchor_loss": anchor_loss.detach(),
        "token_counts": token_counts.detach(),
    }
    if need_gradient:
        result["score_derivative"] = score_derivative.detach() if score_derivative is not None else selected_derivative.detach()
    del trunk_hidden, trunk_args, trunk_kwargs
    return result


def m7c2_adapter_regularization(adapter: Any) -> torch.Tensor:
    family_penalty, contrast_penalty = adapter.shrinkage_loss()
    return BETA_FAMILY * family_penalty + BETA_CONTRAST * contrast_penalty


class _TinyCausalBlock(nn.Module):
    def __init__(self, hidden_size: int = 32, value_size: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, value_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, value_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, value_size, bias=False)
        self.o_proj = nn.Linear(value_size, hidden_size, bias=False)
        self.ff = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        length = hidden.shape[1]
        q = self.q_proj(hidden)
        k = self.k_proj(hidden)
        v = self.v_proj(hidden)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        causal = torch.ones(length, length, dtype=torch.bool, device=hidden.device).triu(1)
        invalid = causal[None, :, :] | (~attention_mask.to(torch.bool))[:, None, :]
        logits = logits.masked_fill(invalid, torch.finfo(logits.dtype).min)
        attended = torch.matmul(torch.softmax(logits, dim=-1), v)
        return self.norm(hidden + self.o_proj(attended) + F.gelu(self.ff(hidden)))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, value_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyCausalBlock(hidden_size, value_size) for _ in range(2)])
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


class _TinyCausalExecutor:
    def __init__(self, model: _TinyCausalLM, adapter: Any) -> None:
        self.model = model
        self.adapter = adapter

    def capture_trunk(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.model.embed(input_ids)
        hidden = self.model.layers[0](hidden, attention_mask)
        return hidden, (attention_mask,), {}

    def run_final(self, hidden: torch.Tensor, args: tuple[Any, ...], kwargs: dict[str, Any], conditions: Any, *, mode: str = "full"):
        attention_mask = args[0]

        def add_adapter(_module: nn.Module, module_args: tuple[Any, ...], output: torch.Tensor):
            return output + self.adapter.delta_for_batch(module_args[0], conditions, mode=mode).to(output.dtype)

        hook = self.model.layers[-1].v_proj.register_forward_hook(add_adapter)
        try:
            result = self.model.layers[-1](hidden, attention_mask)
        finally:
            hook.remove()
        return self.model.final_norm(result)


def _dense_reference_scores(
    executor: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    position_tile_size: int = POSITION_TILE,
) -> torch.Tensor:
    target_ids = input_ids[:, 1:].to(torch.long)
    target_mask = attention_mask[:, 1:].to(torch.bool)
    counts = target_mask.sum(dim=1).to(torch.float32)
    weight, bias = _lm_head_parts(executor, None)
    scores = torch.empty(input_ids.shape[0], len(CANONICAL_LABELS), device=input_ids.device, dtype=torch.float32)
    with torch.no_grad():
        hidden, args, kwargs = _call_capture_trunk(executor, input_ids, attention_mask)
        for condition in range(len(CANONICAL_LABELS)):
            final = _call_final(executor, hidden, args, kwargs, condition, mode="full")
            score, _ = _score_final_hidden(
                final[:, :-1], target_ids, target_mask, counts, weight, bias,
                need_gradient=False, position_tile_size=position_tile_size,
            )
            scores[:, condition] = score
    return scores


def _bf16_streaming_fixture_preflight(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(20261210)
    model = _TinyCausalLM().to(device=device, dtype=torch.bfloat16).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapter = SharedTrunkValueAdapter(
        conditions=CANONICAL_LABELS,
        families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
        in_features=32, out_features=16, rank=RANK, alpha=ALPHA,
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        adapter.family_means.normal_(0.0, 0.025)
        for parameter in adapter.contrast_parameters:
            parameter.normal_(0.0, 0.025)
    executor = _TinyCausalExecutor(model, adapter)
    ids = torch.tensor(
        [[1, 4, 5, 6, 7, 8, 9, 10, 11], [1, 12, 0, 0, 0, 0, 0, 0, 0]],
        dtype=torch.long, device=device,
    )
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 0, 0, 0]],
        dtype=torch.long, device=device,
    )
    result = streamed_m7c2_step_or_loss(
        executor, ids, mask, [0, 17], [1.0, 1.0], 2,
        backward=False, objective="discriminative", position_tile_size=4,
    )
    dense = _dense_reference_scores(executor, ids, mask, position_tile_size=4)
    maximum = float((result["scores"] - dense).abs().max().detach().cpu())
    del result, dense, executor, adapter, model, ids, mask
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not maximum < 0.005:
        raise RuntimeError(f"BF16 streamed-vs-dense score check failed: {maximum}")
    return {
        "dtype": "bfloat16",
        "fixture": {"batch": 2, "sequence_length": 9, "hidden_size": 32, "vocab_size": 64},
        "max_abs_score_error_nats_per_token": maximum,
        "threshold": 0.005,
        "passed": True,
    }


def _compute_m7c2_class_mass_weights(labels: Sequence[str], sources: Sequence[str]) -> np.ndarray:
    labels_array = np.asarray(list(map(str, labels)), dtype=object)
    source_array = np.asarray(list(map(str, sources)), dtype=object)
    if labels_array.shape != source_array.shape or labels_array.ndim != 1:
        raise ValueError("training labels and source tags must be aligned vectors")
    if set(labels_array).difference(CANONICAL_LABELS):
        raise ValueError("training rows contain a non-canonical model label")
    if set(source_array).difference({"OFFICIAL", "P1", "P2"}):
        raise ValueError("M7C-2 training source must be OFFICIAL, P1, or P2")
    total = len(labels_array)
    if total < 1:
        raise ValueError("training rows cannot be empty")
    class_mass = float(total) / float(len(CANONICAL_LABELS))
    weights = np.empty(total, dtype=np.float64)
    for label in CANONICAL_LABELS:
        official_rows = np.flatnonzero((labels_array == label) & (source_array == "OFFICIAL"))
        external_rows = np.flatnonzero((labels_array == label) & np.isin(source_array, ("P1", "P2")))
        if not len(official_rows) or not len(external_rows):
            raise ValueError(f"class/source support is incomplete for {label}")
        weights[official_rows] = 2.0 * class_mass / (3.0 * len(official_rows))
        weights[external_rows] = (class_mass / 3.0) / float(len(external_rows))
    if not math.isclose(float(weights.sum(dtype=np.float64)), float(total), rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError("FP64 class-mass weights do not sum to the training row count")
    for label in CANONICAL_LABELS:
        rows = labels_array == label
        if not math.isclose(float(weights[rows].sum(dtype=np.float64)), class_mass, rel_tol=0.0, abs_tol=1e-9):
            raise AssertionError(f"class mass differs from N/18 for {label}")
    return weights


def _tokenize_127(tokenizer: Any, texts: Sequence[str]) -> dict[str, np.ndarray]:
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Qwen tokenizer must expose eos_token_id for the fixed left context")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    input_ids = np.full((len(texts), SEQUENCE_LENGTH), int(pad_id), dtype=np.int64)
    attention_mask = np.zeros((len(texts), SEQUENCE_LENGTH), dtype=np.int64)
    lengths = np.empty(len(texts), dtype=np.int64)
    for row, text in enumerate(texts):
        content = tokenizer.encode(str(text), add_special_tokens=False)[:CONTENT_TOKENS]
        if len(content) < 1:
            raise ValueError(f"passage row {row} has no content tokens after raw-text tokenization")
        values = [int(eos_id), *map(int, content)]
        input_ids[row, :len(values)] = values
        attention_mask[row, :len(values)] = 1
        lengths[row] = len(content)
    if np.any(lengths < 1) or input_ids.shape[1] != 128:
        raise AssertionError("M7C-2 127-content-token window contract failed")
    return {"input_ids": input_ids, "attention_mask": attention_mask, "lengths": lengths}


def _tensor_batch(tokenized: dict[str, np.ndarray], indices: Sequence[int] | np.ndarray, device: torch.device):
    row = np.asarray(indices, dtype=np.int64)
    return (
        torch.as_tensor(tokenized["input_ids"][row], dtype=torch.long, device=device),
        torch.as_tensor(tokenized["attention_mask"][row], dtype=torch.long, device=device),
    )


def _adapter_for_model(value_projection: Any, device: torch.device) -> SharedTrunkValueAdapter:
    adapter = SharedTrunkValueAdapter(
        conditions=CANONICAL_LABELS,
        families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
        in_features=int(value_projection.in_features),
        out_features=int(value_projection.out_features),
        rank=RANK,
        alpha=ALPHA,
    ).to(device=device, dtype=torch.float32)
    expected = RANK * (int(value_projection.in_features) + len(CANONICAL_LABELS) * int(value_projection.out_features))
    if adapter.trainable_parameter_count() != expected or expected != 81920:
        raise AssertionError(f"M7C-2 trainable scalar count must be 81,920; found {adapter.trainable_parameter_count()}")
    return adapter


def _learning_rate_for_update(index: int, total_updates: int) -> float:
    if index < WARMUP_UPDATES:
        return BASE_LR * float(index + 1) / float(WARMUP_UPDATES)
    span = max(total_updates - WARMUP_UPDATES, 1)
    progress = min(max(float(index - WARMUP_UPDATES + 1) / float(span), 0.0), 1.0)
    return BASE_LR * 0.5 * (1.0 + math.cos(math.pi * progress))


def _one_optimizer_update(
    model_executor: Any,
    adapter: SharedTrunkValueAdapter,
    optimizer: Any,
    tokenized: dict[str, np.ndarray],
    global_indices: np.ndarray,
    labels: np.ndarray,
    row_weights: np.ndarray,
    update_index: int,
    *,
    objective: str,
    device: torch.device,
    total_updates: int = 124,
) -> float:
    update_count = int(len(global_indices))
    if update_count < 1:
        raise ValueError("optimizer update cannot be empty")
    optimizer.zero_grad(set_to_none=True)
    update_loss = 0.0
    for start in range(0, update_count, PHYSICAL_BATCH):
        selected = global_indices[start:start + PHYSICAL_BATCH]
        input_ids, attention_mask = _tensor_batch(tokenized, selected, device)
        weight_tensor = torch.as_tensor(row_weights[selected], dtype=torch.float32, device=device)
        label_tensor = torch.as_tensor(labels[selected], dtype=torch.long, device=device)
        result = streamed_m7c2_step_or_loss(
            model_executor, input_ids, attention_mask, label_tensor, weight_tensor, update_count,
            objective=objective, backward=True,
        )
        update_loss += float(result["loss"].detach().cpu())
        del result, input_ids, attention_mask, weight_tensor, label_tensor
    regularizer = m7c2_adapter_regularization(adapter)
    regularizer.backward()
    learning_rate = _learning_rate_for_update(update_index, total_updates)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP_NORM)
    optimizer.step()
    return update_loss + float(regularizer.detach().cpu())


def _score_indices(
    executor: Any,
    tokenized: dict[str, np.ndarray],
    indices: Sequence[int] | np.ndarray,
    labels: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = PHYSICAL_BATCH,
) -> np.ndarray:
    rows = np.asarray(indices, dtype=np.int64)
    output = np.empty((len(rows), len(CANONICAL_LABELS)), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        input_ids, attention_mask = _tensor_batch(tokenized, selected, device)
        result = streamed_m7c2_step_or_loss(
            executor, input_ids, attention_mask, labels[selected],
            np.ones(len(selected), dtype=np.float32), len(selected),
            objective="discriminative", backward=False,
        )
        output[start:start + len(selected)] = result["scores"].detach().cpu().numpy()
        del result, input_ids, attention_mask
    return output


def _softmax_numpy(scores: np.ndarray, temperature: float = TAU) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64) / float(temperature)
    values -= values.max(axis=1, keepdims=True)
    probability = np.exp(values)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability


def _classification_metrics(labels: Sequence[str] | Sequence[int], probabilities: np.ndarray) -> dict[str, float]:
    truth_values = list(labels)
    if truth_values and isinstance(truth_values[0], str):
        truth = np.asarray([CANONICAL_LABELS.index(str(value)) for value in truth_values], dtype=np.int64)
    else:
        truth = np.asarray(truth_values, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if probability.shape != (len(truth), len(CANONICAL_LABELS)) or not np.isfinite(probability).all():
        raise ValueError("classification probability matrix must be finite and n x 18")
    prediction = probability.argmax(axis=1)
    recalls: list[float] = []
    f1_values: list[float] = []
    for label in range(len(CANONICAL_LABELS)):
        truth_mask = truth == label
        tp = int(np.sum(truth_mask & (prediction == label)))
        fp = int(np.sum(~truth_mask & (prediction == label)))
        fn = int(np.sum(truth_mask & (prediction != label)))
        if truth_mask.any():
            recalls.append(float(tp / int(truth_mask.sum())))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0)
    selected = probability[np.arange(len(truth)), truth]
    return {
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_values)),
        "log_loss": float(-np.mean(np.log(np.clip(selected, np.finfo(np.float64).tiny, 1.0)))),
        "accuracy": float(np.mean(prediction == truth)),
    }


def _within_triple_accuracy(labels: Sequence[str], probabilities: np.ndarray) -> dict[str, float | None]:
    from whatsllm.experiments.r06a.m7c0_atlas_ngram import SIBLING_TRIPLES

    truth = np.asarray(list(map(str, labels)), dtype=object)
    result: dict[str, float | None] = {}
    for name, triple in SIBLING_TRIPLES.items():
        rows = np.flatnonzero(np.isin(truth, triple))
        if not len(rows):
            result[name] = None
            continue
        columns = [CANONICAL_LABELS.index(value) for value in triple]
        pred = np.asarray(triple, dtype=object)[probabilities[rows][:, columns].argmax(axis=1)]
        result[name] = float(np.mean(pred == truth[rows]))
    return result


def _scope_payload(payload: dict[str, Any], *, split_sha: str = EXPECTED_SPLIT_SHA256) -> dict[str, Any]:
    return {
        **payload,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_adapter_checkpoint(adapter: Any, path: Path, *, arm: str, fold: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "m7c2_adapter_weights_v1",
        "arm": arm,
        "fold": int(fold),
        "label_order": list(CANONICAL_LABELS),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "state_dict": {name: value.detach().to(device="cpu", dtype=torch.float32).contiguous() for name, value in adapter.state_dict().items()},
    }
    torch.save(payload, path)
    checked = torch.load(path, map_location="cpu", weights_only=True)
    if checked.get("format") != "m7c2_adapter_weights_v1" or checked.get("fold") != fold:
        raise ValueError("adapter checkpoint failed weights_only reload verification")


def _load_adapter_checkpoint(adapter: Any, path: Path, *, arm: str, fold: int) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload.get("format") != "m7c2_adapter_weights_v1"
        or payload.get("arm") != arm
        or payload.get("fold") != fold
        or payload.get("label_order") != list(CANONICAL_LABELS)
        or payload.get("training_scope") != TRAINING_SCOPE
        or payload.get("competition_submission_scope_status") != SUBMISSION_SCOPE
        or payload.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256
    ):
        raise ValueError("adapter checkpoint metadata is incompatible")
    adapter.load_state_dict(payload["state_dict"], strict=True)


def _write_predictions_npz(path: Path, *, ids: Sequence[str], prompt_ids: Sequence[str], labels: Sequence[str], fold: int, scores: np.ndarray, probabilities: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.asarray(list(map(str, ids)), dtype=str),
        prompt_ids=np.asarray(list(map(str, prompt_ids)), dtype=str),
        labels=np.asarray(list(map(str, labels)), dtype=str),
        fold=np.full(len(ids), int(fold), dtype=np.int16),
        scores=np.asarray(scores, dtype=np.float32),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        r06_split_sha256=np.asarray([EXPECTED_SPLIT_SHA256], dtype=str),
        training_scope=np.asarray([TRAINING_SCOPE], dtype=str),
        competition_submission_scope_status=np.asarray([SUBMISSION_SCOPE], dtype=str),
    )
    with np.load(path, allow_pickle=False) as data:
        if data["scores"].shape != (len(ids), len(CANONICAL_LABELS)) or data["probabilities"].shape != data["scores"].shape:
            raise ValueError("prediction NPZ failed non-pickle shape verification")


def _verify_fold_artifacts(fold_dir: Path, *, arm: str, fold: int) -> dict[str, Any] | None:
    manifest_path = fold_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("arm") != arm
        or manifest.get("fold") != fold
        or manifest.get("training_scope") != TRAINING_SCOPE
        or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
        or manifest.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256
    ):
        raise ValueError(f"fold {fold} Volume reuse manifest has invalid scope or identity")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or set(entries) != {"checkpoint.pt", "predictions.npz", "fold_report.json"}:
        raise ValueError(f"fold {fold} Volume reuse manifest has an invalid file set")
    for name, expected_sha in entries.items():
        path = fold_dir / name
        if not path.is_file() or _sha256_file(path) != expected_sha:
            raise ValueError(f"fold {fold} Volume artifact SHA-256 failed: {name}")
    with np.load(fold_dir / "predictions.npz", allow_pickle=False) as data:
        if (
            str(data["r06_split_sha256"][0]) != EXPECTED_SPLIT_SHA256
            or str(data["training_scope"][0]) != TRAINING_SCOPE
            or str(data["competition_submission_scope_status"][0]) != SUBMISSION_SCOPE
            or len(data["ids"]) != 180
        ):
            raise ValueError(f"fold {fold} Volume predictions are not the registered 180-row fold")
    return manifest


def _commit_volume() -> None:
    if MODEL_VOLUME is not None:
        MODEL_VOLUME.commit()


def _load_remote_inputs(include_b03: bool = True):
    sys.path.insert(0, "/root/src")
    from whatsllm.experiments.r06a.modal_r06a_lm import _load_r06a_inputs

    return _load_r06a_inputs(include_b03=include_b03)


def _load_remote_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, local_files_only=True, use_fast=True, trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if len(model.model.layers) != 28:
        raise ValueError(f"Qwen3-1.7B-Base must expose 28 blocks, found {len(model.model.layers)}")
    if int(model.config.hidden_size) != 2048 or int(model.config.vocab_size) != 151936:
        raise ValueError("Qwen3-1.7B-Base hidden size or vocabulary differs from the registered architecture")
    value_projection = model.model.layers[-1].self_attn.v_proj
    if int(value_projection.in_features) != 2048 or int(value_projection.out_features) != 1024:
        raise ValueError("Qwen final v_proj must have dimensions H=2048 and Dv=1024")
    return model, tokenizer, value_projection


def _preflight_training(
    model: Any,
    tokenizer: Any,
    value_projection: Any,
    tokenized: dict[str, np.ndarray],
    labels: np.ndarray,
    *,
    arm: str,
    run_started: float,
) -> dict[str, Any]:
    device = torch.device("cuda")
    bf16_result = _bf16_streaming_fixture_preflight(device)
    torch.manual_seed(20261210)
    adapter = _adapter_for_model(value_projection, device)
    executor_type = __import__("whatsllm.experiments.r06a.m7c1_shared_trunk", fromlist=["Qwen3SharedTrunkExecutor"]).Qwen3SharedTrunkExecutor
    executor = executor_type(model, adapter)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=BASE_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
    )
    rows = np.arange(min(len(labels), EFFECTIVE_BATCH), dtype=np.int64)
    if len(rows) < EFFECTIVE_BATCH:
        rows = np.resize(rows, EFFECTIVE_BATCH)
    weights = np.ones(len(labels), dtype=np.float64)
    for warmup_index in range(3):
        _one_optimizer_update(
            executor, adapter, optimizer, tokenized, rows,
            labels, weights, warmup_index, objective="mle" if arm == "mle_control" else "discriminative",
            device=device,
        )
    score_start = time.perf_counter()
    for batch_index in range(10):
        selected = np.resize(np.arange(batch_index * PHYSICAL_BATCH, (batch_index + 1) * PHYSICAL_BATCH), PHYSICAL_BATCH) % len(labels)
        input_ids, attention_mask = _tensor_batch(tokenized, selected, device)
        result = streamed_m7c2_step_or_loss(
            executor, input_ids, attention_mask, labels[selected],
            np.ones(PHYSICAL_BATCH, dtype=np.float32), PHYSICAL_BATCH,
            objective="discriminative", backward=False,
        )
        del result, input_ids, attention_mask
    score_only_seconds = time.perf_counter() - score_start

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    update_times: list[float] = []
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    whole_device_peak = int(total_bytes - free_bytes)
    for update_index in range(20):
        selected = np.resize(np.arange(update_index * EFFECTIVE_BATCH, (update_index + 1) * EFFECTIVE_BATCH), EFFECTIVE_BATCH) % len(labels)
        started = time.perf_counter()
        _one_optimizer_update(
            executor, adapter, optimizer, tokenized, selected,
            labels, weights, WARMUP_UPDATES + update_index,
            objective="mle" if arm == "mle_control" else "discriminative",
            device=device,
        )
        torch.cuda.synchronize()
        update_times.append(time.perf_counter() - started)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        whole_device_peak = max(whole_device_peak, int(total_bytes - free_bytes))
    torch.cuda.synchronize()
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    if max(peak_allocated, peak_reserved, whole_device_peak) >= MAX_GPU_BYTES:
        raise RuntimeError(
            f"L40S memory preflight exceeded 36,000,000,000 bytes: "
            f"allocated={peak_allocated}, reserved={peak_reserved}, whole_device={whole_device_peak}"
        )
    average_update = float(np.mean(update_times))
    average_score_batch = float(score_only_seconds / 10.0)
    total_fold_updates = 5 * 124
    # The function timeout includes this preflight's 20 updates as well as all
    # 620 registered outer-fold updates and the five 180-row validation passes.
    projected = (
        time.perf_counter() - run_started
        + total_fold_updates * average_update
        + 5 * math.ceil(180 / PHYSICAL_BATCH) * average_score_batch
    )
    if projected >= 2700.0:
        raise RuntimeError(f"{arm} projected five-fold runtime {projected:.1f}s is not below 2,700s")
    result = {
        "format": "m7c2_l40s_preflight_v1",
        "arm": arm,
        "bf16_streamed_dense": bf16_result,
        "warmup_updates": 3,
        "score_only_batches": 10,
        "timed_optimizer_updates": len(update_times),
        "mean_timed_update_seconds": average_update,
        "score_only_batch_seconds": average_score_batch,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "whole_device_peak_bytes": whole_device_peak,
        "memory_limit_bytes": MAX_GPU_BYTES,
        "projected_five_fold_runtime_seconds": float(projected),
        "runtime_limit_seconds": 2700,
        "passed": True,
    }
    del executor, optimizer, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return _scope_payload(result)


def _fold_directory(run_root: Path, fold: int) -> Path:
    return run_root / f"fold_{fold}"


def _read_fold_prediction(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _save_fold_oof(
    dev: Any,
    oof_scores: np.ndarray,
    run_root: Path,
    *,
    arm: str,
    split_sha: str,
) -> Path:
    import pandas as pd
    from whatsllm.experiments.r06a.modal_r06a_lm import _save_parquet_with_scope

    probabilities = _softmax_numpy(oof_scores)
    frame = pd.DataFrame({
        "id": dev.id.astype(str).to_numpy(),
        "prompt_id": dev.prompt_id.astype(str).to_numpy(),
        "model": dev.model.astype(str).to_numpy(),
        "r06_dev_fold": dev.r06_dev_fold.astype(int).to_numpy(),
    })
    for index, label in enumerate(CANONICAL_LABELS):
        frame[f"score_{label}"] = oof_scores[:, index]
        frame[f"prob_{label}"] = probabilities[:, index]
    path = run_root / "oof.parquet"
    _save_parquet_with_scope(frame, path, split_sha=split_sha, extra_metadata={"arm": arm, "base_model": BASE_MODEL})
    return path


def _run_arm_remote(arm: str) -> dict[str, Any]:
    if arm not in {"discriminative", "mle_control"}:
        raise ValueError("unknown M7C-2 training arm")
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.experiments.r06a.m7c1_shared_trunk import Qwen3SharedTrunkExecutor

    run_started = time.perf_counter()
    dev, external, split_sha, b03_probabilities = _load_remote_inputs(include_b03=True)
    if len(dev) != EXPECTED_SPLIT_ROWS or dev.prompt_id.nunique() != EXPECTED_SPLIT_PROMPTS or split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("remote Dev-50 inputs failed the frozen split contract")
    model, tokenizer, value_projection = _load_remote_model()
    texts = [*dev.text.astype(str).tolist(), *external.text.astype(str).tolist()]
    tokenized = _tokenize_127(tokenizer, texts)
    all_labels_text = [*dev.model.astype(str).tolist(), *external.model.astype(str).tolist()]
    labels_all = np.asarray([CANONICAL_LABELS.index(value) for value in all_labels_text], dtype=np.int64)
    sources_all = np.asarray(
        ["OFFICIAL"] * len(dev) + external.source.astype(str).tolist(), dtype=object,
    )
    run_relative = DISCRIM_RUN_RELATIVE if arm == "discriminative" else MLE_RUN_RELATIVE
    run_root = Path("/vol") / run_relative
    run_root.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    preflight = _preflight_training(
        model, tokenizer, value_projection, tokenized, labels_all,
        arm=arm, run_started=run_started,
    )
    preflight_path = run_root / "preflight.json"
    _write_json(preflight_path, preflight)
    _commit_volume()

    oof_scores = np.full((len(dev), len(CANONICAL_LABELS)), np.nan, dtype=np.float32)
    fold_records: dict[str, Any] = {}
    device = torch.device("cuda")
    for fold in range(5):
        fold_dir = _fold_directory(run_root, fold)
        fold_dir.mkdir(parents=True, exist_ok=True)
        reused = _verify_fold_artifacts(fold_dir, arm=arm, fold=fold)
        if reused is not None:
            cached = _read_fold_prediction(fold_dir / "predictions.npz")
            expected_rows = np.flatnonzero(dev.r06_dev_fold.astype(int).to_numpy() == fold)
            expected_ids = dev.id.astype(str).to_numpy()[expected_rows]
            if not np.array_equal(cached["ids"].astype(str), expected_ids):
                raise ValueError(f"fold {fold} Volume reuse IDs differ from the frozen validation fold")
            oof_scores[expected_rows] = cached["scores"]
            fold_records[str(fold)] = json.loads((fold_dir / "fold_report.json").read_text(encoding="utf-8"))
            print(f"[M7C2] reused verified {arm} fold {fold}", flush=True)
            continue

        validation_rows = np.flatnonzero(dev.r06_dev_fold.astype(int).to_numpy() == fold)
        official_train_rows = np.flatnonzero(dev.r06_dev_fold.astype(int).to_numpy() != fold)
        if len(official_train_rows) != 720 or len(validation_rows) != 180:
            raise ValueError(f"fold {fold} requires 720 official train and 180 validation rows")
        external_global_rows = np.arange(len(dev), len(texts), dtype=np.int64)
        training_indices = np.concatenate([official_train_rows, external_global_rows])
        training_labels = labels_all[training_indices]
        training_sources = sources_all[training_indices]
        class_weights = _compute_m7c2_class_mass_weights(
            [all_labels_text[index] for index in training_indices],
            [str(value) for value in training_sources],
        )
        if len(training_indices) != 3953:
            raise ValueError(f"fold {fold} training rows must equal 3,953")

        torch.manual_seed(20261210 + fold)
        np_rng = np.random.default_rng(20261210 + fold)
        adapter = _adapter_for_model(value_projection, device)
        executor = Qwen3SharedTrunkExecutor(model, adapter)
        optimizer = torch.optim.AdamW(
            adapter.parameters(), lr=BASE_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
        )
        order = np_rng.permutation(len(training_indices))
        training_losses: list[float] = []
        train_started = time.perf_counter()
        total_updates = 0
        for update_index, start in enumerate(range(0, len(order), EFFECTIVE_BATCH)):
            positions = order[start:start + EFFECTIVE_BATCH]
            selected_global = training_indices[positions]
            selected_weights = np.zeros(len(texts), dtype=np.float64)
            selected_weights[selected_global] = class_weights[positions]
            # The update helper indexes a global vector; fill only the current update rows.
            update_weight_map = np.zeros(len(texts), dtype=np.float64)
            update_weight_map[selected_global] = selected_weights[selected_global]
            update_loss = _one_optimizer_update(
                executor, adapter, optimizer, tokenized, selected_global,
                labels_all, update_weight_map, update_index,
                objective="mle" if arm == "mle_control" else "discriminative",
                device=device,
            )
            training_losses.append(float(update_loss))
            total_updates += 1
            if total_updates % 20 == 0:
                print(f"[M7C2] arm={arm} fold={fold} update={total_updates}/124 loss={update_loss:.6f}", flush=True)
        train_seconds = time.perf_counter() - train_started
        if total_updates != 124:
            raise AssertionError(f"fold {fold} must contain exactly 124 optimizer updates")

        validation_scores = _score_indices(
            executor, tokenized, validation_rows, labels_all,
            device=device, batch_size=PHYSICAL_BATCH,
        )
        validation_probabilities = _softmax_numpy(validation_scores)
        validation_labels = dev.model.astype(str).to_numpy()[validation_rows]
        validation_b03 = b03_probabilities[validation_rows]
        blend = 0.8 * validation_b03 + 0.2 * validation_probabilities
        blend /= blend.sum(axis=1, keepdims=True)
        score_metrics = _classification_metrics(validation_labels, validation_probabilities)
        blend_metrics = _classification_metrics(validation_labels, blend)
        fold_report = _scope_payload({
            "format": "m7c2_fold_report_v1",
            "arm": arm,
            "fold": fold,
            "base_model": BASE_MODEL,
            "training_rows": len(training_indices),
            "official_rows": len(official_train_rows),
            "external_rows": len(external_global_rows),
            "training_updates": total_updates,
            "effective_batch_size": EFFECTIVE_BATCH,
            "physical_batch_size": PHYSICAL_BATCH,
            "gradient_accumulation": GRAD_ACCUM,
            "training_seconds": float(train_seconds),
            "mean_update_objective": float(np.mean(training_losses)),
            "trainable_parameters": adapter.trainable_parameter_count(),
            "family_contrast_sum_max_abs": adapter.family_sum_max_abs(),
            "class_mass_weight_sum_fp64": float(class_weights.sum(dtype=np.float64)),
            "native_tau": TAU,
            "validation_rows": len(validation_rows),
            "native_metrics": {**score_metrics, "within_triple_accuracy": _within_triple_accuracy(validation_labels, validation_probabilities)},
            "fixed_0_8_B03_D2_plus_0_2_native": {
                **blend_metrics,
                "within_triple_accuracy": _within_triple_accuracy(validation_labels, blend),
                "delta_balanced_accuracy_vs_B03": blend_metrics["balanced_accuracy"] - _classification_metrics(validation_labels, validation_b03)["balanced_accuracy"],
                "delta_log_loss_vs_B03": blend_metrics["log_loss"] - _classification_metrics(validation_labels, validation_b03)["log_loss"],
            },
        })
        checkpoint_path = fold_dir / "checkpoint.pt"
        prediction_path = fold_dir / "predictions.npz"
        report_path = fold_dir / "fold_report.json"
        _save_adapter_checkpoint(adapter, checkpoint_path, arm=arm, fold=fold)
        _write_predictions_npz(
            prediction_path,
            ids=dev.id.astype(str).to_numpy()[validation_rows],
            prompt_ids=dev.prompt_id.astype(str).to_numpy()[validation_rows],
            labels=validation_labels,
            fold=fold,
            scores=validation_scores,
            probabilities=validation_probabilities,
        )
        parity: dict[str, Any] | None = None
        if fold == 0:
            parity_rows = validation_rows[:4]
            batch_four_bf16 = _score_indices(executor, tokenized, parity_rows, labels_all, device=device, batch_size=4)
            reloaded = _adapter_for_model(value_projection, device)
            _load_adapter_checkpoint(reloaded, checkpoint_path, arm=arm, fold=fold)
            reload_executor = Qwen3SharedTrunkExecutor(model, reloaded)
            reload_scores_bf16 = _score_indices(reload_executor, tokenized, parity_rows, labels_all, device=device, batch_size=4)
            bf16_reload_error = float(np.max(np.abs(batch_four_bf16 - reload_scores_bf16)))
            model.to(dtype=torch.float32)
            try:
                batch_one_fp32 = _score_indices(reload_executor, tokenized, parity_rows, labels_all, device=device, batch_size=1)
                batch_four_fp32 = _score_indices(reload_executor, tokenized, parity_rows, labels_all, device=device, batch_size=4)
            finally:
                model.to(dtype=torch.bfloat16)
                torch.cuda.empty_cache()
            fp32_batch_error = float(np.max(np.abs(batch_one_fp32 - batch_four_fp32)))
            parity = {
                "cold_start_dtype": "float32",
                "bf16_reload_error": bf16_reload_error,
                "fp32_batch1_vs_batch4_error": fp32_batch_error,
                "batch_size_1_vs_4_max_abs_score_error": fp32_batch_error,
                "checkpoint_reload_max_abs_score_error": bf16_reload_error,
                "threshold": 0.002,
                "passed": bool(bf16_reload_error < 0.002 and fp32_batch_error < 0.002),
            }
            del reloaded, reload_executor, batch_four_bf16, reload_scores_bf16, batch_one_fp32, batch_four_fp32
            if not parity["passed"]:
                raise RuntimeError(f"Fold-0 deterministic cold-start/reload parity failed: {parity}")
        if parity is not None:
            fold_report["cold_start_parity"] = parity
        _write_json(report_path, fold_report)
        manifest = _scope_payload({
            "format": "m7c2_fold_artifact_manifest_v1",
            "arm": arm,
            "fold": fold,
            "files": {
                name: _sha256_file(fold_dir / name)
                for name in ("checkpoint.pt", "predictions.npz", "fold_report.json")
            },
        })
        _write_json(fold_dir / "artifact_manifest.json", manifest)
        _commit_volume()
        oof_scores[validation_rows] = validation_scores
        fold_records[str(fold)] = fold_report
        del executor, optimizer, adapter
        gc.collect()
        torch.cuda.empty_cache()

    if not np.isfinite(oof_scores).all():
        raise ValueError("M7C-2 OOF score matrix is incomplete after the five folds")
    oof_path = _save_fold_oof(dev, oof_scores, run_root, arm=arm, split_sha=split_sha)
    run_report = _scope_payload({
        "format": "m7c2_arm_run_report_v1",
        "arm": arm,
        "base_model": BASE_MODEL,
        "folds": fold_records,
        "completed_folds": sorted(map(int, fold_records)),
        "oof_path": str(oof_path.relative_to(Path("/vol"))),
        "preflight": preflight,
    })
    _write_json(run_root / "run_report.json", run_report)
    _commit_volume()
    files = _bundle_arm_files(run_root, run_relative)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"status": "COMPLETED", "arm": arm, "oof": run_relative + "/oof.parquet", "files": files}


def _bundle_volume_file(source: Path, local_relative: str) -> dict[str, str]:
    payload = source.read_bytes()
    return {
        "path": local_relative,
        "content_b64": base64.b64encode(payload).decode("ascii"),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": str(len(payload)),
    }


def _bundle_arm_files(run_root: Path, run_relative: str) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for fold in range(5):
        fold_dir = _fold_directory(run_root, fold)
        _verify_fold_artifacts(fold_dir, arm="discriminative" if "discrim" in run_relative else "mle_control", fold=fold)
        for name in ("checkpoint.pt", "predictions.npz", "fold_report.json", "artifact_manifest.json"):
            output.append(_bundle_volume_file(fold_dir / name, f"{run_relative}/fold_{fold}/{name}"))
    for name in ("oof.parquet", "preflight.json", "run_report.json"):
        path = run_root / name
        if path.is_file():
            output.append(_bundle_volume_file(path, f"{run_relative}/{name}"))
    return output


def _read_oof(path: Path):
    import pyarrow.parquet as pq

    metadata = pq.read_metadata(path).metadata or {}
    if (
        metadata.get(b"training_scope", b"").decode("ascii", errors="ignore") != TRAINING_SCOPE
        or metadata.get(b"competition_submission_scope_status", b"").decode("ascii", errors="ignore") != SUBMISSION_SCOPE
        or metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="ignore") != EXPECTED_SPLIT_SHA256
    ):
        raise ValueError(f"OOF artifact scope metadata is invalid: {path}")
    return pq.read_table(path).to_pandas()


def _metrics_rows_for_group(
    name: str,
    labels: Sequence[str],
    probabilities: np.ndarray,
    prompts: Sequence[str],
    folds: Sequence[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overall = _classification_metrics(labels, probabilities)
    rows.append({
        "fold": "Dev50",
        "evaluation": name,
        **overall,
        "within_triple_accuracy": json.dumps(_within_triple_accuracy(labels, probabilities), sort_keys=True),
    })
    fold_array = np.asarray(folds, dtype=np.int64)
    for fold in range(5):
        selected = np.flatnonzero(fold_array == fold)
        if not len(selected):
            raise ValueError(f"missing fold {fold} rows in OOF metrics")
        fold_metrics = _classification_metrics(np.asarray(labels)[selected].tolist(), probabilities[selected])
        rows.append({
            "fold": fold,
            "evaluation": name,
            **fold_metrics,
            "within_triple_accuracy": json.dumps(
                _within_triple_accuracy(np.asarray(labels)[selected].tolist(), probabilities[selected]),
                sort_keys=True,
            ),
        })
    return rows


def _paired_prompt_cluster_bootstrap(
    labels: Sequence[str],
    prompt_ids: Sequence[str],
    comparisons: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    draws: int = 2000,
    seed: int = 20261207,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels_array = np.asarray(list(map(str, labels)), dtype=object)
    prompt_array = np.asarray(list(map(str, prompt_ids)), dtype=object)
    prompts = np.asarray(sorted(set(prompt_array.tolist())), dtype=object)
    if len(prompts) != EXPECTED_SPLIT_PROMPTS:
        raise ValueError("paired bootstrap requires the registered 50 Dev-50 prompts")
    prompt_rows = {prompt: np.flatnonzero(prompt_array == prompt) for prompt in prompts}
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    deltas: dict[str, dict[str, list[float]]] = {
        name: {"balanced_accuracy": [], "log_loss": []} for name in comparisons
    }
    for draw in range(draws):
        sampled_prompts = rng.choice(prompts, size=len(prompts), replace=True)
        rows = np.concatenate([prompt_rows[prompt] for prompt in sampled_prompts])
        for name, (candidate, reference) in comparisons.items():
            candidate_metrics = _classification_metrics(labels_array[rows].tolist(), candidate[rows])
            reference_metrics = _classification_metrics(labels_array[rows].tolist(), reference[rows])
            delta_ba = candidate_metrics["balanced_accuracy"] - reference_metrics["balanced_accuracy"]
            delta_ll = candidate_metrics["log_loss"] - reference_metrics["log_loss"]
            deltas[name]["balanced_accuracy"].append(float(delta_ba))
            deltas[name]["log_loss"].append(float(delta_ll))
            records.append({
                "draw": draw,
                "comparison": name,
                "delta_balanced_accuracy": float(delta_ba),
                "delta_log_loss": float(delta_ll),
                "sampled_prompt_count": int(len(sampled_prompts)),
            })
    summary: dict[str, Any] = {}
    for name, metrics in deltas.items():
        ba = np.asarray(metrics["balanced_accuracy"], dtype=np.float64)
        ll = np.asarray(metrics["log_loss"], dtype=np.float64)
        summary[name] = {
            "draws": draws,
            "seed": seed,
            "delta_balanced_accuracy_ci95": np.quantile(ba, [0.025, 0.5, 0.975]).tolist(),
            "delta_log_loss_ci95": np.quantile(ll, [0.025, 0.5, 0.975]).tolist(),
            "probability_delta_balanced_accuracy_gt_zero": float(np.mean(ba > 0.0)),
            "probability_delta_log_loss_le_zero": float(np.mean(ll <= 0.0)),
        }
    return records, summary


def _finalize_metrics_remote() -> dict[str, Any]:
    import pandas as pd
    from whatsllm.experiments.r06a.modal_r06a_lm import _save_csv_with_scope, _write_json_with_scope

    dev, _external, split_sha, b03 = _load_remote_inputs(include_b03=True)
    discrim = _read_oof(Path("/vol") / DISCRIM_RUN_RELATIVE / "oof.parquet")
    mle = _read_oof(Path("/vol") / MLE_RUN_RELATIVE / "oof.parquet")
    expected_ids = dev.id.astype(str).tolist()
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, frame in (("M7C2", discrim), ("MLE_control", mle)):
        frame["id"] = frame.id.astype(str)
        if frame.id.duplicated().any() or set(frame.id) != set(expected_ids):
            raise ValueError(f"{name} OOF IDs do not align to the frozen Dev-50 projection")
        frame = frame.set_index("id").loc[expected_ids].reset_index()
        for column in ("prompt_id", "model", "r06_dev_fold"):
            if frame[column].astype(str).tolist() != dev[column].astype(str).tolist():
                raise ValueError(f"{name} OOF metadata differs from Dev-50 for {column}")
        score_columns = [f"score_{label}" for label in CANONICAL_LABELS]
        probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
        scores = frame[score_columns].to_numpy(dtype=np.float64)
        probabilities = frame[probability_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(scores).all() or not np.isfinite(probabilities).all():
            raise ValueError(f"{name} OOF scores/probabilities are not finite")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"{name} OOF probabilities are not normalized")
        arrays[name] = scores, probabilities

    labels = dev.model.astype(str).tolist()
    prompts = dev.prompt_id.astype(str).tolist()
    folds = dev.r06_dev_fold.astype(int).tolist()
    b03_probability = np.asarray(b03, dtype=np.float64)
    discrim_score, discrim_probability = arrays["M7C2"]
    mle_score, mle_probability = arrays["MLE_control"]
    discrim_blend = 0.8 * b03_probability + 0.2 * _softmax_numpy(discrim_score)
    mle_blend = 0.8 * b03_probability + 0.2 * _softmax_numpy(mle_score)
    discrim_blend /= discrim_blend.sum(axis=1, keepdims=True)
    mle_blend /= mle_blend.sum(axis=1, keepdims=True)
    groups = {
        "B03_D2": b03_probability,
        "M7C2_native": discrim_probability,
        "M7C2_fixed_0_8_B03_D2_plus_0_2_native": discrim_blend,
        "MLE_control_native": mle_probability,
        "MLE_control_fixed_0_8_B03_D2_plus_0_2_native": mle_blend,
    }
    metric_rows: list[dict[str, Any]] = []
    for name, probabilities in groups.items():
        metric_rows.extend(_metrics_rows_for_group(name, labels, probabilities, prompts, folds))
    bootstrap_records, bootstrap_summary = _paired_prompt_cluster_bootstrap(
        labels, prompts,
        {
            "M7C2_fixed_blend_vs_B03_D2": (discrim_blend, b03_probability),
            "M7C2_fixed_blend_vs_MLE_control_fixed_blend": (discrim_blend, mle_blend),
        },
    )
    for record in bootstrap_records:
        record.update({
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_SCOPE,
            "r06_split_sha256": split_sha,
        })
    metrics_frame = pd.DataFrame(metric_rows)
    bootstrap_frame = pd.DataFrame(bootstrap_records)
    artifact_root = Path("/vol") / ARTIFACT_RELATIVE
    artifact_root.mkdir(parents=True, exist_ok=True)
    metrics_path = artifact_root / "innov_m7c2_metrics.csv"
    bootstrap_path = artifact_root / "innov_m7c2_paired_bootstrap.csv"
    _save_csv_with_scope(metrics_frame, metrics_path, split_sha=split_sha)
    _save_csv_with_scope(bootstrap_frame, bootstrap_path, split_sha=split_sha)
    summary = _scope_payload({
        "format": "r06a_innov_m7c2_summary_v1",
        "base_model": BASE_MODEL,
        "architecture": {
            "frozen": "embeddings, blocks 0..26, final norm, lm_head",
            "adapted_module": "final block self_attn.v_proj",
            "rank": RANK,
            "alpha": ALPHA,
            "trainable_parameters": 81920,
        },
        "token_window": {"raw_text": True, "add_special_tokens": False, "content_tokens": CONTENT_TOKENS, "left_context": "eos_token_id", "sequence_length": SEQUENCE_LENGTH},
        "objective": {
            "discriminative": "weighted CE(softmax((S-row_mean(S))/0.05)) - 0.05*S_y",
            "mle_control": "weighted -S_y",
            "shrinkage": {"beta_family": BETA_FAMILY, "beta_delta": BETA_CONTRAST},
        },
        "fold_count": 5,
        "dev50_rows": len(dev),
        "dev50_prompts": dev.prompt_id.nunique(),
        "metrics": {
            name: {
                **_classification_metrics(labels, probabilities),
                "within_triple_accuracy": _within_triple_accuracy(labels, probabilities),
            }
            for name, probabilities in groups.items()
        },
        "fixed_blend_deltas": {
            "M7C2_vs_B03_D2": {
                "balanced_accuracy": _classification_metrics(labels, discrim_blend)["balanced_accuracy"] - _classification_metrics(labels, b03_probability)["balanced_accuracy"],
                "log_loss": _classification_metrics(labels, discrim_blend)["log_loss"] - _classification_metrics(labels, b03_probability)["log_loss"],
            },
            "M7C2_vs_MLE_control": {
                "balanced_accuracy": _classification_metrics(labels, discrim_blend)["balanced_accuracy"] - _classification_metrics(labels, mle_blend)["balanced_accuracy"],
                "log_loss": _classification_metrics(labels, discrim_blend)["log_loss"] - _classification_metrics(labels, mle_blend)["log_loss"],
            },
        },
        "paired_prompt_cluster_bootstrap": bootstrap_summary,
        "bootstrap_draws": 2000,
        "bootstrap_seed": 20261207,
        "output_files": [
            "research/NTL-R06A/artifacts/innov_m7c2_summary.json",
            "research/NTL-R06A/artifacts/innov_m7c2_metrics.csv",
            "research/NTL-R06A/artifacts/innov_m7c2_paired_bootstrap.csv",
        ],
    })
    summary_path = artifact_root / "innov_m7c2_summary.json"
    _write_json_with_scope(summary_path, summary, split_sha=split_sha)
    _commit_volume()
    return {
        "status": "COMPLETED",
        "files": [
            _bundle_volume_file(summary_path, f"{ARTIFACT_RELATIVE}/innov_m7c2_summary.json"),
            _bundle_volume_file(metrics_path, f"{ARTIFACT_RELATIVE}/innov_m7c2_metrics.csv"),
            _bundle_volume_file(bootstrap_path, f"{ARTIFACT_RELATIVE}/innov_m7c2_paired_bootstrap.csv"),
        ],
    }


def _write_local_artifact_bundle(result: dict[str, Any]) -> list[str]:
    roots = (Path(DISCRIM_RUN_RELATIVE), Path(MLE_RUN_RELATIVE), Path(ARTIFACT_RELATIVE))
    written: list[str] = []
    for entry in result.get("files", []):
        relative = Path(str(entry["path"]))
        if relative.is_absolute() or ".." in relative.parts or not any(relative.is_relative_to(root) for root in roots):
            raise ValueError(f"returned artifact path is outside the approved M7C-2 output roots: {relative}")
        payload = base64.b64decode(str(entry["content_b64"]), validate=True)
        if hashlib.sha256(payload).hexdigest() != str(entry["sha256"]):
            raise ValueError(f"returned artifact SHA-256 mismatch: {relative}")
        destination = PROJECT_ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        written.append(relative.as_posix())
        print(f"[M7C2] wrote {relative} ({len(payload)} bytes)", flush=True)
    return written


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_modal_cost_ledger(
    *,
    started_at_utc: str,
    completed_at_utc: str,
    cache_result: dict[str, Any],
    gpu_results: Sequence[dict[str, Any]],
) -> None:
    ledger_path = PROJECT_ROOT / ARTIFACT_RELATIVE / "modal_cost_ledger.json"
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("existing Modal cost ledger is malformed; refusing to replace it") from exc
    else:
        ledger = {"format_version": "modal_cost_ledger_v1", "jobs": []}
    if not isinstance(ledger, dict) or not isinstance(ledger.get("jobs"), list):
        raise ValueError("existing Modal cost ledger must contain a jobs list")
    gpu_seconds = float(sum(float(item["gpu_invocation_wall_seconds"]) for item in gpu_results))
    successful_arms = sum(item.get("status") == "COMPLETED" for item in gpu_results)
    status = "COMPLETED_PASS" if successful_arms == 2 else f"INCOMPLETE_{successful_arms}_OF_2_GPU_ARMS"
    estimated_with_reserve = gpu_seconds / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER
    started_key = started_at_utc.replace(":", "").replace("-", "")
    ledger["jobs"].append({
        "job_id": f"r06a_m7c2_l40s_{started_key}",
        "app_name": APP_NAME,
        "experiment": "R06A_M7C2_discriminative_plus_127tok_MLE_control",
        "profile": "modal_new_01",
        "gpu_type": "Nvidia L40S",
        "start_time_iso": started_at_utc,
        "end_time_iso": completed_at_utc,
        "wall_seconds": gpu_seconds,
        "hourly_rate_usd": L40S_USD_PER_HOUR,
        "formula_cost_usd": gpu_seconds / 3600.0 * L40S_USD_PER_HOUR,
        "estimated_cost_with_15_percent_reserve_usd": estimated_with_reserve,
        "cpu_cache_wall_seconds": float(cache_result.get("wall_seconds", 0.0)),
        "cpu_cache_status": cache_result.get("status"),
        "gpu_invocations": list(gpu_results),
        "status": status,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    })
    profile_name = str(ledger.get("rotation_policy", {}).get("initial_profile", "modal_new_01"))
    profiles = ledger.get("profiles")
    if isinstance(profiles, dict) and isinstance(profiles.get(profile_name), dict):
        profile = profiles[profile_name]
        profile["conservative_cumulative_usd"] = float(
            profile.get("conservative_cumulative_usd", 0.0)
        ) + estimated_with_reserve
    ledger["updated_at_iso"] = completed_at_utc
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _invoke_gpu_and_record(remote_function: Any, arm: str, gpu_results: list[dict[str, Any]]) -> dict[str, Any]:
    started = time.perf_counter()
    started_at = _utc_now_iso()
    try:
        result = remote_function.remote()
    except Exception as exc:
        gpu_results.append({
            "arm": arm,
            "gpu_invocation_wall_seconds": float(time.perf_counter() - started),
            "start_time_iso": started_at,
            "end_time_iso": _utc_now_iso(),
            "status": f"FAILED_{type(exc).__name__}",
            "model_repo_id": BASE_MODEL,
        })
        raise
    gpu_results.append({
        "arm": arm,
        "gpu_invocation_wall_seconds": float(time.perf_counter() - started),
        "start_time_iso": started_at,
        "end_time_iso": _utc_now_iso(),
        "status": str(result.get("status", "UNKNOWN")),
        "model_repo_id": BASE_MODEL,
    })
    return result


try:
    import modal  # type: ignore[import-not-found]
except ModuleNotFoundError:
    modal = None
    app = None
    MODEL_VOLUME = None
else:
    app = modal.App(APP_NAME)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    BASE_PACKAGES = (
        "numpy==2.2.2", "pandas==2.2.3", "pyarrow==19.0.1",
        "scipy==1.15.1", "scikit-learn==1.6.1",
    )
    CPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
        *BASE_PACKAGES, "torch==2.6.0", "huggingface_hub==0.30.2", "tokenizers>=0.20",
    )
    GPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
        *BASE_PACKAGES, "torch==2.6.0", "transformers==4.51.3",
        "accelerate==1.6.0", "huggingface_hub==0.30.2", "safetensors==0.5.3",
    )

    def _attach_approved_uploads(image: Any):
        for relative in UPLOAD_RELATIVE_PATHS:
            image = image.add_local_file(str(PROJECT_ROOT / relative), f"/root/{relative}", copy=False)
        image = image.add_local_dir(
            str(PROJECT_ROOT / CODE_DIRECTORY), "/root/src/whatsllm",
            copy=False, ignore=UPLOAD_IGNORE,
        )
        return image

    CPU_IMAGE = _attach_approved_uploads(CPU_IMAGE)
    GPU_IMAGE = _attach_approved_uploads(GPU_IMAGE)

    @app.function(
        image=CPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        cpu=2.0, memory=8192, timeout=600,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def cache_qwen3_1p7b_if_needed() -> dict[str, Any]:
        from huggingface_hub import snapshot_download

        model_dir = Path(MODEL_PATH)
        model_dir.mkdir(parents=True, exist_ok=True)
        cached = (model_dir / "config.json").is_file() and bool(list(model_dir.glob("*.safetensors")))
        if not cached:
            snapshot_download(
                repo_id=BASE_MODEL,
                local_dir=str(model_dir),
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"],
            )
        MODEL_VOLUME.commit()
        return {
            "status": "READY",
            "repo_id": BASE_MODEL,
            "volume_path": MODEL_PATH,
            "used_cached_volume": bool(cached),
        }

    @app.function(
        image=GPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        gpu="L40S", cpu=4.0, memory=32768, timeout=2700,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def run_m7c2_l40s() -> dict[str, Any]:
        return _run_arm_remote("discriminative")

    @app.function(
        image=GPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        gpu="L40S", cpu=4.0, memory=32768, timeout=2700,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def run_m7c2_mle_control_l40s() -> dict[str, Any]:
        return _run_arm_remote("mle_control")

    @app.function(
        image=CPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        cpu=4.0, memory=8192, timeout=600,
        single_use_containers=True, min_containers=0, scaledown_window=2, max_containers=1,
    )
    def finalize_m7c2_cpu() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        return _finalize_metrics_remote()

    @app.local_entrypoint()
    def modal_entrypoint() -> dict[str, Any]:
        validated = validate_upload_whitelist(_build_upload_path_list())
        print(
            f"M7C-2 upload whitelist passed: {len(validated)} filtered files, "
            f"{sum(path.stat().st_size for path in validated)} bytes",
            flush=True,
        )
        started_at_utc = _utc_now_iso()
        cache_result: dict[str, Any] = {"status": "NOT_RUN", "wall_seconds": 0.0}
        gpu_results: list[dict[str, Any]] = []
        result: dict[str, Any] = {}
        try:
            cache_started = time.perf_counter()
            try:
                cache_result = cache_qwen3_1p7b_if_needed.remote()
            except Exception as exc:
                cache_result = {
                    "status": f"FAILED_{type(exc).__name__}",
                    "wall_seconds": float(time.perf_counter() - cache_started),
                }
                raise
            cache_result["wall_seconds"] = float(time.perf_counter() - cache_started)
            print(f"Qwen model volume cache: {cache_result}", flush=True)
            discriminative = _invoke_gpu_and_record(run_m7c2_l40s, "discriminative", gpu_results)
            discriminative["local_files_written"] = _write_local_artifact_bundle(discriminative)
            discriminative.pop("files", None)
            result["m7c2"] = discriminative
            mle = _invoke_gpu_and_record(run_m7c2_mle_control_l40s, "mle_control", gpu_results)
            mle["local_files_written"] = _write_local_artifact_bundle(mle)
            mle.pop("files", None)
            result["mle_control"] = mle
            finalized = finalize_m7c2_cpu.remote()
            finalized["local_files_written"] = _write_local_artifact_bundle(finalized)
            finalized.pop("files", None)
            result["finalization"] = finalized
            return result
        finally:
            _write_modal_cost_ledger(
                started_at_utc=started_at_utc,
                completed_at_utc=_utc_now_iso(),
                cache_result=cache_result,
                gpu_results=gpu_results,
            )


if __name__ == "__main__":
    raise SystemExit(_local_cli())
