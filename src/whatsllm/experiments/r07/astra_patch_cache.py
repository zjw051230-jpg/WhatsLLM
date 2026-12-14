"""Frozen, row-local patch feature cache for the NTL-R07 Astra-1 NP experiment.

The extraction path is deliberately one passage at a time and never reads labels,
prompt identifiers, the official training CSV, or Holdout/Lockbox data.  Cached
arrays use NumPy's non-pickle formats and every output file is covered by a SHA-256
record in ``cache_manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import (
    scope_metadata,
    sha256_bytes,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


_SENTENCE_TERMINAL_RE = re.compile(r"[.!?]+(?:\s+|$)")
_SENTENCE_PUNCT_RE = re.compile(r"[.!?]+")
_CLAUSE_DELIMITER_RE = re.compile(r",|:|;|—|–| - ")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".onnx", ".msgpack")
_TOKENIZER_FILENAMES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
}
_CONFIG_FILENAMES = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
}


@dataclass(frozen=True)
class SpanSegmentation:
    """Token-index spans over the compact visible-token sequence."""

    visible_token_indices: tuple[int, ...]
    visible_offsets: tuple[tuple[int, int], ...]
    visible_char_end: int
    sent_spans: tuple[tuple[int, ...], ...]
    clause_spans: tuple[tuple[int, ...], ...]
    n_raw_sent_windows: int
    n_raw_clause_spans: int


@dataclass(frozen=True)
class PassageFeatures:
    whole: np.ndarray
    sent_pairs: np.ndarray
    clauses: np.ndarray
    sent_pairs_scrambled: np.ndarray
    clauses_scrambled: np.ndarray
    sent_count: int
    clause_count: int
    n_visible_tokens: int
    is_truncated: bool
    n_raw_sent_windows: int
    n_raw_clause_spans: int


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _flatten_batch(value: Any, *, name: str) -> np.ndarray:
    arr = _to_numpy(value)
    if arr.ndim >= 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 0:
        raise ValueError(f"{name} must contain a token sequence")
    return arr


def _trim_interval(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def sentence_char_intervals(visible_text: str) -> list[tuple[int, int]]:
    """Split visible text at sentence terminals while retaining character offsets."""
    intervals: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_TERMINAL_RE.finditer(visible_text):
        punct = _SENTENCE_PUNCT_RE.match(visible_text, match.start())
        if punct is None:
            continue
        end = punct.end()
        interval = _trim_interval(visible_text, cursor, end)
        if interval is not None:
            intervals.append(interval)
        cursor = match.end()
    interval = _trim_interval(visible_text, cursor, len(visible_text))
    if interval is not None:
        intervals.append(interval)
    return intervals


def clause_char_intervals(visible_text: str) -> list[tuple[int, int]]:
    """Split visible text at the registered clause delimiters."""
    intervals: list[tuple[int, int]] = []
    cursor = 0
    for match in _CLAUSE_DELIMITER_RE.finditer(visible_text):
        interval = _trim_interval(visible_text, cursor, match.start())
        if interval is not None and interval[1] - interval[0] >= 2:
            intervals.append(interval)
        cursor = match.end()
    interval = _trim_interval(visible_text, cursor, len(visible_text))
    if interval is not None and interval[1] - interval[0] >= 2:
        intervals.append(interval)
    return intervals


def _intervals_to_token_spans(
    intervals: Sequence[tuple[int, int]], visible_offsets: Sequence[tuple[int, int]]
) -> list[tuple[int, ...]]:
    spans: list[tuple[int, ...]] = []
    for c0, c1 in intervals:
        indices = tuple(
            i for i, (start, end) in enumerate(visible_offsets) if start < c1 and end > c0
        )
        if indices:
            spans.append(indices)
    return spans


def _fallback_span(n_visible: int) -> tuple[int, ...]:
    return tuple(range(n_visible))


def _cap_spans(spans: Sequence[tuple[int, ...]], max_spans: int) -> list[tuple[int, ...]]:
    if max_spans <= 0:
        raise ValueError("max_spans must be a positive integer")
    if len(spans) <= max_spans:
        return list(spans)
    selected = np.linspace(0, len(spans) - 1, max_spans).round().astype(int)
    ordered_unique = list(dict.fromkeys(int(i) for i in selected))
    return [spans[i] for i in ordered_unique]


def segment_text_to_token_spans(
    text: str,
    offset_mapping: Any,
    special_tokens_mask: Any | None = None,
    *,
    attention_mask: Any | None = None,
    max_spans: int = 8,
) -> SpanSegmentation:
    """Build sentence-pair and clause spans using only visible tokenizer offsets.

    Offset indices marked special (or with a ``(0, 0)`` offset) are removed before
    mapping.  Offsets are character positions, as returned by a fast HF tokenizer.
    Returned span positions index the compact visible-token sequence, not the raw
    tokenizer sequence.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if max_spans <= 0:
        raise ValueError("max_spans must be a positive integer")

    offsets_arr = _flatten_batch(offset_mapping, name="offset_mapping")
    if offsets_arr.ndim != 2 or offsets_arr.shape[1] != 2:
        raise ValueError("offset_mapping must have shape (tokens, 2) or (1, tokens, 2)")
    offsets = [(int(pair[0]), int(pair[1])) for pair in offsets_arr]
    n_tokens = len(offsets)

    if special_tokens_mask is None:
        special = np.zeros(n_tokens, dtype=bool)
    else:
        special = _flatten_batch(special_tokens_mask, name="special_tokens_mask").reshape(-1).astype(bool)
        if len(special) != n_tokens:
            raise ValueError("special_tokens_mask length does not match offset_mapping")
    if attention_mask is None:
        attended = np.ones(n_tokens, dtype=bool)
    else:
        attended = _flatten_batch(attention_mask, name="attention_mask").reshape(-1).astype(bool)
        if len(attended) != n_tokens:
            raise ValueError("attention_mask length does not match offset_mapping")

    visible_indices: list[int] = []
    visible_offsets: list[tuple[int, int]] = []
    for i, (start, end) in enumerate(offsets):
        if special[i] or not attended[i] or (start == 0 and end == 0):
            continue
        if start < 0 or end < start:
            raise ValueError(f"Invalid tokenizer offset at position {i}: {(start, end)}")
        start = min(start, len(text))
        end = min(end, len(text))
        if start == end:
            continue
        visible_indices.append(i)
        visible_offsets.append((start, end))

    visible_char_end = max((end for _, end in visible_offsets), default=0)
    visible_text = text[:visible_char_end]
    n_visible = len(visible_offsets)

    sentences = sentence_char_intervals(visible_text)
    sent_intervals = (
        [(sentences[i][0], sentences[i + 1][1]) for i in range(len(sentences) - 1)]
        if len(sentences) > 2
        else []
    )
    raw_sent = len(sent_intervals)
    sent_spans = _intervals_to_token_spans(sent_intervals, visible_offsets)
    if not sent_spans:
        sent_spans = [_fallback_span(n_visible)]
    sent_spans = _cap_spans(sent_spans, max_spans)

    clause_intervals = clause_char_intervals(visible_text)
    raw_clause = len(clause_intervals)
    clause_spans = _intervals_to_token_spans(clause_intervals, visible_offsets)
    if len(clause_spans) <= 1:
        clause_spans = [_fallback_span(n_visible)]
    clause_spans = _cap_spans(clause_spans, max_spans)

    return SpanSegmentation(
        visible_token_indices=tuple(visible_indices),
        visible_offsets=tuple(visible_offsets),
        visible_char_end=visible_char_end,
        sent_spans=tuple(sent_spans),
        clause_spans=tuple(clause_spans),
        n_raw_sent_windows=raw_sent,
        n_raw_clause_spans=raw_clause,
    )


def make_orthonormal_projection(hidden_size: int, proj_dim: int = 256, seed: int = 20261207) -> np.ndarray:
    """Create the fixed seeded ``(hidden_size, proj_dim)`` orthonormal matrix."""
    if hidden_size <= 0 or proj_dim <= 0:
        raise ValueError("hidden_size and proj_dim must be positive")
    if hidden_size < proj_dim:
        raise ValueError(f"hidden_size ({hidden_size}) must be >= proj_dim ({proj_dim})")
    rng = np.random.default_rng(int(seed))
    matrix = rng.standard_normal((hidden_size, proj_dim))
    q, r = np.linalg.qr(matrix, mode="reduced")
    diagonal = np.diag(r)
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    # A zero diagonal is exceedingly unlikely, but use a deterministic fallback.
    for j, diagonal_value in enumerate(diagonal):
        if diagonal_value == 0.0:
            pivot = int(np.argmax(np.abs(q[:, j])))
            signs[j] = -1.0 if q[pivot, j] < 0 else 1.0
    q *= signs[np.newaxis, :]
    return np.asarray(q, dtype=np.float32)


def passage_permutation(n_visible: int, *, seed: int, row_id: str | int) -> np.ndarray:
    """Return a deterministic, row-local token permutation independent of row order."""
    if n_visible < 0:
        raise ValueError("n_visible must be nonnegative")
    digest = hashlib.blake2b(f"{int(seed)}:{row_id}".encode("utf-8"), digest_size=16).digest()
    local_seed = int.from_bytes(digest, byteorder="little", signed=False)
    return np.random.default_rng(local_seed).permutation(n_visible)


def _pool_spans(hidden: np.ndarray, spans: Sequence[Sequence[int]], max_spans: int) -> np.ndarray:
    dim = hidden.shape[1]
    out = np.zeros((max_spans, dim), dtype=np.float32)
    for i, span in enumerate(spans):
        if i >= max_spans:
            break
        indices = np.asarray(span, dtype=np.int64)
        if indices.size:
            out[i] = hidden[indices].mean(axis=0, dtype=np.float64).astype(np.float32)
    return out


def _encoding_length(input_ids: Any) -> int:
    ids = _flatten_batch(input_ids, name="input_ids")
    return int(ids.shape[0])


def _tokenizer_output(tokenizer: Any, text: str, *, max_length: int) -> Mapping[str, Any]:
    return tokenizer(
        text,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )


def _is_truncated(tokenizer: Any, text: str, input_ids: Any, *, max_length: int) -> bool:
    truncated_length = _encoding_length(input_ids)
    if truncated_length < max_length:
        return False
    try:
        full_encoding = tokenizer(
            text,
            padding=False,
            truncation=False,
            return_tensors="pt",
        )
        return _encoding_length(full_encoding["input_ids"]) > truncated_length
    except (TypeError, NotImplementedError, KeyError):
        # Fast tokenizers support the full-length check.  This fallback is useful
        # for small injected test doubles and conservatively marks a full window.
        return truncated_length >= max_length


def extract_passage_features(
    text: str,
    row_id: str | int,
    tokenizer: Any,
    model: Any,
    projection: np.ndarray,
    *,
    max_length: int = 512,
    max_spans: int = 8,
    seed: int = 20261207,
    device: Any | None = None,
) -> PassageFeatures:
    """Run one unpadded model forward and pool real and scrambled patch views."""
    if max_length <= 0 or max_length > 512:
        raise ValueError("max_length must be between 1 and 512")
    if max_spans <= 0:
        raise ValueError("max_spans must be positive")

    import torch

    encoding = _tokenizer_output(tokenizer, text, max_length=max_length)
    input_ids = encoding["input_ids"]
    if _encoding_length(input_ids) > max_length:
        raise ValueError("tokenizer violated truncation/max_length contract")
    attention = encoding.get("attention_mask")
    if attention is None:
        attention = torch.ones_like(input_ids)

    model_inputs: dict[str, Any] = {}
    for key, value in encoding.items():
        if key in {"offset_mapping", "special_tokens_mask", "overflow_to_sample_mapping", "num_truncated_tokens"}:
            continue
        if not hasattr(value, "to"):
            value = torch.as_tensor(value)
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if device is not None:
            value = value.to(device)
        model_inputs[key] = value
    if "attention_mask" not in model_inputs:
        value = attention if hasattr(attention, "to") else torch.as_tensor(attention)
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if device is not None:
            value = value.to(device)
        model_inputs["attention_mask"] = value

    try:
        model.eval()
    except AttributeError:
        pass
    with torch.inference_mode():
        outputs = model(**model_inputs, output_hidden_states=True)
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None and isinstance(outputs, Mapping):
        hidden_states = outputs.get("hidden_states")
    if hidden_states is None or len(hidden_states) < 2:
        raise ValueError("model must return hidden_states with a penultimate layer")
    penultimate = hidden_states[-2]
    if penultimate.ndim != 3 or penultimate.shape[0] != 1:
        raise ValueError("model output must have shape (1, tokens, hidden_size)")

    segmentation = segment_text_to_token_spans(
        text,
        encoding["offset_mapping"],
        encoding.get("special_tokens_mask"),
        attention_mask=attention,
        max_spans=max_spans,
    )
    if penultimate.shape[1] != _encoding_length(input_ids):
        raise ValueError("penultimate sequence length does not match tokenizer output")
    projection = np.asarray(projection, dtype=np.float32)
    if projection.ndim != 2 or penultimate.shape[2] != projection.shape[0]:
        raise ValueError("projection shape does not match model hidden size")

    if segmentation.visible_token_indices:
        token_positions = torch.as_tensor(segmentation.visible_token_indices, dtype=torch.long, device=penultimate.device)
        visible_hidden = penultimate[0].index_select(0, token_positions).float().cpu().numpy()
        h_visible = np.asarray(visible_hidden, dtype=np.float32) @ projection
    else:
        h_visible = np.zeros((0, projection.shape[1]), dtype=np.float32)
    # Accumulate in float64 and store float32.  This also makes the whole mean
    # insensitive to the summation order induced by a token permutation.
    whole = h_visible.mean(axis=0, dtype=np.float64).astype(np.float32) if len(h_visible) else np.zeros(projection.shape[1], dtype=np.float32)

    sent = _pool_spans(h_visible, segmentation.sent_spans, max_spans)
    clauses = _pool_spans(h_visible, segmentation.clause_spans, max_spans)
    perm = passage_permutation(len(h_visible), seed=seed, row_id=row_id)
    h_scrambled = h_visible[perm]
    sent_scrambled = _pool_spans(h_scrambled, segmentation.sent_spans, max_spans)
    clauses_scrambled = _pool_spans(h_scrambled, segmentation.clause_spans, max_spans)

    return PassageFeatures(
        whole=np.asarray(whole, dtype=np.float32),
        sent_pairs=sent,
        clauses=clauses,
        sent_pairs_scrambled=sent_scrambled,
        clauses_scrambled=clauses_scrambled,
        sent_count=len(segmentation.sent_spans),
        clause_count=len(segmentation.clause_spans),
        n_visible_tokens=len(h_visible),
        is_truncated=_is_truncated(tokenizer, text, input_ids, max_length=max_length),
        n_raw_sent_windows=segmentation.n_raw_sent_windows,
        n_raw_clause_spans=segmentation.n_raw_clause_spans,
    )


def _features_as_dict(features: PassageFeatures) -> dict[str, np.ndarray]:
    return {
        "whole": features.whole,
        "sent_pairs": features.sent_pairs,
        "clauses": features.clauses,
        "sent_pairs_scrambled": features.sent_pairs_scrambled,
        "clauses_scrambled": features.clauses_scrambled,
    }


def _max_feature_diff(a: PassageFeatures, b: PassageFeatures) -> float:
    diffs = [float(np.max(np.abs(x - y))) if x.size else 0.0 for x, y in zip(_features_as_dict(a).values(), _features_as_dict(b).values())]
    return max(diffs, default=0.0)


def _model_hidden_size(model: Any) -> int:
    config = getattr(model, "config", None)
    for name in ("hidden_size", "d_model", "dim"):
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    raise ValueError("model config must expose hidden_size, d_model, or dim")


def _normalise_rows(rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in records:
        missing = {"id", "source_group", "text"} - set(row)
        if missing:
            raise ValueError(f"row is missing required fields: {sorted(missing)}")
        row_id = str(row["id"])
        if row_id in seen:
            raise ValueError(f"duplicate row id: {row_id}")
        seen.add(row_id)
        text = row["text"]
        if not isinstance(text, str):
            raise TypeError(f"text for id {row_id!r} must be a string")
        normalized.append({"id": row_id, "source_group": str(row["source_group"]), "text": text})
    if not normalized:
        raise ValueError("at least one row is required")
    return normalized


def _write_npy(path: pathlib.Path, array: np.ndarray) -> None:
    with path.open("wb") as f:
        np.save(f, array, allow_pickle=False)


def _hash_records(records: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(list(records), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)


def _hash_model_directory(model_dir: pathlib.Path) -> dict[str, str]:
    """Hash local model, config and tokenizer files without recording absolute paths."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")
    all_records: list[dict[str, Any]] = []
    weight_records: list[dict[str, Any]] = []
    config_records: list[dict[str, Any]] = []
    tokenizer_records: list[dict[str, Any]] = []
    # Model snapshots may use symlinks into an offline HF cache; hash the bytes
    # resolved by the local path while recording only the model-relative name.
    for path in sorted(p for p in model_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(model_dir).as_posix()
        record = {"path": rel, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        all_records.append(record)
        name = path.name.lower()
        if name.endswith(_WEIGHT_SUFFIXES):
            weight_records.append(record)
        if name in _CONFIG_FILENAMES:
            config_records.append(record)
        if name in _TOKENIZER_FILENAMES or name.startswith("vocab."):
            tokenizer_records.append(record)
    if not all_records:
        raise ValueError(f"model directory contains no regular files: {model_dir}")
    return {
        "model_sha256": _hash_records(weight_records or all_records),
        "config_sha256": _hash_records(config_records),
        "tokenizer_sha256": _hash_records(tokenizer_records),
        "model_directory_sha256": _hash_records(all_records),
    }


def _stratified_p1_pilot_rows(p1: pd.DataFrame, pilot_n: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    if pilot_n <= 0:
        raise ValueError("pilot_n must be positive")
    if p1.empty:
        raise ValueError("P1 dataset is empty")
    ranked = p1.copy()
    ranked["_char_length"] = ranked["text"].map(lambda value: len(str(value)))
    ranked = ranked.sort_values(["_char_length", "id"], kind="mergesort").reset_index(drop=True)
    strata = [
        ranked.iloc[indices].reset_index(drop=True)
        for indices in np.array_split(np.arange(len(ranked)), 3)
    ]
    n = min(int(pilot_n), len(ranked))
    if n == 1:
        quotas = [0, 1, 0]
    elif n == 2:
        quotas = [1, 0, 1]
    else:
        base, remainder = divmod(n, 3)
        quotas = [base + (remainder > 0), base + (remainder > 1), base]
    labels = ("short", "median", "long")
    selected: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for label, stratum, quota in zip(labels, strata, quotas):
        take = min(int(quota), len(stratum))
        counts[label] = take
        if take:
            positions = np.linspace(0, len(stratum) - 1, take).round().astype(int)
            selected.append(stratum.iloc[positions])
    picked = pd.concat(selected, ignore_index=True) if selected else ranked.iloc[:0].copy()
    picked = picked.drop(columns=["_char_length"])
    return picked, {
        "selection": "P1-only short/median/long character-length strata",
        "requested_n": int(pilot_n),
        "selected_n": len(picked),
        "stratum_counts": counts,
    }


def _load_local_backbone(model_dir: pathlib.Path, dtype_name: str) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if dtype_name not in dtype_map:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not getattr(tokenizer, "is_fast", True):
        raise ValueError("a fast tokenizer with character offsets is required")
    model = AutoModel.from_pretrained(
        str(model_dir),
        output_hidden_states=True,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype_map[dtype_name],
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=dtype_map[dtype_name])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    return tokenizer, model, device


def _combine_authorized_rows(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(
        [
            datasets["dev"][["id", "source_group", "text"]],
            datasets["p1"][["id", "source_group", "text"]],
            datasets["p2"][["id", "source_group", "text"]],
        ],
        ignore_index=True,
    )


def run_cache(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = pathlib.Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_existing:
        raise FileExistsError(f"output directory is not empty: {out_dir}; pass --allow-existing to reuse it")

    root = pathlib.Path(args.root)
    if args.pilot_n > 0:
        # The preflight path reads only the curated P1 file so no Dev passages
        # are loaded or forwarded during pilot work.
        p1_path = root / "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"
        p1 = pd.read_parquet(p1_path)
        required = {"id", "text"}
        if not required.issubset(p1.columns):
            raise ValueError(f"P1 pilot source lacks required columns: {sorted(required - set(p1.columns))}")
        if len(p1) != 2466 or p1["id"].astype(str).duplicated().any():
            raise ValueError("P1 pilot source does not match the authorized 2,466 unique-row contract")
        p1 = p1[["id", "text"]].copy()
        p1["source_group"] = "p1"
        rows, pilot_meta = _stratified_p1_pilot_rows(p1, args.pilot_n)
    else:
        datasets = verify_r06_split_and_load_datasets(root)
        rows, pilot_meta = _combine_authorized_rows(datasets), None
    model_dir = pathlib.Path(args.models_root) / args.backbone
    file_hashes = _hash_model_directory(model_dir)
    tokenizer, model, device = _load_local_backbone(model_dir, args.dtype)
    provenance = {
        **file_hashes,
        "code_sha256": sha256_file(pathlib.Path(__file__)),
    }
    return build_patch_cache(
        rows,
        tokenizer,
        model,
        out_dir,
        backbone=args.backbone,
        max_length=args.max_length,
        max_spans=args.max_spans,
        proj_dim=args.proj_dim,
        seed=args.seed,
        dtype=args.dtype,
        allow_existing=args.allow_existing,
        provenance=provenance,
        extra_metadata=pilot_meta,
        device=device,
    )


def build_patch_cache(
    rows: pd.DataFrame | Iterable[Mapping[str, Any]],
    tokenizer: Any,
    model: Any,
    out_dir: pathlib.Path,
    *,
    backbone: str,
    max_length: int = 512,
    max_spans: int = 8,
    proj_dim: int = 256,
    seed: int = 20261207,
    dtype: str = "float32",
    allow_existing: bool = False,
    provenance: Mapping[str, str] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    parity_tolerance: float = 1e-4,
    device: Any | None = None,
) -> dict[str, Any]:
    """Extract rows with injected tokenizer/model and write the complete cache."""
    if max_length <= 0 or max_length > 512:
        raise ValueError("max_length must be between 1 and 512")
    if max_spans <= 0:
        raise ValueError("max_spans must be positive")
    normalized = _normalise_rows(rows)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()) and not allow_existing:
        raise FileExistsError(f"output directory is not empty: {out_dir}; pass --allow-existing to reuse it")

    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    projection = make_orthonormal_projection(_model_hidden_size(model), proj_dim, seed)
    n_rows = len(normalized)
    whole = np.zeros((n_rows, proj_dim), dtype=np.float32)
    sent = np.zeros((n_rows, max_spans, proj_dim), dtype=np.float32)
    clauses = np.zeros_like(sent)
    sent_scrambled = np.zeros_like(sent)
    clauses_scrambled = np.zeros_like(sent)
    sent_counts = np.zeros(n_rows, dtype=np.int32)
    clause_counts = np.zeros(n_rows, dtype=np.int32)
    index_rows: list[dict[str, Any]] = []
    features_by_id: dict[str, PassageFeatures] = {}

    for i, row in enumerate(normalized):
        feature = extract_passage_features(
            row["text"], row["id"], tokenizer, model, projection,
            max_length=max_length, max_spans=max_spans, seed=seed, device=device,
        )
        features_by_id[row["id"]] = feature
        whole[i] = feature.whole
        sent[i] = feature.sent_pairs
        clauses[i] = feature.clauses
        sent_scrambled[i] = feature.sent_pairs_scrambled
        clauses_scrambled[i] = feature.clauses_scrambled
        sent_counts[i] = feature.sent_count
        clause_counts[i] = feature.clause_count
        index_rows.append({
            "id": row["id"],
            "source_group": row["source_group"],
            "text_sha256": sha256_bytes(row["text"].encode("utf-8")),
            "n_visible_tokens": feature.n_visible_tokens,
            "is_truncated": bool(feature.is_truncated),
            "n_raw_sent_windows": feature.n_raw_sent_windows,
            "n_raw_clause_spans": feature.n_raw_clause_spans,
            "sent_count": feature.sent_count,
            "clause_count": feature.clause_count,
        })

    probe_rows = sorted(normalized, key=lambda row: row["id"])[: min(8, n_rows)]
    repeat_diffs: list[float] = []
    order_diffs: list[float] = []
    for row in probe_rows:
        repeated = extract_passage_features(
            row["text"], row["id"], tokenizer, model, projection,
            max_length=max_length, max_spans=max_spans, seed=seed, device=device,
        )
        repeat_diffs.append(_max_feature_diff(features_by_id[row["id"]], repeated))
    for row in reversed(probe_rows):
        reordered = extract_passage_features(
            row["text"], row["id"], tokenizer, model, projection,
            max_length=max_length, max_spans=max_spans, seed=seed, device=device,
        )
        order_diffs.append(_max_feature_diff(features_by_id[row["id"]], reordered))
    repeat_max = max(repeat_diffs, default=0.0)
    order_max = max(order_diffs, default=0.0)
    if repeat_max > parity_tolerance or order_max > parity_tolerance:
        raise RuntimeError(
            f"probe parity failed: repeat={repeat_max:.8g}, order={order_max:.8g}, "
            f"tolerance={parity_tolerance:.8g}"
        )

    import torch

    if torch.cuda.is_available():
        try:
            peak_cuda_reserved_mib = float(torch.cuda.max_memory_reserved(device) / (1024**2))
        except (AttributeError, RuntimeError):
            peak_cuda_reserved_mib = None
    else:
        peak_cuda_reserved_mib = 0.0

    row_index = pd.DataFrame(index_rows, columns=[
        "id", "source_group", "text_sha256", "n_visible_tokens", "is_truncated",
        "n_raw_sent_windows", "n_raw_clause_spans", "sent_count", "clause_count",
    ])
    index_path = out_dir / "row_index.parquet"
    npz_path = out_dir / "patch_features.npz"
    projection_path = out_dir / "proj_Q.npy"
    if not allow_existing:
        collisions = [str(p.name) for p in (index_path, npz_path, projection_path, out_dir / "cache_manifest.json") if p.exists()]
        if collisions:
            raise FileExistsError(f"refusing to overwrite existing cache files: {collisions}")
    row_index.to_parquet(index_path, index=False)
    np.savez_compressed(
        npz_path,
        whole=whole,
        sent_pairs=sent,
        clauses=clauses,
        sent_pairs_scrambled=sent_scrambled,
        clauses_scrambled=clauses_scrambled,
        sent_counts=sent_counts,
        clause_counts=clause_counts,
        proj_Q=projection,
    )
    _write_npy(projection_path, projection)

    file_records = [
        {"path": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in (index_path, npz_path, projection_path)
    ]
    elapsed = time.perf_counter() - started
    manifest: dict[str, Any] = {
        "format": "ntl_r07_astra_patch_cache_v1",
        "created_at_utc": started_at,
        "backbone": backbone,
        "n_rows": n_rows,
        "max_length": max_length,
        "max_spans": max_spans,
        "proj_dim": proj_dim,
        "seed": int(seed),
        "dtype": dtype,
        "forward_contract": {
            "batch_size": 1,
            "padding": False,
            "truncation": True,
            "local_files_only": True,
            "trust_remote_code": False,
            "layer": "hidden_states[-2]",
        },
        "parity": {
            "single_pass_repeat": {"n_probe_passages": len(probe_rows), "max_abs_diff": repeat_max},
            "order_permutation": {"n_probe_passages": len(probe_rows), "max_abs_diff": order_max},
            "max_abs_diff": max(repeat_max, order_max),
            "tolerance": parity_tolerance,
        },
        "timing": {
            "started_at_utc": started_at,
            "elapsed_sec": elapsed,
            "seconds_per_cached_row": elapsed / n_rows,
        },
        "peak_cuda_reserved_mib": peak_cuda_reserved_mib,
        "projection": {"shape": list(projection.shape), "dtype": str(projection.dtype)},
        "provenance": {
            "code_sha256": sha256_file(pathlib.Path(__file__)),
            **dict(provenance or {}),
        },
        "files": file_records,
        **scope_metadata(),
    }
    if extra_metadata:
        manifest["run_metadata"] = dict(extra_metadata)
    manifest_path = out_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--models-root", type=pathlib.Path, required=True)
    parser.add_argument("--backbone", choices=("modernbert-large", "deberta-v3-large"), required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-spans", type=int, default=8)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--pilot-n", type=int, default=0)
    parser.add_argument("--allow-existing", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_length <= 0 or args.max_length > 512:
        raise SystemExit("--max-length must be between 1 and 512")
    if args.max_spans <= 0 or args.proj_dim <= 0:
        raise SystemExit("--max-spans and --proj-dim must be positive")
    if args.pilot_n < 0:
        raise SystemExit("--pilot-n must be nonnegative")
    manifest = run_cache(args)
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "n_rows": manifest["n_rows"],
        "repeat_max_abs_diff": manifest["parity"]["single_pass_repeat"]["max_abs_diff"],
        "order_max_abs_diff": manifest["parity"]["order_permutation"]["max_abs_diff"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
