"""R09 Track A sequential probability fingerprints.

The numerical helpers are offline and deterministic. Model loading happens only
inside :func:`extract_reference_trajectory_cache`, after path validation, and
uses local snapshots. Cached arrays contain compact per-position scalars only.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import pathlib
import re
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from whatsllm.experiments.r06a import m7b_uid_features
from whatsllm.experiments.r09 import contracts


SCALAR_NAMES = ("log_rank", "surprisal", "entropy", "top1_gap")
TOKEN_TYPE_NAMES = ("punct", "function_word", "content_word", "other_subword")
TOKEN_TYPE_MASKED = np.uint8(255)
MAX_LOGIT_CHUNK = 64
M0_WIDTH = 52
M1_WIDTH = 84
M2_WIDTH = 76
A0123_WIDTH = M0_WIDTH + 190
PERMUTATION_DOMAIN = "R09-A-PERM"
DEFAULT_SMOOTHING_GRID = (0.5, 1.0, 2.0)

_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", flags=re.UNICODE)
_FUNCTION_WORDS = frozenset(
    "a an the and or but nor so yet if then else as than that which who whom whose what when where why how "
    "in on at to of for from with by about into over under through between upon out up down off before after "
    "is am are was were be been being have has had do does did can could may might must shall should will would "
    "I me my mine we us our ours you your yours he him his she her hers it its they them their theirs "
    "this these those there here all any some no not none each every both either neither such very also just".split()
)
_FUNCTION_WORDS = frozenset(unicodedata.normalize("NFKC", word).casefold().replace("’", "'") for word in _FUNCTION_WORDS)


def _stable_lse_fp32(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable log-sum-exp whose reductions remain float32."""
    z = np.asarray(values, dtype=np.float32)
    maximum = np.max(z, axis=axis, keepdims=True)
    shifted = z - maximum
    total = np.sum(np.exp(shifted, dtype=np.float32), axis=axis, keepdims=True, dtype=np.float32)
    result = maximum + np.log(total, dtype=np.float32)
    return np.squeeze(result, axis=axis).astype(np.float32, copy=False)


def _token_types_array(token_types: Any, n: int) -> np.ndarray:
    if token_types is None:
        return np.full(n, 3, dtype=np.uint8)
    values = np.asarray(token_types)
    if values.ndim != 1 or len(values) != n:
        raise ValueError("token_types must be a one-dimensional array aligned with target tokens")
    if values.dtype.kind in "USO":
        values = classify_token_types(values.tolist())
    values = np.asarray(values, dtype=np.uint8)
    if np.any(~np.isin(values, np.asarray([0, 1, 2, 3, 255], dtype=np.uint8))):
        raise ValueError("token_types must use 0..3 or masked value 255")
    return values.copy()


def _conditional_tail_row(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Return p, e, V, I, q using FP32 expectations for one vocabulary row."""
    z = np.asarray(logits, dtype=np.float32)
    log_z = _stable_lse_fp32(z)
    logp = z - log_z
    p = np.exp(logp, dtype=np.float32)
    surprisal = -logp
    entropy = np.sum(p * surprisal, dtype=np.float32)
    e = surprisal - entropy
    variance = np.sum(p * e * e, dtype=np.float32)
    if not np.isfinite(variance) or variance <= np.float32(1e-8):
        q = np.zeros_like(z, dtype=np.float32)
        return p, e.astype(np.float32, copy=False), float(variance), 0.0, q
    root_variance = np.sqrt(variance, dtype=np.float32)
    h = np.maximum(e - root_variance, np.float32(0.0)).astype(np.float32, copy=False)
    mean_h = np.sum(p * h, dtype=np.float32)
    centered_h = h - mean_h
    covariance = np.sum(p * centered_h * e, dtype=np.float32)
    slope = covariance / variance
    q = centered_h - slope * e
    variance_h = np.sum(p * centered_h * centered_h, dtype=np.float32)
    information = max(float(variance_h - slope * slope * variance), 0.0)
    return p, e.astype(np.float32, copy=False), float(variance), information, q.astype(np.float32, copy=False)


def conditional_tail_components(logits: Any) -> dict[str, Any]:
    """Compute Astra §10.3's reference-distribution quantities for one prefix.

    This diagnostic helper returns vocabulary-sized arrays in memory. The cache
    builder only persists four scalar values per target position.
    """
    z = np.asarray(logits, dtype=np.float32)
    if z.ndim != 1 or z.size < 2 or not np.isfinite(z).all():
        raise ValueError("logits must be a finite one-dimensional vector with at least two classes")
    p, e, variance, information, q = _conditional_tail_row(z)
    return {"p": p, "e": e, "q": q, "variance": variance, "information": information}


def tail_score_expectation_under_tilt(logits: Any, score: Any, direction: Any, strength: float) -> float:
    """Evaluate a score expectation under a normalized exponential tilt."""
    z = np.asarray(logits, dtype=np.float32)
    q = np.asarray(score, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    if z.ndim != 1 or q.shape != z.shape or d.shape != z.shape:
        raise ValueError("logits, score, and direction must be aligned vectors")
    logp = z.astype(np.float64) - _stable_lse_fp32(z).astype(np.float64)
    logw = logp + float(strength) * d
    logw -= np.max(logw)
    weights = np.exp(logw)
    weights /= weights.sum()
    return float(np.dot(weights, q))


def _reduce_logits_numpy(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, ...]:
    z = np.asarray(logits, dtype=np.float32)
    target = np.asarray(targets, dtype=np.int64)
    if z.ndim != 2 or target.ndim != 1 or len(z) != len(target):
        raise ValueError("logits must be positions x vocabulary and align with shifted target IDs")
    if z.shape[1] < 2 or np.any(target < 0) or np.any(target >= z.shape[1]):
        raise ValueError("target IDs must be valid indices and vocabulary width must be at least two")
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    lse = _stable_lse_fp32(z, axis=1)
    rows = np.arange(len(target))
    target_logp = z[rows, target] - lse
    logp = z - lse[:, None]
    p = np.exp(logp, dtype=np.float32)
    safe_logp = np.where(p > 0, logp, np.float32(0.0))
    entropy = -np.sum(p * safe_logp, axis=1, dtype=np.float32)
    rank = 1 + np.count_nonzero(z > z[rows, target, None], axis=1)
    top2 = np.partition(z, kth=z.shape[1] - 2, axis=1)[:, -2:]
    gap = np.max(top2, axis=1) - np.min(top2, axis=1)
    e = -logp - entropy[:, None]
    variance = np.sum(p * e * e, axis=1, dtype=np.float32)
    valid_var = variance > np.float32(1e-8)
    h = np.maximum(e - np.sqrt(np.maximum(variance, 0.0), dtype=np.float32)[:, None], np.float32(0.0))
    mean_h = np.sum(p * h, axis=1, dtype=np.float32)
    centered_h = h - mean_h[:, None]
    covariance = np.sum(p * centered_h * e, axis=1, dtype=np.float32)
    slope = np.divide(covariance, variance, out=np.zeros_like(covariance), where=valid_var)
    q = centered_h - slope[:, None] * e
    q[~valid_var] = 0.0
    variance_h = np.sum(p * centered_h * centered_h, axis=1, dtype=np.float32)
    information = np.maximum(variance_h - slope * slope * variance, np.float32(0.0))
    information[~valid_var] = 0.0
    observed_e = -target_logp - entropy
    observed_q = q[rows, target]
    return (
        np.log1p(rank).astype(np.float32),
        (-target_logp).astype(np.float32),
        entropy.astype(np.float32),
        gap.astype(np.float32),
        observed_e.astype(np.float32),
        observed_q.astype(np.float32),
        variance.astype(np.float32),
        information.astype(np.float32),
    )


def extract_token_trajectories_from_logits(
    logits: Any,
    input_ids: Any,
    attention_mask: Any = None,
    token_types: Any = None,
) -> dict[str, np.ndarray]:
    """Extract shifted next-token features, with masked positions retained.

    ``logits[t]`` predicts ``input_ids[t+1]``. Invalid targets are represented
    by zero-valued scalars and token type 255, preserving holes and offsets.
    Vocabulary reductions are performed in FP32 and in at most 64-row chunks.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("input_ids must be one-dimensional")
    if hasattr(logits, "detach") and hasattr(logits, "shape"):
        tensor = logits
        if getattr(tensor, "ndim", None) == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if getattr(tensor, "ndim", None) != 2:
            raise ValueError("logits must have shape positions x vocabulary")
        num_logits, vocab = int(tensor.shape[0]), int(tensor.shape[1])
        if num_logits > max(len(ids) - 1, 0):
            tensor = tensor[: max(len(ids) - 1, 0)]
            num_logits = int(tensor.shape[0])
        if vocab < 2:
            raise ValueError("logits vocabulary must contain at least two entries")
        device = tensor.device
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch-backed path only
            raise RuntimeError("torch is required for tensor logits") from exc
        z = tensor.to(dtype=torch.float32)
        values = np.zeros((num_logits, 4), dtype=np.float32)
        extras = np.zeros((num_logits, 4), dtype=np.float32)
        target_types = _token_types_array(token_types, len(ids))
        target_types = target_types[1 : num_logits + 1]
        mask = np.ones(len(ids), dtype=bool) if attention_mask is None else np.asarray(attention_mask, dtype=bool)
        if mask.ndim != 1 or len(mask) not in (len(ids), num_logits):
            raise ValueError("attention_mask must align with input_ids or logit positions")
        if len(mask) == num_logits:
            valid = mask.copy()
        else:
            valid = mask[:num_logits] & mask[1 : num_logits + 1]
        valid &= target_types != TOKEN_TYPE_MASKED
        positions = np.flatnonzero(valid)
        if len(positions):
            target_tensor = torch.as_tensor(ids[1 : num_logits + 1], dtype=torch.long, device=device)
            for start in range(0, len(positions), MAX_LOGIT_CHUNK):
                chunk_idx = positions[start : start + MAX_LOGIT_CHUNK]
                idx = torch.as_tensor(chunk_idx, dtype=torch.long, device=device)
                chunk = z.index_select(0, idx)
                target = target_tensor.index_select(0, idx)
                lse = torch.logsumexp(chunk, dim=1)
                target_logp = chunk.gather(1, target[:, None]).squeeze(1) - lse
                logp = chunk - lse[:, None]
                p = torch.exp(logp)
                entropy = -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(dim=1)
                target_values = chunk.gather(1, target[:, None]).squeeze(1)
                rank = 1 + (chunk > target_values[:, None]).sum(dim=1)
                top2 = torch.topk(chunk, k=2, dim=1, largest=True, sorted=True).values
                gap = top2[:, 0] - top2[:, 1]
                e = -logp - entropy[:, None]
                variance = (p * e.square()).sum(dim=1)
                h = torch.clamp(e - torch.sqrt(torch.clamp(variance, min=0.0))[:, None], min=0.0)
                mean_h = (p * h).sum(dim=1)
                centered_h = h - mean_h[:, None]
                covariance = (p * centered_h * e).sum(dim=1)
                slope = torch.where(variance > 1e-8, covariance / torch.clamp(variance, min=1e-30), torch.zeros_like(variance))
                q = centered_h - slope[:, None] * e
                q = torch.where(variance[:, None] > 1e-8, q, torch.zeros_like(q))
                variance_h = (p * centered_h.square()).sum(dim=1)
                information = torch.clamp(variance_h - slope.square() * variance, min=0.0)
                information = torch.where(variance > 1e-8, information, torch.zeros_like(information))
                observed_e = -target_logp - entropy
                observed_q = q.gather(1, target[:, None]).squeeze(1)
                reduced = torch.stack((torch.log1p(rank.to(torch.float32)), -target_logp, entropy, gap), dim=1)
                tail = torch.stack((observed_e, observed_q, variance, information), dim=1)
                values[chunk_idx] = reduced.detach().cpu().numpy().astype(np.float32, copy=False)
                extras[chunk_idx] = tail.detach().cpu().numpy().astype(np.float32, copy=False)
        valid &= np.isfinite(values).all(axis=1) & np.isfinite(extras).all(axis=1)
        target_types[~valid] = TOKEN_TYPE_MASKED
        values[~valid] = 0.0
        extras[~valid] = 0.0
        return _trajectory_result(values, target_types, valid, extras)

    z = np.asarray(logits, dtype=np.float32)
    if z.ndim == 3:
        if z.shape[0] != 1:
            raise ValueError("batched logits are accepted only for a singleton input")
        z = z[0]
    if z.ndim != 2:
        raise ValueError("logits must have shape positions x vocabulary")
    n = min(len(z), max(len(ids) - 1, 0))
    z = z[:n]
    target_types = _token_types_array(token_types, len(ids))[1 : n + 1]
    if attention_mask is None:
        valid = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(attention_mask, dtype=bool)
        if mask.ndim != 1 or len(mask) not in (len(ids), n):
            raise ValueError("attention_mask must align with input_ids or logit positions")
        valid = mask.copy() if len(mask) == n else mask[:n] & mask[1 : n + 1]
    valid &= target_types != TOKEN_TYPE_MASKED
    values = np.zeros((n, 4), dtype=np.float32)
    extras = np.zeros((n, 4), dtype=np.float32)
    valid_idx = np.flatnonzero(valid)
    targets = ids[1 : n + 1]
    for start in range(0, len(valid_idx), MAX_LOGIT_CHUNK):
        chunk_idx = valid_idx[start : start + MAX_LOGIT_CHUNK]
        reduced = _reduce_logits_numpy(z[chunk_idx], targets[chunk_idx])
        values[chunk_idx] = np.stack(reduced[:4], axis=1)
        extras[chunk_idx] = np.stack(reduced[4:], axis=1)
    valid &= np.isfinite(values).all(axis=1) & np.isfinite(extras).all(axis=1)
    target_types[~valid] = TOKEN_TYPE_MASKED
    values[~valid] = 0.0
    extras[~valid] = 0.0
    return _trajectory_result(values, target_types, valid, extras)


def _trajectory_result(values: np.ndarray, token_types: np.ndarray, mask: np.ndarray, extras: np.ndarray) -> dict[str, np.ndarray]:
    result = {
        "values": np.asarray(values, dtype=np.float32),
        "token_types": np.asarray(token_types, dtype=np.uint8),
        "valid_mask": np.asarray(mask, dtype=bool),
        "tail_e": np.asarray(extras[:, 0], dtype=np.float32),
        "tail_q": np.asarray(extras[:, 1], dtype=np.float32),
        "tail_variance": np.asarray(extras[:, 2], dtype=np.float32),
        "tail_information": np.asarray(extras[:, 3], dtype=np.float32),
    }
    for i, name in enumerate(SCALAR_NAMES):
        result[name] = result["values"][:, i]
    return result


def classify_token_types(tokens: Sequence[Any]) -> np.ndarray:
    """Classify decoded tokens as punct/function/content/subword uint8 values."""
    result = np.empty(len(tokens), dtype=np.uint8)
    for i, value in enumerate(tokens):
        token = str(value).strip()
        if not token:
            result[i] = 3
            continue
        if all(unicodedata.category(ch).startswith("P") for ch in token):
            result[i] = 0
            continue
        match = _WORD_RE.fullmatch(token)
        if match is not None:
            normalized = unicodedata.normalize("NFKC", token).casefold().replace("’", "'")
            result[i] = 1 if normalized in _FUNCTION_WORDS else 2
        else:
            result[i] = 3
    return result


def classify_offset_spans(text: str, offsets: Sequence[Sequence[int]]) -> np.ndarray:
    """Apply the memo's Unicode scanner and tokenizer-offset classification."""
    spans = np.asarray(offsets, dtype=np.int64)
    if spans.ndim != 2 or spans.shape[1] != 2:
        raise ValueError("offsets must have shape (n, 2)")
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(text)]
    out = np.full(len(spans), 255, dtype=np.uint8)
    for i, (start, end) in enumerate(spans):
        start, end = int(start), int(end)
        if start < 0 or end <= start or end > len(text):
            continue
        token = text[start:end].strip()
        if not token:
            continue
        if all(unicodedata.category(ch).startswith("P") for ch in token):
            out[i] = 0
            continue
        trimmed_start = start + len(text[start:end]) - len(text[start:end].lstrip())
        trimmed_end = end - (len(text[start:end]) - len(text[start:end].rstrip()))
        exact_word = next((word for a, b, word in words if a == trimmed_start and b == trimmed_end), None)
        if exact_word is not None:
            norm = unicodedata.normalize("NFKC", exact_word).casefold().replace("’", "'")
            out[i] = 1 if norm in _FUNCTION_WORDS else 2
        else:
            out[i] = 3
    return out


def _as_record(record: Any, *, index: int | None = None) -> dict[str, Any]:
    if isinstance(record, Mapping):
        out = dict(record)
        values = out.get("values", out.get("scalars"))
        if values is None:
            named = [out.get(name) for name in SCALAR_NAMES]
            if all(value is not None for value in named):
                values = np.column_stack(named)
        if values is None:
            raise ValueError("trajectory record requires a values/scalars array")
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError("trajectory values must have shape (n, 4)")
        n = len(values)
        types = _token_types_array(out.get("token_types"), n)
        mask = np.asarray(out.get("valid_mask", types != TOKEN_TYPE_MASKED), dtype=bool)
        if mask.ndim != 1 or len(mask) != n:
            raise ValueError("valid_mask must align with trajectory values")
        mask &= types != TOKEN_TYPE_MASKED
        types[~mask] = TOKEN_TYPE_MASKED
        values = values.copy()
        values[~mask] = 0.0
        out.update({"values": values, "token_types": types, "valid_mask": mask})
        for key in ("tail_e", "tail_q", "tail_variance", "tail_information"):
            if key in out:
                arr = np.asarray(out[key], dtype=np.float32)
                if arr.shape != (n,):
                    raise ValueError(f"{key} must align with trajectory positions")
                arr = arr.copy()
                arr[~mask] = 0.0
                out[key] = arr
        out.setdefault("offsets", np.column_stack((np.arange(n), np.arange(n) + 1)).astype(np.int64))
        out.setdefault("utf8_bytes", int(len(str(out.get("text", "")).encode("utf-8"))))
        out.setdefault("truncated", False)
        out.setdefault("doc_id", str(index) if index is not None else "")
        return out
    arr = np.asarray(record, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("trajectory records must be mappings or (n, 4) arrays")
    return _as_record({"values": arr, "doc_id": str(index or "")}, index=index)


def _records(records: Sequence[Any]) -> list[dict[str, Any]]:
    return [_as_record(record, index=i) for i, record in enumerate(records)]


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q, method="linear")) if len(values) else 0.0


def _weighted_edges(values: np.ndarray, weights: np.ndarray, *, quantiles: Sequence[float] = (0.25, 0.5, 0.75)) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float64)
    if v.ndim != 1 or w.shape != v.shape:
        raise ValueError("weighted edge inputs must be aligned vectors")
    keep = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not keep.any():
        return np.empty(0, dtype=np.float32)
    v, w = v[keep], w[keep]
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cumulative = np.cumsum(w, dtype=np.float64)
    total = cumulative[-1]
    minimum = v[0]
    edges = []
    for q in quantiles:
        value = v[min(int(np.searchsorted(cumulative, float(q) * total, side="left")), len(v) - 1)]
        if value > minimum and (not edges or value > edges[-1]):
            edges.append(np.float32(value))
    return np.asarray(edges, dtype=np.float32)


def fit_quantile_cutpoints(
    records: Sequence[Any],
    document_weights: Sequence[float] | None = None,
    *,
    n_bins: int = 4,
) -> tuple[np.ndarray, ...]:
    """Fit weighted empirical-CDF cuts on fit rows only."""
    docs = _records(records)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    weights = np.ones(len(docs), dtype=np.float64) if document_weights is None else np.asarray(document_weights, dtype=np.float64)
    if weights.shape != (len(docs),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("document_weights must be finite, nonnegative, and row aligned")
    quantiles = tuple(i / n_bins for i in range(1, n_bins))
    result = []
    for channel in range(4):
        values, token_weights = [], []
        for doc, doc_weight in zip(docs, weights, strict=True):
            valid = doc["valid_mask"]
            count = int(valid.sum())
            if count and doc_weight > 0:
                values.extend(doc["values"][valid, channel].tolist())
                token_weights.extend([float(doc_weight) / count] * count)
        result.append(_weighted_edges(np.asarray(values, dtype=np.float32), np.asarray(token_weights), quantiles=quantiles))
    return tuple(result)


def fit_length_slice_knots(
    records: Sequence[Any],
    document_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Fit weighted quartile knots on fit-only valid-token document lengths."""
    docs = _records(records)
    weights = np.ones(len(docs), dtype=np.float64) if document_weights is None else np.asarray(document_weights, dtype=np.float64)
    if weights.shape != (len(docs),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("document_weights must be finite, nonnegative, and row aligned")
    lengths = np.asarray([int(doc["valid_mask"].sum()) for doc in docs], dtype=np.float32)
    return _weighted_edges(lengths, weights, quantiles=(0.25, 0.5, 0.75))


def _bin(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=np.float32), np.asarray(values, dtype=np.float32), side="right").astype(np.int8)


def _weighted_doc_weights(frame: pd.DataFrame) -> np.ndarray:
    if "model" not in frame or "source_group" not in frame:
        return np.ones(len(frame), dtype=np.float64)
    weights = contracts.compute_d2_class_weights(frame["model"].astype(str).tolist(), frame["source_group"].astype(str).tolist())
    if not np.isfinite(weights).all() or not np.any(weights > 0):
        return np.ones(len(frame), dtype=np.float64)
    return np.asarray(weights, dtype=np.float64)


def m7b_document_summary(record: Any) -> np.ndarray:
    """Mirror the registered 30-column M7B summary for one trajectory."""
    doc = _as_record(record)
    if "fixed_m7b_features" in doc:
        cached = np.asarray(doc["fixed_m7b_features"], dtype=np.float64)
        if cached.shape != (30,):
            raise ValueError("fixed_m7b_features must have exactly 30 entries")
        return cached.copy()
    valid = doc["valid_mask"]
    if not valid.any():
        values = m7b_uid_features.summarize_token_statistics([], [], [], utf8_bytes=doc["utf8_bytes"])
    else:
        scalar = doc["values"][valid]
        recovered = np.expm1(scalar[:, 0].astype(np.float64))
        recovered = np.nan_to_num(recovered, nan=1.0, posinf=9e18, neginf=1.0)
        ranks = np.rint(np.clip(recovered, 1.0, 9e18)).astype(np.int64)
        ranks = np.maximum(ranks, 1)
        values = m7b_uid_features.summarize_token_statistics(
            scalar[:, 1], ranks, scalar[:, 2], utf8_bytes=int(doc["utf8_bytes"])
        )
    return np.asarray([values[name] for name in m7b_uid_features.FEATURE_NAMES_30], dtype=np.float64)


def build_m0_features(records: Sequence[Any], cutpoints: Sequence[np.ndarray]) -> np.ndarray:
    """Build the 48-column shared M0 block."""
    docs = _records(records)
    if len(cutpoints) != 4:
        raise ValueError("four scalar cutpoint arrays are required")
    rows = []
    for doc in docs:
        valid = doc["valid_mask"]
        vals = doc["values"][valid]
        row: list[float] = []
        for channel, edges in enumerate(cutpoints):
            x = vals[:, channel].astype(np.float64) if len(vals) else np.empty(0, dtype=np.float64)
            row.extend((float(np.mean(x)) if len(x) else 0.0, float(np.std(x, ddof=0)) if len(x) else 0.0))
            row.extend(_quantile(x, q) for q in (0.10, 0.25, 0.50, 0.75, 0.90))
            if len(vals):
                bins = _bin(vals[:, channel], np.asarray(edges))
                counts = np.bincount(bins, minlength=4)[:4].astype(np.float64)
                row.extend((counts / len(vals)).tolist())
            else:
                row.extend([0.0] * 4)
        types = doc["token_types"][valid]
        denom = max(1, len(types))
        row.extend(float(np.count_nonzero(types == typ) / denom) for typ in range(4))
        row.extend((math.log1p(int(valid.sum())), math.log1p(int(doc["utf8_bytes"])), float(not valid.any()), float(bool(doc["truncated"]))))
        rows.append(row)
    result = np.asarray(rows, dtype=np.float64).reshape(len(docs), M0_WIDTH)
    return result


def build_legacy_m7b_features(records: Sequence[Any]) -> np.ndarray:
    """Return original-stream M7B vectors; caller performs fit-only imputation."""
    docs = _records(records)
    if not docs:
        return np.empty((0, 30), dtype=np.float64)
    return np.vstack([m7b_document_summary(doc) for doc in docs])


def _pairwise_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sx, sy = np.std(x, ddof=0), np.std(y, ddof=0)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    value = float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / (sx * sy))
    return value if np.isfinite(value) else 0.0


def _valid_edge_mask(mask: np.ndarray, lag: int = 1) -> np.ndarray:
    n = len(mask)
    if lag < 1 or n <= lag:
        return np.zeros(max(0, n - lag), dtype=bool)
    valid = np.ones(n - lag, dtype=bool)
    for offset in range(lag + 1):
        valid &= mask[offset : offset + n - lag]
    return valid


def build_m1_features(record: Any, cutpoints: Sequence[np.ndarray]) -> np.ndarray:
    """Build the 84-column directed M1 block for a single document."""
    doc = _as_record(record)
    mask = doc["valid_mask"]
    values = doc["values"]
    features: list[float] = []
    for channel, edges in enumerate(cutpoints):
        bins = np.zeros(len(mask), dtype=np.int8)
        bins[mask] = _bin(values[mask, channel], np.asarray(edges))
        edge_mask = _valid_edge_mask(mask, 1)
        counts = np.zeros((4, 4), dtype=np.float64)
        if edge_mask.any():
            src, dst = bins[:-1][edge_mask], bins[1:][edge_mask]
            np.add.at(counts, (src, dst), 1.0)
        features.extend((counts / max(1, int(edge_mask.sum()))).ravel(order="C").tolist())
        pair1 = _valid_edge_mask(mask, 1)
        pair2 = _valid_edge_mask(mask, 2)
        features.append(_pairwise_corr(values[:-1, channel][pair1], values[1:, channel][pair1]))
        features.append(_pairwise_corr(values[:-2, channel][pair2], values[2:, channel][pair2]))
        run_lengths: list[int] = []
        current = 0
        previous_bin = -1
        for index in range(len(mask)):
            if not mask[index]:
                if current:
                    run_lengths.append(current)
                current, previous_bin = 0, -1
            elif current and bins[index] == previous_bin:
                current += 1
            else:
                if current:
                    run_lengths.append(current)
                current, previous_bin = 1, int(bins[index])
        if current:
            run_lengths.append(current)
        denom = max(1, int(mask.sum()))
        features.extend((
            float(np.mean(run_lengths) / denom) if run_lengths else 0.0,
            float(np.std(run_lengths, ddof=0) / denom) if run_lengths else 0.0,
            float(max(run_lengths) / denom) if run_lengths else 0.0,
        ))
    return np.asarray(features, dtype=np.float64)


def build_m2_features(record: Any, cutpoints: Sequence[np.ndarray]) -> np.ndarray:
    """Build 64 type-conditioned rank edges and 12 directed cross-correlations."""
    doc = _as_record(record)
    mask = doc["valid_mask"]
    bins = np.zeros(len(mask), dtype=np.int8)
    bins[mask] = _bin(doc["values"][mask, 0], np.asarray(cutpoints[0]))
    edge_mask = _valid_edge_mask(mask, 1)
    source_types = doc["token_types"][:-1]
    for typ in range(4):
        selected = edge_mask & (source_types == typ)
        counts = np.zeros((4, 4), dtype=np.float64)
        if selected.any():
            np.add.at(counts, (bins[:-1][selected], bins[1:][selected]), 1.0)
        denom = max(1, int(selected.sum()))
        yield_values = counts / denom
        # Preserve the registered source-type, source-bin, target-bin order.
        if typ == 0:
            result = yield_values.ravel(order="C").tolist()
        else:
            result.extend(yield_values.ravel(order="C").tolist())
    for source_channel in range(4):
        for target_channel in range(4):
            if source_channel == target_channel:
                continue
            result.append(_pairwise_corr(doc["values"][:-1, source_channel][edge_mask], doc["values"][1:, target_channel][edge_mask]))
    return np.asarray(result, dtype=np.float64)


def _passage_seed(record: Mapping[str, Any], perm_seed: int, snapshot_digest: str = "") -> int:
    doc_id = str(record.get("doc_id", ""))
    text = str(record.get("text", ""))
    payload = f"{PERMUTATION_DOMAIN}|{int(perm_seed)}|{snapshot_digest}|{doc_id}|".encode("utf-8") + text.encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def permute_document_sequences(
    records: Sequence[Any] | pd.DataFrame | Any,
    perm_seed: int,
    *,
    snapshot_digest: str = "",
) -> list[dict[str, Any]] | dict[str, Any] | pd.DataFrame:
    """Shuffle complete valid scalar/type records independently by passage key."""
    if isinstance(records, pd.DataFrame):
        frame = records.copy()
        if "trajectory" in frame:
            source = []
            for row_index, (_, row) in enumerate(frame.iterrows()):
                item = _as_record(row["trajectory"], index=row_index)
                item["doc_id"] = str(row.get("doc_id", row.get("id", item.get("doc_id", row_index))))
                if "text" in row and not item.get("text"):
                    item["text"] = str(row["text"])
                source.append(item)
            result = permute_document_sequences(source, perm_seed, snapshot_digest=snapshot_digest)
            frame["trajectory"] = pd.Series(result, index=frame.index, dtype=object)
            return frame
        if not {"values", "token_types", "valid_mask"}.issubset(frame.columns):
            raise ValueError("trajectory DataFrame needs a trajectory column or values/token_types/valid_mask columns")
        source = []
        for _, row in frame.iterrows():
            record = row.to_dict()
            record["doc_id"] = str(row.get("doc_id", row.get("id", "")))
            source.append(record)
        result = permute_document_sequences(source, perm_seed, snapshot_digest=snapshot_digest)
        for key in ("values", "token_types", "valid_mask", "fixed_m7b_features"):
            if result and key in result[0]:
                frame[key] = pd.Series([item[key] for item in result], index=frame.index, dtype=object)
        return frame
    is_single = isinstance(records, Mapping) or (isinstance(records, np.ndarray) and records.ndim == 2)
    source = [records] if is_single else list(records)
    output = []
    for index, item in enumerate(source):
        doc = _as_record(item, index=index)
        shuffled = copy.deepcopy(doc)
        if "fixed_m7b_features" not in shuffled:
            shuffled["fixed_m7b_features"] = m7b_document_summary(doc)
        valid_indices = np.flatnonzero(doc["valid_mask"])
        rng = np.random.Generator(np.random.PCG64(_passage_seed(doc, perm_seed, snapshot_digest)))
        order = rng.permutation(len(valid_indices))
        for key in ("values", "token_types"):
            arr = np.asarray(doc[key]).copy()
            arr[valid_indices] = arr[valid_indices[order]]
            shuffled[key] = arr
        # Tail measures are not used in A03. Keep them associated with original
        # score positions; A03 shuffles only the four-channel/type records.
        shuffled["valid_mask"] = doc["valid_mask"].copy()
        output.append(shuffled)
    return output[0] if is_single else output


@dataclass(frozen=True)
class WeightedScaler:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, weights: Sequence[float] | None = None) -> "WeightedScaler":
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("scaler fit matrix must be finite and two-dimensional")
        w = np.ones(len(values), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        if w.shape != (len(values),) or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("scaler weights must be finite, nonnegative, and have positive mass")
        w = w / w.sum()
        mean = np.sum(values * w[:, None], axis=0, dtype=np.float64)
        variance = np.sum((values - mean) ** 2 * w[:, None], axis=0, dtype=np.float64)
        scale = np.sqrt(np.maximum(variance, 0.0))
        scale[scale == 0.0] = 1.0
        return cls(mean.copy(), scale.copy())

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean_):
            raise ValueError("scaler transform shape mismatch")
        return (values - self.mean_) / self.scale_


def _impute_fit_only(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    x = np.asarray(train, dtype=np.float64).copy()
    if x.ndim != 2:
        raise ValueError("legacy feature matrix must be two-dimensional")
    medians = np.zeros(x.shape[1], dtype=np.float64)
    for col in range(x.shape[1]):
        finite = np.isfinite(x[:, col])
        if finite.any():
            medians[col] = np.median(x[finite, col])
    x[~np.isfinite(x)] = np.broadcast_to(medians, x.shape)[~np.isfinite(x)]
    result = [x]
    for matrix in others:
        value = np.asarray(matrix, dtype=np.float64).copy()
        if value.ndim != 2 or value.shape[1] != x.shape[1]:
            raise ValueError("legacy feature matrices must have matching widths")
        bad = ~np.isfinite(value)
        if bad.any():
            value[bad] = np.broadcast_to(medians, value.shape)[bad]
        result.append(value)
    return tuple(result)


def _padding_matrix(width: int, seed: int = 20261207) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    weights = rng.standard_normal((M0_WIDTH, width), dtype=np.float64)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=width)
    return weights, phases


def _make_padding(m0_scaled: np.ndarray, width: int, seed: int = 20261207) -> np.ndarray:
    if width == 0:
        return np.empty((len(m0_scaled), 0), dtype=np.float64)
    w, b = _padding_matrix(width, seed)
    return np.sqrt(2.0) * np.cos(np.asarray(m0_scaled, dtype=np.float64) @ w + b)


@dataclass
class TrackAPreprocessor:
    arm: str
    cutpoints: tuple[np.ndarray, ...]
    length_slice_knots: np.ndarray
    legacy_medians: np.ndarray
    m0_scaler: WeightedScaler
    feature_scaler: WeightedScaler
    padding_seed: int

    @classmethod
    def fit(
        cls,
        records: Sequence[Any],
        document_weights: Sequence[float],
        *,
        arm: str,
        seed: int = 20261207,
        cutpoints: Sequence[np.ndarray] | None = None,
        permutation_seed: int | None = None,
        snapshot_digest: str = "",
    ) -> tuple["TrackAPreprocessor", np.ndarray]:
        if arm not in {"A01", "A02", "A03", "A04"}:
            raise ValueError("preprocessor arm must be A01 through A04")
        docs = _records(records)
        weights = np.asarray(document_weights, dtype=np.float64)
        if weights.shape != (len(docs),):
            raise ValueError("document weights must align with records")
        cuts = tuple(np.asarray(edge, dtype=np.float32).copy() for edge in (cutpoints or fit_quantile_cutpoints(docs, weights)))
        length_knots = fit_length_slice_knots(docs, weights)
        original_legacy = build_legacy_m7b_features(docs)
        legacy_medians = np.zeros(30, dtype=np.float64)
        for col in range(30):
            finite = np.isfinite(original_legacy[:, col])
            if finite.any():
                legacy_medians[col] = np.median(original_legacy[finite, col])
        m0 = build_m0_features(docs, cuts)
        m0_scaler = WeightedScaler.fit(m0, weights)
        transformed = cls._raw_features(docs, arm, cuts, legacy_medians, m0_scaler, seed, permutation_seed, snapshot_digest)
        feature_scaler = WeightedScaler.fit(transformed, weights)
        fitted = cls(arm, cuts, length_knots, legacy_medians, m0_scaler, feature_scaler, int(seed))
        return fitted, feature_scaler.transform(transformed)

    @staticmethod
    def _raw_features(
        docs: Sequence[Mapping[str, Any]], arm: str, cuts: Sequence[np.ndarray], legacy_medians: np.ndarray,
        m0_scaler: WeightedScaler, seed: int, permutation_seed: int | None, snapshot_digest: str,
    ) -> np.ndarray:
        m0 = build_m0_features(docs, cuts)
        legacy = build_legacy_m7b_features(docs)
        bad = ~np.isfinite(legacy)
        if bad.any():
            legacy[bad] = np.broadcast_to(legacy_medians, legacy.shape)[bad]
        standardized_m0 = m0_scaler.transform(m0)
        if arm == "A01":
            return np.column_stack((m0, _make_padding(standardized_m0, 190, seed)))
        dynamics_docs = docs
        if arm == "A03":
            dynamics_docs = permute_document_sequences(docs, seed if permutation_seed is None else permutation_seed, snapshot_digest=snapshot_digest)
        m1 = np.vstack([build_m1_features(doc, cuts) for doc in dynamics_docs]) if docs else np.empty((0, M1_WIDTH))
        base = np.column_stack((m0, legacy, m1, _make_padding(standardized_m0, 76, seed)))
        if arm == "A04":
            m2 = np.vstack([build_m2_features(doc, cuts) for doc in docs]) if docs else np.empty((0, M2_WIDTH))
            base = np.column_stack((base, m2))
        return base

    def transform(
        self,
        records: Sequence[Any],
        *,
        permutation_seed: int | None = None,
        snapshot_digest: str = "",
    ) -> np.ndarray:
        docs = _records(records)
        raw = self._raw_features(
            docs, self.arm, self.cutpoints, self.legacy_medians, self.m0_scaler,
            self.padding_seed, permutation_seed, snapshot_digest,
        )
        return self.feature_scaler.transform(raw)


@dataclass(frozen=True)
class VARReference:
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray


def fit_pooled_ridge_var(
    records: Sequence[Any],
    document_weights: Sequence[float] | None = None,
    *,
    ridge: float = 0.1,
) -> VARReference:
    """Fit Astra §10.2's pooled, weighted ridge VAR on valid adjacent edges."""
    docs = _records(records)
    weights = np.ones(len(docs), dtype=np.float64) if document_weights is None else np.asarray(document_weights, dtype=np.float64)
    if weights.shape != (len(docs),):
        raise ValueError("document weights must align with records")
    all_vals = np.concatenate([doc["values"][doc["valid_mask"]] for doc in docs if doc["valid_mask"].any()], axis=0) if any(doc["valid_mask"].any() for doc in docs) else np.zeros((1, 4), dtype=np.float32)
    mean = np.mean(all_vals, axis=0, dtype=np.float64)
    scale = np.std(all_vals, axis=0, ddof=0, dtype=np.float64)
    scale[scale == 0.0] = 1.0
    xs, ys, edge_weights = [], [], []
    for doc, doc_weight in zip(docs, weights, strict=True):
        edge = _valid_edge_mask(doc["valid_mask"], 1)
        n_edges = int(edge.sum())
        if not n_edges or doc_weight <= 0:
            continue
        standardized = (doc["values"].astype(np.float64) - mean) / scale
        xs.append(standardized[:-1][edge])
        ys.append(standardized[1:][edge])
        edge_weights.extend([float(doc_weight) / n_edges] * n_edges)
    if not xs:
        return VARReference(mean, scale, np.zeros((4, 4), dtype=np.float64))
    x, y = np.concatenate(xs), np.concatenate(ys)
    w = np.asarray(edge_weights, dtype=np.float64)
    w /= w.sum()
    covariance_yx = (y * w[:, None]).T @ x
    covariance_xx = (x * w[:, None]).T @ x
    coefficient = covariance_yx @ np.linalg.inv(covariance_xx + float(ridge) * np.eye(4))
    return VARReference(mean, scale, coefficient)


def _var_passage_features(record: Any, reference: VARReference) -> np.ndarray:
    doc = _as_record(record)
    valid = doc["valid_mask"]
    standardized = (doc["values"].astype(np.float64) - reference.mean) / reference.scale
    edge = _valid_edge_mask(valid, 1)
    if edge.any():
        x, y = standardized[:-1][edge], standardized[1:][edge]
        residual = y - x @ reference.coefficient.T
        j = residual.T @ x / (int(edge.sum()) + 16.0)
        antisymmetric = j - j.T
        directional = [antisymmetric[i, j] for i in range(4) for j in range(i + 1, 4)]
    else:
        directional = [0.0] * 6
    n = len(valid)
    phase = []
    if n <= 1:
        phase = [0.0] * 4
    else:
        u = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
        for channel in range(4):
            keep = valid
            if not keep.any():
                phase.append(0.0)
                continue
            uu, ss = u[keep], standardized[keep, channel]
            uc, sc = uu - np.mean(uu), ss - np.mean(ss)
            phase.append(float(np.sum(uc * sc) / (np.sum(uc * uc) + 1.0)))
    return np.asarray([*directional, *phase], dtype=np.float64)


def build_var_diagnostics(
    fit_records: Sequence[Any],
    score_records: Sequence[Any],
    fit_weights: Sequence[float] | None = None,
    *,
    perm_seed: int = 20261207,
    snapshot_digest: str = "",
) -> dict[str, np.ndarray]:
    """Return §10.2 directional/phase diagnostics and joint-record shuffle match."""
    reference = fit_pooled_ridge_var(fit_records, fit_weights)
    docs = _records(score_records)
    permuted = permute_document_sequences(docs, perm_seed, snapshot_digest=snapshot_digest)
    return {
        "ordered": np.vstack([_var_passage_features(doc, reference) for doc in docs]) if docs else np.empty((0, 10)),
        "permuted": np.vstack([_var_passage_features(doc, reference) for doc in permuted]) if docs else np.empty((0, 10)),
        "m7b": build_legacy_m7b_features(docs),
    }


@dataclass(frozen=True)
class HierarchicalMarkovTables:
    pool: np.ndarray
    family: np.ndarray
    classes: np.ndarray
    smoothing: float
    labels: tuple[str, ...]
    families: tuple[str, ...]
    pooled_only: bool = False


def _transition_counts(record: Any, cutpoints: Sequence[np.ndarray]) -> np.ndarray:
    doc = _as_record(record)
    result = np.zeros((4, 4, 4), dtype=np.float64)
    edge = _valid_edge_mask(doc["valid_mask"], 1)
    for channel, edges in enumerate(cutpoints):
        bins = np.zeros(len(doc["valid_mask"]), dtype=np.int8)
        bins[doc["valid_mask"]] = _bin(doc["values"][doc["valid_mask"], channel], np.asarray(edges))
        if edge.any():
            np.add.at(result[channel], (bins[:-1][edge], bins[1:][edge]), 1.0)
    return result


def _row_stochastic(counts: np.ndarray) -> np.ndarray:
    values = np.asarray(counts, dtype=np.float64)
    totals = values.sum(axis=-1, keepdims=True)
    return np.divide(values, totals, out=np.full_like(values, 0.25), where=totals > 0)


def _normalize_rows_exact(table: np.ndarray) -> np.ndarray:
    """Normalize rows and pin the final entry so the FP64 row sum is exactly 1."""
    out = np.asarray(table, dtype=np.float64).copy()
    totals = out.sum(axis=-1, keepdims=True)
    out = np.divide(out, totals, out=np.full_like(out, 0.25), where=totals > 0)
    out[..., -1] = 1.0 - np.sum(out[..., :-1], axis=-1, dtype=np.float64)
    if np.any(out < 0.0):
        raise FloatingPointError("row-stochastic correction became negative")
    return out


def fit_hierarchical_markov(
    records: Sequence[Any],
    labels: Sequence[Any],
    document_weights: Sequence[float],
    cutpoints: Sequence[np.ndarray],
    *,
    smoothing: float = 1.0,
    class_order: Sequence[str] = contracts.LABELS,
    family_map: Mapping[str, str] = contracts.FAMILY_MAP,
    pooled_only: bool = False,
) -> HierarchicalMarkovTables:
    """Fit pooled → family → class tables with D2-weighted document counts."""
    docs = _records(records)
    y = np.asarray(labels, dtype=object)
    w = np.asarray(document_weights, dtype=np.float64)
    names = tuple(str(value) for value in class_order)
    if y.shape != (len(docs),) or w.shape != (len(docs),):
        raise ValueError("labels and document weights must align with records")
    if smoothing <= 0 or not np.isfinite(smoothing):
        raise ValueError("smoothing must be finite and positive")
    families = tuple(dict.fromkeys(str(family_map[label]) for label in names))
    family_index = {name: i for i, name in enumerate(families)}
    class_index = {name: i for i, name in enumerate(names)}
    count_shape = (4, 4, 4)
    pooled_counts = np.zeros(count_shape, dtype=np.float64)
    family_counts = np.zeros((len(families),) + count_shape, dtype=np.float64)
    class_counts = np.zeros((len(names),) + count_shape, dtype=np.float64)
    for doc, label, weight in zip(docs, y, w, strict=True):
        key = str(label)
        if key not in class_index or weight < 0 or not np.isfinite(weight):
            raise ValueError(f"unsupported label or invalid weight: {key}")
        counts = _transition_counts(doc, cutpoints)
        transitions = max(1, int(_valid_edge_mask(doc["valid_mask"], 1).sum()))
        normalized = counts * (float(weight) / transitions)
        pooled_counts += normalized
        family_counts[family_index[str(family_map[key])]] += normalized
        class_counts[class_index[key]] += normalized
    uniform = np.full(count_shape, 0.25, dtype=np.float64)
    pool_row = pooled_counts.sum(axis=-1, keepdims=True)
    pool = _normalize_rows_exact((pooled_counts + uniform) / (pool_row + 1.0))
    family = np.empty_like(family_counts)
    for fi in range(len(families)):
        fam_row = family_counts[fi].sum(axis=-1, keepdims=True)
        family[fi] = _normalize_rows_exact((family_counts[fi] + 8.0 * smoothing * pool) / (fam_row + 8.0 * smoothing))
    if pooled_only:
        family = np.broadcast_to(pool, family.shape).copy()
    classes = np.empty_like(class_counts)
    for ci, label in enumerate(names):
        fi = family_index[str(family_map[label])]
        cls_row = class_counts[ci].sum(axis=-1, keepdims=True)
        classes[ci] = _normalize_rows_exact((class_counts[ci] + 8.0 * smoothing * family[fi] + 4.0 * smoothing * pool) / (cls_row + 12.0 * smoothing))
    for table in (pool, family, classes):
        if not np.isfinite(table).all() or not np.allclose(table.sum(axis=-1), 1.0, atol=0.0, rtol=0.0):
            raise FloatingPointError("smoothed Markov table is not finite and exactly row-stochastic")
    return HierarchicalMarkovTables(pool, family, classes, float(smoothing), names, families, bool(pooled_only))


def hierarchical_markov_logits(
    records: Sequence[Any],
    tables: HierarchicalMarkovTables,
    cutpoints: Sequence[np.ndarray],
) -> np.ndarray:
    docs = _records(records)
    out = np.zeros((len(docs), len(tables.labels)), dtype=np.float64)
    for row, doc in enumerate(docs):
        counts = _transition_counts(doc, cutpoints)
        denom = max(1, int(_valid_edge_mask(doc["valid_mask"], 1).sum()))
        for class_index in range(len(tables.labels)):
            total = 0.0
            for channel in range(4):
                ratio = np.log(tables.classes[class_index, channel] / tables.pool[channel])
                total += float(np.sum(counts[channel] * ratio, dtype=np.float64))
            out[row, class_index] = 12.0 * total / (4.0 * denom)
    return out


def _encode_labels(values: Sequence[Any]) -> np.ndarray:
    labels = np.asarray(values, dtype=object)
    out = np.empty(len(labels), dtype=np.int64)
    for i, label in enumerate(labels):
        if isinstance(label, (int, np.integer)):
            code = int(label)
        else:
            code = contracts.LABEL_TO_IDX.get(str(label), -1)
        if not 0 <= code < contracts.NUM_CLASSES:
            raise ValueError(f"unknown 18-class label: {label!r}")
        out[i] = code
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def overlay_a06_with_b8(b8_probabilities: Any, a06_logits: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the ordinary eight-plus-one geometric log pool for A06."""
    base = np.asarray(b8_probabilities, dtype=np.float64)
    logits = np.asarray(a06_logits, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != contracts.NUM_CLASSES or logits.shape != base.shape:
        raise ValueError("B8 probabilities and A06 logits must both have shape (N, 18)")
    if not np.isfinite(base).all() or np.any(base < 0.0) or not np.isfinite(logits).all():
        raise ValueError("B8 probabilities and A06 logits must be finite and probabilities nonnegative")
    totals = base.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0) or not np.allclose(totals, 1.0, atol=1e-8, rtol=0.0):
        raise ValueError("each B8 probability row must sum to one")
    overlay_logits = (8.0 * np.log(np.maximum(base, 1e-300)) + logits) / 9.0
    return overlay_logits, _softmax(overlay_logits)


@dataclass(frozen=True)
class LinearSoftmaxHead:
    weights: np.ndarray
    intercept: np.ndarray
    converged: bool = True
    iterations: int = 0
    objective: float = 0.0

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.weights.shape[1]:
            raise ValueError("linear head input shape mismatch")
        # Row-wise evaluation makes singleton and batch results bitwise stable.
        return np.vstack([values[i : i + 1] @ self.weights.T + self.intercept for i in range(len(values))]) if len(values) else np.empty((0, len(self.intercept)))


def fit_linear_softmax(
    features: np.ndarray,
    labels: Sequence[int],
    sample_weights: Sequence[float],
    *,
    base_logits: np.ndarray | None = None,
    l2: float = 0.005,
    maxiter: int = 500,
) -> LinearSoftmaxHead:
    """Fit the registered D2-weighted linear softmax objective from zero."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(sample_weights, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or w.shape != (len(x),) or len(x) == 0:
        raise ValueError("softmax fit inputs must be nonempty and aligned")
    if not np.isfinite(x).all() or np.any(y < 0) or np.any(y >= contracts.NUM_CLASSES):
        raise ValueError("softmax fit inputs contain invalid features or labels")
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("softmax sample weights must have positive finite mass")
    w = w / w.sum()
    base = np.zeros((len(x), contracts.NUM_CLASSES), dtype=np.float64) if base_logits is None else np.asarray(base_logits, dtype=np.float64)
    if base.shape != (len(x), contracts.NUM_CLASSES) or not np.isfinite(base).all():
        raise ValueError("base_logits must be finite (N, 18)")
    n_features = x.shape[1]
    include_intercept = not (base_logits is not None)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        weights = flat[: contracts.NUM_CLASSES * n_features].reshape(contracts.NUM_CLASSES, n_features)
        offset = contracts.NUM_CLASSES * n_features
        intercept = flat[offset : offset + contracts.NUM_CLASSES] if include_intercept else np.zeros(contracts.NUM_CLASSES)
        logits = base + x @ weights.T + intercept
        log_norm = np.logaddexp.reduce(logits, axis=1)
        loss = float(np.sum(w * (log_norm - logits[np.arange(len(y)), y])) + l2 * np.sum(weights * weights))
        probabilities = _softmax(logits)
        errors = probabilities
        errors[np.arange(len(y)), y] -= 1.0
        errors *= w[:, None]
        grad_weights = errors.T @ x + 2.0 * l2 * weights
        if include_intercept:
            grad_intercept = errors.sum(axis=0)
            grad = np.concatenate((grad_weights.ravel(), grad_intercept))
        else:
            grad = grad_weights.ravel()
        return loss, grad

    dimensions = contracts.NUM_CLASSES * n_features + (contracts.NUM_CLASSES if include_intercept else 0)
    result = minimize(
        objective,
        np.zeros(dimensions, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-7},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError("linear softmax fit returned nonfinite parameters")
    weights = result.x[: contracts.NUM_CLASSES * n_features].reshape(contracts.NUM_CLASSES, n_features)
    if include_intercept:
        intercept = result.x[contracts.NUM_CLASSES * n_features :]
    else:
        intercept = np.zeros(contracts.NUM_CLASSES, dtype=np.float64)
    return LinearSoftmaxHead(weights.copy(), intercept.copy(), bool(result.success), int(result.nit), float(result.fun))


def _a06_one_evaluator(record: Mapping[str, Any]) -> np.ndarray:
    if "a06_features" in record:
        values = np.asarray(record["a06_features"], dtype=np.float64).reshape(-1)
        if len(values) not in (3, 6):
            raise ValueError("a06_features must contain three values per evaluator")
        return values[:3]
    required = ("tail_e", "tail_q", "tail_variance", "tail_information")
    if not all(key in record for key in required):
        return np.zeros(3, dtype=np.float64)
    mask = np.asarray(record.get("valid_mask", np.ones(len(record["tail_e"]), dtype=bool)), dtype=bool)
    e = np.asarray(record["tail_e"], dtype=np.float64)
    q = np.asarray(record["tail_q"], dtype=np.float64)
    v = np.asarray(record["tail_variance"], dtype=np.float64)
    info = np.asarray(record["tail_information"], dtype=np.float64)
    if not (e.shape == q.shape == v.shape == info.shape == mask.shape):
        raise ValueError("A06 token arrays and validity mask must align")
    if not mask.any():
        return np.zeros(3, dtype=np.float64)
    t = float(np.sum(e[mask]) / np.sqrt(1.0 + np.sum(v[mask])))
    q_score = float(np.sum(q[mask]) / np.sqrt(1.0 + np.sum(info[mask])))
    a = np.zeros(len(mask), dtype=np.float64)
    for i in range(1, len(mask)):
        if mask[i - 1] and mask[i]:
            a[i] = np.tanh(e[i - 1] / np.sqrt(v[i - 1] + 1e-8))
    r = float(np.sum(a[mask] * q[mask]) / np.sqrt(1.0 + np.sum(a[mask] ** 2 * info[mask])))
    return np.asarray((t, q_score, r), dtype=np.float64)


def build_a06_features(records: Sequence[Any]) -> np.ndarray:
    """Build six evaluator-native A06 features (zero-fill a missing evaluator)."""
    rows = []
    for index, item in enumerate(records):
        doc = _as_record(item, index=index)
        if "evaluators" in doc:
            evaluator_map = doc["evaluators"]
            pieces = []
            for name in ("qwen3-1.7b-base", "smollm2-1.7b"):
                source = evaluator_map.get(name)
                pieces.extend(_a06_one_evaluator(source) if source is not None else [0.0, 0.0, 0.0])
            rows.append(pieces)
        elif "a06_features" in doc:
            values = np.asarray(doc["a06_features"], dtype=np.float64).reshape(-1)
            if len(values) == 3:
                values = np.concatenate((values, np.zeros(3)))
            if len(values) != 6:
                raise ValueError("a06_features must have three or six values")
            rows.append(values.tolist())
        else:
            one = _a06_one_evaluator(doc)
            rows.append([*one.tolist(), 0.0, 0.0, 0.0])
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), 6)


def combine_evaluator_trajectory_records(
    qwen_records: Sequence[Any] | Mapping[str, Any],
    smollm_records: Sequence[Any] | Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Join evaluator documents by ID without aligning their tokenizer positions."""
    def keyed(source: Sequence[Any] | Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        if isinstance(source, Mapping):
            return {str(key): _as_record(value) for key, value in source.items()}
        output: dict[str, dict[str, Any]] = {}
        for index, value in enumerate(source):
            doc = _as_record(value, index=index)
            key = str(doc.get("doc_id", index))
            if key in output:
                raise ValueError(f"duplicate evaluator document key: {key}")
            output[key] = doc
        return output

    qwen, smollm = keyed(qwen_records), keyed(smollm_records)
    if set(qwen) != set(smollm):
        raise ValueError("evaluator caches must cover the same passage IDs")
    combined = []
    scalar_keys = ("valid_mask", "tail_e", "tail_q", "tail_variance", "tail_information")
    for doc_id in sorted(qwen):
        primary, secondary = qwen[doc_id], smollm[doc_id]
        record = copy.deepcopy(primary)
        record["doc_id"] = doc_id
        record["evaluators"] = {
            "qwen3-1.7b-base": {key: primary[key] for key in scalar_keys if key in primary},
            "smollm2-1.7b": {key: secondary[key] for key in scalar_keys if key in secondary},
        }
        for evaluator_record in record["evaluators"].values():
            evaluator_record["doc_id"] = doc_id
            evaluator_record["text"] = str(primary.get("text", ""))
        combined.append(record)
    return combined


def permute_a06_predecessor_scores(
    record: Mapping[str, Any],
    perm_seed: int,
) -> np.ndarray:
    """Recompute R after permuting predecessor weights across eligible edges."""
    if "values" in record or "scalars" in record:
        doc = _as_record(record)
    else:
        doc = dict(record)
        lengths = [len(np.asarray(doc[key])) for key in ("tail_e", "tail_q", "tail_variance", "tail_information") if key in doc]
        if len(lengths) != 4 or len(set(lengths)) != 1:
            raise ValueError("A06 evaluator record requires four aligned tail arrays")
        doc["valid_mask"] = np.asarray(doc.get("valid_mask", np.ones(lengths[0], dtype=bool)), dtype=bool)
        if doc["valid_mask"].shape != (lengths[0],):
            raise ValueError("A06 evaluator mask must align with tail arrays")
        doc.setdefault("doc_id", "")
        doc.setdefault("text", "")
    original = _a06_one_evaluator(doc)
    if not all(key in doc for key in ("tail_e", "tail_q", "tail_variance", "tail_information")):
        return original
    e = np.asarray(doc["tail_e"], dtype=np.float64)
    q = np.asarray(doc["tail_q"], dtype=np.float64)
    v = np.asarray(doc["tail_variance"], dtype=np.float64)
    info = np.asarray(doc["tail_information"], dtype=np.float64)
    mask = doc["valid_mask"]
    eligible = np.asarray([i for i in range(1, len(mask)) if mask[i - 1] and mask[i]], dtype=np.int64)
    if len(eligible) < 2:
        return original
    a = np.tanh(e[eligible - 1] / np.sqrt(v[eligible - 1] + 1e-8))
    rng = np.random.Generator(np.random.PCG64(_passage_seed(doc, perm_seed)))
    permuted_a = a[rng.permutation(len(a))]
    numerator = float(np.sum(permuted_a * q[eligible]))
    denominator = float(np.sqrt(1.0 + np.sum(permuted_a ** 2 * info[eligible])))
    return np.asarray((original[0], original[1], numerator / denominator), dtype=np.float64)


def permute_a06_feature_rows(records: Sequence[Any], perm_seed: int) -> np.ndarray:
    """Build the §10.4 edge-control rows while keeping T/Q and A02 fixed."""
    rows = []
    for index, value in enumerate(records):
        doc = _as_record(value, index=index)
        if "evaluators" in doc:
            pieces = []
            for name in ("qwen3-1.7b-base", "smollm2-1.7b"):
                evaluator = doc["evaluators"].get(name)
                pieces.extend(
                    permute_a06_predecessor_scores(evaluator, perm_seed).tolist()
                    if evaluator is not None else [0.0, 0.0, 0.0]
                )
            rows.append(pieces)
        elif all(key in doc for key in ("tail_e", "tail_q", "tail_variance", "tail_information")):
            scores = permute_a06_predecessor_scores(doc, perm_seed)
            rows.append([*scores.tolist(), 0.0, 0.0, 0.0])
        else:
            rows.append(build_a06_features([doc])[0].tolist())
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), 6)


@dataclass(frozen=True)
class A06Correction:
    feature_scaler: WeightedScaler
    head: LinearSoftmaxHead

    def predict_logits(self, a02_logits: np.ndarray, features: np.ndarray) -> np.ndarray:
        x = self.feature_scaler.transform(features)
        return np.asarray(a02_logits, dtype=np.float64) + self.head.predict_logits(x)

    def predict_tail_disabled(self, a02_logits: np.ndarray, features: np.ndarray) -> np.ndarray:
        x = self.feature_scaler.transform(features)
        x = x.copy()
        x[:, (1, 2, 4, 5)] = 0.0
        return np.asarray(a02_logits, dtype=np.float64) + self.head.predict_logits(x)


def fit_a06_correction(
    a02_logits: np.ndarray,
    a06_features: np.ndarray,
    labels: Sequence[int],
    sample_weights: Sequence[float],
) -> A06Correction:
    """Fit the one six-column, zero-intercept D2 correction head."""
    scaler = WeightedScaler.fit(a06_features, sample_weights)
    x = scaler.transform(a06_features)
    head = fit_linear_softmax(x, labels, sample_weights, base_logits=a02_logits, l2=0.005)
    if np.any(head.intercept != 0.0):
        raise AssertionError("A06 correction intercept must be exactly zero")
    return A06Correction(scaler, head)


def _row_ids(frame: pd.DataFrame) -> list[str]:
    if "id" in frame:
        return frame["id"].astype(str).tolist()
    if "doc_id" in frame:
        return frame["doc_id"].astype(str).tolist()
    return [str(i) for i in range(len(frame))]


def _records_from_frame(frame: pd.DataFrame, trajectory_cache: Any = None) -> list[dict[str, Any]]:
    if trajectory_cache is None:
        for name in ("trajectory", "trajectory_record", "features"):
            if name in frame:
                trajectory_cache = frame[name].tolist()
                break
    ids = _row_ids(frame)
    if trajectory_cache is None:
        raise ValueError("trajectory cache or trajectory column is required")
    if isinstance(trajectory_cache, Mapping):
        selected = [trajectory_cache[row_id] for row_id in ids]
    else:
        selected = list(trajectory_cache)
        if len(selected) != len(frame):
            raise ValueError("trajectory cache must align with the supplied frame")
    out = []
    for i, (row_id, value) in enumerate(zip(ids, selected, strict=True)):
        doc = _as_record(value, index=i)
        doc["doc_id"] = row_id
        if "text" in frame:
            doc.setdefault("text", str(frame.iloc[i]["text"]))
        out.append(doc)
    return out


def _sample_weights(frame: pd.DataFrame) -> np.ndarray:
    values = _weighted_doc_weights(frame)
    return values / np.mean(values) if len(values) and np.mean(values) > 0 else np.ones(len(frame), dtype=np.float64)


def inner_pair_code(fold_k: int, fold_j: int) -> int:
    """Return the frozen unordered inner-pair code from memo §3."""
    k, j = int(fold_k), int(fold_j)
    if k == j or min(k, j) < 0 or max(k, j) > 4:
        raise ValueError("inner pair must contain two distinct folds in 0..4")
    return 5 * min(k, j) + max(k, j) + 1


def _track_a_fit_artifacts(arm: str, carrier_parameters: Mapping[str, Any], model_parameters: Mapping[str, Any]) -> dict[str, str]:
    """Hash the actual fitted carrier and prediction-head/smoother parameters."""
    from whatsllm.experiments.r09 import track_d_convergence

    return {
        "carrier_sha256": track_d_convergence.nested._hash_value(carrier_parameters),
        "model_sha256": track_d_convergence.nested._hash_value(model_parameters),
        "producer": f"r09.track_a_dynamics.{arm}",
    }


def _attach_track_a_split_provenance(
    result: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    arm: str,
    seed: int,
    excluded_folds: Sequence[int],
    fold_column: str,
) -> None:
    """Attach fit-produced R09 lineage for one actual outer or symmetric-pair fit."""
    from whatsllm.experiments.r09 import track_d_convergence

    excluded = sorted(int(value) for value in excluded_folds)
    if len(excluded) not in (1, 2) or len(set(excluded)) != len(excluded):
        raise ValueError("Track A provenance requires one outer fold or a distinct inner pair")
    fit_artifacts = result.get("fit_artifacts")
    if not isinstance(fit_artifacts, Mapping):
        raise ValueError("Track A fitter did not attach its actual fit artifacts")
    voter = f"R09-{arm}"
    producer = f"r09.track_a_dynamics.{arm}"
    if fit_artifacts.get("producer") != producer:
        raise ValueError("Track A fit artifact producer does not match the fitted arm")
    fit_ids = sorted(_row_ids(train_df))
    pred_ids = [str(value) for value in result["val_ids"]]
    fit_prompts = train_df["prompt_id"].astype(str).tolist() if "prompt_id" in train_df else fit_ids
    prompt_by_id = (
        dict(zip(_row_ids(val_df), val_df["prompt_id"].astype(str).tolist(), strict=True))
        if "prompt_id" in val_df else {row_id: row_id for row_id in _row_ids(val_df)}
    )
    fold_by_id = dict(zip(_row_ids(val_df), val_df[fold_column].astype(int).tolist(), strict=True))
    fit_folds = sorted(set(range(5)) - set(excluded))
    external_ids = sorted(
        _row_ids(train_df.loc[train_df[fold_column].astype(int) < 0])
    ) if fold_column in train_df else []
    expected_external = {"expected_external_ids": external_ids}
    split_seed = int(seed + (inner_pair_code(*excluded) if len(excluded) == 2 else excluded[0]))
    dag = track_d_convergence.ProvenanceDAG()
    carrier_sha = str(fit_artifacts["carrier_sha256"])
    model_sha = str(fit_artifacts["model_sha256"])
    carrier = track_d_convergence._new_node(
        dag,
        voter=voter,
        scope="carrier_fit",
        excluded=excluded,
        target=None,
        fit_ids=fit_ids,
        fit_prompts=fit_prompts,
        pred_ids=[],
        pred_prompts=[],
        seed=split_seed,
        parents=[],
        payload={"component": "track_a_carrier", "carrier_sha256": carrier_sha},
        metadata={**expected_external, "fit_artifact_sha256": carrier_sha, "fit_producer": producer},
    )
    fit_scope = "inner_pair_fit" if len(excluded) == 2 else "outer_fit"
    fit_metadata: dict[str, Any] = {
        **expected_external,
        "fit_artifact_sha256": model_sha,
        "fit_producer": producer,
    }
    if len(excluded) == 2:
        fit_metadata["pair_code"] = inner_pair_code(*excluded)
    else:
        fit_metadata["outer_fold"] = excluded[0]
    fitted_node = track_d_convergence._new_node(
        dag,
        voter=voter,
        scope=fit_scope,
        excluded=excluded,
        target=None,
        fit_ids=fit_ids,
        fit_prompts=fit_prompts,
        pred_ids=[],
        pred_prompts=[],
        seed=split_seed,
        parents=[carrier["artifact_sha256"]],
        payload={"component": "track_a_fitted_model", "model_sha256": model_sha},
        metadata=fit_metadata,
    )
    logits = np.asarray(result["logits"], dtype=np.float64)
    labels = np.asarray(result["y_true"], dtype=np.int64)
    if logits.shape != (len(pred_ids), contracts.NUM_CLASSES) or labels.shape != (len(pred_ids),):
        raise ValueError("Track A split predictions are not aligned to provenance IDs")
    if len(excluded) == 1:
        target = excluded[0]
        if any(fold_by_id[row_id] != target for row_id in pred_ids):
            raise ValueError("outer Track A fitter scored rows outside its held-out fold")
        logits_sha = track_d_convergence.nested.canonical_logits_sha256(logits)
        track_d_convergence._new_node(
            dag,
            voter=voter,
            scope="outer_prediction",
            excluded=excluded,
            target=target,
            fit_ids=fit_ids,
            fit_prompts=fit_prompts,
            pred_ids=pred_ids,
            pred_prompts=[prompt_by_id[row_id] for row_id in pred_ids],
            seed=split_seed,
            parents=[fitted_node["artifact_sha256"]],
            payload={"logits_fp64": logits, "logits_sha256": logits_sha},
            metadata={**expected_external, "outer_fold": target, "logits_sha256": logits_sha},
        )
    else:
        fit_set_sha = track_d_convergence._array_sha256(np.asarray(fit_ids, dtype="U"))
        for target in excluded:
            take = np.asarray([index for index, row_id in enumerate(pred_ids) if fold_by_id[row_id] == target], dtype=np.int64)
            if not len(take):
                raise ValueError("inner Track A fitter omitted one side of its held-out fold pair")
            slice_ids = [pred_ids[index] for index in take]
            slice_logits = np.ascontiguousarray(logits[take], dtype=np.float64)
            slice_prompts = [prompt_by_id[row_id] for row_id in slice_ids]
            outer = next(fold for fold in excluded if fold != target)
            pair_code = inner_pair_code(*excluded)
            logits_sha = track_d_convergence.nested.canonical_logits_sha256(slice_logits)
            slice_node = track_d_convergence._new_node(
                dag,
                voter=voter,
                scope="directed_inner_slice",
                excluded=excluded,
                target=target,
                fit_ids=fit_ids,
                fit_prompts=fit_prompts,
                pred_ids=slice_ids,
                pred_prompts=slice_prompts,
                seed=split_seed,
                parents=[fitted_node["artifact_sha256"]],
                payload={"logits_fp64": slice_logits, "logits_sha256": logits_sha},
                metadata={
                    **expected_external,
                    "outer_fold": outer,
                    "pair_code": pair_code,
                    "logits_sha256": logits_sha,
                    "fit_set_sha256": fit_set_sha,
                },
            )
            dag.add_directed_slice(
                outer_fold=outer,
                target_fold=target,
                ids=slice_ids,
                prediction_digests={voter: slice_node["artifact_sha256"]},
                pair_code=pair_code,
            )
    result["provenance_dag"] = dag.to_dict()


def _inner_select_smoothing(
    frame: pd.DataFrame,
    records: Sequence[Mapping[str, Any]],
    seed: int,
    grid: Sequence[float],
    *,
    permuted: bool = False,
) -> float:
    fallback = 1.0 if any(float(value) == 1.0 for value in grid) else float(grid[0])
    if "fold" not in frame or len(grid) == 1:
        return fallback
    train_folds = frame["fold"].dropna().tolist()
    official_folds = sorted({int(fold_value) for fold_value in train_folds if int(fold_value) >= 0})
    fold_values = official_folds
    if len(fold_values) < 2:
        return fallback
    labels = frame["model"].astype(str).to_numpy()
    weights = _sample_weights(frame)
    losses = {float(alpha): [] for alpha in grid}
    fold_column = frame["fold"].astype(float).to_numpy()
    for pair_pos, fold_k in enumerate(fold_values):
        for fold_j in fold_values[pair_pos + 1 :]:
            train_mask = (fold_column != fold_k) & (fold_column != fold_j)
            val_mask = (fold_column == fold_k) | (fold_column == fold_j)
            if not train_mask.any() or not val_mask.any():
                continue
            pair_seed = int(seed + inner_pair_code(fold_k, fold_j))
            inner_records = [records[i] for i in np.flatnonzero(train_mask)]
            val_records = [records[i] for i in np.flatnonzero(val_mask)]
            if permuted:
                inner_records = permute_document_sequences(inner_records, pair_seed)
                val_records = permute_document_sequences(val_records, pair_seed)
            inner_weights = weights[train_mask]
            cuts = fit_quantile_cutpoints(inner_records, inner_weights)
            y_train = labels[train_mask]
            y_val = _encode_labels(labels[val_mask])
            for alpha in grid:
                tables = fit_hierarchical_markov(inner_records, y_train, inner_weights, cuts, smoothing=float(alpha))
                logits = hierarchical_markov_logits(val_records, tables, cuts)
                p = _softmax(logits)
                val_w = weights[val_mask]
                val_w = val_w / val_w.sum()
                losses[float(alpha)].append(float(-np.sum(val_w * np.log(np.maximum(p[np.arange(len(y_val)), y_val], 1e-300)))))
    scored = [(float(np.mean(value)), alpha) for alpha, value in losses.items() if value]
    return min(scored)[1] if scored else fallback


def fit_predict_track_a_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    trajectory_cache: Any = None,
    *,
    arm: str = "A02",
    seed: int = 20261207,
    fold: int = 0,
    smoothing_grid: Sequence[float] = DEFAULT_SMOOTHING_GRID,
    b8_probabilities: Any = None,
    _provenance_excluded_folds: Sequence[int] | None = None,
    _provenance_fold_column: str = "fold",
) -> dict[str, Any]:
    """Fit one leakage-safe split and return logits, probabilities and fit state."""
    arm = str(arm).upper()
    allowed = {"A01", "A02", "A03", "A04", "A05", "A05_PERMUTED", "A05_POOLED", "A06"}
    if arm not in allowed:
        raise ValueError(f"unknown Track A arm: {arm}")
    if train_df.empty or val_df.empty:
        raise ValueError("train and validation frames must both be nonempty")
    if "model" not in train_df or "model" not in val_df:
        raise ValueError("train and validation frames require model labels")
    if "id" in train_df and "id" in val_df and set(train_df["id"].astype(str)) & set(val_df["id"].astype(str)):
        raise ValueError("train and validation row IDs overlap")
    if "prompt_id" in train_df and "prompt_id" in val_df and set(train_df["prompt_id"].astype(str)) & set(val_df["prompt_id"].astype(str)):
        raise ValueError("train and validation prompt IDs overlap")
    train_df = train_df.copy()
    val_df = val_df.copy()
    if trajectory_cache is not None and not isinstance(trajectory_cache, Mapping):
        sequence_cache = list(trajectory_cache)
        if len(sequence_cache) != len(train_df) + len(val_df):
            raise ValueError("sequence trajectory cache must follow concatenated train-then-validation row order")
        keys = _row_ids(train_df) + _row_ids(val_df)
        trajectory_cache = dict(zip(keys, sequence_cache, strict=True))
    order_column = "id" if "id" in train_df and "id" in val_df else None
    if order_column is not None:
        train_df = train_df.assign(_r09_order_key=train_df[order_column].astype(str)).sort_values("_r09_order_key", kind="mergesort").drop(columns="_r09_order_key").reset_index(drop=True)
        val_df = val_df.assign(_r09_order_key=val_df[order_column].astype(str)).sort_values("_r09_order_key", kind="mergesort").drop(columns="_r09_order_key").reset_index(drop=True)
    train_records = _records_from_frame(train_df, trajectory_cache)
    val_records = _records_from_frame(val_df, trajectory_cache)
    train_weights = _sample_weights(train_df)
    y_train = _encode_labels(train_df["model"].astype(str).tolist())
    y_val = _encode_labels(val_df["model"].astype(str).tolist())
    split_offset = (
        inner_pair_code(*sorted(map(int, _provenance_excluded_folds)))
        if _provenance_excluded_folds is not None and len(_provenance_excluded_folds) == 2
        else int(fold)
    )
    prep_seed = int(seed + split_offset)
    permutation_seed = int(seed + split_offset)

    if arm in {"A05", "A05_PERMUTED", "A05_POOLED"}:
        smoothing = _inner_select_smoothing(
            train_df, train_records, int(seed), smoothing_grid,
        )
        fit_records = train_records
        score_records = val_records
        if arm == "A05_PERMUTED":
            fit_records = permute_document_sequences(train_records, permutation_seed)
            score_records = permute_document_sequences(val_records, permutation_seed)
        cutpoints = fit_quantile_cutpoints(train_records, train_weights)
        tables = fit_hierarchical_markov(
            fit_records, train_df["model"].astype(str), train_weights, cutpoints,
            smoothing=smoothing, pooled_only=arm == "A05_POOLED",
        )
        train_logits = hierarchical_markov_logits(fit_records, tables, cutpoints)
        val_logits = hierarchical_markov_logits(score_records, tables, cutpoints)
        result = {
            "arm": arm, "fold": int(fold), "train_logits": train_logits, "logits": val_logits,
            "probabilities": _softmax(val_logits), "y_true": y_val, "tables": tables,
            "cutpoints": cutpoints, "smoothing": smoothing, "train_ids": _row_ids(train_df), "val_ids": _row_ids(val_df),
        }
        if _provenance_excluded_folds is not None:
            fit_artifacts = _track_a_fit_artifacts(
                arm,
                {"cutpoints": cutpoints},
                {
                    "pool": tables.pool,
                    "family": tables.family,
                    "classes": tables.classes,
                    "smoothing": tables.smoothing,
                    "labels": tables.labels,
                    "families": tables.families,
                    "pooled_only": tables.pooled_only,
                },
            )
            result["fit_artifacts"] = fit_artifacts
            _attach_track_a_split_provenance(
                result,
                train_df,
                val_df,
                arm=arm,
                seed=seed,
                excluded_folds=_provenance_excluded_folds,
                fold_column=_provenance_fold_column,
            )
        return result

    # A06 is a same-split correction over A02 logits, with exactly the A02 fit.
    feature_arm = "A02" if arm == "A06" else arm
    shared_cutpoints = fit_quantile_cutpoints(train_records, train_weights)
    perm_seed_arg = permutation_seed if feature_arm == "A03" else None
    preprocessor, x_train = TrackAPreprocessor.fit(
        train_records, train_weights, arm=feature_arm, seed=prep_seed,
        cutpoints=shared_cutpoints, permutation_seed=perm_seed_arg,
    )
    x_val = preprocessor.transform(val_records, permutation_seed=perm_seed_arg)
    x_train, x_val = _impute_fit_only(x_train, x_val)
    head = fit_linear_softmax(x_train, y_train, train_weights, l2=0.005, maxiter=500)
    train_logits = head.predict_logits(x_train)
    val_logits = head.predict_logits(x_val)
    result: dict[str, Any] = {
        "arm": arm, "fold": int(fold), "train_logits": train_logits,
        "logits": val_logits, "probabilities": _softmax(val_logits), "y_true": y_val,
        "preprocessor": preprocessor, "head": head, "cutpoints": preprocessor.cutpoints,
        "train_features": x_train, "val_features": x_val,
        "optimizer": {"converged": head.converged, "iterations": head.iterations, "objective": head.objective},
        "train_ids": _row_ids(train_df), "val_ids": _row_ids(val_df),
    }
    if arm == "A06":
        a06_train = build_a06_features(train_records)
        a06_val = build_a06_features(val_records)
        correction = fit_a06_correction(train_logits, a06_train, y_train, train_weights)
        result["logits_a02"] = val_logits
        result["logits"] = correction.predict_logits(val_logits, a06_val)
        result["probabilities"] = _softmax(result["logits"])
        result["tail_disabled_logits"] = correction.predict_tail_disabled(val_logits, a06_val)
        result["edge_permuted_logits"] = correction.predict_logits(
            val_logits, permute_a06_feature_rows(val_records, permutation_seed)
        )
        if b8_probabilities is not None:
            overlay_logits, overlay_probabilities = overlay_a06_with_b8(b8_probabilities, result["logits"])
            result["overlay_logits"] = overlay_logits
            result["overlay_probabilities"] = overlay_probabilities
            result["tail_disabled_overlay_logits"], result["tail_disabled_overlay_probabilities"] = overlay_a06_with_b8(
                b8_probabilities, result["tail_disabled_logits"]
            )
            result["edge_permuted_overlay_logits"], result["edge_permuted_overlay_probabilities"] = overlay_a06_with_b8(
                b8_probabilities, result["edge_permuted_logits"]
            )
        result["a06_correction"] = correction
        result["a06_features"] = a06_val
    if _provenance_excluded_folds is not None:
        carrier_parameters = {
            "arm": preprocessor.arm,
            "cutpoints": preprocessor.cutpoints,
            "length_slice_knots": preprocessor.length_slice_knots,
            "legacy_medians": preprocessor.legacy_medians,
            "m0_scaler_mean": preprocessor.m0_scaler.mean_,
            "m0_scaler_scale": preprocessor.m0_scaler.scale_,
            "feature_scaler_mean": preprocessor.feature_scaler.mean_,
            "feature_scaler_scale": preprocessor.feature_scaler.scale_,
            "padding_seed": preprocessor.padding_seed,
        }
        model_parameters = {"weights": head.weights, "intercept": head.intercept}
        result["fit_artifacts"] = _track_a_fit_artifacts(arm, carrier_parameters, model_parameters)
        _attach_track_a_split_provenance(
            result,
            train_df,
            val_df,
            arm=arm,
            seed=seed,
            excluded_folds=_provenance_excluded_folds,
            fold_column=_provenance_fold_column,
        )
    return result


def _canonical_oof_frame(rows: list[dict[str, Any]], arm: str) -> pd.DataFrame:
    records = []
    for block in rows:
        ids = block["val_ids"]
        y = block["y_true"]
        probs = block["probabilities"]
        logits = block["logits"]
        if len(ids) != len(y) or probs.shape != (len(ids), 18) or logits.shape != (len(ids), 18):
            raise ValueError("split predictions do not align to canonical validation rows")
        for i, row_id in enumerate(ids):
            record: dict[str, Any] = {
                "id": row_id,
                "prompt_id": str(block.get("val_prompt_ids", [row_id] * len(ids))[i]),
                "fold": int(block["fold"]),
                "y_true": int(y[i]),
            }
            record.update({f"prob_{j}": float(probs[i, j]) for j in range(18)})
            record.update({f"logit_{j}": float(logits[i, j]) for j in range(18)})
            records.append(record)
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame = frame.sort_values(["fold", "id"], kind="mergesort").reset_index(drop=True)
        if frame["id"].duplicated().any():
            raise ValueError(f"{arm} OOF contains duplicate IDs")
    return frame


def run_track_a_cv(
    frame: pd.DataFrame,
    trajectory_cache: Any = None,
    *,
    arms: Sequence[str] = ("A01", "A02", "A03", "A04", "A05", "A06"),
    seed: int = 20261207,
    fold_column: str = "fold",
    b8_probability_cache: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run outer CV and attach fitter-produced nested candidate bundles for Track G."""
    if fold_column not in frame:
        raise ValueError(f"frame requires a {fold_column!r} outer-fold column")
    folds = sorted({int(value) for value in frame[fold_column].dropna().unique() if int(value) >= 0})
    if len(folds) < 2:
        raise ValueError("cross-validation requires at least two folds")
    if "model" not in frame:
        raise ValueError("frame requires model labels")
    by_arm: dict[str, list[dict[str, Any]]] = {str(arm).upper(): [] for arm in arms}
    candidate_arms = [arm for arm in ("A02", "A04", "A05") if arm in by_arm]
    lineage_arms = set(candidate_arms)
    if "A02" in candidate_arms:
        lineage_arms.add("A03")
    outer_fits: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in lineage_arms}
    pair_fits: dict[str, dict[tuple[int, int], dict[str, Any]]] = {arm: {} for arm in lineage_arms}
    overlay_rows: list[dict[str, Any]] = []
    if isinstance(trajectory_cache, Mapping):
        cache = trajectory_cache
    elif trajectory_cache is None:
        cache = None
    else:
        cache = list(trajectory_cache)
        if len(cache) != len(frame):
            raise ValueError("trajectory cache must align with the CV frame")
    row_folds = frame[fold_column].astype(int).to_numpy()
    row_ids = _row_ids(frame)
    id_to_fold = dict(zip(row_ids, row_folds.tolist(), strict=True))

    def split_cache(train_mask: np.ndarray, val_mask: np.ndarray, train_df: pd.DataFrame, val_df: pd.DataFrame) -> Any:
        if cache is None or isinstance(cache, Mapping):
            return cache
        train_records = [cache[index] for index in np.flatnonzero(train_mask)]
        val_records = [cache[index] for index in np.flatnonzero(val_mask)]
        return {
            **dict(zip(_row_ids(train_df), train_records, strict=True)),
            **dict(zip(_row_ids(val_df), val_records, strict=True)),
        }

    for fold in folds:
        val_mask = row_folds == fold
        train_mask = ~val_mask
        train_df = frame.iloc[np.flatnonzero(train_mask)].reset_index(drop=True)
        val_df = frame.iloc[np.flatnonzero(val_mask)].reset_index(drop=True)
        current_cache = split_cache(train_mask, val_mask, train_df, val_df)
        for arm in by_arm:
            fit = fit_predict_track_a_split(
                train_df, val_df, current_cache, arm=arm, seed=int(seed), fold=fold,
                _provenance_excluded_folds=(fold,) if arm in lineage_arms else None,
                _provenance_fold_column=fold_column,
                b8_probabilities=(
                    np.vstack([np.asarray(b8_probability_cache[row_id], dtype=np.float64) for row_id in _row_ids(val_df)])
                    if arm == "A06" and b8_probability_cache is not None else None
                ),
            )
            if arm in lineage_arms:
                outer_fits[arm][fold] = fit
            if "prompt_id" in val_df:
                prompt_by_id = dict(zip(_row_ids(val_df), val_df["prompt_id"].astype(str).tolist(), strict=True))
                fit["val_prompt_ids"] = [prompt_by_id[row_id] for row_id in fit["val_ids"]]
            else:
                fit["val_prompt_ids"] = fit["val_ids"]
            by_arm[arm].append(fit)
            if arm == "A06" and "overlay_logits" in fit:
                overlay = dict(fit)
                overlay["logits"] = fit["overlay_logits"]
                overlay["probabilities"] = fit["overlay_probabilities"]
                overlay_rows.append(overlay)
        if "A02" in candidate_arms and "A03" not in by_arm:
            outer_fits["A03"][fold] = fit_predict_track_a_split(
                train_df,
                val_df,
                current_cache,
                arm="A03",
                seed=int(seed),
                fold=fold,
                _provenance_excluded_folds=(fold,),
                _provenance_fold_column=fold_column,
            )

    for arm in sorted(lineage_arms):
        for low in range(5):
            for high in range(low + 1, 5):
                excluded = (low, high)
                val_mask = np.isin(row_folds, excluded)
                train_mask = ~val_mask
                train_df = frame.iloc[np.flatnonzero(train_mask)].reset_index(drop=True)
                val_df = frame.iloc[np.flatnonzero(val_mask)].reset_index(drop=True)
                pair_cache = split_cache(train_mask, val_mask, train_df, val_df)
                pair_fits[arm][excluded] = fit_predict_track_a_split(
                    train_df,
                    val_df,
                    pair_cache,
                    arm=arm,
                    seed=int(seed),
                    fold=low,
                    _provenance_excluded_folds=excluded,
                    _provenance_fold_column=fold_column,
                )
    outputs = {arm: _canonical_oof_frame(rows, arm) for arm, rows in by_arm.items()}
    if overlay_rows:
        outputs["A06_B8"] = _canonical_oof_frame(overlay_rows, "A06_B8")
    g_candidate_bundles: list[dict[str, Any]] = []
    if lineage_arms:
        from whatsllm.experiments.r09 import track_d_convergence

        bundle_arms = [*candidate_arms]
        if "A02" in candidate_arms:
            bundle_arms.insert(bundle_arms.index("A02") + 1, "A03")
        for arm in bundle_arms:
            if arm not in outer_fits or len(outer_fits[arm]) != 5 or len(pair_fits.get(arm, {})) != 10:
                raise ValueError(f"Track A {arm} is missing a real outer or inner-pair fit")
            dag = track_d_convergence.ProvenanceDAG()
            fit_artifacts: dict[str, dict[str, str]] = {}
            for (low, high), fit in sorted(pair_fits[arm].items()):
                graph = fit["provenance_dag"]
                dag.nodes.extend(graph["nodes"])
                dag.directed_slices.extend(graph["directed_slices"])
                fit_artifacts[f"inner_pair:{low}-{high}"] = dict(fit["fit_artifacts"])
            for fold, fit in sorted(outer_fits[arm].items()):
                graph = fit["provenance_dag"]
                dag.nodes.extend(graph["nodes"])
                dag.directed_slices.extend(graph["directed_slices"])
                fit_artifacts[f"outer_fold:{fold}"] = dict(fit["fit_artifacts"])

            inner_bundle: dict[int, dict[str, Any]] = {}
            for outer_fold in range(5):
                rows_inner: list[tuple[str, int, np.ndarray]] = []
                for target_fold in range(5):
                    if target_fold == outer_fold:
                        continue
                    pair = tuple(sorted((outer_fold, target_fold)))
                    pair_fit = pair_fits[arm][pair]
                    for index, row_id in enumerate(pair_fit["val_ids"]):
                        if id_to_fold[str(row_id)] == target_fold:
                            rows_inner.append((str(row_id), int(pair_fit["y_true"][index]), pair_fit["logits"][index]))
                rows_inner.sort(key=lambda row: row[0])
                ids_inner = [row[0] for row in rows_inner]
                y_inner = np.asarray([row[1] for row in rows_inner], dtype=np.int64)
                z_inner = np.stack([row[2] for row in rows_inner]).astype(np.float64, copy=False)
                inner_bundle[outer_fold] = {
                    "ids": ids_inner,
                    "y": y_inner,
                    "labels": y_inner,
                    "logits": z_inner,
                }

            outer_bundle: dict[int, dict[str, Any]] = {}
            for fold, fit in sorted(outer_fits[arm].items()):
                y_outer = np.asarray(fit["y_true"], dtype=np.int64)
                outer_bundle[fold] = {
                    "ids": list(map(str, fit["val_ids"])),
                    "y": y_outer,
                    "labels": y_outer,
                    "logits": np.asarray(fit["logits"], dtype=np.float64),
                }
            registry_id = f"R09-{arm}"
            candidate: dict[str, Any] = {
                "track": "A",
                "registry_id": registry_id,
                "provenance_voter": registry_id,
                "fit_artifacts": fit_artifacts,
                "provenance_dag": dag.to_dict(),
                "inner": inner_bundle,
                "outer": outer_bundle,
                "eligible": arm in {"A02", "A04", "A05"},
            }
            if arm == "A02":
                candidate["shuffled_control_registry_id"] = "R09-A03"
            g_candidate_bundles.append(candidate)
    outputs["g_candidate_bundles"] = g_candidate_bundles
    return outputs


def _model_snapshot_digest(model_dir: pathlib.Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(model_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"model snapshot contains a symlink: {path.relative_to(model_dir)}")
        if path.is_file() and path.suffix in {".json", ".model", ".safetensors", ".txt", ".py", ".tiktoken"}:
            rel = path.relative_to(model_dir).as_posix()
            digest.update(rel.encode("utf-8"))
            with path.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
    return digest.hexdigest()


def _refuse_protected_rows(frame: pd.DataFrame) -> None:
    for column in ("source_group", "source", "split", "dataset"):
        if column in frame:
            values = frame[column].astype(str).str.casefold()
            forbidden = values.str.contains(r"holdout|lockbox|anyrouter|quarantin", regex=True)
            if bool(forbidden.any()):
                raise ValueError("protected or quarantined rows cannot enter Track A extraction")


def trajectory_records_from_arrays(
    values_fp32: Any,
    token_types_uint8: Any,
    token_offsets_int64: Any,
    document_offsets_int64: Any,
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct in-memory per-document records from compact cache arrays."""
    values = np.asarray(values_fp32)
    types = np.asarray(token_types_uint8)
    token_offsets = np.asarray(token_offsets_int64)
    doc_offsets = np.asarray(document_offsets_int64)
    if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != 7:
        raise ValueError("cache values must be float32 with four core and three A06 columns")
    if types.dtype != np.uint8 or types.shape != (len(values),):
        raise ValueError("cache token types must be aligned uint8 values")
    if token_offsets.dtype != np.int64 or token_offsets.shape != (len(values), 2):
        raise ValueError("cache token offsets must be aligned int64 character spans")
    if doc_offsets.dtype != np.int64 or doc_offsets.shape != (len(rows) + 1,):
        raise ValueError("document offsets must be int64 and delimit every manifest row")
    if len(doc_offsets) == 0 or doc_offsets[0] != 0 or doc_offsets[-1] != len(values) or np.any(np.diff(doc_offsets) < 0):
        raise ValueError("document offsets must be monotone and cover the complete cache")
    if not np.isfinite(values).all() or np.any(~np.isin(types, np.asarray([0, 1, 2, 3, 255], dtype=np.uint8))):
        raise ValueError("cache contains nonfinite scalars or invalid token types")
    records = []
    for index, metadata in enumerate(rows):
        start, end = int(doc_offsets[index]), int(doc_offsets[index + 1])
        block = values[start:end]
        block_types = types[start:end]
        block_offsets = token_offsets[start:end]
        valid = block_types != TOKEN_TYPE_MASKED
        if np.any(block[~valid] != 0.0):
            raise ValueError("masked cache positions must have zero scalar values")
        core = block[:, :4].copy()
        record = {
            "doc_id": str(metadata["doc_id"]),
            "text_sha256": str(metadata["text_sha256"]),
            "values": core,
            "token_types": block_types.copy(),
            "valid_mask": valid,
            "offsets": block_offsets.copy(),
            "utf8_bytes": int(metadata["utf8_bytes"]),
            "truncated": bool(metadata["truncated"]),
            "tail_e": core[:, 1] - core[:, 2],
            "tail_q": block[:, 4].copy(),
            "tail_variance": block[:, 5].copy(),
            "tail_information": block[:, 6].copy(),
        }
        if int(valid.sum()) != int(metadata["valid_count"]) or len(block) != int(metadata["position_count"]):
            raise ValueError("cache row counts do not match the manifest")
        records.append(record)
    return records


def load_reference_trajectory_cache(
    cache_path: str | pathlib.Path,
    manifest_path: str | pathlib.Path,
    *,
    project_root: str | pathlib.Path = ".",
) -> dict[str, Any]:
    """Load a typed cache only through R09's path/hash validation contract."""
    manifest = contracts.load_validated_json(manifest_path, "r09_manifest_json", project_root=project_root)
    if manifest.get("schema") != "r09-track-a-trajectory-cache-v1":
        raise ValueError("unsupported Track A trajectory cache schema")
    supplied = pathlib.Path(cache_path)
    recorded = str(manifest.get("cache_path", ""))
    if supplied.as_posix() != recorded:
        try:
            supplied_rel = supplied.resolve().relative_to(pathlib.Path(project_root).resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("cache path does not match its manifest") from exc
        if supplied_rel != recorded:
            raise ValueError("cache path does not match its manifest")
    arrays = contracts.load_validated_npz(
        cache_path,
        "r09_track_a_cache_npz",
        project_root=project_root,
        allow_pickle=False,
        expected_sha256=str(manifest["cache_sha256"]),
    )
    required = {"values_fp32", "token_types_uint8", "token_offsets_int64", "document_offsets_int64"}
    if set(arrays) != required:
        raise ValueError("Track A cache array schema mismatch")
    records = trajectory_records_from_arrays(
        arrays["values_fp32"], arrays["token_types_uint8"], arrays["token_offsets_int64"],
        arrays["document_offsets_int64"], manifest["rows"],
    )
    return {"records": records, "manifest": manifest}


def _check_contention_in_flight(contention_monitor: Any, *, force: bool = False) -> Any:
    """Poll a monitor while accommodating both the R09 monitor and small test doubles."""
    check = getattr(contention_monitor, "check", None)
    if callable(check):
        try:
            parameters = inspect.signature(check).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
        kwargs: dict[str, Any] = {}
        if accepts_kwargs or "force" in parameters:
            kwargs["force"] = bool(force)
        if accepts_kwargs or "in_flight" in parameters:
            kwargs["in_flight"] = True
        elif hasattr(contention_monitor, "in_flight"):
            # contracts.ContentionMonitor.check() reads this state internally.
            contention_monitor.in_flight = True
        result = check(**kwargs)
    else:
        check_if_due = getattr(contention_monitor, "check_if_due", None)
        if not callable(check_if_due):
            raise TypeError("contention_monitor must provide check() or check_if_due()")
        result = check_if_due(force=bool(force))
    if isinstance(result, Mapping) and result.get("safe") is False:
        raise contracts.ComputeContentionError(result)
    return result


def _resolved_model_parameter_dtype(model: Any) -> str:
    """Return a stable description of the parameter dtypes used for extraction."""
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        raise ValueError("model must expose parameter dtypes for an extraction signature")
    dtypes = {
        str(dtype)
        for parameter in parameters()
        if (dtype := getattr(parameter, "dtype", None)) is not None
    }
    if not dtypes:
        raise ValueError("model must expose at least one parameter dtype for an extraction signature")
    if len(dtypes) == 1:
        return next(iter(dtypes))
    return "mixed[" + ",".join(sorted(dtypes)) + "]"


def extract_reference_trajectory_cache(
    model_dir: str | pathlib.Path,
    df_rows: pd.DataFrame,
    output_dir: str | pathlib.Path,
    *,
    evaluator_name: str,
    device: str = "cuda:0",
    max_length: int = 1024,
    contention_monitor: Any = None,
    project_root: str | pathlib.Path = ".",
    time_cap_seconds: float = 1800.0,
    shard_size: int = 256,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Stream compact per-token features and checkpoint verified immutable shards."""
    if evaluator_name not in {"qwen3-1.7b-base", "smollm2-1.7b"}:
        raise ValueError("evaluator_name must be qwen3-1.7b-base or smollm2-1.7b")
    if max_length < 1:
        raise ValueError("max_length must be positive")
    if not math.isfinite(float(time_cap_seconds)) or float(time_cap_seconds) < 0.0:
        raise ValueError("time_cap_seconds must be finite and nonnegative")
    if int(shard_size) < 1:
        raise ValueError("shard_size must be positive")
    if df_rows.empty or "text" not in df_rows:
        raise ValueError("df_rows must be nonempty and include text")
    _refuse_protected_rows(df_rows)
    if "id" in df_rows and df_rows["id"].astype(str).duplicated().any():
        raise ValueError("df_rows must contain unique passage IDs")
    model_path = contracts.validate_artifact_path(model_dir, "local_model_dir", project_root=project_root)
    if evaluator_name == "qwen3-1.7b-base" and not bool(df_rows.attrs.get("r09_qwen_offline_allowance", False)):
        raise PermissionError("Qwen extraction requires a recorded R09-specific offline allowance in df_rows.attrs")
    requested_device = str(device)
    if requested_device == "cpu":
        selection = contracts.select_r09_device(preferred_gpu=4, fallback_cpu_threads=16, allow_cuda=False)
        device = str(selection["device"])
    elif requested_device in {"cuda:0", "cuda:4"}:
        # cuda:4 is accepted as the canonical physical-device spelling. The
        # safety selector still exposes only the authorized physical GPU 4 as
        # cuda:0 inside the process.
        selection = contracts.select_r09_device(preferred_gpu=4, fallback_cpu_threads=16, allow_cuda=True)
        device = str(selection["device"])
        if device.startswith("cuda") and contention_monitor is None:
            contention_monitor = contracts.ContentionMonitor(gpu_id=4)
    else:
        raise ValueError("device must be 'cuda:0', 'cuda:4', or 'cpu'")
    runtime_device = str(device)
    if runtime_device.startswith("cuda"):
        physical_gpu = selection.get("physical_gpu")
        extraction_device = f"cuda:{int(physical_gpu)}" if physical_gpu is not None else runtime_device
    else:
        extraction_device = runtime_device
    extraction_backend = extraction_device.partition(":")[0].lower()
    if extraction_backend not in {"cuda", "cpu", "mps"}:
        raise ValueError(f"unsupported extraction backend: {extraction_backend}")
    if not str(device).startswith("cuda"):
        contention_monitor = None
    if contention_monitor is not None:
        if int(contention_monitor.gpu_id) != 4:
            raise ValueError("R09 Track A contention monitor must guard physical GPU 4")
        _check_contention_in_flight(contention_monitor, force=True)
    snapshot_digest = _model_snapshot_digest(model_path)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype="auto",
    )
    model.eval()
    model.to(device)
    model_dtype = _resolved_model_parameter_dtype(model)
    start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if start_id is None:
        raise ValueError("tokenizer must provide a BOS or EOS context token")
    config_limit = getattr(model.config, "max_position_embeddings", None)
    if config_limit is None:
        config_limit = getattr(model.config, "n_positions", max_length)
    position_limit = min(int(max_length), int(config_limit))
    tokenizer_settings = {
        "add_special_tokens": False,
        "return_offsets_mapping": True,
        "truncation": False,
        "manual_truncation": "right",
        "padding": False,
        "padding_side": str(getattr(tokenizer, "padding_side", "none")),
        "special_token_ids": sorted({int(value) for value in getattr(tokenizer, "all_special_ids", ())}),
        "context_token_id": int(start_id),
    }
    extraction_signature = {
        "device": extraction_device,
        "backend": extraction_backend,
        "model_dtype": model_dtype,
        "max_length": int(max_length),
        "max_tokens": int(position_limit),
        "evaluator_name": evaluator_name,
        "snapshot_sha256": snapshot_digest,
        "tokenizer_settings": tokenizer_settings,
        "forward_settings": {
            "model_eval": True,
            "inference_mode": True,
            "use_cache": False,
        },
    }

    compact_values: list[np.ndarray] = []
    compact_types: list[np.ndarray] = []
    compact_token_offsets: list[np.ndarray] = []
    document_offsets = [0]
    row_manifest = []
    ordered_rows = [row for _, row in df_rows.iterrows()]
    project_root_path = pathlib.Path(project_root).resolve()
    output_base = pathlib.Path(output_dir)
    if output_base.is_absolute():
        try:
            output_base = output_base.resolve().relative_to(project_root_path)
        except ValueError as exc:
            raise ValueError("output_dir must be inside the project root") from exc
    else:
        try:
            output_base = (project_root_path / output_base).resolve().relative_to(project_root_path)
        except ValueError as exc:
            raise ValueError("output_dir must be inside the project root") from exc
    output_base_fs = project_root_path / output_base
    completed_shards: list[dict[str, Any]] = []
    published_document_count = 0

    def publish_pending_shard() -> None:
        nonlocal published_document_count
        end_document = len(row_manifest)
        if end_document <= published_document_count:
            return
        start_document = published_document_count
        token_start = int(document_offsets[start_document])
        token_end = int(document_offsets[end_document])
        shard_index = len(completed_shards)
        shard_path = output_base / f"{evaluator_name}_trajectory_shard_{shard_index:05d}.npz"
        shard_manifest_path = output_base / f"{evaluator_name}_trajectory_shard_{shard_index:05d}_manifest.json"
        shard_arrays = {
            "values_fp32": np.concatenate(compact_values[start_document:end_document], axis=0),
            "token_types_uint8": np.concatenate(compact_types[start_document:end_document], axis=0),
            "token_offsets_int64": np.concatenate(compact_token_offsets[start_document:end_document], axis=0),
            "document_offsets_int64": np.asarray(document_offsets[start_document : end_document + 1], dtype=np.int64) - token_start,
        }
        shard_sha = contracts.write_immutable_npz(
            shard_path, shard_arrays, role="r09_track_a_cache_npz", project_root=project_root,
        )
        verified_arrays = contracts.load_validated_npz(
            shard_path,
            "r09_track_a_cache_npz",
            project_root=project_root,
            allow_pickle=False,
            expected_sha256=shard_sha,
        )
        if set(verified_arrays) != set(shard_arrays):
            raise ValueError("verified trajectory shard array schema mismatch")
        shard_manifest = {
            "schema": "r09-track-a-trajectory-shard-v1",
            "evaluator_name": evaluator_name,
            "snapshot_sha256": snapshot_digest,
            "device": extraction_device,
            "backend": extraction_backend,
            "extraction_signature": extraction_signature,
            "shard_index": shard_index,
            "start_row": start_document,
            "end_row": end_document,
            "cache_path": shard_path.as_posix(),
            "cache_sha256": shard_sha,
            "rows": row_manifest[start_document:end_document],
            "dtypes": {"values": "float32", "token_types": "uint8", "offsets": "int64"},
            "scalar_columns": [*SCALAR_NAMES, "tail_q", "tail_variance", "tail_information"],
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
        shard_manifest_sha = contracts.write_immutable_json(
            shard_manifest_path, shard_manifest, role="r09_manifest_json", project_root=project_root,
        )
        contracts.load_validated_json(
            shard_manifest_path,
            "r09_manifest_json",
            project_root=project_root,
            expected_sha256=shard_manifest_sha,
        )
        completed_shards.append({
            "shard_index": shard_index,
            "cache_path": shard_path,
            "manifest_path": shard_manifest_path,
            "cache_sha256": shard_sha,
            "manifest_sha256": shard_manifest_sha,
            "start_row": start_document,
            "end_row": end_document,
        })
        published_document_count = end_document

    def resume_existing_shards() -> None:
        """Restore the contiguous, hash-verified immutable prefix for this exact input."""
        nonlocal published_document_count
        if not output_base_fs.exists():
            return
        if output_base_fs.is_symlink() or not output_base_fs.is_dir():
            raise ValueError("trajectory output directory must be a regular directory")
        manifest_name = re.compile(
            rf"^{re.escape(evaluator_name)}_trajectory_shard_(\d{{5}})_manifest\.json$"
        )
        cache_name = re.compile(rf"^{re.escape(evaluator_name)}_trajectory_shard_(\d{{5}})\.npz$")
        manifest_indices: set[int] = set()
        cache_indices: set[int] = set()
        for path in output_base_fs.iterdir():
            manifest_match = manifest_name.fullmatch(path.name)
            cache_match = cache_name.fullmatch(path.name)
            if manifest_match:
                manifest_indices.add(int(manifest_match.group(1)))
            elif cache_match:
                cache_indices.add(int(cache_match.group(1)))
        contiguous_count = 0
        while contiguous_count in manifest_indices:
            contiguous_count += 1
        if any(index >= contiguous_count for index in manifest_indices):
            raise ValueError("trajectory shard manifests contain a gap; refusing an ambiguous resume")
        if any(index >= contiguous_count for index in cache_indices):
            raise ValueError("an immutable trajectory shard cache has no contiguous manifest")

        for shard_index in range(contiguous_count):
            shard_path = output_base / f"{evaluator_name}_trajectory_shard_{shard_index:05d}.npz"
            shard_manifest_path = output_base / f"{evaluator_name}_trajectory_shard_{shard_index:05d}_manifest.json"
            if shard_index not in cache_indices:
                raise ValueError(f"trajectory shard manifest {shard_index} has no NPZ cache")
            _, shard_manifest_sha = contracts.hash_and_read_bytes(
                shard_manifest_path, "r09_manifest_json", project_root=project_root,
            )
            shard_manifest = contracts.load_validated_json(
                shard_manifest_path,
                "r09_manifest_json",
                project_root=project_root,
                expected_sha256=shard_manifest_sha,
            )
            if not isinstance(shard_manifest, Mapping):
                raise ValueError("trajectory shard manifest must be a JSON object")
            existing_signature = shard_manifest.get("extraction_signature")
            signature_mismatches: dict[str, Any] = {}
            if not isinstance(existing_signature, Mapping):
                signature_mismatches["extraction_signature"] = {
                    "expected": extraction_signature,
                    "found": existing_signature,
                }
            elif dict(existing_signature) != extraction_signature:
                for key in sorted(set(extraction_signature) | set(existing_signature)):
                    expected_value = extraction_signature.get(key)
                    found_value = existing_signature.get(key)
                    if expected_value != found_value:
                        signature_mismatches[key] = {"expected": expected_value, "found": found_value}
            if shard_manifest.get("device") != extraction_device:
                signature_mismatches["device"] = {
                    "expected": extraction_device,
                    "found": shard_manifest.get("device"),
                }
            if shard_manifest.get("backend") != extraction_backend:
                signature_mismatches["backend"] = {
                    "expected": extraction_backend,
                    "found": shard_manifest.get("backend"),
                }
            if signature_mismatches:
                details = json.dumps(signature_mismatches, ensure_ascii=True, sort_keys=True)
                raise ValueError(
                    "cross-backend or extraction-setting mismatch on shard resume: " + details
                )
            start_row = int(shard_manifest.get("start_row", -1))
            end_row = int(shard_manifest.get("end_row", -1))
            shard_rows = shard_manifest.get("rows")
            if (
                shard_manifest.get("schema") != "r09-track-a-trajectory-shard-v1"
                or shard_manifest.get("evaluator_name") != evaluator_name
                or shard_manifest.get("snapshot_sha256") != snapshot_digest
                or int(shard_manifest.get("shard_index", -1)) != shard_index
                or start_row != published_document_count
                or end_row <= start_row
                or end_row > len(ordered_rows)
                or not isinstance(shard_rows, list)
                or len(shard_rows) != end_row - start_row
                or shard_manifest.get("cache_path") != shard_path.as_posix()
                or shard_manifest.get("scope_tag") != contracts.SCOPE_TAG
                or shard_manifest.get("submission_clearance") != contracts.SUBMISSION_CLEARANCE
            ):
                raise ValueError(f"trajectory shard manifest {shard_index} does not match this extraction")
            expected_rows = ordered_rows[start_row:end_row]
            expected_ids = [str(row.get("id", row.get("doc_id", index))) for index, row in enumerate(ordered_rows[start_row:end_row], start=start_row)]
            manifest_ids = [str(metadata.get("doc_id", "")) for metadata in shard_rows]
            if manifest_ids != expected_ids:
                raise ValueError(f"trajectory shard {shard_index} row IDs do not match the exact input slice")
            for metadata, row in zip(shard_rows, expected_rows, strict=True):
                text = str(row["text"])
                text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if metadata.get("text_sha256") != text_sha:
                    raise ValueError(f"trajectory shard {shard_index} text digest does not match the exact input slice")
            arrays = contracts.load_validated_npz(
                shard_path,
                "r09_track_a_cache_npz",
                project_root=project_root,
                allow_pickle=False,
                expected_sha256=str(shard_manifest.get("cache_sha256", "")),
            )
            required_arrays = {
                "values_fp32", "token_types_uint8", "token_offsets_int64", "document_offsets_int64",
            }
            if set(arrays) != required_arrays:
                raise ValueError("trajectory shard array schema mismatch")
            trajectory_records_from_arrays(
                arrays["values_fp32"],
                arrays["token_types_uint8"],
                arrays["token_offsets_int64"],
                arrays["document_offsets_int64"],
                shard_rows,
            )
            shard_offsets = arrays["document_offsets_int64"]
            for local_index in range(len(shard_rows)):
                token_start = int(shard_offsets[local_index])
                token_end = int(shard_offsets[local_index + 1])
                compact_values.append(arrays["values_fp32"][token_start:token_end].copy())
                compact_types.append(arrays["token_types_uint8"][token_start:token_end].copy())
                compact_token_offsets.append(arrays["token_offsets_int64"][token_start:token_end].copy())
                document_offsets.append(document_offsets[-1] + token_end - token_start)
            row_manifest.extend(dict(metadata) for metadata in shard_rows)
            completed_shards.append({
                "shard_index": shard_index,
                "cache_path": shard_path,
                "manifest_path": shard_manifest_path,
                "cache_sha256": str(shard_manifest["cache_sha256"]),
                "manifest_sha256": shard_manifest_sha,
                "start_row": start_row,
                "end_row": end_row,
            })
            published_document_count = end_row

    def raise_time_cap() -> None:
        publish_pending_shard()
        error = TimeoutError(
            f"Track A extraction reached time_cap_seconds={float(time_cap_seconds):g} "
            f"after {len(row_manifest)} of {len(df_rows)} documents"
        )
        error.completed_shards = list(completed_shards)  # type: ignore[attr-defined]
        error.status = {  # type: ignore[attr-defined]
            "code": "CONTENT_STOPPED_SHARD_SAVED" if completed_shards else "TIME_CAP_NO_SHARD_SAVED",
            "processed_rows": len(row_manifest),
            "total_rows": len(df_rows),
        }
        raise error

    def poll_monitor(*, force: bool = False) -> None:
        if contention_monitor is None:
            return
        try:
            _check_contention_in_flight(contention_monitor, force=force)
        except contracts.ComputeContentionError as error:
            publish_pending_shard()
            error.status["code"] = "CONTENT_STOPPED_SHARD_SAVED" if completed_shards else "CONTENT_STOPPED_NO_SHARD_SAVED"
            error.status["processed_rows"] = len(row_manifest)
            error.status["total_rows"] = len(df_rows)
            error.completed_shards = list(completed_shards)  # type: ignore[attr-defined]
            raise

    resume_existing_shards()
    t0 = float(clock_fn())
    last_monitor_poll = t0
    with torch.inference_mode():
        for row_index in range(published_document_count, len(ordered_rows)):
            row = ordered_rows[row_index]
            current_time = float(clock_fn())
            if current_time - t0 >= float(time_cap_seconds):
                raise_time_cap()
            if contention_monitor is not None and current_time - last_monitor_poll >= 60.0:
                poll_monitor()
                last_monitor_poll = float(clock_fn())
                if last_monitor_poll - t0 >= float(time_cap_seconds):
                    raise_time_cap()
            text = str(row["text"])
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
            token_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
            offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64)
            if token_ids.size == 0 and offsets.size == 0:
                offsets = np.empty((0, 2), dtype=np.int64)
            if token_ids.ndim != 1 or offsets.shape != (len(token_ids), 2):
                raise ValueError("fast tokenizer must return aligned input IDs and character offsets")
            truncated = len(token_ids) > position_limit
            token_ids = token_ids[:position_limit]
            offsets = offsets[:position_limit]
            target_types = classify_offset_spans(text, offsets)
            special_ids = set(int(value) for value in getattr(tokenizer, "all_special_ids", ()))
            target_types[np.isin(token_ids, list(special_ids))] = TOKEN_TYPE_MASKED
            input_sequence = np.concatenate((np.asarray([int(start_id)], dtype=np.int64), token_ids))
            sequence_types = np.concatenate((np.asarray([TOKEN_TYPE_MASKED], dtype=np.uint8), target_types))
            input_tensor = torch.as_tensor(input_sequence, dtype=torch.long, device=device).unsqueeze(0)
            output = model(input_ids=input_tensor, use_cache=False)
            logit_positions = output.logits[0, : len(input_sequence) - 1]
            trajectory = extract_token_trajectories_from_logits(
                logit_positions,
                input_sequence,
                attention_mask=np.ones(len(input_sequence), dtype=bool),
                token_types=sequence_types,
            )
            # The first trajectory position scores the first text token.
            token_offsets = offsets.copy()
            if len(token_offsets) != len(trajectory["values"]):
                token_offsets = token_offsets[: len(trajectory["values"])]
            invalid_offsets = ~trajectory["valid_mask"]
            token_offsets[invalid_offsets] = 0
            # e(y) is reconstructed as surprisal minus entropy. Persist only
            # q(y), V and I in addition to the four core scalar channels.
            compact = np.column_stack((
                trajectory["values"], trajectory["tail_q"],
                trajectory["tail_variance"], trajectory["tail_information"],
            )).astype(np.float32)
            compact_values.append(compact)
            compact_types.append(trajectory["token_types"].astype(np.uint8, copy=False))
            compact_token_offsets.append(token_offsets.astype(np.int64, copy=False))
            document_offsets.append(document_offsets[-1] + len(compact))
            doc_id = str(row.get("id", row.get("doc_id", row_index)))
            row_manifest.append({
                "doc_id": doc_id,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "position_count": int(len(compact)),
                "valid_count": int(trajectory["valid_mask"].sum()),
                "truncated": bool(truncated),
                "utf8_bytes": int(len(text.encode("utf-8"))),
            })
            del output, input_tensor, logit_positions

            at_shard_boundary = len(row_manifest) - published_document_count >= int(shard_size)
            if at_shard_boundary:
                publish_pending_shard()
            current_time = float(clock_fn())
            if contention_monitor is not None and (at_shard_boundary or current_time - last_monitor_poll >= 60.0):
                poll_monitor()
                last_monitor_poll = float(clock_fn())
                current_time = last_monitor_poll
            if current_time - t0 >= float(time_cap_seconds):
                raise_time_cap()

    # The final partial shard is durable before the whole-pass cache is published.
    publish_pending_shard()
    if contention_monitor is not None:
        poll_monitor()

    cache_values = np.concatenate(compact_values, axis=0) if compact_values else np.empty((0, 7), dtype=np.float32)
    cache_types = np.concatenate(compact_types, axis=0) if compact_types else np.empty(0, dtype=np.uint8)
    cache_token_offsets = np.concatenate(compact_token_offsets, axis=0) if compact_token_offsets else np.empty((0, 2), dtype=np.int64)
    cache_path = output_base / f"{evaluator_name}_trajectory_cache.npz"
    manifest_path = output_base / f"{evaluator_name}_trajectory_manifest.json"
    cache_sha = contracts.write_immutable_npz(
        cache_path,
        {
            "values_fp32": cache_values,
            "token_types_uint8": cache_types,
            "token_offsets_int64": cache_token_offsets,
            "document_offsets_int64": np.asarray(document_offsets, dtype=np.int64),
        },
        role="r09_track_a_cache_npz",
        project_root=project_root,
    )
    manifest = {
        "schema": "r09-track-a-trajectory-cache-v1",
        "evaluator_name": evaluator_name,
        "snapshot_sha256": snapshot_digest,
        "cache_path": cache_path.as_posix(),
        "cache_sha256": cache_sha,
        "rows": row_manifest,
        "shards": [
            {
                "shard_index": shard["shard_index"],
                "cache_path": pathlib.Path(shard["cache_path"]).as_posix(),
                "cache_sha256": shard["cache_sha256"],
                "manifest_path": pathlib.Path(shard["manifest_path"]).as_posix(),
                "manifest_sha256": shard["manifest_sha256"],
                "start_row": shard["start_row"],
                "end_row": shard["end_row"],
            }
            for shard in completed_shards
        ],
        "dtypes": {"values": "float32", "token_types": "uint8", "offsets": "int64"},
        "scalar_columns": [*SCALAR_NAMES, "tail_q", "tail_variance", "tail_information"],
        "device": extraction_device,
        "backend": extraction_backend,
        "extraction_signature": extraction_signature,
        "position_limit": position_limit,
        "qwen_offline_allowance_recorded": bool(df_rows.attrs.get("r09_qwen_offline_allowance", False)),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    manifest_sha = contracts.write_immutable_json(manifest_path, manifest, role="r09_manifest_json", project_root=project_root)
    return {
        "cache_path": cache_path,
        "manifest_path": manifest_path,
        "cache_sha256": cache_sha,
        "manifest_sha256": manifest_sha,
        "snapshot_sha256": snapshot_digest,
        "completed_shards": list(completed_shards),
    }


__all__ = [
    "A06Correction",
    "DEFAULT_SMOOTHING_GRID",
    "HierarchicalMarkovTables",
    "LinearSoftmaxHead",
    "M0_WIDTH",
    "M1_WIDTH",
    "M2_WIDTH",
    "SCALAR_NAMES",
    "TOKEN_TYPE_NAMES",
    "TrackAPreprocessor",
    "VARReference",
    "WeightedScaler",
    "build_a06_features",
    "build_legacy_m7b_features",
    "build_m0_features",
    "build_m1_features",
    "build_m2_features",
    "build_var_diagnostics",
    "classify_offset_spans",
    "classify_token_types",
    "combine_evaluator_trajectory_records",
    "conditional_tail_components",
    "extract_reference_trajectory_cache",
    "extract_token_trajectories_from_logits",
    "fit_a06_correction",
    "fit_hierarchical_markov",
    "fit_length_slice_knots",
    "fit_linear_softmax",
    "fit_pooled_ridge_var",
    "fit_predict_track_a_split",
    "fit_quantile_cutpoints",
    "inner_pair_code",
    "hierarchical_markov_logits",
    "load_reference_trajectory_cache",
    "m7b_document_summary",
    "overlay_a06_with_b8",
    "permute_a06_predecessor_scores",
    "permute_a06_feature_rows",
    "permute_document_sequences",
    "run_track_a_cv",
    "tail_score_expectation_under_tilt",
    "trajectory_records_from_arrays",
]
