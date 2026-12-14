"""Pure feature mathematics and frozen-LM scoring helpers for R06A M7B.

The module is safe to import offline.  Model loading is deliberately kept out
of import time; only :func:`extract_lm_text_features` imports torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SURPRISAL_STATS = ("mean", "sd", "skewness", "q10", "q25", "q50", "q90", "q95")
LOG_RANK_STATS = ("mean", "sd", "q50", "q90", "share_le_10")
ENTROPY_STATS = ("mean", "sd", "q10", "q50", "q90")
ABS_DIFF_STATS = ("mean", "sd", "q50", "q90", "q95")
WINDOW_WIDTHS = (8, 16)
WINDOW_STATS = ("mean", "q90")
LOGIT_POSITION_CHUNK = 64


def single_lm_feature_names(prefix: str = "") -> tuple[str, ...]:
    """Return the registered 30 feature names for one language model."""
    stem = f"{prefix}_" if prefix else ""
    names = [f"{stem}surprisal_{stat}" for stat in SURPRISAL_STATS]
    names += [f"{stem}log_rank_{stat}" for stat in LOG_RANK_STATS]
    names += [f"{stem}entropy_{stat}" for stat in ENTROPY_STATS]
    names += [f"{stem}abs_diff_surprisal_{stat}" for stat in ABS_DIFF_STATS]
    for width in WINDOW_WIDTHS:
        names.extend(f"{stem}window_var_{width}_{stat}" for stat in WINDOW_STATS)
    names.extend((f"{stem}surprisal_lag1_corr", f"{stem}burstiness"))
    names.append(f"{stem}byte_normalized_nll")
    if len(names) != 30:
        raise AssertionError(f"single-LM feature contract has {len(names)} columns, expected 30")
    return tuple(names)


def dual_lm_feature_names(first_prefix: str = "smollm2", second_prefix: str = "qwen3") -> tuple[str, ...]:
    """Return 58 native features plus h1 and (h2-h1), exactly 60 columns."""
    first = single_lm_feature_names(first_prefix)[:-1]
    second = single_lm_feature_names(second_prefix)[:-1]
    result = (*first, *second, "smollm2_byte_normalized_nll", "qwen3_minus_smollm2_byte_normalized_nll")
    if len(result) != 60:
        raise AssertionError("dual-LM feature contract must contain exactly 60 columns")
    return result


FEATURE_NAMES_30 = single_lm_feature_names()
FEATURE_NAMES_60 = dual_lm_feature_names()


@dataclass(frozen=True)
class TokenStatistics:
    surprisal: Any
    rank: Any
    entropy: Any


def token_surprisal_rank_entropy(logits: Any, target_ids: Any) -> TokenStatistics:
    """Compute exact float32 surprisal, strict-tie rank, and entropy per token.

    ``logits`` is positions × vocabulary.  The observed rank uses a strict
    comparison, so ties receive the minimum rank (``1 + #{z_v > z_y}``).
    """
    z = np.asarray(logits, dtype=np.float32)
    targets = np.asarray(target_ids, dtype=np.int64)
    if z.ndim != 2 or targets.ndim != 1 or len(targets) != len(z):
        raise ValueError("logits must be positions x vocabulary and align with target_ids")
    if z.shape[1] < 1 or np.any(targets < 0) or np.any(targets >= z.shape[1]):
        raise ValueError("target_ids must index the vocabulary")
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    # Stable float32 log-softmax, retaining the registered arithmetic dtype.
    maximum = z.max(axis=1, keepdims=True)
    shifted = z - maximum
    logsumexp = np.log(np.exp(shifted, dtype=np.float32).sum(axis=1, dtype=np.float32)) + maximum[:, 0]
    observed = z[np.arange(len(z)), targets]
    surprisal = logsumexp - observed
    rank = 1 + np.count_nonzero(z > observed[:, None], axis=1)
    log_probability = z - logsumexp[:, None]
    probability = np.exp(log_probability, dtype=np.float32)
    entropy = logsumexp - np.sum(probability * z, axis=1, dtype=np.float32)
    return TokenStatistics(
        surprisal=np.asarray(surprisal, dtype=np.float64),
        rank=np.asarray(rank, dtype=np.int64),
        entropy=np.asarray(entropy, dtype=np.float64),
    )


def token_surprisal_rank_entropy_torch(logits_tensor: Any, target_ids_tensor: Any) -> TokenStatistics:
    """Compute exact float32 token statistics on the logits' current device.

    This path keeps the position-by-vocabulary tensor on the accelerator and
    returns device tensors. Callers can transfer only the three per-position
    outputs to the host after the vocabulary reductions finish.
    """
    import torch

    z = logits_tensor.to(dtype=torch.float32)
    targets = torch.as_tensor(target_ids_tensor, dtype=torch.long, device=z.device)
    if z.ndim != 2 or targets.ndim != 1 or targets.shape[0] != z.shape[0]:
        raise ValueError("logits must be positions x vocabulary and align with target_ids")
    if z.shape[1] < 1:
        raise ValueError("logits must contain at least one vocabulary entry")

    maximum = z.max(dim=1, keepdim=True).values
    shifted = z - maximum
    logsumexp = torch.log(torch.exp(shifted).sum(dim=1)) + maximum[:, 0]
    observed = z[torch.arange(z.shape[0], device=z.device), targets]
    surprisal = logsumexp - observed
    rank = 1 + (z > observed.unsqueeze(1)).sum(dim=1)
    probs = torch.exp(z - logsumexp.unsqueeze(1))
    entropy = logsumexp - (probs * z).sum(dim=1)
    return TokenStatistics(surprisal=surprisal, rank=rank, entropy=entropy)


def _mean_sd(values: np.ndarray) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=0))


def _quantile(values: np.ndarray, q: float) -> float:
    # NumPy's default method is the required linear interpolation.
    return float(np.quantile(values, q, method="linear"))


def _window_population_variances(values: np.ndarray, width: int) -> np.ndarray:
    if not len(values):
        return np.empty(0, dtype=np.float64)
    if len(values) < width:
        return np.asarray([np.var(values, ddof=0)], dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(values, width)
    return np.var(windows, axis=1, ddof=0)


def _lag1_correlation(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    left, right = values[:-1], values[1:]
    if np.std(left, ddof=0) == 0.0 or np.std(right, ddof=0) == 0.0:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else 0.0


def summarize_token_statistics(
    surprisal: Any,
    ranks: Any,
    entropy: Any,
    *,
    utf8_bytes: int | None = None,
) -> dict[str, float]:
    """Summarize token-level values into the exact 29+1 native columns.

    Empty target sequences produce NaN for all columns so the caller can fit
    imputation medians on each training fold.  Undefined skew/correlation are
    finite zeroes, as registered.
    """
    s = np.asarray(surprisal, dtype=np.float64)
    r = np.asarray(ranks, dtype=np.float64)
    h = np.asarray(entropy, dtype=np.float64)
    if s.ndim != 1 or r.ndim != 1 or h.ndim != 1 or not (len(s) == len(r) == len(h)):
        raise ValueError("surprisal, ranks, and entropy must be aligned one-dimensional arrays")
    if not len(s):
        return {name: float("nan") for name in FEATURE_NAMES_30}
    if not np.isfinite(s).all() or not np.isfinite(r).all() or not np.isfinite(h).all() or np.any(r < 1):
        raise ValueError("token statistics must be finite and ranks positive")

    result: dict[str, float] = {}
    mean_s, sd_s = _mean_sd(s)
    skew = float(np.mean(((s - mean_s) / sd_s) ** 3)) if sd_s > 0 else 0.0
    result.update({
        "surprisal_mean": mean_s,
        "surprisal_sd": sd_s,
        "surprisal_skewness": skew if np.isfinite(skew) else 0.0,
        "surprisal_q10": _quantile(s, 0.10),
        "surprisal_q25": _quantile(s, 0.25),
        "surprisal_q50": _quantile(s, 0.50),
        "surprisal_q90": _quantile(s, 0.90),
        "surprisal_q95": _quantile(s, 0.95),
    })

    log_rank = np.log(r)
    mean_r, sd_r = _mean_sd(log_rank)
    result.update({
        "log_rank_mean": mean_r,
        "log_rank_sd": sd_r,
        "log_rank_q50": _quantile(log_rank, 0.50),
        "log_rank_q90": _quantile(log_rank, 0.90),
        "log_rank_share_le_10": float(np.mean(r <= 10)),
    })

    mean_h, sd_h = _mean_sd(h)
    result.update({
        "entropy_mean": mean_h,
        "entropy_sd": sd_h,
        "entropy_q10": _quantile(h, 0.10),
        "entropy_q50": _quantile(h, 0.50),
        "entropy_q90": _quantile(h, 0.90),
    })

    abs_diff = np.abs(np.diff(s))
    if len(abs_diff):
        mean_d, sd_d = _mean_sd(abs_diff)
        result.update({
            "abs_diff_surprisal_mean": mean_d,
            "abs_diff_surprisal_sd": sd_d,
            "abs_diff_surprisal_q50": _quantile(abs_diff, 0.50),
            "abs_diff_surprisal_q90": _quantile(abs_diff, 0.90),
            "abs_diff_surprisal_q95": _quantile(abs_diff, 0.95),
        })
        burst_denominator = sd_d + mean_d + 1e-8
        burstiness = (sd_d - mean_d) / burst_denominator
    else:
        result.update({
            "abs_diff_surprisal_mean": float("nan"),
            "abs_diff_surprisal_sd": float("nan"),
            "abs_diff_surprisal_q50": float("nan"),
            "abs_diff_surprisal_q90": float("nan"),
            "abs_diff_surprisal_q95": float("nan"),
        })
        burstiness = 0.0
    for width in WINDOW_WIDTHS:
        window_var = _window_population_variances(s, width)
        result[f"window_var_{width}_mean"] = float(np.mean(window_var))
        result[f"window_var_{width}_q90"] = _quantile(window_var, 0.90)
    result["surprisal_lag1_corr"] = _lag1_correlation(s)
    result["burstiness"] = float(burstiness)

    bytes_count = int(utf8_bytes) if utf8_bytes is not None else 0
    result["byte_normalized_nll"] = float(np.sum(s, dtype=np.float64) / bytes_count) if bytes_count > 0 else float("nan")
    if tuple(result) != FEATURE_NAMES_30:
        # Keep the emitted mapping order tied to the published feature contract.
        result = {name: result[name] for name in FEATURE_NAMES_30}
    return result


def truncate_utf8_codepoint_prefix(text: str, byte_limit: int = 128) -> str:
    """Return the longest valid UTF-8 prefix no longer than ``byte_limit``."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if byte_limit < 0:
        raise ValueError("byte_limit must be non-negative")
    raw = text.encode("utf-8")
    if len(raw) <= byte_limit:
        return text
    prefix = raw[:byte_limit]
    try:
        return prefix.decode("utf-8")
    except UnicodeDecodeError as exc:
        # The original string is valid UTF-8; the only possible error is the
        # incomplete final code point cut by the byte limit.
        return prefix[:exc.start].decode("utf-8")


def iter_disjoint_target_windows(
    token_ids: Sequence[int],
    *,
    start_token_id: int,
    max_ctx: int = 2048,
    excluded_target_ids: Iterable[int] = (),
) -> Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield ``(input_ids, target_ids, logit_positions)`` with disjoint targets.

    The prepended start token is context only.  Windows overlap through their
    causal context, while every text token target is scored at most once.
    """
    raw_ids = np.asarray(token_ids, dtype=np.int64)
    if raw_ids.ndim != 1:
        raise ValueError("token_ids must be one-dimensional")
    if max_ctx < 1:
        raise ValueError("max_ctx must be positive")
    stream = np.concatenate((np.asarray([int(start_token_id)], dtype=np.int64), raw_ids))
    excluded = set(int(value) for value in excluded_target_ids)
    for target_start in range(0, len(raw_ids), max_ctx):
        target_end = min(len(raw_ids), target_start + max_ctx)
        # To predict text[target_start], the final input token is its predecessor.
        stream_start = max(0, target_end - max_ctx)
        input_ids = stream[stream_start:target_end]
        target_ids = raw_ids[target_start:target_end]
        logit_positions = np.arange(target_start, target_end, dtype=np.int64) - stream_start
        keep = np.asarray([int(token) not in excluded for token in target_ids], dtype=bool)
        if keep.any():
            yield input_ids, target_ids[keep], logit_positions[keep]


def extract_lm_text_features(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    max_ctx: int = 2048,
) -> dict[str, float]:
    """Score each text token once using a frozen causal LM and summarize it."""
    import torch

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    start_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if start_token_id is None:
        raise ValueError("tokenizer must provide bos_token_id or eos_token_id")
    encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    token_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
    if token_ids.ndim == 2:
        if token_ids.shape[0] != 1:
            raise ValueError("single-text tokenizer call returned more than one row")
        token_ids = token_ids[0]
    excluded = {int(start_token_id)}
    if tokenizer.eos_token_id is not None:
        excluded.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        excluded.add(int(tokenizer.pad_token_id))

    all_s: list[np.ndarray] = []
    all_r: list[np.ndarray] = []
    all_h: list[np.ndarray] = []
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for input_ids, target_ids, positions in iter_disjoint_target_windows(
            token_ids,
            start_token_id=int(start_token_id),
            max_ctx=max_ctx,
            excluded_target_ids=excluded,
        ):
            input_tensor = torch.as_tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
            output = model(input_ids=input_tensor, use_cache=False)
            for chunk_start in range(0, len(target_ids), LOGIT_POSITION_CHUNK):
                chunk_end = min(len(target_ids), chunk_start + LOGIT_POSITION_CHUNK)
                chunk_positions = torch.as_tensor(positions[chunk_start:chunk_end], dtype=torch.long, device=device)
                logits = output.logits[0].index_select(0, chunk_positions).to(dtype=torch.float32)
                chunk_targets = torch.as_tensor(
                    target_ids[chunk_start:chunk_end], dtype=torch.long, device=device
                )
                stats = token_surprisal_rank_entropy_torch(logits, chunk_targets)
                # Only compact per-token vectors cross PCIe; never copy the
                # position-by-vocabulary logits to CPU for NumPy reductions.
                all_s.append(stats.surprisal.cpu().numpy())
                all_r.append(stats.rank.cpu().numpy())
                all_h.append(stats.entropy.cpu().numpy())
                del logits, chunk_positions, chunk_targets, stats
            del output, input_tensor

    if not all_s:
        return summarize_token_statistics([], [], [], utf8_bytes=len(text.encode("utf-8")))
    return summarize_token_statistics(
        np.concatenate(all_s),
        np.concatenate(all_r),
        np.concatenate(all_h),
        utf8_bytes=len(text.encode("utf-8")),
    )


def make_dual_features(first: Mapping[str, float], second: Mapping[str, float]) -> dict[str, float]:
    """Combine two 30-column records into the registered 60-column vector."""
    first_native = single_lm_feature_names("smollm2")
    second_native = single_lm_feature_names("qwen3")
    result = {f"smollm2_{name}": float(first[name]) for name in FEATURE_NAMES_30[:-1]}
    result.update({f"qwen3_{name}": float(second[name]) for name in FEATURE_NAMES_30[:-1]})
    h1 = float(first["byte_normalized_nll"])
    h2 = float(second["byte_normalized_nll"])
    result["smollm2_byte_normalized_nll"] = h1
    result["qwen3_minus_smollm2_byte_normalized_nll"] = h2 - h1
    if tuple(result) != dual_lm_feature_names():
        result = {name: result[name] for name in dual_lm_feature_names()}
    if len(result) != 60 or len(first_native) != 30 or len(second_native) != 30:
        raise AssertionError("dual-LM feature width contract failed")
    return result


def training_fold_median_impute(
    train: Any,
    validation: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute NaNs using train-fold medians only; all-empty columns use 0.0."""
    x_train = np.asarray(train, dtype=np.float64)
    x_valid = np.asarray(validation, dtype=np.float64)
    if x_train.ndim != 2 or x_valid.ndim != 2 or x_train.shape[1] != x_valid.shape[1]:
        raise ValueError("train and validation matrices must be 2D with the same width")
    medians = np.zeros(x_train.shape[1], dtype=np.float64)
    for column in range(x_train.shape[1]):
        finite = x_train[np.isfinite(x_train[:, column]), column]
        medians[column] = float(np.median(finite)) if len(finite) else 0.0
    train_out = np.where(np.isfinite(x_train), x_train, medians[None, :])
    valid_out = np.where(np.isfinite(x_valid), x_valid, medians[None, :])
    return train_out, valid_out, medians

