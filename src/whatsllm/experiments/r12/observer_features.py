"""Frozen causal observer and exact low-dimensional R12 feature construction."""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from .contracts import (
    R12ContractError,
    sha256_bytes,
    verify_model_file_digests,
    verify_scientific_registry,
)

MAX_BODY_TOKENS = 384
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 0
HIDDEN_SIZE = 960
VOCAB_SIZE = 49152
MEAN_PROJECTION_DIM = 32
RESIDUAL_PROJECTION_DIM = 64
GATE_DIM = 8
MIN_VARIANCE = 1.0e-4
VARIANCE_NEGATIVE_TOLERANCE = 1.0e-8
PROJECTION_A_RAW_SHA256 = "42cb223d4563c07acc64a30fcb3b93c79c00001eec5f605e181032eaa4d0856f"
PROJECTION_B_RAW_SHA256 = "85936f117825593b7aa0abe91ecb769c153b9146198a773c3bfaec064047d679"
PROJECTION_A_SCALED_SHA256 = "f8691aa2012f7c1a9d85e268e654a6eceb9fe3f73b2c281b3a1a8e58ed234a09"
PROJECTION_B_SCALED_SHA256 = "68053f51bbeaae2cd685c53025dde041f78a6907511299d9002fc31d010b3d5d"


@dataclass(frozen=True)
class ProjectionBundle:
    a_raw: np.ndarray
    b_raw: np.ndarray
    a: np.ndarray
    b: np.ndarray
    a_raw_sha256: str
    b_raw_sha256: str
    a_scaled_sha256: str
    b_scaled_sha256: str


@dataclass(frozen=True)
class MomentBatch:
    mu: np.ndarray
    m: np.ndarray
    covariance: np.ndarray
    sigma2: np.ndarray
    ell_target: np.ndarray
    s: np.ndarray
    r: np.ndarray
    e: np.ndarray
    rank_count: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class PassageFeatures:
    arms: Mapping[str, np.ndarray]
    body_length: int
    valid_positions: int
    degenerate: bool
    body_token_ids: np.ndarray


def _hash_int8(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int8).tobytes(order="C")).hexdigest()


def _hash_float64_le(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def guard_variance(values: np.ndarray | float) -> np.ndarray:
    """Apply the signed negative-variance tolerance and zero clamp."""
    variance = np.asarray(values, dtype=np.float64)
    if not np.isfinite(variance).all() or np.any(variance < -VARIANCE_NEGATIVE_TOLERANCE):
        raise R12ContractError("observer log-probability variance is below -1e-8 or non-finite")
    return np.maximum(variance, 0.0)


def make_sign_projections(
    hidden_size: int = HIDDEN_SIZE,
    *,
    seed: int = 20261213,
    mean_dim: int = MEAN_PROJECTION_DIM,
    residual_dim: int = RESIDUAL_PROJECTION_DIM,
    verify_reference: bool = True,
) -> ProjectionBundle:
    """Generate the one-stream PCG64 sign projections and verify fixed hashes."""
    if min(hidden_size, mean_dim, residual_dim) <= 0:
        raise R12ContractError("projection dimensions must be positive")
    generator = np.random.Generator(np.random.PCG64(seed))
    a_raw = (2 * generator.integers(0, 2, size=(hidden_size, mean_dim), dtype=np.int64) - 1).astype(np.int8)
    b_raw = (2 * generator.integers(0, 2, size=(hidden_size, residual_dim), dtype=np.int64) - 1).astype(np.int8)
    a = a_raw.astype(np.float64) / math.sqrt(mean_dim)
    b = b_raw.astype(np.float64) / math.sqrt(hidden_size)
    hashes = (_hash_int8(a_raw), _hash_int8(b_raw), _hash_float64_le(a), _hash_float64_le(b))
    if verify_reference and (hidden_size, mean_dim, residual_dim, seed) == (
        HIDDEN_SIZE, MEAN_PROJECTION_DIM, RESIDUAL_PROJECTION_DIM, 20261213
    ):
        expected = (
            PROJECTION_A_RAW_SHA256,
            PROJECTION_B_RAW_SHA256,
            PROJECTION_A_SCALED_SHA256,
            PROJECTION_B_SCALED_SHA256,
        )
        if hashes != expected or (int(a_raw.sum()), int(b_raw.sum())) != (-136, 316):
            raise R12ContractError("fixed R12 sign projection reference mismatch")
    return ProjectionBundle(a_raw, b_raw, a, b, *hashes)


def logsumexp_fp64(values: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise R12ContractError("logsumexp input contains non-finite values")
    maximum = np.max(x, axis=axis, keepdims=True)
    result = maximum + np.log(np.sum(np.exp(x - maximum), axis=axis, keepdims=True, dtype=np.float64))
    if axis is None:
        return float(np.asarray(result).reshape(-1)[0])
    return np.squeeze(result, axis=axis)


def chunked_logsumexp(values: np.ndarray, *, chunk_size: int = 4096, axis: int = -1) -> np.ndarray | float:
    """Stable FP64 logsumexp using the same sequence of vocabulary chunks."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 0 or not np.isfinite(x).all() or chunk_size <= 0:
        raise R12ContractError("invalid chunked logsumexp input")
    normalized_axis = axis % x.ndim
    moved = np.moveaxis(x, normalized_axis, -1)
    leading = moved.shape[:-1]
    accumulator = np.full(leading, -np.inf, dtype=np.float64)
    for start in range(0, moved.shape[-1], chunk_size):
        chunk = moved[..., start : start + chunk_size]
        local_max = np.max(chunk, axis=-1)
        local = local_max + np.log(np.sum(np.exp(chunk - local_max[..., None]), axis=-1, dtype=np.float64))
        accumulator = np.logaddexp(accumulator, local)
    if accumulator.ndim == 0:
        return float(accumulator)
    return accumulator


def log_softmax_fp32(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim == 0 or not np.isfinite(x).all():
        raise R12ContractError("observer logits must be finite and have a vocabulary axis")
    maximum = np.max(x, axis=axis, keepdims=True)
    shifted = x - maximum
    denominator = np.sum(np.exp(shifted), axis=axis, keepdims=True, dtype=np.float32)
    return shifted - np.log(denominator).astype(np.float32)


def renormalize_log_probs(log_probs: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(log_probs, dtype=np.float64)
    normalizer = np.asarray(logsumexp_fp64(values, axis=axis), dtype=np.float64)
    return values - np.expand_dims(normalizer, axis=axis)


def build_causal_inputs(body_token_ids: list[int] | np.ndarray, *, bos_token_id: int = BOS_TOKEN_ID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return [BOS,y1..y(L-1)], target [y1..yL], and length mask."""
    body = np.asarray(body_token_ids, dtype=np.int64)
    if body.ndim != 1:
        raise R12ContractError("body token IDs must be a one-dimensional sequence")
    if body.size == 0:
        return np.asarray([bos_token_id], dtype=np.int64), body.copy(), np.asarray([0], dtype=np.int64)
    inputs = np.empty(body.size, dtype=np.int64)
    inputs[0] = int(bos_token_id)
    if body.size > 1:
        inputs[1:] = body[:-1]
    # The mask is based on sequence length.  Token ID 0 is valid content here.
    mask = np.ones(body.size, dtype=np.int64)
    return inputs, body.copy(), mask


def tokenized_body(tokenizer: Any, text: str, *, max_body_tokens: int = MAX_BODY_TOKENS) -> np.ndarray:
    if not isinstance(text, str) or not text.strip():
        raise R12ContractError("study passage must be a non-empty string")
    encoded = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_body_tokens,
    )
    body = np.asarray(encoded[:max_body_tokens], dtype=np.int64)
    if body.ndim != 1 or body.size == 0:
        raise R12ContractError("tokenizer returned an empty study passage")
    return body


def empty_inference_probabilities(classes: int = 18) -> np.ndarray:
    if classes != 18:
        raise R12ContractError("R12 empty-input accounting is defined for 18 classes")
    return np.full(classes, 1.0 / classes, dtype=np.float64)


def projected_vocabulary_vectors(
    output_weight: Any,
    projection_a: np.ndarray,
    *,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Center and normalize each output row, then project it through A."""
    try:
        import torch
    except ImportError as exc:
        raise R12ContractError("PyTorch is required to inspect the observer output matrix") from exc
    if not isinstance(output_weight, torch.Tensor) or output_weight.ndim != 2:
        raise R12ContractError("observer output weights must be a two-dimensional tensor")
    vocab_size, hidden_size = map(int, output_weight.shape)
    a = np.asarray(projection_a, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != hidden_size or chunk_size <= 0:
        raise R12ContractError("output weights and A projection dimensions do not match")
    row_sum = np.zeros(hidden_size, dtype=np.float64)
    for start in range(0, vocab_size, chunk_size):
        end = min(vocab_size, start + chunk_size)
        row_sum += output_weight[start:end].detach().to(dtype=torch.float64, device="cpu").numpy().sum(axis=0, dtype=np.float64)
    mean_row = row_sum / vocab_size
    projected = np.empty((vocab_size, a.shape[1]), dtype=np.float64)
    for start in range(0, vocab_size, chunk_size):
        end = min(vocab_size, start + chunk_size)
        rows = output_weight[start:end].detach().to(dtype=torch.float64, device="cpu").numpy()
        centered = rows - mean_row
        norms = np.linalg.norm(centered, axis=1)
        norms = np.maximum(norms, 1e-12)
        projected[start:end] = (centered / norms[:, None]) @ a
    if not np.isfinite(projected).all():
        raise R12ContractError("projected vocabulary contains non-finite values")
    return projected


LogitChunkFactory = Callable[[], Iterator[tuple[int, np.ndarray]]]


def _moments_from_chunk_factory(
    chunks: LogitChunkFactory,
    vocab_vectors: np.ndarray,
    target_ids: np.ndarray,
    *,
    vocab_size: int,
) -> MomentBatch:
    vectors = np.asarray(vocab_vectors, dtype=np.float64)
    targets = np.asarray(target_ids, dtype=np.int64)
    if vectors.ndim != 2 or vectors.shape[0] != vocab_size or targets.ndim != 1:
        raise R12ContractError("vocabulary vectors or target IDs have invalid shape")
    if np.any(targets < 0) or np.any(targets >= vocab_size):
        raise R12ContractError("target token ID falls outside the observer vocabulary")
    initial = iter(chunks())
    try:
        first = next(initial)
    except StopIteration as exc:
        raise R12ContractError("observer returned no vocabulary logits")
    length = np.asarray(first[1]).shape[0]
    maximum = np.full(length, -np.inf, dtype=np.float32)
    covered = np.zeros(vocab_size, dtype=bool)
    for start, values in itertools.chain((first,), initial):
        block = np.asarray(values, dtype=np.float32)
        if block.ndim != 2 or block.shape[0] != length or start < 0 or start + block.shape[1] > vocab_size:
            raise R12ContractError("malformed observer vocabulary chunk")
        if covered[start : start + block.shape[1]].any():
            raise R12ContractError("observer vocabulary chunks overlap")
        covered[start : start + block.shape[1]] = True
        if not np.isfinite(block).all():
            raise R12ContractError("observer logits contain non-finite values")
        maximum = np.maximum(maximum, np.max(block, axis=1))
    if not covered.all():
        raise R12ContractError("observer vocabulary chunks do not cover the full vocabulary")
    # Re-run the factory to accumulate the FP32 log-softmax normalizer.
    denominator = np.zeros(length, dtype=np.float32)
    for start, values in chunks():
        block = np.asarray(values, dtype=np.float32)
        denominator += np.sum(np.exp(block - maximum[:, None]), axis=1, dtype=np.float32)
    log_norm32 = maximum + np.log(denominator).astype(np.float32)

    # FP64 logsumexp renormalization of the FP32 log-softmax, matching §3.3.
    logp_lse = np.full(length, -np.inf, dtype=np.float64)
    for start, values in chunks():
        logp = np.asarray(values, dtype=np.float32) - log_norm32[:, None]
        local = np.asarray(logsumexp_fp64(logp.astype(np.float64), axis=1))
        logp_lse = np.logaddexp(logp_lse, local)

    mu = np.zeros((length, vectors.shape[1]), dtype=np.float64)
    mean_logp = np.zeros(length, dtype=np.float64)
    second_moment = np.zeros(length, dtype=np.float64)
    cross = np.zeros((length, vectors.shape[1]), dtype=np.float64)
    ell_target = np.empty(length, dtype=np.float64)
    rank_count = np.zeros(length, dtype=np.int64)
    target_found = np.zeros(length, dtype=bool)
    for start, values in chunks():
        end = start + np.asarray(values).shape[1]
        logp = np.asarray(values, dtype=np.float32) - log_norm32[:, None]
        ell = logp.astype(np.float64) - logp_lse[:, None]
        q = np.exp(ell)
        block_v = vectors[start:end]
        mu += q @ block_v
        mean_logp += np.sum(q * ell, axis=1, dtype=np.float64)
        second_moment += np.sum(q * ell * ell, axis=1, dtype=np.float64)
        cross += (q * ell) @ block_v
        for position, token in enumerate(targets):
            if start <= token < end:
                local_index = int(token - start)
                ell_target[position] = ell[position, local_index]
                target_found[position] = True
    if not target_found.all():
        raise R12ContractError("target token was absent from streamed vocabulary")
    # Rank is computed after ell_y is known; this final stream is bounded by one chunk.
    for start, values in chunks():
        logp = np.asarray(values, dtype=np.float32) - log_norm32[:, None]
        ell = logp.astype(np.float64) - logp_lse[:, None]
        for position in range(length):
            rank_count[position] += int(np.count_nonzero(ell[position] > ell_target[position]))
    covariance = cross - mu * mean_logp[:, None]
    sigma2 = second_moment - mean_logp * mean_logp
    if not np.isfinite(mu).all() or not np.isfinite(covariance).all() or not np.isfinite(sigma2).all():
        raise R12ContractError("full-vocabulary observer moments are non-finite")
    sigma2 = guard_variance(sigma2)
    s = ell_target - mean_logp
    r = np.empty_like(mu)
    e = np.zeros_like(mu)
    valid = sigma2 >= MIN_VARIANCE
    r[:] = 0.0
    for position, token in enumerate(targets):
        # V_y is indexed directly; no token identity enters as a model feature.
        r[position] = vectors[int(token)] - mu[position]
    e[valid] = r[valid] - covariance[valid] * (s[valid] / sigma2[valid])[:, None]
    return MomentBatch(mu, mean_logp, covariance, sigma2, ell_target, s, r, e, rank_count, valid)


def full_vocabulary_moments(
    logits: np.ndarray,
    vocab_vectors: np.ndarray,
    target_ids: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> MomentBatch:
    values = np.asarray(logits, dtype=np.float32)
    vectors = np.asarray(vocab_vectors, dtype=np.float64)
    if values.ndim != 2 or vectors.shape[0] != values.shape[1]:
        raise R12ContractError("full-vocabulary logits and vectors are misaligned")
    size = values.shape[1] if chunk_size is None else int(chunk_size)
    if size <= 0:
        raise R12ContractError("vocabulary chunk size must be positive")

    def factory() -> Iterator[tuple[int, np.ndarray]]:
        for start in range(0, values.shape[1], size):
            yield start, values[:, start : start + size]

    return _moments_from_chunk_factory(factory, vectors, target_ids, vocab_size=values.shape[1])


def moments_from_distribution(probabilities: np.ndarray, vocab_vectors: np.ndarray) -> MomentBatch:
    """FP64 algebra helper for registered synthetic distributions."""
    q = np.asarray(probabilities, dtype=np.float64)
    vectors = np.asarray(vocab_vectors, dtype=np.float64)
    if q.ndim != 1 or vectors.ndim != 2 or vectors.shape[0] != len(q):
        raise R12ContractError("synthetic distribution and vocabulary vectors are misaligned")
    if not np.isfinite(q).all() or (q <= 0.0).any() or not np.isfinite(vectors).all():
        raise R12ContractError("synthetic probabilities and vectors must be finite and positive")
    if not np.isclose(q.sum(dtype=np.float64), 1.0, rtol=0.0, atol=1e-14):
        raise R12ContractError("synthetic probabilities must sum to one")
    ell = np.log(q)
    mu = q @ vectors
    m = float(q @ ell)
    covariance = (q[:, None] * ell[:, None] * vectors).sum(axis=0, dtype=np.float64) - mu * m
    sigma2 = float(q @ (ell * ell) - m * m)
    sigma2 = float(guard_variance(sigma2))
    s = ell - m
    r = vectors - mu
    valid = np.full(len(q), sigma2 >= MIN_VARIANCE, dtype=bool)
    e = np.zeros_like(r)
    if sigma2 >= MIN_VARIANCE:
        e = r - s[:, None] * covariance[None, :] / sigma2
    return MomentBatch(
        mu=np.repeat(mu[None, :], len(q), axis=0),
        m=np.full(len(q), m, dtype=np.float64),
        covariance=np.repeat(covariance[None, :], len(q), axis=0),
        sigma2=np.full(len(q), sigma2, dtype=np.float64),
        ell_target=ell,
        s=s,
        r=r,
        e=e,
        rank_count=np.asarray([np.count_nonzero(ell > value) for value in ell], dtype=np.int64),
        valid=valid,
    )


def _interaction(matrix: np.ndarray, gates: np.ndarray) -> np.ndarray:
    return np.einsum("ni,nj->ij", matrix, gates, optimize=True)


def build_arm_features(
    hidden_states: np.ndarray,
    target_projected_vectors: np.ndarray,
    u: np.ndarray,
    moments: MomentBatch,
) -> dict[str, np.ndarray]:
    hidden = np.asarray(hidden_states, dtype=np.float64)
    vy = np.asarray(target_projected_vectors, dtype=np.float64)
    projected_u = np.asarray(u, dtype=np.float64)
    length = len(vy)
    if hidden.ndim != 2 or vy.shape != (length, 32) or projected_u.shape != (length, 64):
        raise R12ContractError("observer passage features have invalid dimensions")
    if moments.e.shape != (length, 32) or moments.valid.shape != (length,):
        raise R12ContractError("observer moments do not align to body positions")
    if length <= 0:
        raise R12ContractError("study passages cannot have zero body tokens")
    scalar_values = np.column_stack(
        (
            -moments.ell_target,
            -moments.m,
            np.log1p(moments.rank_count.astype(np.float64)),
            moments.s / np.maximum(np.sqrt(moments.sigma2), 0.01),
            np.abs(moments.s),
        )
    )
    common = np.concatenate(
        (
            vy.mean(axis=0, dtype=np.float64),
            projected_u.mean(axis=0, dtype=np.float64),
            scalar_values.mean(axis=0, dtype=np.float64),
            scalar_values.std(axis=0, ddof=0, dtype=np.float64),
            np.asarray([math.log1p(length)], dtype=np.float64),
        )
    )
    if common.shape != (107,):
        raise R12ContractError("R12 common feature must have 107 dimensions")
    valid_ids = np.flatnonzero(moments.valid)
    n_valid = int(valid_ids.size)
    gates = projected_u[:, :GATE_DIM]
    blocks: dict[str, np.ndarray] = {}
    blocks["R"] = _interaction(vy[valid_ids], gates[valid_ids]) / length
    blocks["P"] = _interaction(moments.e[valid_ids], gates[valid_ids]) / length
    blocks["C"] = _interaction(moments.r[valid_ids], gates[valid_ids]) / length
    if n_valid:
        shifted_gates = np.roll(gates[valid_ids], shift=-(n_valid // 2), axis=0)
        blocks["S"] = _interaction(moments.e[valid_ids], shifted_gates) / length
    else:
        blocks["S"] = np.zeros((32, GATE_DIM), dtype=np.float64)
    blocks["Z"] = np.zeros((32, GATE_DIM), dtype=np.float64)
    result = {arm: np.concatenate((common, block.reshape(-1, order="C"))) for arm, block in blocks.items()}
    if any(value.shape != (363,) or not np.isfinite(value).all() for value in result.values()):
        raise R12ContractError("R12 arm feature must be a finite 363-vector")
    return result


def features_from_logits(
    body_token_ids: np.ndarray,
    hidden_states: np.ndarray,
    logits: np.ndarray,
    vocab_vectors: np.ndarray,
    projections: ProjectionBundle,
) -> PassageFeatures:
    body = np.asarray(body_token_ids, dtype=np.int64)
    hidden = np.asarray(hidden_states, dtype=np.float64)
    logits_array = np.asarray(logits, dtype=np.float32)
    vectors = np.asarray(vocab_vectors, dtype=np.float64)
    if body.ndim != 1 or body.size == 0 or len(body) > MAX_BODY_TOKENS:
        raise R12ContractError("body IDs must contain 1 to 384 tokens")
    if hidden.shape != (len(body), projections.b.shape[0]):
        raise R12ContractError("hidden states do not match the frozen projection width")
    if logits_array.shape != (len(body), vectors.shape[0]):
        raise R12ContractError("observer logits are not aligned to the body targets")
    moments = full_vocabulary_moments(logits_array, vectors, body)
    normalized = hidden / np.maximum(np.sqrt(np.mean(hidden * hidden, axis=1, keepdims=True)), 1e-12)
    u = np.tanh(normalized @ projections.b)
    vy = vectors[body]
    arms = build_arm_features(hidden, vy, u, moments)
    return PassageFeatures(arms, len(body), int(moments.valid.sum()), not bool(moments.valid.any()), body.copy())


def extract_passage_features(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    projections: ProjectionBundle | None = None,
    max_body_tokens: int = MAX_BODY_TOKENS,
    vocab_chunk_size: int = 2048,
    device: str | None = None,
    vocab_vectors: np.ndarray | None = None,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> PassageFeatures:
    """Extract R/P/C/S/Z features with a length mask and streamed vocabulary."""
    try:
        import torch
        import torch.nn.functional as torch_functional
    except ImportError as exc:
        raise R12ContractError("PyTorch is required for observer feature extraction") from exc
    expected_bos = BOS_TOKEN_ID if bos_token_id is None else int(bos_token_id)
    expected_eos = EOS_TOKEN_ID if eos_token_id is None else int(eos_token_id)
    if getattr(tokenizer, "bos_token_id", expected_bos) != expected_bos:
        raise R12ContractError("observer tokenizer BOS ID differs from the declared observer contract")
    if getattr(tokenizer, "eos_token_id", expected_eos) != expected_eos:
        raise R12ContractError("observer tokenizer EOS ID differs from the declared observer contract")
    body = tokenized_body(tokenizer, text, max_body_tokens=max_body_tokens)
    ids_np, targets, length_mask = build_causal_inputs(body, bos_token_id=expected_bos)
    model.eval()
    output_head = model.get_output_embeddings()
    if output_head is None or not hasattr(output_head, "weight"):
        raise R12ContractError("observer has no identifiable language-model output matrix")
    weight = output_head.weight
    hidden_width = int(weight.shape[1])
    if projections is None:
        projections = make_sign_projections(hidden_width, verify_reference=(hidden_width == HIDDEN_SIZE))
    if projections.a.shape[0] != hidden_width or projections.b.shape[0] != hidden_width:
        raise R12ContractError("observer projection width does not match its output matrix")
    vectors = (
        projected_vocabulary_vectors(weight, projections.a, chunk_size=vocab_chunk_size)
        if vocab_vectors is None
        else np.asarray(vocab_vectors, dtype=np.float64)
    )
    if vectors.shape != (int(weight.shape[0]), MEAN_PROJECTION_DIM) or not np.isfinite(vectors).all():
        raise R12ContractError("cached projected vocabulary vectors are invalid")
    selected_device = torch.device(device) if device else weight.device
    ids = torch.as_tensor(ids_np, dtype=torch.long, device=selected_device).unsqueeze(0)
    # This mask depends only on sequence length.  A valid token whose ID is 0 remains visible.
    mask = torch.as_tensor(length_mask, dtype=torch.long, device=selected_device).unsqueeze(0)
    base_model = getattr(model, "model", None)
    if base_model is None:
        base_model = getattr(model, "base_model", None)
    if base_model is None:
        raise R12ContractError("observer causal base model is unavailable")
    with torch.inference_mode():
        output = base_model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
    if hidden.shape[1] != len(body):
        raise R12ContractError("causal output length differs from the body length")
    hidden_cpu = hidden[0].detach().to(dtype=torch.float64, device="cpu").numpy()
    vocab_size = int(weight.shape[0])

    def chunks() -> Iterator[tuple[int, np.ndarray]]:
        for start in range(0, vocab_size, vocab_chunk_size):
            end = min(vocab_size, start + vocab_chunk_size)
            with torch.inference_mode():
                block = torch_functional.linear(
                    hidden,
                    weight[start:end],
                    output_head.bias[start:end] if getattr(output_head, "bias", None) is not None else None,
                )
            yield start, block[0].float().detach().to(device="cpu").numpy()

    moments = _moments_from_chunk_factory(chunks, vectors, targets, vocab_size=vocab_size)
    normalized = hidden_cpu / np.maximum(np.sqrt(np.mean(hidden_cpu * hidden_cpu, axis=1, keepdims=True)), 1e-12)
    u = np.tanh(normalized @ projections.b)
    vy = vectors[targets]
    arms = build_arm_features(hidden_cpu, vy, u, moments)
    return PassageFeatures(arms, len(body), int(moments.valid.sum()), not bool(moments.valid.any()), body.copy())


def load_frozen_observer(
    model_dir: str | Path,
    *,
    project_root: str | Path = ".",
    model_name: str = "HuggingFaceTB/SmolLM2-360M",
) -> tuple[Any, Any, dict[str, str]]:
    """Load only the hash-pinned local SmolLM2-360M safetensors bundle."""
    registry = verify_scientific_registry(project_root)
    if model_name != "HuggingFaceTB/SmolLM2-360M":
        raise R12ContractError("primary observer model name is frozen")
    expected = registry["reader"]["safe_file_sha256"]
    observed = verify_model_file_digests(model_dir, expected)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            output_loading_info=False,
        )
    except Exception as exc:
        raise R12ContractError("cannot load the hash-pinned local observer") from exc
    if tokenizer.bos_token_id != BOS_TOKEN_ID or tokenizer.eos_token_id != EOS_TOKEN_ID:
        raise R12ContractError("cached observer tokenizer differs from the signed BOS/EOS contract")
    model.eval()
    return model, tokenizer, observed
