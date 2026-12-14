"""M7C-0 clipped relative-likelihood scoring on admitted R06 Dev-50 data.

This module reads only the frozen Dev-50 projection plus P1+P2 rows returned by
``require_r06_admitted``.  It writes only under the R06A run and artifact roots.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ...schema import CANONICAL_LABELS
from ...split import PROJECT_ROOT
from ..r06.admission import require_r06_admitted

try:  # The fallback is byte-for-byte compatible with the inspected M5b scorer.
    from ...baselines.m5b_ngram_lm import SourceConditionedNgramLM as _M5bBase
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent fallback
    if exc.name != "sklearn":
        raise

    class _M5bBase:  # noqa: D101 - mirrors the minimal inspected M5b contract
        _BOS = 256
        _EOS = 257

        def __init__(self, *, unit="utf8_byte", order=5, alpha=0.05, interp_weights=None):
            if unit not in {"utf8_byte", "char"} or order < 1 or alpha <= 0:
                raise ValueError("invalid M5b language-model parameters")
            self.unit, self.order, self.alpha = unit, int(order), float(alpha)
            weights = np.asarray(interp_weights if interp_weights is not None else np.ones(order), dtype=np.float64)
            if weights.shape != (order,) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
                raise ValueError("interp_weights must be finite, non-negative and match order")
            self.interp_weights = weights / weights.sum()
            self.vocabulary_ = None
            self.char_to_id_ = None
            self.class_counts_ = {}
            self.context_counts_ = {}

        def _fit_vocab(self, texts):
            if self.unit == "char":
                chars = sorted({char for text in texts for char in text})
                self.vocabulary_ = tuple(chars) + ("<UNK>", "<EOS>")
                self.char_to_id_ = {char: index for index, char in enumerate(chars)}
                self.unk_id_ = len(chars)
                self.eos_id_ = len(chars) + 1
                self.vocab_size_ = len(chars) + 2
            else:
                self.vocabulary_ = self.char_to_id_ = None
                self.eos_id_, self.vocab_size_ = self._EOS, 257

        def fit(self, texts, labels):
            if len(texts) != len(labels) or not texts:
                raise ValueError("fit requires equal non-empty text and label sequences")
            self._fit_vocab(texts)
            self.class_counts_ = {label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS}
            self.context_counts_ = {label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS}
            for text, label in zip(texts, labels):
                tokens = self._units(text) + [self.eos_id_]
                for position, target in enumerate(tokens):
                    for order_index in range(self.order):
                        context = self._context(tokens, position, order_index)
                        self.class_counts_[str(label)][order_index][context + (target,)] += 1.0
                        self.context_counts_[str(label)][order_index][context] += 1.0
            self.classes_ = tuple(CANONICAL_LABELS)
            self.is_fitted_ = True
            return self

        def _units(self, text):
            if self.unit == "utf8_byte":
                return list(text.encode("utf-8"))
            return [self.char_to_id_.get(char, self.unk_id_) for char in text]

        @staticmethod
        def _context(tokens, position, width):
            if width == 0:
                return ()
            prior = list(tokens[max(0, position - width):position])
            return (_M5bBase._BOS,) * (width - len(prior)) + tuple(prior)

        def _score_text(self, text):
            tokens = self._units(text) + [self.eos_id_]
            score = np.zeros(len(CANONICAL_LABELS), dtype=np.float64)
            for position, target in enumerate(tokens):
                mixed = np.zeros(len(CANONICAL_LABELS), dtype=np.float64)
                for order_index in range(self.order):
                    context = self._context(tokens, position, order_index)
                    ngram = context + (target,)
                    probabilities = np.empty(len(CANONICAL_LABELS), dtype=np.float64)
                    for class_index, label in enumerate(CANONICAL_LABELS):
                        denominator = self.context_counts_[label][order_index].get(context, 0) + self.alpha * self.vocab_size_
                        numerator = self.class_counts_[label][order_index].get(ngram, 0) + self.alpha
                        probabilities[class_index] = numerator / denominator
                    mixed += self.interp_weights[order_index] * probabilities
                score += np.log(np.maximum(mixed, np.finfo(float).tiny))
            return score / max(1, len(tokens) - 1)

        def raw_log_likelihoods(self, texts):
            if not getattr(self, "is_fitted_", False):
                raise RuntimeError("LM must be fitted before scoring")
            return np.asarray([self._score_text(text) for text in texts], dtype=np.float64).reshape(len(texts), 18)


BYTE_CONFIG = {"unit": "utf8_byte", "order": 5, "alpha": 0.05, "interp_weights": [0.05, 0.10, 0.15, 0.25, 0.45]}
CHAR_CONFIG = {"unit": "char", "order": 4, "alpha": 0.10, "interp_weights": [0.10, 0.20, 0.30, 0.40]}
UNIT_CONFIGS = {"byte": BYTE_CONFIG, "char": CHAR_CONFIG}
ARM_TEMPERATURES = {
    "C1": (1.0, 2.0, 4.0, 8.0),
    "C1n": (0.25, 0.5, 1.0, 2.0),
}
SCORING_ARMS = ("C0", "C1", "C1n", "C2")
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
LOG_FLOOR = float(np.log(np.finfo(np.float64).tiny))
_BOS_TOKEN = 256
PROJECTION_PATH = PROJECT_ROOT / "data/curated/NTL-R06/r06_dev50_projection.parquet"
ADMISSION_MANIFEST_PATH = PROJECT_ROOT / "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
RUNS_ROOT = PROJECT_ROOT / "runs/NTL-R06A"
ARTIFACTS_ROOT = PROJECT_ROOT / "research/NTL-R06A/artifacts"
SIBLING_TRIPLES = {
    "claude_opus": ("claude-opus-4-6", "claude-opus-4-8", "claude-opus-5"),
    "gemini_flash": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "gpt56": ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_r06a_inputs() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Read the Dev-50-only Parquet and admitted P1+P2 table; never open holdouts."""
    table = pq.read_table(PROJECTION_PATH)
    metadata = table.schema.metadata or {}
    split_sha = metadata.get(b"r06_split_sha256", b"").decode("ascii")
    if len(split_sha) != 64:
        raise ValueError("Dev-50 projection lacks a valid r06_split_sha256 schema value")
    dev = table.to_pandas()
    required_dev = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if not required_dev.issubset(dev.columns):
        raise ValueError("Dev-50 projection schema does not match the frozen contract")
    if len(dev) != 900 or dev.prompt_id.nunique() != 50 or set(dev.model) != set(CANONICAL_LABELS):
        raise ValueError("projection must contain exactly 900 Dev-50 rows and all 18 labels")
    if set(dev.r06_dev_fold.astype(int)) != set(range(5)):
        raise ValueError("projection has unexpected R06 fold values")
    prompt_counts = dev.groupby("r06_dev_fold").prompt_id.nunique().to_dict()
    if prompt_counts != {fold: 10 for fold in range(5)}:
        raise ValueError("each R06 outer fold must contain exactly 10 prompt groups")
    if dev.id.astype(str).duplicated().any() or dev.prompt_id.isna().any() or dev.text.isna().any():
        raise ValueError("Dev-50 projection contains duplicate IDs or null required values")
    dev = dev[["id", "prompt_id", "text", "model", "r06_dev_fold"]].copy()
    dev["id"] = dev.id.astype(str)
    dev["prompt_id"] = dev.prompt_id.astype(str)
    dev["text"] = dev.text.astype(str)
    dev["model"] = dev.model.astype(str)
    dev["r06_dev_fold"] = dev.r06_dev_fold.astype(int)

    admitted = require_r06_admitted(ADMISSION_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY")
    external = admitted.to_pandas()
    required_ext = {"id", "model", "text", "rejection_reason", "r03_linked_component_match"}
    if not required_ext.issubset(external.columns):
        raise ValueError("admitted P1+P2 table lacks required training columns")
    linked = external.r03_linked_component_match.fillna(False).astype(bool)
    if linked.any():
        external = external.loc[~linked].copy()
    external["id"] = external.id.astype(str)
    external["text"] = external.text.astype(str)
    external["model"] = external.model.astype(str)
    external["source"] = np.where(external.rejection_reason.astype(str).eq("NONE"), "P1", "P2")
    external = external[["id", "text", "model", "source"]].reset_index(drop=True)
    if external.id.duplicated().any() or external.id.isin(set(dev.id)).any():
        raise ValueError("admitted external IDs overlap each other or Dev-50 IDs")
    if set(external.model).difference(CANONICAL_LABELS):
        raise ValueError("admitted P1+P2 data contain labels outside the canonical set")
    if set(external.source) != {"P1", "P2"}:
        raise ValueError("admitted P1+P2 source strata are incomplete")
    return dev.reset_index(drop=True), external, split_sha


class WeightedSourceConditionedNgramLM(_M5bBase):
    """M5b-compatible weighted counts with access to the exact positionwise L tensor."""

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        sample_weights: Sequence[float] | None = None,
    ) -> "WeightedSourceConditionedNgramLM":
        if len(texts) != len(labels) or not texts:
            raise ValueError("fit requires equal, non-empty text and label sequences")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("LM texts must be strings")
        unknown = set(map(str, labels)).difference(CANONICAL_LABELS)
        if unknown:
            raise ValueError(f"LM fit contains unknown labels: {sorted(unknown)}")
        weights = np.ones(len(texts), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        if weights.shape != (len(texts),) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("sample_weights must be a finite non-negative vector with positive total mass")
        self._fit_vocab(texts)
        self.class_counts_ = {label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS}
        self.context_counts_ = {label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS}
        grouped: dict[tuple[str, float], list[np.ndarray]] = {}
        for text, label, weight in zip(texts, labels, weights):
            key = (str(label), float(weight))
            grouped.setdefault(key, []).append(np.asarray(self._units(text) + [self.eos_id_], dtype=np.int64))
        for (label, weight), sequences in grouped.items():
            for order_index in range(self.order):
                ngram_width = order_index + 1
                windows = []
                for tokens in sequences:
                    padded = np.concatenate((np.full(order_index, _BOS_TOKEN, dtype=np.int64), tokens))
                    windows.append(np.lib.stride_tricks.sliding_window_view(padded, ngram_width))
                all_windows = np.concatenate(windows, axis=0)
                unique_ngrams, ngram_counts = np.unique(all_windows, axis=0, return_counts=True)
                self.class_counts_[label][order_index].update({
                    tuple(map(int, ngram)): float(count) * weight
                    for ngram, count in zip(unique_ngrams, ngram_counts)
                })
                if order_index == 0:
                    self.context_counts_[label][order_index][()] += float(len(all_windows)) * weight
                else:
                    unique_contexts, context_counts = np.unique(all_windows[:, :-1], axis=0, return_counts=True)
                    self.context_counts_[label][order_index].update({
                        tuple(map(int, context)): float(count) * weight
                        for context, count in zip(unique_contexts, context_counts)
                    })
        self.classes_ = tuple(CANONICAL_LABELS)
        self.is_fitted_ = True
        self._numeric_indexes_ = None
        return self

    def _numeric_indexes(self) -> tuple[Any, Any, int, np.ndarray]:
        """Build sorted integer-key tables for vectorized CPU scoring."""
        if getattr(self, "_numeric_indexes_", None) is not None:
            return self._numeric_indexes_
        base = max(258, int(self.vocab_size_) + 1)
        if base ** self.order >= np.iinfo(np.int64).max:
            raise OverflowError("character vocabulary is too large for exact int64 n-gram keys")
        ngram_indexes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        context_indexes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        powers_by_order = [np.asarray([base ** power for power in range(order_index, -1, -1)], dtype=np.int64) for order_index in range(self.order)]
        context_powers_by_order = [powers[:-1] for powers in powers_by_order]
        for label in CANONICAL_LABELS:
            ngram_indexes[label] = []
            context_indexes[label] = []
            for order_index in range(self.order):
                width = order_index + 1
                ngram_table = self.class_counts_[label][order_index]
                ngram_matrix = np.asarray(list(ngram_table.keys()), dtype=np.int64).reshape((-1, width))
                ngram_keys = ngram_matrix @ powers_by_order[order_index]
                ngram_values = np.fromiter(ngram_table.values(), dtype=np.float64, count=len(ngram_table))
                ngram_order = np.argsort(ngram_keys, kind="mergesort")
                ngram_indexes[label].append((ngram_keys[ngram_order], ngram_values[ngram_order]))

                context_table = self.context_counts_[label][order_index]
                context_width = width - 1
                if context_width:
                    context_matrix = np.asarray(list(context_table.keys()), dtype=np.int64).reshape((-1, context_width))
                    context_keys = context_matrix @ context_powers_by_order[order_index]
                else:
                    context_keys = np.zeros(len(context_table), dtype=np.int64)
                context_values = np.fromiter(context_table.values(), dtype=np.float64, count=len(context_table))
                context_order = np.argsort(context_keys, kind="mergesort")
                context_indexes[label].append((context_keys[context_order], context_values[context_order]))
        self._numeric_indexes_ = (ngram_indexes, context_indexes, base, np.asarray([base ** power for power in range(self.order - 1, -1, -1)], dtype=np.int64))
        return self._numeric_indexes_

    @staticmethod
    def _lookup_numeric(index: tuple[np.ndarray, np.ndarray], query: np.ndarray) -> np.ndarray:
        keys, values = index
        if len(keys) == 0:
            return np.zeros(len(query), dtype=np.float64)
        positions = np.searchsorted(keys, query, side="left")
        valid = positions < len(keys)
        result = np.zeros(len(query), dtype=np.float64)
        selected = np.flatnonzero(valid)
        if len(selected):
            found = positions[selected]
            matched = keys[found] == query[selected]
            result[selected[matched]] = values[found[matched]]
        return result

    def positionwise_log_likelihoods(self, text: str) -> np.ndarray:
        """Return ``(n_observed_units + 1, 18)`` finite log likelihoods including EOS."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("LM must be fitted before scoring")
        if not isinstance(text, str):
            raise TypeError("LM text must be a string")
        tokens = np.asarray(self._units(text) + [self.eos_id_], dtype=np.int64)
        ngram_indexes, context_indexes, _base, _powers = self._numeric_indexes()
        n_positions = len(tokens)
        mixed_by_position = np.zeros((n_positions, len(CANONICAL_LABELS)), dtype=np.float64)
        for order_index in range(self.order):
            width = order_index + 1
            padded = np.concatenate((np.full(order_index, _BOS_TOKEN, dtype=np.int64), tokens))
            windows = np.lib.stride_tricks.sliding_window_view(padded, width)
            powers = np.asarray([_base ** power for power in range(order_index, -1, -1)], dtype=np.int64)
            ngram_queries = windows @ powers
            if order_index:
                context_queries = windows[:, :-1] @ powers[:-1]
            else:
                context_queries = np.zeros(n_positions, dtype=np.int64)
            for class_index, label in enumerate(CANONICAL_LABELS):
                numerator = self._lookup_numeric(ngram_indexes[label][order_index], ngram_queries) + self.alpha
                denominator = self._lookup_numeric(context_indexes[label][order_index], context_queries) + self.alpha * self.vocab_size_
                mixed_by_position[:, class_index] += self.interp_weights[order_index] * numerator / denominator
        result = np.log(np.maximum(mixed_by_position, np.finfo(np.float64).tiny))
        if not np.isfinite(result).all():
            raise FloatingPointError("positionwise log-likelihood tensor is not finite")
        return np.maximum(result, LOG_FLOOR)

    def state_dict(self) -> dict[str, Any]:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("LM must be fitted before serialization")
        def encode(table: Counter) -> list[list[Any]]:
            return [[list(key), float(value)] for key, value in sorted(table.items())]
        return {
            "format": "r06a_weighted_m5b_counts_v1",
            "unit": self.unit,
            "order": self.order,
            "alpha": self.alpha,
            "interp_weights": self.interp_weights.tolist(),
            "vocabulary": list(self.vocabulary_) if self.vocabulary_ is not None else None,
            "class_counts": {label: [encode(table) for table in self.class_counts_[label]] for label in CANONICAL_LABELS},
            "context_counts": {label: [encode(table) for table in self.context_counts_[label]] for label in CANONICAL_LABELS},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "WeightedSourceConditionedNgramLM":
        if state.get("format") != "r06a_weighted_m5b_counts_v1":
            raise ValueError("unknown weighted M5b state format")
        model = cls(unit=state["unit"], order=int(state["order"]), alpha=float(state["alpha"]), interp_weights=state["interp_weights"])
        vocabulary = state.get("vocabulary")
        if model.unit == "char":
            if not isinstance(vocabulary, list) or len(vocabulary) < 2 or vocabulary[-2:] != ["<UNK>", "<EOS>"]:
                raise ValueError("serialized character vocabulary is malformed")
            chars = vocabulary[:-2]
            model.vocabulary_ = tuple(vocabulary)
            model.char_to_id_ = {char: index for index, char in enumerate(chars)}
            model.unk_id_ = len(chars)
            model.eos_id_ = len(chars) + 1
            model.vocab_size_ = len(chars) + 2
        else:
            model.vocabulary_ = model.char_to_id_ = None
            model.eos_id_, model.vocab_size_ = 257, 257
        def decode(mapping: dict[str, Any]) -> dict[str, list[Counter]]:
            result = {}
            for label in CANONICAL_LABELS:
                order_tables = mapping[label]
                if len(order_tables) != model.order:
                    raise ValueError("serialized n-gram order count mismatch")
                result[label] = [Counter({tuple(record[0]): float(record[1]) for record in table}) for table in order_tables]
            return result
        model.class_counts_ = decode(state["class_counts"])
        model.context_counts_ = decode(state["context_counts"])
        model.classes_ = tuple(CANONICAL_LABELS)
        model.is_fitted_ = True
        model._numeric_indexes_ = None
        return model


def scoring_arms(positionwise: Any, n_observed: int) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Compute the four registered score arms from one shared finite L tensor."""
    likelihood = np.asarray(positionwise, dtype=np.float64)
    if likelihood.ndim != 2 or likelihood.shape[1] != 18 or likelihood.shape[0] != max(1, int(n_observed)) + (1 if n_observed > 0 else 0):
        # Empty strings still have one EOS position; non-empty strings have n + EOS.
        if likelihood.ndim != 2 or likelihood.shape[1] != 18 or likelihood.shape[0] != int(n_observed) + 1:
            raise ValueError("positionwise likelihoods must have shape (n_observed + 1, 18)")
    if not np.isfinite(likelihood).all():
        raise ValueError("positionwise likelihoods must be finite")
    scores: dict[str, np.ndarray] = {"C0": likelihood.sum(axis=0, dtype=np.float64) / max(1, int(n_observed))}
    saturation: dict[str, dict[str, Any]] = {"C1": {}, "C1n": {}}
    # Axis 1 is candidate class k, axis 2 is rival class j.
    rival_gaps = np.maximum(likelihood[:, None, :] - likelihood[:, :, None], 0.0).sum(axis=2, dtype=np.float64)
    for arm, temperatures in ARM_TEMPERATURES.items():
        denominator_scale = 1.0 if arm == "C1" else 17.0
        arm_score = np.zeros(18, dtype=np.float64)
        for temperature in temperatures:
            relative = np.exp(-rival_gaps / (denominator_scale * temperature))
            arm_score += relative.mean(axis=0) / len(temperatures)
            saturated = int(np.count_nonzero(relative < 0.01))
            pairs = int(relative.size)
            saturation[arm][str(temperature)] = {
                "saturated_pairs": saturated,
                "total_position_class_pairs": pairs,
                "fraction_below_0_01": saturated / pairs if pairs else 0.0,
            }
        scores[arm] = arm_score
    signed = np.clip(likelihood[:, :, None] - likelihood[:, None, :], -2.0, 2.0)
    scores["C2"] = signed.sum(axis=2, dtype=np.float64).mean(axis=0) / 17.0
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise FloatingPointError("one or more scoring arms produced non-finite scores")
    return scores, saturation


def _exact_zero_sum_bias(values: Any) -> np.ndarray:
    """Copy A1-TB's float64 correction so literal Python and NumPy sums are zero."""
    bias = np.asarray(values, dtype=np.float64).copy()
    if bias.shape != (18,) or not np.isfinite(bias).all():
        raise ValueError("bias must be a finite canonical 18-vector")
    peak = float(np.max(np.abs(bias)))
    if peak > 5.0:
        bias *= 5.0 / peak
    if float(np.sum(bias)) == 0.0 and sum(float(x) for x in bias.tolist()) == 0.0:
        candidate = bias
    else:
        candidates = sorted((i for i in range(17) if abs(float(bias[i])) < 4.9), key=lambda i: abs(float(bias[i])))
        if len(candidates) < 2:
            bias *= min(1.0, 4.89 / max(float(np.max(np.abs(bias))), 1e-300))
            candidates = sorted(range(17), key=lambda i: abs(float(bias[i])))
        candidate = None
        original = bias.copy()
        for count, steps in ((8, 32), (12, 64), (17, 128)):
            chosen = candidates[:count]
            offsets = {}
            for index in chosen:
                values_i = [float(bias[index])]
                lo = hi = float(bias[index])
                for _ in range(steps):
                    lo = float(np.nextafter(lo, -np.inf))
                    hi = float(np.nextafter(hi, np.inf))
                    values_i.extend((lo, hi))
                offsets[index] = values_i
            for i, j in itertools.combinations(chosen, 2):
                for value_i in offsets[i]:
                    bias[i] = value_i
                    for value_j in offsets[j]:
                        bias[j] = value_j
                        bias[-1] = -sum(float(x) for x in bias[:-1].tolist())
                        if abs(float(bias[-1])) > 5.0:
                            continue
                        if sum(float(x) for x in bias.tolist()) == 0.0 and float(np.sum(bias, dtype=np.float64)) == 0.0:
                            candidate = bias.copy()
                            break
                    if candidate is not None:
                        break
                if candidate is not None:
                    break
            if candidate is not None:
                break
            bias = original.copy()
        if candidate is None:
            raise AssertionError("could not enforce literal exact zero-sum bias")
    if float(np.max(np.abs(candidate))) > 5.0 or float(np.sum(candidate, dtype=np.float64)) != 0.0 or sum(float(x) for x in candidate.tolist()) != 0.0:
        raise AssertionError("literal zero-sum bias constraint failed")
    roundtrip = json.loads(json.dumps(candidate.tolist(), allow_nan=False))
    if sum(roundtrip) != 0.0 or float(np.sum(np.asarray(roundtrip, dtype=np.float64))) != 0.0:
        raise AssertionError("bias failed JSON round-trip zero-sum check")
    return np.asarray(roundtrip, dtype=np.float64)


def fit_a1_tb(scores: Any, labels: Sequence[str], *, l2_reg: float = 0.05) -> dict[str, Any]:
    """Fit the pre-registered class-balanced ``softmax(S/tau+b)`` calibrator."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 18 or not len(x) or not np.isfinite(x).all() or len(labels) != len(x):
        raise ValueError("calibration scores must be a finite non-empty n x 18 matrix")
    y = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=int)
    counts = np.bincount(y, minlength=18)
    if np.any(counts == 0):
        raise ValueError("all canonical classes must occur in calibration labels")
    sample_weights = len(y) / (18.0 * counts[y])
    sample_weights /= sample_weights.mean()
    basis = np.zeros((18, 17), dtype=np.float64)
    for j in range(17):
        basis[:j + 1, j] = 1.0 / np.sqrt((j + 1) * (j + 2))
        basis[j + 1, j] = -(j + 1) / np.sqrt((j + 1) * (j + 2))

    def unpack(vector: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.exp(vector[0])), basis @ vector[1:]

    def objective(vector: np.ndarray) -> float:
        temperature, bias = unpack(vector)
        z = x / temperature + bias
        nll = np.sum(sample_weights * (logsumexp(z, axis=1) - z[np.arange(len(y)), y])) / sample_weights.sum()
        return float(nll + 0.5 * l2_reg * float(bias @ bias))

    def constraints(vector: np.ndarray) -> np.ndarray:
        bias = basis @ vector[1:]
        return np.r_[5.0 - bias, 5.0 + bias]

    result = minimize(
        objective,
        np.zeros(18, dtype=np.float64),
        method="SLSQP",
        bounds=[(math.log(0.005), math.log(50.0))] + [(None, None)] * 17,
        constraints=[{"type": "ineq", "fun": constraints}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"A1-TB temperature/bias fit failed: {result.message}")
    temperature, bias = unpack(result.x)
    bias = _exact_zero_sum_bias(bias - bias.mean())
    return {
        "format": "r06a_a1_tb_v1",
        "temperature": float(temperature),
        "bias": {label: float(bias[index]) for index, label in enumerate(CANONICAL_LABELS)},
        "fit_objective": float(result.fun),
        "l2_reg": float(l2_reg),
        "penalty_coefficient": float(0.5 * l2_reg),
        "label_order": list(CANONICAL_LABELS),
    }


def _check_calibrator_state(state: dict[str, Any]) -> np.ndarray:
    if state.get("format") != "r06a_a1_tb_v1" or state.get("label_order") != list(CANONICAL_LABELS):
        raise ValueError("calibrator manifest label order or format mismatch")
    bias_map = state.get("bias")
    if not isinstance(bias_map, dict) or set(bias_map) != set(CANONICAL_LABELS):
        raise ValueError("calibrator bias must follow canonical label order")
    bias = np.asarray([float(bias_map[label]) for label in CANONICAL_LABELS], dtype=np.float64)
    if sum(bias.tolist()) != 0.0 or float(np.sum(bias)) != 0.0 or np.max(np.abs(bias)) > 5.0:
        raise ValueError("calibrator bias violates exact zero-sum bounds")
    json_bias = json.loads(json.dumps(bias.tolist(), allow_nan=False))
    if sum(json_bias) != 0.0 or float(np.sum(np.asarray(json_bias, dtype=np.float64))) != 0.0:
        raise ValueError("calibrator bias lost exact zero sum after JSON reload")
    temperature = float(state["temperature"])
    if not np.isfinite(temperature) or not 0.005 <= temperature <= 50.0:
        raise ValueError("calibrator temperature lies outside registered bounds")
    return bias


def calibrate(scores: Any, state: dict[str, Any]) -> np.ndarray:
    bias = _check_calibrator_state(state)
    return softmax(np.asarray(scores, dtype=np.float64) / float(state["temperature"]) + bias, axis=1)


def _class_balanced_metrics(labels: Sequence[str], predicted: Sequence[str]) -> tuple[float, float]:
    matrix = np.zeros((18, 18), dtype=np.int64)
    for truth, prediction in zip(labels, predicted):
        matrix[CANONICAL_LABELS.index(str(truth)), CANONICAL_LABELS.index(str(prediction))] += 1
    supports = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), supports, out=np.zeros(18, dtype=float), where=supports > 0)
    precision_denom = matrix.sum(axis=0)
    precision = np.divide(np.diag(matrix), precision_denom, out=np.zeros(18, dtype=float), where=precision_denom > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(18, dtype=float), where=(precision + recall) > 0)
    return float(recall.mean()), float(f1.mean())


def _probability_metrics(labels: Sequence[str], probabilities: Any) -> dict[str, float]:
    p = np.asarray(probabilities, dtype=np.float64).copy()
    y = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=int)
    if p.shape != (len(y), 18) or not np.isfinite(p).all():
        raise ValueError("probabilities must be a finite n x 18 matrix")
    eps = np.finfo(np.float64).eps
    p = np.clip(p, eps, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    one_hot = np.eye(18, dtype=np.float64)[y]
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum((bins == bucket).mean() * abs(correct[bins == bucket].mean() - confidence[bins == bucket].mean()) for bucket in range(15) if np.any(bins == bucket))
    return {
        "multi_class_log_loss": float(-np.mean(np.log(p[np.arange(len(y)), y]))),
        "brier_score": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
        "ece_15": float(ece),
    }


def evaluate_arm(dev: pd.DataFrame, scores: Any, probabilities: Any, saturation: dict[str, dict[str, Any]]) -> dict[str, Any]:
    score_matrix = np.asarray(scores, dtype=np.float64)
    probability_matrix = np.asarray(probabilities, dtype=np.float64)
    labels = dev.model.astype(str).tolist()
    predicted = np.asarray(CANONICAL_LABELS, dtype=object)[probability_matrix.argmax(axis=1)].tolist()
    ba, macro_f1 = _class_balanced_metrics(labels, predicted)
    result: dict[str, Any] = {
        "n_rows": int(len(dev)),
        "n_prompts": int(dev.prompt_id.nunique()),
        "balanced_accuracy_18": ba,
        "macro_f1_18": macro_f1,
        **_probability_metrics(labels, probability_matrix),
    }
    fold_ba = {}
    for fold in range(5):
        mask = dev.r06_dev_fold.to_numpy(dtype=int) == fold
        fold_ba[str(fold)] = _class_balanced_metrics(np.asarray(labels)[mask].tolist(), np.asarray(predicted)[mask].tolist())[0]
    values = np.asarray(list(fold_ba.values()), dtype=np.float64)
    result["fold_balanced_accuracy"] = fold_ba
    result["fold_balanced_accuracy_mean"] = float(values.mean())
    result["fold_balanced_accuracy_std"] = float(values.std(ddof=0))
    sibling_accuracies: dict[str, float] = {}
    sibling_margins: dict[str, float] = {}
    label_array = np.asarray(labels, dtype=object)
    for name, triple in SIBLING_TRIPLES.items():
        idx = np.asarray([CANONICAL_LABELS.index(label) for label in triple], dtype=int)
        mask = np.isin(label_array, triple)
        restricted = np.asarray(triple, dtype=object)[score_matrix[mask][:, idx].argmax(axis=1)]
        sibling_accuracies[name] = float(np.mean(restricted == label_array[mask]))
        margins = []
        for row_index in np.flatnonzero(mask):
            truth_index = CANONICAL_LABELS.index(str(label_array[row_index]))
            rival_indices = [index for index in idx if index != truth_index]
            margins.append(float(score_matrix[row_index, truth_index] - np.max(score_matrix[row_index, rival_indices])))
        sibling_margins[name] = float(np.mean(margins))
    result["within_triple_sibling_accuracy"] = sibling_accuracies
    result["within_triple_sibling_accuracy_mean"] = float(np.mean(list(sibling_accuracies.values())))
    result["true_minus_best_sibling_score_margin"] = sibling_margins
    result["true_minus_best_sibling_score_margin_mean"] = float(np.mean(list(sibling_margins.values())))
    word_lengths = dev.text.map(lambda text: len(str(text).split())).to_numpy()
    length_ba: dict[str, float | None] = {}
    for name, mask in {
        "<=70": word_lengths <= 70,
        "71-130": (word_lengths > 70) & (word_lengths <= 130),
        ">130": word_lengths > 130,
    }.items():
        length_ba[name] = _class_balanced_metrics(np.asarray(labels)[mask].tolist(), np.asarray(predicted)[mask].tolist())[0] if mask.any() else None
    result["length_bucket_balanced_accuracy"] = length_ba
    result["saturation_rates"] = saturation
    return result


def _balanced_accuracy_from_indices(y: np.ndarray, pred: np.ndarray) -> float:
    supports = np.bincount(y, minlength=18)
    correct = np.bincount(y[pred == y], minlength=18)
    return float(np.mean(np.divide(correct, supports, out=np.zeros(18, dtype=float), where=supports > 0)))


def paired_prompt_bootstrap(dev: pd.DataFrame, baseline: Any, comparison: Any, *, n_resamples: int = 2000, seed: int = 20261207) -> dict[str, Any]:
    """Paired prompt-cluster bootstrap for ``BA(comparison) - BA(baseline)``."""
    prompts = list(dict.fromkeys(dev.prompt_id.astype(str).tolist()))
    row_indices = {prompt: np.flatnonzero(dev.prompt_id.astype(str).to_numpy() == prompt) for prompt in prompts}
    truth = np.asarray([CANONICAL_LABELS.index(str(value)) for value in dev.model], dtype=int)
    pred_a = np.asarray(baseline, dtype=np.float64).argmax(axis=1)
    pred_b = np.asarray(comparison, dtype=np.float64).argmax(axis=1)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for replicate in range(n_resamples):
        draw = rng.integers(0, len(prompts), size=len(prompts))
        indices = np.concatenate([row_indices[prompts[int(index)]] for index in draw])
        deltas[replicate] = _balanced_accuracy_from_indices(truth[indices], pred_b[indices]) - _balanced_accuracy_from_indices(truth[indices], pred_a[indices])
    return {
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "estimate_delta_ba": float(_class_balanced_metrics(dev.model.tolist(), np.asarray(CANONICAL_LABELS, dtype=object)[pred_b].tolist())[0] - _class_balanced_metrics(dev.model.tolist(), np.asarray(CANONICAL_LABELS, dtype=object)[pred_a].tolist())[0]),
        "bootstrap_mean_delta_ba": float(deltas.mean()),
        "ci_95_percentile": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "bootstrap_sd": float(deltas.std(ddof=1)),
    }


def _balanced_sample_weights(official_labels: Sequence[str], external: pd.DataFrame) -> np.ndarray:
    """Give each class exactly 2.0 official and 1.0 external mass."""
    official = np.asarray(official_labels, dtype=object)
    external_labels = external.model.astype(str).to_numpy(dtype=object)
    external_multiplier = external.get("weight_multiplier", pd.Series(np.ones(len(external)))).to_numpy(dtype=np.float64)
    weights = np.empty(len(official) + len(external), dtype=np.float64)
    for label in CANONICAL_LABELS:
        official_rows = np.flatnonzero(official == label)
        ext_rows = np.flatnonzero(external_labels == label)
        if len(official_rows) == 0 or len(ext_rows) == 0:
            raise ValueError(f"weighted source mix requires official and external rows for class {label}")
        weights[official_rows] = 2.0 / len(official_rows)
        raw = external_multiplier[ext_rows]
        if raw.sum() <= 0:
            raise ValueError(f"all external mass for class {label} has zero weight")
        weights[len(official) + ext_rows] = raw / raw.sum()
    return weights


def _inner_fold_by_prompt(prompts: Sequence[str], *, seed: int) -> dict[str, int]:
    unique = sorted(set(map(str, prompts)))
    ordered = sorted(unique, key=lambda prompt: (hashlib.sha256(f"{seed}::{prompt}".encode("utf-8")).hexdigest(), prompt))
    if len(ordered) != 40:
        raise ValueError("R06A inner cross-fit must contain exactly the 40 outer-train prompts")
    return {prompt: index % 4 for index, prompt in enumerate(ordered)}


def assert_nested_disjointness(outer_train: pd.DataFrame, outer_val: pd.DataFrame, inner_train: pd.DataFrame, inner_val: pd.DataFrame) -> None:
    for key in ("id", "prompt_id"):
        outer = set(outer_val[key].astype(str))
        train = set(inner_train[key].astype(str))
        val = set(inner_val[key].astype(str))
        if train.intersection(val) or train.intersection(outer) or val.intersection(outer):
            raise AssertionError(f"nested {key} sets overlap")
    if set(inner_train.id.astype(str)).union(inner_val.id.astype(str)) != set(outer_train.id.astype(str)):
        raise AssertionError("inner folds do not partition outer-train rows")


def _score_texts(model: WeightedSourceConditionedNgramLM, texts: Sequence[str], arms: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    scores = {arm: np.empty((len(texts), 18), dtype=np.float64) for arm in arms}
    saturation_counts = {arm: {str(t): {"saturated_pairs": 0, "total_position_class_pairs": 0} for t in ARM_TEMPERATURES[arm]} for arm in arms if arm in ARM_TEMPERATURES}
    for row, text in enumerate(texts):
        tensor = model.positionwise_log_likelihoods(text)
        n_observed = len(text.encode("utf-8")) if model.unit == "utf8_byte" else len(text)
        arm_scores, arm_saturation = scoring_arms(tensor, n_observed)
        for arm in arms:
            scores[arm][row] = arm_scores[arm]
            if arm in saturation_counts:
                for temperature, record in arm_saturation[arm].items():
                    saturation_counts[arm][temperature]["saturated_pairs"] += int(record["saturated_pairs"])
                    saturation_counts[arm][temperature]["total_position_class_pairs"] += int(record["total_position_class_pairs"])
    return scores, saturation_counts


def _merge_saturation(total: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    return {
        arm: {
            temperature: {
                **counts,
                "fraction_below_0_01": counts["saturated_pairs"] / counts["total_position_class_pairs"] if counts["total_position_class_pairs"] else 0.0,
            }
            for temperature, counts in by_temperature.items()
        }
        for arm, by_temperature in total.items()
    }


def _metadata_bytes(extra: dict[str, Any]) -> dict[bytes, bytes]:
    payload = {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        **extra,
    }
    return {str(key).encode("utf-8"): json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8") for key, value in payload.items()}


def _save_oof(path: Path, frame: pd.DataFrame, *, split_sha: str, unit: str, arm: str) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(_metadata_bytes({"r06_split_sha256": split_sha, "unit": unit, "scoring_arm": arm}))
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd", version="2.6")


def _write_model_state(path: Path, model: WeightedSourceConditionedNgramLM, *, split_sha: str, unit: str, fold: int, train_ids_sha: str, external_ids_sha: str) -> dict[str, Any]:
    path.mkdir(parents=True, exist_ok=True)
    model_path = path / "model_counts.json"
    _json_write(model_path, model.state_dict())
    manifest = {
        "format": "r06a_m7c0_model_manifest_v1",
        "kind": "weighted_m5b_ngram_counts",
        "unit": unit,
        "outer_fold": int(fold),
        "label_order": list(CANONICAL_LABELS),
        "files": {model_path.name: {"sha256": _sha256_file(model_path), "size_bytes": model_path.stat().st_size}},
        "train_ids_sha256": train_ids_sha,
        "external_ids_sha256": external_ids_sha,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    }
    _json_write(path / "model_manifest.json", manifest)
    return manifest


def _load_model_state(path: Path) -> tuple[WeightedSourceConditionedNgramLM, dict[str, Any]]:
    manifest = json.loads((path / "model_manifest.json").read_text(encoding="utf-8"))
    model_path = path / "model_counts.json"
    entry = manifest.get("files", {}).get(model_path.name, {})
    if entry.get("sha256") != _sha256_file(model_path):
        raise ValueError("saved weighted model SHA-256 does not match manifest")
    return WeightedSourceConditionedNgramLM.from_state_dict(json.loads(model_path.read_text(encoding="utf-8"))), manifest


def _ids_digest(values: Iterable[str]) -> str:
    return _sha256_bytes("\n".join(sorted(map(str, values))).encode("utf-8"))


def run_unit(
    unit: str,
    dev: pd.DataFrame,
    external: pd.DataFrame,
    split_sha: str,
    *,
    save: bool = True,
    arms: Sequence[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    if unit not in UNIT_CONFIGS:
        raise ValueError(f"unknown M7C-0 unit: {unit}")
    config = UNIT_CONFIGS[unit]
    arms = tuple(SCORING_ARMS if arms is None else arms)
    if not arms or set(arms).difference(SCORING_ARMS):
        raise ValueError("arms must be a non-empty subset of the four registered score arms")
    n_rows = len(dev)
    score_oof = {arm: np.zeros((n_rows, 18), dtype=np.float64) for arm in arms}
    probability_oof = {arm: np.zeros((n_rows, 18), dtype=np.float64) for arm in arms}
    saturation_total = {arm: {str(t): {"saturated_pairs": 0, "total_position_class_pairs": 0} for t in ARM_TEMPERATURES[arm]} for arm in ("C1", "C1n")}
    fold_records: dict[str, Any] = {}
    start = time.perf_counter()
    run_dirs = {arm: RUNS_ROOT / f"M7C0_{unit}_{arm}" for arm in arms}

    for outer_fold in range(5):
        fold_start = time.perf_counter()
        val_mask = dev.r06_dev_fold.to_numpy(dtype=int) == outer_fold
        outer_val = dev.loc[val_mask].reset_index(drop=True)
        outer_train = dev.loc[~val_mask].reset_index(drop=True)
        inner_assignment = _inner_fold_by_prompt(outer_train.prompt_id.tolist(), seed=20261207 + outer_fold)
        assignments = outer_train.prompt_id.astype(str).map(inner_assignment).to_numpy(dtype=int)
        inner_scores = {arm: np.zeros((len(outer_train), 18), dtype=np.float64) for arm in arms}
        for inner_fold in range(4):
            inner_val_mask = assignments == inner_fold
            inner_train_df = outer_train.loc[~inner_val_mask].reset_index(drop=True)
            inner_val_df = outer_train.loc[inner_val_mask].reset_index(drop=True)
            assert_nested_disjointness(outer_train, outer_val, inner_train_df, inner_val_df)
            train_texts = inner_train_df.text.tolist() + external.text.tolist()
            train_labels = inner_train_df.model.tolist() + external.model.tolist()
            weights = _balanced_sample_weights(inner_train_df.model.tolist(), external)
            model = WeightedSourceConditionedNgramLM(**config).fit(train_texts, train_labels, weights)
            inner_fold_scores, _ = _score_texts(model, inner_val_df.text.tolist(), arms)
            index_lookup = {identifier: index for index, identifier in enumerate(outer_train.id.astype(str))}
            target_indices = [index_lookup[identifier] for identifier in inner_val_df.id.astype(str)]
            for arm in arms:
                inner_scores[arm][target_indices] = inner_fold_scores[arm]
            del model
        if any(not np.isfinite(matrix).all() for matrix in inner_scores.values()):
            raise FloatingPointError("inner OOF score matrix contains non-finite values")
        if len(outer_train) != 720:
            raise AssertionError("strict nested A1-TB calibration must use 720 clean inner-OOF rows")
        calibrators = {arm: fit_a1_tb(inner_scores[arm], outer_train.model.tolist(), l2_reg=0.05) for arm in arms}

        outer_weights = _balanced_sample_weights(outer_train.model.tolist(), external)
        outer_model = WeightedSourceConditionedNgramLM(**config).fit(
            outer_train.text.tolist() + external.text.tolist(),
            outer_train.model.tolist() + external.model.tolist(),
            outer_weights,
        )
        outer_fold_scores, fold_saturation = _score_texts(outer_model, outer_val.text.tolist(), arms)
        parity_rows = min(3, len(outer_val))
        legacy_scores = outer_model.raw_log_likelihoods(outer_val.text.iloc[:parity_rows].tolist())
        if np.max(np.abs(outer_fold_scores["C0"][:parity_rows] - legacy_scores)) >= 1e-10:
            raise AssertionError("C0 positionwise parity with M5b raw_log_likelihoods failed")
        for arm in arms:
            score_oof[arm][np.flatnonzero(val_mask)] = outer_fold_scores[arm]
            probability_oof[arm][np.flatnonzero(val_mask)] = calibrate(outer_fold_scores[arm], calibrators[arm])
        for arm in ("C1", "C1n"):
            if arm not in fold_saturation:
                continue
            for temperature, record in fold_saturation[arm].items():
                saturation_total[arm][temperature]["saturated_pairs"] += int(record["saturated_pairs"])
                saturation_total[arm][temperature]["total_position_class_pairs"] += int(record["total_position_class_pairs"])

        fold_record: dict[str, Any] = {
            "fit_scope": "outer_train_40_prompts_plus_admitted_P1_P2",
            "inner_fit_prompts": 30,
            "inner_validation_prompts_per_fold": 10,
            "inner_folds": 4,
            "inner_oof_rows": 720,
            "outer_train_prompts": int(outer_train.prompt_id.nunique()),
            "outer_validation_prompts": int(outer_val.prompt_id.nunique()),
            "outer_train_rows": int(len(outer_train)),
            "outer_validation_rows": int(len(outer_val)),
            "outer_train_ids_sha256": _ids_digest(outer_train.id),
            "outer_validation_ids_sha256": _ids_digest(outer_val.id),
            "external_ids_sha256": _ids_digest(external.id),
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_SCOPE,
            "r06_split_sha256": split_sha,
            "calibration": {},
            "wall_seconds": 0.0,
        }
        for arm, state in calibrators.items():
            fold_record["calibration"][arm] = state
        if save:
            model_path = run_dirs["C0"] / f"fold_{outer_fold}"
            _write_model_state(
                model_path,
                outer_model,
                split_sha=split_sha,
                unit=unit,
                fold=outer_fold,
                train_ids_sha=fold_record["outer_train_ids_sha256"],
                external_ids_sha=fold_record["external_ids_sha256"],
            )
            # Cold-start reload must reproduce all outer-fold scores and probabilities.
            cold_model, model_manifest = _load_model_state(model_path)
            cold_fold_scores, _ = _score_texts(cold_model, outer_val.text.tolist(), arms)
            vs_oof = 0.0
            for arm in arms:
                calibrator_dir = run_dirs[arm] / f"fold_{outer_fold}"
                calibrator_dir.mkdir(parents=True, exist_ok=True)
                state = calibrators[arm]
                calibrator_path = calibrator_dir / "calibrator_state.json"
                _json_write(calibrator_path, state)
                _check_calibrator_state(json.loads(calibrator_path.read_text(encoding="utf-8")))
                calibrator_manifest = {
                    "format": "r06a_a1_tb_manifest_v1",
                    "kind": "a1_tb_calibrator",
                    "unit": unit,
                    "scoring_arm": arm,
                    "outer_fold": int(outer_fold),
                    "files": {calibrator_path.name: {"sha256": _sha256_file(calibrator_path), "size_bytes": calibrator_path.stat().st_size}},
                    "temperature": float(state["temperature"]),
                    "bias": state["bias"],
                    "inner_oof_rows": 720,
                    "train_ids_sha256": fold_record["outer_train_ids_sha256"],
                    "validation_ids_sha256": fold_record["outer_validation_ids_sha256"],
                    "training_scope": TRAINING_SCOPE,
                    "competition_submission_scope_status": SUBMISSION_SCOPE,
                    "r06_split_sha256": split_sha,
                }
                _json_write(calibrator_dir / "calibrator_manifest.json", calibrator_manifest)
                cold_probs = calibrate(cold_fold_scores[arm], json.loads(calibrator_path.read_text(encoding="utf-8")))
                expected_indices = np.flatnonzero(val_mask)
                vs_oof = max(
                    vs_oof,
                    float(np.max(np.abs(cold_fold_scores[arm] - score_oof[arm][expected_indices]))),
                    float(np.max(np.abs(cold_probs - probability_oof[arm][expected_indices]))),
                )
                fold_record["calibration"][arm]["cold_start_vs_oof_max_abs_diff"] = float(
                    max(
                        np.max(np.abs(cold_fold_scores[arm] - score_oof[arm][expected_indices])),
                        np.max(np.abs(cold_probs - probability_oof[arm][expected_indices])),
                    )
                )
                fold_record["calibration"][arm]["model_manifest_sha256"] = _sha256_file(model_path / "model_manifest.json")
            # Four independent JSON reloads of one fixed validation row must agree exactly.
            first_scores = None
            one_v_four_diff = 0.0
            if len(outer_val):
                for _replica in range(4):
                    reloaded, _ = _load_model_state(model_path)
                    replica_scores, _ = _score_texts(reloaded, [outer_val.text.iloc[0]], arms)
                    current = np.concatenate([replica_scores[arm][0] for arm in arms])
                    if first_scores is None:
                        first_scores = current
                    else:
                        one_v_four_diff = max(one_v_four_diff, float(np.max(np.abs(first_scores - current))))
            fold_record["cold_start_1v4_max_abs_diff"] = float(one_v_four_diff)
            fold_record["cold_start_vs_oof_max_abs_diff"] = float(vs_oof)
            fold_record["model_manifest_sha256"] = _sha256_file(model_path / "model_manifest.json")
            for arm in arms:
                arm_fold_dir = run_dirs[arm] / f"fold_{outer_fold}"
                fold_manifest = {
                    "format": "r06a_m7c0_fold_manifest_v1",
                    "unit": unit,
                    "scoring_arm": arm,
                    "outer_fold": int(outer_fold),
                    "model_manifest_relative_path": f"../../M7C0_{unit}_C0/fold_{outer_fold}/model_manifest.json",
                    "model_state_relative_path": f"../../M7C0_{unit}_C0/fold_{outer_fold}/model_counts.json",
                    "model_state_sha256": _sha256_file(model_path / "model_counts.json"),
                    "calibrator_manifest_sha256": _sha256_file(arm_fold_dir / "calibrator_manifest.json"),
                    "training_scope": TRAINING_SCOPE,
                    "competition_submission_scope_status": SUBMISSION_SCOPE,
                    "r06_split_sha256": split_sha,
                }
                _json_write(arm_fold_dir / "fold_manifest.json", fold_manifest)
        fold_record["wall_seconds"] = float(time.perf_counter() - fold_start)
        fold_records[str(outer_fold)] = fold_record
        print(f"M7C0 {unit} fold {outer_fold}: completed ({fold_record['wall_seconds']:.1f}s)", flush=True)
        del outer_model

    saturation = _merge_saturation(saturation_total)
    outputs: dict[str, pd.DataFrame] = {}
    metrics_by_arm: dict[str, Any] = {}
    for arm in arms:
        oof = dev[["id", "prompt_id", "r06_dev_fold", "model"]].copy()
        oof = oof.rename(columns={"r06_dev_fold": "dev_fold"})
        oof["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[probability_oof[arm].argmax(axis=1)]
        for index, label in enumerate(CANONICAL_LABELS):
            oof[f"score_{label}"] = score_oof[arm][:, index]
            oof[f"prob_{label}"] = probability_oof[arm][:, index]
        metrics = evaluate_arm(dev, score_oof[arm], probability_oof[arm], saturation.get(arm, {}))
        metrics.update({
            "unit": unit,
            "scoring_arm": arm,
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_SCOPE,
            "r06_split_sha256": split_sha,
            "folds": fold_records,
            "wall_seconds": float(time.perf_counter() - start),
            "m5b_config": config,
            "official_to_external_mass_per_class": "2:1",
            "calibrator": "A1-TB class-balanced NLL + 0.025 * ||b||^2, tau=[0.005,50], exact sum(b)=0, |b|<=5",
        })
        if save:
            run_dir = run_dirs[arm]
            run_dir.mkdir(parents=True, exist_ok=True)
            _save_oof(run_dir / "oof.parquet", oof, split_sha=split_sha, unit=unit, arm=arm)
            _json_write(run_dir / "metrics.json", metrics)
            _json_write(run_dir / "experiment_manifest.json", {
                "format": "r06a_m7c0_experiment_manifest_v1",
                "experiment_id": f"M7C0_{unit}_{arm}",
                "n_oof_rows": int(len(oof)),
                "label_order": list(CANONICAL_LABELS),
                "oof_file": "oof.parquet",
                "metrics_file": "metrics.json",
                "training_scope": TRAINING_SCOPE,
                "competition_submission_scope_status": SUBMISSION_SCOPE,
                "r06_split_sha256": split_sha,
            })
        outputs[arm] = oof
        metrics_by_arm[arm] = metrics
    return outputs, metrics_by_arm


def verify_unweighted_parity() -> float:
    """Check C0 against the inspected legacy M5b raw score with unit weights."""
    toy_texts = ["alpha beta", "a short line", "alpha gamma", "one more line"]
    toy_labels = [CANONICAL_LABELS[0], CANONICAL_LABELS[1], CANONICAL_LABELS[0], CANONICAL_LABELS[1]]
    config = BYTE_CONFIG
    legacy = _M5bBase(**config).fit(toy_texts, toy_labels)
    weighted = WeightedSourceConditionedNgramLM(**config).fit(toy_texts, toy_labels, np.ones(len(toy_texts)))
    query = ["alpha beta", "unseen text", ""]
    raw = legacy.raw_log_likelihoods(query)
    position_scores = []
    for text in query:
        tensor = weighted.positionwise_log_likelihoods(text)
        n_observed = len(text.encode("utf-8"))
        position_scores.append(tensor.sum(axis=0, dtype=np.float64) / max(1, n_observed))
    diff = float(np.max(np.abs(raw - np.asarray(position_scores))))
    if diff >= 1e-10:
        raise AssertionError(f"unweighted C0 parity failed: max_abs_diff={diff}")
    return diff


def _write_combined_artifacts(all_metrics: dict[str, Any], all_oof: dict[str, dict[str, pd.DataFrame]], dev: pd.DataFrame, split_sha: str) -> dict[str, Any]:
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    comparisons: dict[str, Any] = {}
    for unit in UNIT_CONFIGS:
        baseline = all_oof[unit]["C0"][[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
        for arm in ("C1n", "C1", "C2"):
            comparison = all_oof[unit][arm][[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
            comparisons[f"{unit}_{arm}_vs_C0"] = paired_prompt_bootstrap(dev, baseline, comparison, n_resamples=2000, seed=20261207)
            comparisons[f"{unit}_{arm}_vs_C0"]["primary"] = arm == "C1n"
    payload = {
        "format": "r06a_m7c0_summary_v1",
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
        "dev_rows": int(len(dev)),
        "dev_prompts": int(dev.prompt_id.nunique()),
        "unweighted_c0_legacy_parity_max_abs_diff": verify_unweighted_parity(),
        "metrics": all_metrics,
        "paired_prompt_cluster_bootstrap": {
            "metric": "balanced_accuracy_18",
            "resamples": 2000,
            "prompt_clusters": 50,
            "seed": 20261207,
            "comparisons": comparisons,
        },
    }
    _json_write(ARTIFACTS_ROOT / "m7c0_summary.json", payload)
    rows = []
    for unit, arms in all_metrics.items():
        for arm, metrics in arms.items():
            rows.append({
                "unit": unit,
                "arm": arm,
                "balanced_accuracy_18": metrics["balanced_accuracy_18"],
                "macro_f1_18": metrics["macro_f1_18"],
                "multi_class_log_loss": metrics["multi_class_log_loss"],
                "brier_score": metrics["brier_score"],
                "ece_15": metrics["ece_15"],
                "fold_balanced_accuracy_mean": metrics["fold_balanced_accuracy_mean"],
                "fold_balanced_accuracy_std": metrics["fold_balanced_accuracy_std"],
                "within_triple_sibling_accuracy_mean": metrics["within_triple_sibling_accuracy_mean"],
                "true_minus_best_sibling_score_margin_mean": metrics["true_minus_best_sibling_score_margin_mean"],
                "paired_bootstrap_delta_ba": "",
                "paired_bootstrap_ci_low": "",
                "paired_bootstrap_ci_high": "",
            })
    pd.DataFrame(rows).to_csv(ARTIFACTS_ROOT / "m7c0_metrics.csv", index=False)
    bootstrap_rows = []
    for name, record in comparisons.items():
        bootstrap_rows.append({
            "comparison": name,
            "estimate_delta_ba": record["estimate_delta_ba"],
            "ci_95_low": record["ci_95_percentile"][0],
            "ci_95_high": record["ci_95_percentile"][1],
            "bootstrap_sd": record["bootstrap_sd"],
            "resamples": record["n_resamples"],
            "seed": record["seed"],
            "primary": record["primary"],
        })
    pd.DataFrame(bootstrap_rows).to_csv(ARTIFACTS_ROOT / "m7c0_paired_bootstrap.csv", index=False)
    return payload


def run(save: bool = True) -> dict[str, Any]:
    dev, external, split_sha = load_r06a_inputs()
    all_metrics: dict[str, Any] = {}
    all_oof: dict[str, dict[str, pd.DataFrame]] = {}
    print(f"R06A M7C-0: Dev-50={len(dev)} rows / {dev.prompt_id.nunique()} prompts; admitted P1+P2={len(external)} rows", flush=True)
    print(f"R06 split SHA-256: {split_sha}; unweighted legacy parity={verify_unweighted_parity():.3g}", flush=True)
    for unit in ("byte", "char"):
        oof, metrics = run_unit(unit, dev, external, split_sha, save=save)
        all_oof[unit], all_metrics[unit] = oof, metrics
    summary = _write_combined_artifacts(all_metrics, all_oof, dev, split_sha) if save else {
        "metrics": all_metrics,
        "paired_prompt_cluster_bootstrap": {
            f"{unit}_{arm}_vs_C0": paired_prompt_bootstrap(
                dev,
                all_oof[unit]["C0"][[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64),
                all_oof[unit][arm][[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64),
                n_resamples=2000,
                seed=20261207,
            )
            for unit in UNIT_CONFIGS for arm in ("C1n", "C1", "C2")
        },
    }
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    run(save=not args.no_save)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
