"""From-scratch, source-conditioned smoothed n-gram language models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from ..schema import CANONICAL_LABELS
from .common import (
    RUNS_ROOT,
    authenticate_dev_frame,
    build_and_validate_oof,
    fold_id_digests,
    load_authenticated_dev_with_folds,
    protocol_config,
)

EXPERIMENTS = ("M5b_byte_ngram5_interp", "M5b_char_ngram4_add_alpha")
_BOS = 256
_EOS = 257
_UNK = -1


class SourceConditionedNgramLM:
    """18 independent class LMs; no identifiers or cross-row state are consumed."""

    def __init__(
        self,
        *,
        unit: str = "utf8_byte",
        order: int = 5,
        alpha: float = 0.05,
        interp_weights: Sequence[float] | None = None,
    ):
        if unit not in {"utf8_byte", "char"}:
            raise ValueError("unit must be 'utf8_byte' or 'char'")
        if order < 1 or alpha <= 0:
            raise ValueError("order and alpha must be positive")
        self.unit = unit
        self.order = int(order)
        self.alpha = float(alpha)
        weights = np.asarray(
            interp_weights if interp_weights is not None else np.ones(order), dtype=np.float64
        )
        if weights.shape != (order,) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("interp_weights must be finite, non-negative and match order")
        self.interp_weights = weights / weights.sum()
        self.vocabulary_: tuple[str, ...] | None = None
        self.char_to_id_: dict[str, int] | None = None
        self.class_counts_: dict[str, list[Counter[tuple[int, ...]]]] = {}
        self.context_counts_: dict[str, list[Counter[tuple[int, ...]]]] = {}

    def _fit_vocab(self, texts: Sequence[str]) -> None:
        if self.unit == "char":
            chars = sorted({char for text in texts for char in text})
            self.vocabulary_ = tuple(chars) + ("<UNK>", "<EOS>")
            self.char_to_id_ = {char: index for index, char in enumerate(chars)}
            self.unk_id_ = len(chars)
            self.eos_id_ = len(chars) + 1
            self.vocab_size_ = len(chars) + 2
        else:
            self.vocabulary_ = None
            self.char_to_id_ = None
            self.eos_id_ = _EOS
            self.vocab_size_ = 257  # all 256 byte values and EOS; BOS is context-only

    def _units(self, text: str) -> list[int]:
        if self.unit == "utf8_byte":
            return list(text.encode("utf-8"))
        assert self.char_to_id_ is not None
        return [self.char_to_id_.get(char, self.unk_id_) for char in text]

    @staticmethod
    def _context(tokens: Sequence[int], position: int, width: int) -> tuple[int, ...]:
        if width == 0:
            return ()
        prior = list(tokens[max(0, position - width):position])
        return (_BOS,) * (width - len(prior)) + tuple(prior)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "SourceConditionedNgramLM":
        if len(texts) != len(labels) or not texts:
            raise ValueError("fit requires equal non-empty text and label sequences")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("LM texts must be strings")
        unknown = set(labels).difference(CANONICAL_LABELS)
        if unknown:
            raise ValueError(f"LM fit contains unknown labels: {sorted(unknown)}")
        self._fit_vocab(texts)
        self.class_counts_ = {
            label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS
        }
        self.context_counts_ = {
            label: [Counter() for _ in range(self.order)] for label in CANONICAL_LABELS
        }
        for text, label in zip(texts, labels):
            tokens = self._units(text) + [self.eos_id_]
            class_tables = self.class_counts_[str(label)]
            class_contexts = self.context_counts_[str(label)]
            for position, target in enumerate(tokens):
                for ngram_order in range(1, self.order + 1):
                    context = self._context(tokens, position, ngram_order - 1)
                    class_tables[ngram_order - 1][context + (target,)] += 1
                    class_contexts[ngram_order - 1][context] += 1
        self.classes_ = tuple(CANONICAL_LABELS)
        self.is_fitted_ = True
        return self

    def _score_text(self, text: str) -> np.ndarray:
        tokens = self._units(text) + [self.eos_id_]
        score = np.zeros(len(CANONICAL_LABELS), dtype=np.float64)
        for position, target in enumerate(tokens):
            mixed_probability = np.zeros(len(CANONICAL_LABELS), dtype=np.float64)
            for order_index in range(self.order):
                context = self._context(tokens, position, order_index)
                ngram = context + (target,)
                probabilities = np.empty(len(CANONICAL_LABELS), dtype=np.float64)
                for class_index, label in enumerate(CANONICAL_LABELS):
                    denominator = self.context_counts_[label][order_index].get(context, 0) + self.alpha * self.vocab_size_
                    numerator = self.class_counts_[label][order_index].get(ngram, 0) + self.alpha
                    probabilities[class_index] = numerator / denominator
                mixed_probability += self.interp_weights[order_index] * probabilities
            score += np.log(np.maximum(mixed_probability, np.finfo(float).tiny))
        denominator_units = max(1, len(tokens) - 1)
        return score / denominator_units

    def raw_log_likelihoods(self, texts: Sequence[str]) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("LM must be fitted before scoring")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("LM texts must be strings")
        return np.asarray([self._score_text(text) for text in texts], dtype=np.float64).reshape(len(texts), 18)

    def predict_proba(self, texts: Sequence[str], temperature: float = 1.0) -> np.ndarray:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        return softmax(self.raw_log_likelihoods(texts) / float(temperature), axis=1)

    def ngram_count(self, label: str, order: int, ngram: tuple[int, ...]) -> int:
        if label not in self.class_counts_ or order < 1 or order > self.order:
            raise KeyError("unknown label or n-gram order")
        return int(self.class_counts_[label][order - 1].get(tuple(ngram), 0))


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _inner_fold_by_prompt(prompts: Sequence[str], *, seed: int, n_splits: int) -> dict[str, int]:
    unique = sorted(set(str(value) for value in prompts))
    ordered = sorted(
        unique,
        key=lambda prompt: (hashlib.sha256(f"{seed}::{prompt}".encode("utf-8")).hexdigest(), prompt),
    )
    if len(ordered) % n_splits:
        raise ValueError("inner prompt groups cannot be evenly divided into configured folds")
    return {prompt: index % n_splits for index, prompt in enumerate(ordered)}


def _fit_temperature(raw_ll: np.ndarray, labels: Sequence[str]) -> float:
    indices = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=int)
    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        scores = raw_ll / temperature
        return float(np.mean(logsumexp(scores, axis=1) - scores[np.arange(len(indices)), indices]))
    result = minimize_scalar(objective, bounds=(math.log(0.02), math.log(50.0)), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("inner OOF temperature calibration failed")
    return float(math.exp(result.x))


def _new_lm(exp_cfg: dict[str, Any]) -> SourceConditionedNgramLM:
    return SourceConditionedNgramLM(
        unit=exp_cfg["unit"],
        order=int(exp_cfg["order"]),
        alpha=float(exp_cfg["alpha"]),
        interp_weights=exp_cfg["interp_weights"],
    )


def _calibrate_outer_train(
    exp_cfg: dict[str, Any], train_df: Any, *, seed: int
) -> tuple[float, dict[str, Any]]:
    n_inner = int(exp_cfg.get("inner_cv_folds", 4))
    prompt_to_inner = _inner_fold_by_prompt(train_df["prompt_id"].astype(str), seed=seed, n_splits=n_inner)
    raw = np.zeros((len(train_df), len(CANONICAL_LABELS)), dtype=np.float64)
    assignments = train_df["prompt_id"].astype(str).map(prompt_to_inner).to_numpy()
    texts = train_df["text"].astype(str).tolist()
    labels = train_df["model"].astype(str).tolist()
    for inner_fold in range(n_inner):
        inner_train = assignments != inner_fold
        inner_val = ~inner_train
        model = _new_lm(exp_cfg).fit(
            [texts[i] for i in np.flatnonzero(inner_train)],
            [labels[i] for i in np.flatnonzero(inner_train)],
        )
        raw[inner_val] = model.raw_log_likelihoods([texts[i] for i in np.flatnonzero(inner_val)])
    temperature = _fit_temperature(raw, labels)
    return temperature, {
        "n_inner_folds": n_inner,
        "n_inner_oof_rows": int(len(train_df)),
        "inner_prompt_counts": {
            str(index): int(sum(value == index for value in prompt_to_inner.values())) for index in range(n_inner)
        },
        "inner_row_counts": {
            str(index): int(sum(value == index for value in assignments)) for index in range(n_inner)
        },
        "temperature": temperature,
        "fit_scope": "outer_train_fold_only",
    }


def run_experiment(exp_id: str, dev_df: Any | None = None, *, save: bool = True) -> tuple[Any, dict[str, Any]]:
    if exp_id not in EXPERIMENTS:
        raise ValueError(f"unknown R04 M5b experiment: {exp_id}")
    if dev_df is None:
        dev_df = load_authenticated_dev_with_folds()
    else:
        dev_df = authenticate_dev_frame(dev_df)
    config, protocol_hash = protocol_config()
    exp_cfg = config["m5b_generative_ngram_lm"][exp_id]
    texts = dev_df["text"].astype(str).tolist()
    labels = dev_df["model"].astype(str).tolist()
    probs = np.zeros((len(dev_df), len(CANONICAL_LABELS)), dtype=np.float64)
    logits = np.zeros_like(probs)
    raw_ll_all = np.zeros_like(probs)
    raw_probs_all = np.zeros_like(probs)
    fold_records: dict[str, Any] = {}
    temperatures: dict[str, float] = {}
    start = time.perf_counter()
    rss_before = _peak_rss_bytes()
    seed = int(exp_cfg.get("seed", config["global_seed"]))
    for fold in range(5):
        train_mask = dev_df["dev_fold"].to_numpy() != fold
        val_mask = ~train_mask
        train_indices = np.flatnonzero(train_mask)
        val_indices = np.flatnonzero(val_mask)
        train_df = dev_df.iloc[train_indices]
        fold_start = time.perf_counter()
        temperature, calibration = _calibrate_outer_train(exp_cfg, train_df, seed=seed + fold)
        model = _new_lm(exp_cfg).fit(
            [texts[i] for i in train_indices], [labels[i] for i in train_indices]
        )
        raw_ll = model.raw_log_likelihoods([texts[i] for i in val_indices])
        fold_probs = softmax(raw_ll / temperature, axis=1)
        probs[val_indices] = fold_probs
        logits[val_indices] = raw_ll / temperature
        raw_ll_all[val_indices] = raw_ll
        raw_probs_all[val_indices] = softmax(raw_ll, axis=1)
        temperatures[str(fold)] = temperature
        record = {
            "fit_scope": "train_fold_only",
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(val_indices)),
            **fold_id_digests(dev_df, fold),
            "calibration": calibration,
            "wall_seconds": float(time.perf_counter() - fold_start),
        }
        fold_records[str(fold)] = record
        if save:
            from .artifacts import save_ngram_artifact
            fold_dir = RUNS_ROOT / exp_id / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            save_ngram_artifact(fold_dir, exp_id, model, temperature)
        print(
            f"{exp_id}: completed outer fold {fold} in {record['wall_seconds']:.1f}s "
            f"(inner temperature {temperature:.5g})",
            flush=True,
        )
        del model

    provenance = {"model_name": exp_id, "protocol_sha256": protocol_hash, "folds": fold_records}
    _, metrics = build_and_validate_oof(
        dev_df,
        probs,
        logits,
        provenance,
        model_name=exp_id,
        extra_metrics={
            "wall_seconds": float(time.perf_counter() - start),
            "peak_rss_bytes": max(rss_before, _peak_rss_bytes()),
            "device": "cpu",
            "calibration_status": "UNCALIBRATED_RAW_LIKELIHOOD",
            "calibrated_probability_status": "FOLD_INTERNAL_PROMPT_GROUPED_TEMPERATURE",
            "raw_score_columns": [f"raw_ll_{label}" for label in CANONICAL_LABELS],
            "uncalibrated_probability_columns": [f"uncalibrated_prob_{label}" for label in CANONICAL_LABELS],
            "fold_temperatures": temperatures,
            "experiment_description": exp_cfg["description"],
        },
        extra_oof_columns={
            **{f"raw_ll_{label}": raw_ll_all[:, index] for index, label in enumerate(CANONICAL_LABELS)},
            **{f"uncalibrated_prob_{label}": raw_probs_all[:, index] for index, label in enumerate(CANONICAL_LABELS)},
        },
        save=save,
    )
    return _, metrics


def run_all_experiments(*, experiments: Sequence[str] = EXPERIMENTS, save: bool = True) -> dict[str, Any]:
    dev_df = load_authenticated_dev_with_folds()
    return {exp_id: run_experiment(exp_id, dev_df, save=save)[1] for exp_id in experiments}


def verify_cpu_repeatability(*, exp_id: str = "M5b_byte_ngram5_interp") -> dict[str, Any]:
    dev_df = load_authenticated_dev_with_folds()
    first_oof, first_metrics = run_experiment(exp_id, dev_df, save=False)
    second_oof, second_metrics = run_experiment(exp_id, dev_df, save=False)
    columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    if not np.array_equal(first_oof[columns].to_numpy(float), second_oof[columns].to_numpy(float)):
        raise AssertionError(f"{exp_id} repeated OOF probabilities are not exactly equal")
    if first_metrics["pooled_oof"] != second_metrics["pooled_oof"]:
        raise AssertionError(f"{exp_id} repeated OOF metrics differ")
    report = {"experiment_id": exp_id, "exact_oof_probability_match": True,
              "exact_metrics_match": True, "runs": 2}
    run_dir = RUNS_ROOT / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "repeatability.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="*", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--verify-repeatability", action="store_true")
    args = parser.parse_args(argv)
    run_all_experiments(experiments=args.experiments)
    if args.verify_repeatability:
        verify_cpu_repeatability()
    print(json.dumps({"completed": args.experiments, "repeatability_verified": args.verify_repeatability}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
