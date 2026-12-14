"""Pre-registered CPU sparse baselines B00-B03 for NTL-R04."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..schema import CANONICAL_LABELS
from .artifacts import save_sparse_artifact, save_uniform_artifact
from .common import (
    RUNS_ROOT,
    authenticate_dev_frame,
    build_and_validate_oof,
    fold_id_digests,
    load_authenticated_dev_with_folds,
    protocol_config,
)
from .features import DEFAULT_TOKENIZER_SPECS, FoldSparseFeaturePipeline

EXPERIMENTS = (
    "B00_uniform",
    "B01_char_tfidf_lr",
    "B02_word_style_lr",
    "B02_ablation_no_raw_length",
    "B03_combined_sparse_xrtok_lr",
    "B03_ablation_no_xrtok",
)


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _pipeline_for(exp_id: str, cfg: dict[str, Any]) -> FoldSparseFeaturePipeline:
    char_cfg = cfg.get("B01_char_tfidf_lr", {})
    word_cfg = cfg.get("B02_word_style_lr", {})
    combined_cfg = cfg.get("B03_combined_sparse_xrtok_lr", {})
    is_char = exp_id == "B01_char_tfidf_lr"
    is_word = exp_id in {"B02_word_style_lr", "B02_ablation_no_raw_length"}
    is_combined = exp_id in {"B03_combined_sparse_xrtok_lr", "B03_ablation_no_xrtok"}
    base = cfg[exp_id]
    return FoldSparseFeaturePipeline(
        include_char=is_char or is_combined,
        include_word=is_word or is_combined,
        include_raw_length=bool(base.get("include_raw_length", False if is_char else True)),
        include_normalized_style=bool(base.get("include_normalized_style", is_char is False)),
        include_cross_tokenizer=exp_id == "B03_combined_sparse_xrtok_lr",
        char_ngram_range=tuple(combined_cfg.get("char_ngram_range", char_cfg.get("char_ngram_range", (2, 5)))),
        char_max_features=int(combined_cfg.get("char_max_features", char_cfg.get("char_max_features", 80000))),
        char_min_df=int(char_cfg.get("char_min_df", 2)),
        word_ngram_range=tuple(combined_cfg.get("word_ngram_range", word_cfg.get("word_ngram_range", (1, 2)))),
        word_max_features=int(combined_cfg.get("word_max_features", word_cfg.get("word_max_features", 40000))),
        word_min_df=int(word_cfg.get("word_min_df", 2)),
        tokenizer_specs=DEFAULT_TOKENIZER_SPECS,
    )


def _ordered_probabilities(model: LogisticRegression, matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    raw = model.predict_proba(matrix)
    probabilities = np.zeros((raw.shape[0], len(CANONICAL_LABELS)), dtype=np.float64)
    decision = np.asarray(model.decision_function(matrix), dtype=np.float64)
    ordered_logits = np.zeros_like(probabilities)
    for column, label in enumerate(model.classes_):
        probabilities[:, CANONICAL_LABELS.index(str(label))] = raw[:, column]
        ordered_logits[:, CANONICAL_LABELS.index(str(label))] = decision[:, column]
    return probabilities, ordered_logits


def run_experiment(exp_id: str, dev_df: Any | None = None, *, save: bool = True) -> tuple[Any, dict[str, Any]]:
    if exp_id not in EXPERIMENTS:
        raise ValueError(f"unknown R04 M2 experiment: {exp_id}")
    if dev_df is None:
        dev_df = load_authenticated_dev_with_folds()
    else:
        dev_df = authenticate_dev_frame(dev_df)
    config, protocol_hash = protocol_config()
    exp_cfg = config["m2_sparse_experiments"][exp_id]
    labels = dev_df["model"].astype(str).to_numpy()
    ids = dev_df["id"].astype(str).to_numpy()
    texts = dev_df["text"].astype(str).tolist()
    probabilities = np.zeros((len(dev_df), len(CANONICAL_LABELS)), dtype=np.float64)
    logits = np.zeros_like(probabilities)
    fold_records: dict[str, Any] = {}
    start = time.perf_counter()
    rss_before = _peak_rss_bytes()
    seed = int(exp_cfg.get("seed", config["global_seed"]))

    for fold in range(5):
        train_mask = dev_df["dev_fold"].to_numpy() != fold
        val_mask = ~train_mask
        train_idx = np.flatnonzero(train_mask)
        val_idx = np.flatnonzero(val_mask)
        fold_start = time.perf_counter()
        if exp_id == "B00_uniform":
            fold_probs = np.full((len(val_idx), 18), 1.0 / 18.0, dtype=np.float64)
            fold_logits = np.log(fold_probs)
            artifact = {"kind": "uniform", "label_order": list(CANONICAL_LABELS)}
        else:
            pipeline = _pipeline_for(exp_id, config["m2_sparse_experiments"])
            train_matrix = pipeline.fit_transform([texts[i] for i in train_idx])
            val_matrix = pipeline.transform([texts[i] for i in val_idx])
            classifier_cfg = config["m2_sparse_experiments"].get(
                "B03_combined_sparse_xrtok_lr" if exp_id.startswith("B03") else exp_id,
                exp_cfg,
            )
            if exp_id == "B01_char_tfidf_lr":
                classifier_cfg = exp_cfg
            model = LogisticRegression(
                C=float(classifier_cfg["C"]),
                max_iter=int(classifier_cfg["max_iter"]),
                class_weight="balanced",
                solver="lbfgs",
                random_state=seed,
            )
            model.fit(train_matrix, labels[train_idx])
            fold_probs, fold_logits = _ordered_probabilities(model, val_matrix)
            artifact = {"kind": "sparse_lr", "pipeline": pipeline, "classifier": model,
                        "label_order": list(CANONICAL_LABELS), "experiment_id": exp_id}
            del train_matrix, val_matrix
        probabilities[val_idx] = fold_probs
        logits[val_idx] = fold_logits
        digests = fold_id_digests(dev_df, fold)
        fold_records[str(fold)] = {
            "fit_scope": "train_fold_only",
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            **digests,
            "wall_seconds": time.perf_counter() - fold_start,
        }
        if save:
            fold_dir = RUNS_ROOT / exp_id / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            if exp_id == "B00_uniform":
                save_uniform_artifact(fold_dir, exp_id)
            else:
                save_sparse_artifact(fold_dir, exp_id, pipeline, model)
        print(
            f"{exp_id}: completed outer fold {fold} in "
            f"{fold_records[str(fold)]['wall_seconds']:.1f}s",
            flush=True,
        )
        if exp_id != "B00_uniform":
            del pipeline, model
        del artifact, fold_probs, fold_logits
    provenance = {
        "model_name": exp_id,
        "protocol_sha256": protocol_hash,
        "folds": fold_records,
    }
    oof, metrics = build_and_validate_oof(
        dev_df,
        probabilities,
        logits,
        provenance,
        model_name=exp_id,
        extra_metrics={
            "wall_seconds": float(time.perf_counter() - start),
            "peak_rss_bytes": max(rss_before, _peak_rss_bytes()),
            "device": "cpu",
            "experiment_description": exp_cfg["description"],
        },
        save=save,
    )
    return oof, metrics


def run_all_experiments(*, experiments: Sequence[str] = EXPERIMENTS, save: bool = True) -> dict[str, Any]:
    dev_df = load_authenticated_dev_with_folds()
    results: dict[str, Any] = {}
    for exp_id in experiments:
        _, metrics = run_experiment(exp_id, dev_df, save=save)
        results[exp_id] = metrics
    return results


def verify_cpu_repeatability(*, exp_id: str = "B03_combined_sparse_xrtok_lr") -> dict[str, Any]:
    """Fit twice from scratch and demand byte-identical OOF probability arrays."""
    dev_df = load_authenticated_dev_with_folds()
    first_oof, first_metrics = run_experiment(exp_id, dev_df, save=False)
    second_oof, second_metrics = run_experiment(exp_id, dev_df, save=False)
    columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    first = first_oof[columns].to_numpy(dtype=np.float64)
    second = second_oof[columns].to_numpy(dtype=np.float64)
    if not np.array_equal(first, second):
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
